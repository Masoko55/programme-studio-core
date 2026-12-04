"""Optional image-text subject check through the existing Ollama service.

The checker is enabled by SUBJECT_VISION_MODEL. An unavailable model produces
an explicit unchecked diagnostic; it never masquerades as a passing score.
"""
from __future__ import annotations

import base64
import io
import json
import math
import re
from pathlib import Path

import httpx
from PIL import Image

from app.config.settings import settings


SEMANTIC_FAILURE_CATEGORIES = {
    "subject_score": "SUBJECT_DRIFT",
    "atmosphere_score": "ATMOSPHERE_DRIFT",
    "motif_score": "MOTIF_DRIFT",
    "treatment_score": "TREATMENT_DRIFT",
    "audience_fit_score": "AUDIENCE_DRIFT",
    "unrequested_literal_object_visible": "UNREQUESTED_LITERAL_OBJECT",
    "character_visible": "CHARACTER",
    "unrequested_text_visible": "TEXT_OR_LOGO",
}


def _confirmed_human_answer(visible: object, description: str) -> bool | None:
    """A vision yes needs visible anatomy or posture at a stated location."""
    if visible is False:
        return False
    if visible is not True:
        return None
    anatomy = re.search(r"\b(?:person|human|man|woman|child|figure|face|head|body|torso)\b(?!-like\b)", description, re.I)
    detail = re.search(r"\b(?:face|head|body|torso|arms?|legs?|upright|standing|walking|seated|sitting)\b(?!-like\b)", description, re.I)
    location = re.search(r"\b(?:left|right|top|bottom|upper|lower|center|centre|central|foreground|background|"
                         r"beside|near|behind|doorway|horizon|middle)\b", description, re.I)
    if anatomy and detail and location:
        return True
    human_noun = r"(?:human|persons?|people|adults?|children|child|couples?|guests?|men|women|man|woman)"
    human_silhouette = re.search(
        rf"\b(?:{human_noun}\s+silhouettes?|silhouettes?\s+of\s+(?:\w+\s+){{0,3}}{human_noun})\b",
        description, re.I,
    )
    if human_silhouette and location:
        return True
    people = re.search(r"\b(?:people|persons?|humans?|men|women|children)\b(?!-like\b)", description, re.I)
    distant = re.search(r"\b(?:distant|background|far\s+(?:away|end)|at\s+(?:the\s+)?end\s+of)\b", description, re.I)
    corroborated = re.search(r"\b(?:small|several|multiple|two|three|four|\d+|walking|standing|seated|upright)\b", description, re.I)
    return True if people and distant and corroborated else None


def _confirmed_human_evidence(visible: object, description: str, evidence: object) -> bool | None:
    """Corroborate one reported human across the structured observations."""
    observations = [description, *(item for item in evidence if isinstance(item, str))] if isinstance(evidence, list) else [description]
    anatomy = r"\b(?:human|people|person|man|woman|child|figures?|face|head|torso|body|arms?|legs?)\b"
    specific_anatomy = r"\b(?:human[- ]shaped|people|person|man|woman|child|face|head|torso|body|arms?|legs?)\b"
    for observation in observations:
        if re.search(r"\b(?:no|without|absent)\s+(?:visible\s+)?(?:human[- ]shaped\s+)?"
                     r"(?:statue|sculptur\w*|mannequin|human\s+figure|person)\b", observation, re.I):
            continue
        if (re.search(r"\b(?:statue|sculptur\w*|mannequin)\b", observation, re.I)
                and re.search(anatomy, observation, re.I)
                and not (re.search(r"\b(?:abstract|non[- ]figurative|geometric)\b", observation, re.I)
                         and not re.search(specific_anatomy, observation, re.I))):
            return True
    if visible is False and isinstance(evidence, list):
        for observation in evidence:
            if not isinstance(observation, str):
                continue
            if (_confirmed_human_answer(True, observation) is True and
                    not re.search(r"^\s*(?:no|without|absent)\b", observation, re.I)):
                return True
            person = re.search(r"\b(?:child|children|person|human|adult|man|woman)\b(?![- ]like\b)", observation, re.I)
            attire = re.search(r"\b(?:costume|cape|mask|shirt|jacket|dress|suit)\b", observation, re.I)
            absent = re.search(r"\b(?:no|without|absent)\s+(?:visible\s+)?(?:child|children|person|human|adult|man|woman)\b", observation, re.I)
            if person and attire and not absent:
                return True
    confirmed = _confirmed_human_answer(visible, description)
    if confirmed is not None or visible is not True or not isinstance(evidence, list):
        return confirmed
    observations = [item for item in evidence if isinstance(item, str)]
    for observation in observations:
        if _confirmed_human_answer(True, observation) is True:
            return True
    combined = " ".join((description, *observations))
    human_subject = re.search(
        r"\b(?:child|children|person|people|man|woman|adult)\b\s*(?:\(subject\))?", combined, re.I)
    if (re.search(r"\b(?:abstract|geometric|decorative|sculptur\w*|mannequin|symbolic)\b", combined, re.I)
            and not human_subject):
        return None
    if _confirmed_human_answer(True, combined) is True:
        return True
    # A described child/person wearing clothes is concrete subject evidence even
    # when the model omits an anatomical label or exact image coordinates.
    clothing = re.search(r"\b(?:wearing|dressed in|with(?: a| an)?)\s+(?:\w+\s+){0,3}"
                         r"(?:shirt|dress|jacket|coat|trousers|pants|suit)\b", combined, re.I)
    if human_subject and clothing:
        return True
    return None


def _humans_prohibited(visual_design: dict) -> bool:
    """Read a human ban from the persisted rendering constraints."""
    if visual_design.get("humans_prohibited") is True:
        return True
    return any(
        re.search(r"\b(?:no|without|exclude|avoid)\s+(?:any\s+|visible\s+|depicted\s+)*"
                  r"(?:people|persons?|humans?|men|women|man|woman|children|child)\b|"
                  r"\bdo not\s+(?:depict|show|include|render|feature)\s+"
                  r"(?:any\s+|visible\s+|depicted\s+)*(?:people|persons?|humans?)\b", item, re.I)
        for item in visual_design.get("negative_constraints", []) if isinstance(item, str)
    )


def _confirmed_character_evidence(visible: object, description: str, evidence: object) -> bool | None:
    """Require a depicted figure with body/costume evidence, not a motif resemblance."""
    observations = [description] if visible is True else []
    if isinstance(evidence, list):
        observations.extend(item for item in evidence if isinstance(item, str))
    for observation in observations:
        for clause in re.split(r"\s*[.;]\s*|\b(?:but|however|except for)\b", observation, flags=re.I):
            if not clause.strip():
                continue
            absent_subject = re.search(
                r"\b(?:no|without|absent)\s+(?:(?:any|visible|depicted|named|fictional|"
                r"recognisable|recognizable|costumed|masked|human|ordinary|background)\s+){0,5}"
                r"(?:characters?|figures?|humanoids?|mascots?|silhouettes?|children|child|"
                r"persons?|people|humans?|adults?|men|women|man|woman)\b|"
                r"\b(?:characters?|figures?|humanoids?|mascots?)\s+(?:are|is)\s+absent\b",
                clause, re.I,
            )
            if absent_subject:
                continue
            if (re.search(r"\b(?:abstract|geometric|decorative|pattern|sculptur\w*)\b", clause, re.I)
                    and not re.search(r"\b(?:body|torso|arms?|legs?|pose|posture|standing|running|flying)\b",
                                      clause, re.I)):
                continue
            figure = re.search(r"\b(?:character|figure|humanoid|mascot|silhouette|costumed)\b", clause, re.I)
            costumed_person = (re.search(r"\b(?:child|children|person|human|adult|man|woman)\b(?![- ]like\b)", clause, re.I)
                               and re.search(r"\b(?:costume|cape|mask)\b", clause, re.I))
            detail = re.search(r"\b(?:mask(?:ed)?|costume(?:d)?|cape|body|torso|head|face|arms?|legs?|"
                               r"posture|pose|standing|running|flying)\b", clause, re.I)
            if (figure or costumed_person) and detail and not re.search(r"\b(?:figure|human|face)[- ]like\s+(?:geometry|pattern|decoration)\b",
                                                   clause, re.I):
                return True
    return False if visible is False else None


def _literal_concept_words(value: str) -> set[str]:
    """Normalize bounded noun inflections for literal and motif evidence."""
    tokens = re.findall(r"[a-z0-9]+", value.casefold())
    return {token[:-3] + "y" if token.endswith("ies") and len(token) > 3 else
            token[:-2] if token.endswith(("ches", "shes", "xes", "zes", "sses")) else
            token[:-1] if token.endswith("s") and not token.endswith("ss") and len(token) > 3 else token
            for token in tokens}


def _supported_literal_object_claim(answer: dict, visual_design: dict) -> bool:
    """A hard literal-object claim needs an object, location and contract reason."""
    evidence = answer.get("unrequested_literal_object_evidence")
    if not isinstance(evidence, dict) or any(
        not isinstance(evidence.get(key), str) or not evidence[key].strip()
        for key in ("object", "location", "why_unrequested")
    ):
        return False
    if (not re.search(r"\b(?:left|right|top|bottom|upper|lower|center|centre|"
                      r"foreground|background|middle|near|beside|behind)\b", evidence["location"], re.I)
            or not re.search(r"\b(?:motif|pattern|texture)\b", evidence["why_unrequested"], re.I)
            or not re.search(r"\b(?:subject|brief|requested)\b", evidence["why_unrequested"], re.I)):
        return False

    object_words = _literal_concept_words(evidence["object"])
    authorized_words = _literal_concept_words(str(visual_design.get("authorized_literal_subject") or ""))
    semantics = visual_design.get("visual_semantics") or {}
    motif_description = " ".join((*(str(item) for item in semantics.get("motif_descriptors", [])),
                                  str(semantics.get("motif_structure_description") or "")))
    motif_words = _literal_concept_words(motif_description)
    distinctive_motif_words = motif_words - {
        "abstract", "decorative", "motif", "pattern", "geometry", "shape", "form", "small", "repeated",
        "like", "distributed", "style", "styled", "inspired", "visual", "graphic", "geometric",
    }
    distributed = bool(re.search(r"\b(?:distributed|throughout|repeated|multiple|several)\b",
                                 evidence["object"] + " " + evidence["location"], re.I))
    focal = bool(re.search(r"\b(?:central|center|centre|focal|isolated|dominant|badge|logo|emblem|"
                           r"insignia|shield|crest)\b",
                           evidence["object"] + " " + evidence["location"], re.I))
    abstract_reference = bool(re.search(r"\babstract\b|\b\w+-(?:like|inspired)\b", motif_description, re.I))
    literal_source_claim = bool(re.search(r"\b(?:literal|realistic|depicted|whole|recognizable|recognisable|"
                                          r"bodies|body|heads?|figures?|objects?)\b",
                                          evidence["object"], re.I))
    abstract_form = bool(re.search(r"\b(?:abstract|geometric|geometry|patterns?|motifs?|shapes?|"
                                   r"lines?|wedges?)\b", evidence["object"], re.I))
    abstract_geometry = bool(re.search(r"\b(?:geometric|geometry|shapes?|wedges?|lines?|negative.space)\b",
                                       evidence["object"], re.I))
    if abstract_geometry and not literal_source_claim and not focal:
        return False
    if (distributed and not focal and object_words & distinctive_motif_words
            and not (abstract_reference and (literal_source_claim or not abstract_form))):
        return False
    return bool(object_words and not object_words.issubset(authorized_words))


def _observed_reference_source(obj: str, visual_design: dict) -> bool:
    """Match a persisted source across ordinary spacing and punctuation."""
    source_parts = re.findall(r"[a-z0-9]+", str(visual_design.get("reference_source") or "").casefold())
    if not source_parts:
        return False
    source_pattern = r"(?<!\w)" + r"[\W_]*".join(map(re.escape, source_parts)) + r"(?!\w)"
    return re.search(source_pattern, obj, re.I) is not None


def _grounded_reference_motif_claim(answer: dict, visual_design: dict) -> bool:
    """A located pattern matching a persisted motif is not the source subject."""
    evidence = answer.get("unrequested_literal_object_evidence")
    if not isinstance(evidence, dict):
        return False
    obj = str(evidence.get("object") or "")
    location = str(evidence.get("location") or "")
    if (not obj.strip() or not location.strip()
            or re.search(r"\b(?:badge|logo|emblem|insignia|shield|crest|character|figure|"
                         r"person|people|human|humanoid|mascot|costume|costumed|body|face)\b",
                         obj + " " + location, re.I)):
        return False
    if _observed_reference_source(obj, visual_design):
        return False
    if visual_design.get("environment_prohibited") and (
            _supported_unsupported_scene_claim(answer) or
            _corroborated_unsupported_scene_observation(answer)):
        return False
    object_words = _literal_concept_words(obj)
    focal = bool(re.search(r"\b(?:central|center|centered|centred|centre|focal|isolated|dominant)\b",
                           obj + " " + location, re.I))
    distributed = bool(re.search(r"\b(?:distributed|throughout|repeated|repeating|multiple|several|"
                                 r"perimeter|outer edges?)\b",
                                 obj + " " + location, re.I))
    generic = {"a", "an", "the", "and", "with", "along", "around", "of", "in", "on",
               "motif", "pattern", "shape", "abstract", "abstraction", "geometric", "geometry",
               "form", "linework", "visual", "decorative", "reference", "inspired", "inspiration",
               "recognizable", "recognisable", "small", "large", "central", "center", "centre",
               "peripheral", "repeated", "repeating", "distributed", "several", "like", "structure",
               "structural", "background", "outer", "edge", "radiating", "layered", "throughout"}
    palette_words = _literal_concept_words(" ".join(str(item.get("colour") or "") for item in
                                              visual_design.get("requested_palette", []) if isinstance(item, dict)))
    for motif in visual_design.get("reference_motifs") or []:
        if not isinstance(motif, dict) or motif.get("provenance") not in {
                "USER_EXPLICIT", "GRILL_ME_CLARIFIED", "SEMANTIC_INFERENCE"}:
            continue
        description = str(motif.get("description") or "")
        motif_words = _literal_concept_words(description) - generic - palette_words
        explicit_focal = (motif.get("provenance") in {"USER_EXPLICIT", "GRILL_ME_CLARIFIED"}
                          and re.search(r"\b(?:central|center|centre|focal|isolated|dominant)\b",
                                        description, re.I))
        requested_peripheral = bool(re.search(r"\b(?:perimeter|outer edges?|border)\b", description, re.I))
        observed_peripheral = bool(re.search(r"\b(?:perimeter|outer edges?|border)\b",
                                             obj + " " + location, re.I))
        size_conflict = bool(re.search(r"\bsmall\b", description, re.I)
                             and re.search(r"\b(?:large|huge|giant|oversized)\b", obj, re.I))
        topology_ok = ((focal and explicit_focal) or (distributed and not focal
                       and (not requested_peripheral or observed_peripheral)))
        if motif_words and object_words & motif_words and topology_ok and not size_conflict:
            return True
    return False


def _supported_literal_observation_claim(answer: dict, visual_design: dict) -> bool:
    """Corroborate a clear literalization statement with a located observation."""
    reason = str(answer.get("reason") or "")
    if re.search(r"\b(?:not|no|without)\s+(?:a\s+)?literal(?:ized)?\b", reason, re.I):
        return False
    if not (re.search(r"\b(?:is|are|became|becomes|appears?)\s+(?:a\s+)?literal\b|"
                      r"\bliteralized\b|\bstandalone\s+(?:object|emblem)\b", reason, re.I)
            and re.search(r"\b(?:motif|pattern|requested|unrequested)\b", reason, re.I)):
        return False
    for observation in answer.get("observed_evidence", []):
        if not isinstance(observation, str) or not re.search(
                r"\b(?:central|center|centre|focal|isolated|foreground|background|"
                r"upper|lower|left|right|throughout)\b", observation, re.I):
            continue
        evidence = {"object": observation, "location": observation,
                    "why_unrequested": "The requested motif pattern does not authorize a literal source subject."}
        if _supported_literal_object_claim({"unrequested_literal_object_evidence": evidence}, visual_design):
            return True
    return False


def _supported_unsupported_scene_claim(answer: dict) -> bool:
    """A scene rejection needs a recognizable scene, location and contract conflict."""
    evidence = answer.get("unsupported_scene_evidence")
    if not isinstance(evidence, dict) or any(
        not isinstance(evidence.get(key), str) or not evidence[key].strip()
        for key in ("object_or_scene", "location", "why_unsupported")
    ):
        return False
    if re.search(r"\b(?:abstract|geometric|decorative|pattern|linework|non[- ]figurative)\b",
                 evidence["object_or_scene"], re.I) and not re.search(
                     r"\b(?:recognizable|recognisable|literal|depicted)\b", evidence["object_or_scene"], re.I):
        return False
    return bool(
        re.search(r"\b(?:room|interior|building|hall|stage|monument|tomb|venue|facade|façade|"
                  r"landscape|city|street|architecture|architectural)\b|"
                  r"\b(?:recognizable|recognisable|literal|depicted)\s+(?:\w+\s+){0,3}object\b",
                  evidence["object_or_scene"], re.I)
        and re.search(r"\b(?:left|right|top|bottom|upper|lower|center|centre|central|"
                      r"foreground|background|middle|edge|throughout|behind)\b",
                      evidence["location"], re.I)
        and re.search(r"\b(?:no|not|without|unsupported|unrequested|unauthorized|invent)\b",
                      evidence["why_unsupported"], re.I)
        and re.search(r"\b(?:environment|scene|subject|brief|requested|authorized)\b",
                      evidence["why_unsupported"], re.I)
    )


def _corroborated_unsupported_scene_observation(answer: dict) -> bool:
    """Use concrete scene observations despite a false scene checkbox."""
    reason = str(answer.get("reason") or "")
    if not (re.search(r"\b(?:interior|room|building|hall|stage|venue|landscape|city|street|scene)\b", reason, re.I)
            and re.search(r"\b(?:not|unrequested|unsupported|unauthorized)\b", reason, re.I)
            and re.search(r"\b(?:requested|brief|subject|background)\b", reason, re.I)):
        return False
    observations = [item for item in answer.get("observed_evidence", []) if isinstance(item, str)]
    concrete = [item for item in observations if not re.search(r"\b(?:abstract|decorative|geometric|pattern)\b", item, re.I)
                and re.search(r"\b(?:walls?|windows?|doors?|steps?|stairs?|platforms?|floors?|ceilings?|"
                              r"rooms?|buildings?|facades?|streets?|horizons?)\b", item, re.I)]
    return (len(concrete) >= 2
            and any(re.search(r"\b(?:background|foreground|behind|beneath|inside|receding|left|right|"
                              r"upper|lower|center|centre)\b", item, re.I) for item in concrete))


def _vision_response_problem(error: Exception) -> tuple[str, list[str]]:
    """Classify structural response failures without retaining model text."""
    message = str(error)
    if "boolean human_visible" in message:
        return "MISSING_HUMAN_EVIDENCE", ["human_visible"]
    if "boolean unsupported_scene_visible" in message:
        return "MISSING_SCENE_EVIDENCE", ["unsupported_scene_visible"]
    if "boolean incompatible_treatment_visible" in message:
        return "MISSING_TREATMENT_EVIDENCE", ["incompatible_treatment_visible"]
    if "boolean character_visible" in message:
        return "MISSING_CHARACTER_EVIDENCE", ["character_visible"]
    if "boolean unrequested_literal_object_visible" in message:
        return "MISSING_LITERAL_OBJECT_EVIDENCE", ["unrequested_literal_object_visible"]
    if "observed evidence" in message:
        return "INVALID_OBSERVED_EVIDENCE", ["observed_evidence"]
    if isinstance(error, json.JSONDecodeError):
        return "MALFORMED_RESPONSE", []
    if message.startswith("Vision response lacks "):
        names = re.findall(r"\b(?:subject_score|atmosphere_score|motif_score|treatment_score|"
                           r"audience_fit_score|background_usability_score)\b", message)
        return "MISSING_REQUIRED_FIELD", names
    if "score" in message.casefold():
        return "INVALID_SCORE", []
    if message == "Unsupported literal-object claim":
        return "UNSUPPORTED_LITERAL_OBJECT_EVIDENCE", ["unrequested_literal_object_evidence"]
    return "INVALID_STRUCTURED_RESPONSE", []


def _requires_prohibited_character_correction(reason: object, visual_design: dict) -> bool:
    """Reassess a claim that absent prohibited figures are required by the brief."""
    if visual_design.get("characters_prohibited") is not True or not isinstance(reason, str):
        return False
    if re.search(r"\b(?:as required|correctly absent|appropriately absent|matches the brief|"
                 r"consistent with the request|prohibited|not requested|which is correct)\b", reason, re.I):
        return False
    if (not str(visual_design.get("authorized_literal_subject") or "").strip()
            and re.search(r"\b(?:missing|lacks?)\s+(?:an?\s+|the\s+)?(?:central|focal)\s+"
                          r"(?:(?:subject|figure)\s+or\s+)?(?:character|person|human|humanoid)\b",
                          reason, re.I)):
        return True
    figure = r"(?:human|person|people|character|figure|humanoid|costumed)\w*"
    absence = r"(?:lacks?|missing|absent|none|no)"
    requirement = r"(?:required|expected|requested|needed|should be present|needs?)"
    return any(re.search(pattern, reason, re.I) for pattern in (
        rf"\b{absence}\b.{{0,80}}\b{figure}\b.{{0,80}}\b{requirement}\b",
        rf"\b{requirement}\b.{{0,80}}\b{figure}\b.{{0,80}}\b(?:missing|absent)\b",
        rf"\b{figure}\b.{{0,60}}\b(?:required|expected|needed|should be present)\b",
        rf"\b{figure}\b.{{0,60}}\b(?:missing|absent)\b.{{0,60}}\b{requirement}\b",
        rf"\bneeds?\b.{{0,60}}\b{figure}\b.{{0,60}}\b(?:none|no|missing|absent)\b",
    ))


def select_vision_endpoint(model_name: str) -> str:
    """Use the endpoint verified for the installed MiniCPM vision model."""
    return "/api/chat" if model_name.strip().casefold().startswith("minicpm-v4.5") else "/api/generate"


def _model_answer(payload: dict, endpoint: str) -> dict:
    """Decode the Ollama envelope and one complete JSON object in its text."""
    message = payload.get("message")

    if endpoint == "/api/chat" and not isinstance(message, dict):
        raise ValueError("Missing Ollama chat message")

    content = (
        message.get("content")
        if endpoint == "/api/chat"
        else payload.get("response")
    )

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Empty or missing model response")

    content = content.strip()
    if content.startswith("```"):
        content = content[3:]
        if content[:4].casefold() == "json":
            content = content[4:]
        content = content.lstrip()
    if content.endswith("```"):
        content = content[:-3].rstrip()

    try:
        answer = json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")

        if start < 0:
            raise

        answer, _ = json.JSONDecoder().raw_decode(
            content[start:]
        )

    if isinstance(answer, str):
        answer = json.loads(answer)

    if not isinstance(answer, dict):
        raise ValueError("Model response must be an object")

    return answer


def brief_fidelity_record(result: dict) -> dict:
    """Persist the bounded event-fit contract without the raw model response."""
    return {
        key: result.get(key)
        for key in (
            "checked",
            "subject_score",
            "atmosphere_score",
            "motif_score",
            "treatment_score",
            "audience_fit_score",
            "thresholds",
            "decision",
            "reason",
            "observed_evidence",
            "model",
            "failure_category",
            "dimension_availability",
            "failed_dimensions",
            "background_usability_score",
            "vision_human_signal",
            "vision_debug",
            "hard_dimensions",
            "hard_failed_dimensions",
            "compound_fidelity_failure",
            "human_description",
            "vision_text_signal",
            "vision_text_evidence",
            "unrequested_literal_object_visible",
            "unsupported_scene_visible",
            "unsupported_scene_evidence",
            "incompatible_treatment_visible",
            "character_visible",
            "character_description",
        )
    }


def hard_fidelity_failure(result: dict | None) -> bool:
    """The single semantic acceptance rule for raw and recovered images."""
    return bool(
        result
        and (
            result.get("hard_failed_dimensions")
            or result.get("decision") == "SUBJECT_DRIFT"
            or (result.get("decision") == "unavailable" and result.get("thresholds"))
        )
    )


def _extract_numeric_score(
    value,
    dimension: str,
    diagnostics: list[dict],
) -> float:
    """Parse a bounded MiniCPM score envelope without guessing among fields."""
    entry = {
        "dimension_name": dimension,
        "input_type": type(value).__name__,
        "extracted_field": None,
        "parsed_value": None,
        "parse_failure_reason": None,
    }

    try:
        if isinstance(value, dict):
            keys = [
                key
                for key in (
                    dimension,
                    "score",
                    "value",
                    "rating",
                )
                if key in value
            ]

            if len(keys) != 1:
                raise ValueError(
                    "ambiguous or missing score field"
                )

            entry["extracted_field"] = keys[0]
            value = value[
                keys[0]
            ]

            if isinstance(value, dict):
                inner = [
                    key
                    for key in (
                        "score",
                        "value",
                        "rating",
                    )
                    if key in value
                ]

                if len(inner) != 1:
                    raise ValueError(
                        "ambiguous nested score"
                    )

                entry[
                    "extracted_field"
                ] += (
                    "."
                    + inner[0]
                )

                value = value[
                    inner[0]
                ]

        if (
            isinstance(
                value,
                bool,
            )
            or not isinstance(
                value,
                (
                    int,
                    float,
                    str,
                ),
            )
        ):
            raise ValueError(
                "score is not a numeric scalar"
            )

        score = float(
            value
        )

        if (
            not math.isfinite(
                score
            )
            or not 0 <= score <= 1
        ):
            raise ValueError(
                "score must be finite and between zero and one"
            )

        entry[
            "parsed_value"
        ] = score

        return score

    except (
        TypeError,
        ValueError,
    ) as error:
        entry[
            "parse_failure_reason"
        ] = str(
            error
        )[:100]

        raise ValueError(
            f"{dimension}: "
            f"{entry['parse_failure_reason']}"
        ) from error

    finally:
        diagnostics.append(
            entry
        )


def assess_subject_adherence(
    path: Path,
    visual_design: dict,
    *,
    model: str | None = None,
) -> dict:
    subject = str(
        visual_design.get(
            "primary_visual_subject"
        )
        or ""
    ).strip()

    anchors = [
        str(
            value
        )
        for value
        in visual_design.get(
            "visual_anchors",
            [],
        )
        if str(
            value
        ).strip()
    ]

    chosen_model = (
        settings.subject_vision_model
        if model is None
        else model
    )

    threshold = (
        settings.subject_adherence_threshold
    )

    fidelity_threshold = (
        settings.brief_fidelity_threshold
    )

    semantics = (
        visual_design.get(
            "visual_semantics"
        )
        or {}
    )

    motifs = [
        str(
            value
        )
        for value
        in semantics.get(
            "motif_descriptors",
            [],
        )
        if str(
            value
        ).strip()
    ]

    motifs += [
        str(
            value
        )
        for value
        in visual_design.get(
            "symbolic_motifs",
            [],
        )
        if str(
            value
        ).strip()
    ]

    atmosphere = (
        ", ".join(
            semantics.get(
                "atmosphere_descriptors",
                [],
            )
        )
        or str(
            visual_design.get(
                "creative_description"
            )
            or visual_design.get(
                "mood"
            )
            or ""
        ).strip()
    )

    audience = (
        ", ".join(
            semantics.get(
                "audience_descriptors",
                [],
            )
        )
        or str(
            visual_design.get(
                "audience_context"
            )
            or visual_design.get(
                "age_group"
            )
            or ""
        ).strip()
    )

    motif_structure = str(
        semantics.get(
            "motif_structure_description"
        )
        or ""
    ).strip()

    prominence = (
        visual_design.get(
            "visual_hierarchy"
        )
        or {}
    ).get(
        "motif_prominence",
        "supporting",
    )

    incompatible = ", ".join(
        semantics.get(
            "incompatible_treatments",
            [],
        )
    )

    event = str(
        visual_design.get(
            "event_context"
        )
        or ""
    ).strip()

    treatment = str(
        visual_design.get(
            "theme_reference_treatment"
        )
        or ""
    ).strip()

    required = {
        "subject_score": threshold,
    }

    if atmosphere or event:
        required[
            "atmosphere_score"
        ] = fidelity_threshold

    if (
        motifs
        or motif_structure
        or treatment
    ):
        required[
            "motif_score"
        ] = fidelity_threshold

    if audience:
        required[
            "audience_fit_score"
        ] = fidelity_threshold

    provenance = visual_design.get("semantic_provenance") or {}
    explicit_treatment = (provenance.get("theme_reference_treatment") in
                          {"USER_EXPLICIT", "GRILL_ME_CLARIFIED"})
    if (treatment and explicit_treatment and re.search(
            r"\b(?:viewpoint|perspective|traversal|movement|motion|aerial|first[- ]person)\b",
            treatment, re.I)):
        required["treatment_score"] = fidelity_threshold

    base = {
        "checked": False,
        "score": None,
        "threshold": threshold,
        "subject": subject,
        "anchors": anchors,
        "model": chosen_model,
        "decision": "unavailable",
        "reason": "",
        "subject_score": None,
        "atmosphere_score": None,
        "motif_score": None,
        "treatment_score": None,
        "audience_fit_score": None,
        "thresholds": required,
        "observed_evidence": [],
        "background_usability_score": None,
        "vision_human_signal": None,
        "vision_text_signal": None,
        "vision_text_evidence": "",
        "unrequested_literal_object_visible": None,
        "character_visible": None,
        "character_description": "",
        "unsupported_scene_visible": None,
        "unsupported_scene_evidence": None,
        "incompatible_treatment_visible": None,
        "literal_object_dimension_availability": "UNAVAILABLE",
    }

    if not chosen_model or not subject:
        return {
            **base,
            "reason": (
                "Vision model or requested visual subject "
                "is not configured"
            ),
            "dimension_availability": {
                field: "UNAVAILABLE"
                for field
                in required
            } | ({"character_visible": "UNAVAILABLE"} if visual_design.get("characters_prohibited") else {}) | (
                {"human_visible": "UNAVAILABLE"} if _humans_prohibited(visual_design) else {}) | (
                {"unsupported_scene_visible": "UNAVAILABLE"} if visual_design.get("environment_prohibited") else {}) | (
                {"incompatible_treatment_visible": "UNAVAILABLE"} if incompatible else {}),
        }

    with Image.open(
        path
    ) as source:
        image = source.convert(
            "RGB"
        )

        image.thumbnail(
            (
                768,
                768,
            ),
            Image.Resampling.LANCZOS,
        )

        buffer = (
            io.BytesIO()
        )

        image.save(
            buffer,
            format="JPEG",
            quality=85,
        )

    prompt = (
        "Assess this background against the requested brief using independent scores between 0 and 1: "
        "subject_score, atmosphere_score, motif_score, audience_fit_score, and treatment_score when requested. "
        "Judge visible subject, global atmosphere, motif topology, and audience fit separately. "
        "Judge whether visible forms work as visual background artwork for the requested event, theme and subject. "
        "Do not require visible attendees, a venue or literal event objects unless explicitly requested; "
        "an absent explicitly required subject or defining motif still scores low in its own dimension. "
        "When people or characters are prohibited, absence of prohibited people and characters is required; "
        "never lower subject, motif, treatment or audience scores because they are absent. "
        "A named theme reference does not require a named character, person, costume, face or body. "
        "Requested abstract geometry, pattern topology, motion, composition, texture, materials, atmosphere "
        "and spatial relationships can fully satisfy background subject fidelity. "
        "Evaluate only visible evidence against the supplied subject and semantic contract. "
        "Also give background_usability_score for hierarchy, controlled density, and usable calm space, "
        "and human_visible as a boolean based on visible human evidence, including small or distant people. "
        "When people are prohibited, independently report human_visible as a JSON boolean. "
        "When characters are prohibited, independently report character_visible as a JSON boolean. "
        "A character is a visibly depicted fictional or stylized humanoid, masked or costumed figure, "
        "or mascot with concrete body, costume or posture evidence. Ordinary animals, "
        "architecture, abstract linework, repeated symbolic motifs, geometric patterns, "
        "decorative shapes and face-like decoration are not characters unless they visibly form "
        "a depicted humanoid, costumed figure, mascot or other fictional figure. "
        "If character_visible is true, give character_description with the visible figure and body, "
        "costume or posture evidence. "
        "Give human_description with concrete visible body, face, posture and location evidence when a person is present. "
        "Do not judge colours. Do not infer a subject or motif from decorative lines alone. "
        "A motif pattern does not authorize an unrequested literal source object; count such an object against subject fit. "
        "Repeated or distributed whole literal objects remain literal objects; abstract geometry alone is not one. "
        "Set unrequested_literal_object_visible true for recognizable whole source-object silhouettes "
        "even when they are small or repeated; do not require the word 'literal' in your description. "
        "Intentional abstract or sculptural subjects are valid when requested. "
        "A figurative statue or sculpture depicting human anatomy counts as human_visible when people are prohibited; "
        "non-figurative sculpture does not. "
        "Compare visible connected/repeated motif geometry with the supplied motif topology; "
        "Score treatment_score independently for visible viewpoint, motion and spatial relationship; "
        "do not score likeness to a named reference or require its character. "
        "theme resemblance alone is insufficient. "
        "A subtle motif need not dominate, while a primary motif should be clearly visible. "
        "Assess whether subject presence has become full-frame subject saturation or concept-art clutter. "
        "Reject visible treatments incompatible with the requested mood. "
        "Return one JSON object with numeric subject_score, atmosphere_score, motif_score, "
        "audience_fit_score, treatment_score, background_usability_score (0 to 1); "
        "boolean human_visible and unrequested_literal_object_visible; "
        "when unrequested_literal_object_visible is true, include unrequested_literal_object_evidence "
        "with object, location, and why_unrequested relative to the requested subject and motif; "
        "boolean unrequested_text_visible and text_evidence describing any visible words, letters, "
        "numbers, logos, signage or grouped pseudo-glyphs and their location; "
        "observed_evidence as a list of visible forms; and a short reason. "
        "Always include unrequested_literal_object_visible as a JSON boolean, even when false. "
        "When the contract forbids inventing an environment, report unsupported_scene_visible as a JSON boolean. "
        "A recognizable invented room, building, monument, stage or other scene-defining subject counts; "
        "abstract geometry, decorative linework and supporting texture do not. "
        "If true, include unsupported_scene_evidence with object_or_scene, location, and why_unsupported. "
        "When incompatible treatments are listed, report incompatible_treatment_visible as a JSON boolean. "
        "Requested subject: "
        + subject
        + ". Anchors: "
        + "; ".join(
            anchors[:5]
        )
        + ". Event: "
        + event
        + ". Atmosphere: "
        + atmosphere[:350]
        + ". Audience: "
        + audience
        + ". Theme treatment: "
        + treatment[:200]
        + ". Explicit audience requirement: "
        + str(
            visual_design.get(
                "audience_context"
            )
            or visual_design.get(
                "age_group"
            )
            or ""
        )
        + ". Motifs: "
        + "; ".join(
            motifs[:5]
        )
        + ". Motif structure: "
        + motif_structure[:350]
        + ". Motif literalization policy: "
        + str(visual_design.get("motif_literalization_policy") or "literal_allowed")
        + ". Explicitly authorized literal subject: "
        + str(visual_design.get("authorized_literal_subject") or "none")[:200]
        + ". Characters prohibited by explicit brief: "
        + str(bool(visual_design.get("characters_prohibited"))).lower()
        + ". Invented environment prohibited by persisted contract: "
        + str(bool(visual_design.get("environment_prohibited"))).lower()
        + ". Set unrequested_literal_object_visible true only for a clearly visible literal object "
        "introduced solely from a motif and absent from the explicitly authorized subject; otherwise set false"
        + ". Motif prominence: "
        + prominence
        + ". Incompatible treatments: "
        + incompatible[:350]
        + "."
    )

    endpoint = (
        select_vision_endpoint(
            chosen_model
        )
    )

    debug = {
        "endpoint": endpoint,
        "model": chosen_model,
        "score_parsing": [],
    }

    vision_human = None
    human_description = ""

    try:
        encoded_image = (
            base64.b64encode(
                buffer.getvalue()
            ).decode(
                "ascii"
            )
        )

        request = {
            "model": chosen_model,
            "stream": False,
            "format": "json",
            "think": False,
            "keep_alive": 0,
        }

        if endpoint == "/api/chat":
            request[
                "messages"
            ] = [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [
                        encoded_image
                    ],
                }
            ]

        else:
            request.update(
                prompt=prompt,
                images=[
                    encoded_image
                ],
            )

        literal_evidence_unavailable = False
        for assessment_attempt in range(2):
            response = httpx.post(
                settings.ollama_base_url.rstrip("/") + endpoint,
                json=request,
                timeout=90,
            )
            response.raise_for_status()
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Ollama response must be an object")
            message = payload.get("message") if endpoint == "/api/chat" else None
            raw_text = message.get("content") if isinstance(message, dict) else payload.get("response")
            thinking = message.get("thinking") if isinstance(message, dict) else payload.get("thinking")
            debug["thinking_present"] = bool(thinking)
            debug["thinking_preview_length"] = len(thinking) if isinstance(thinking, str) else 0
            debug["response_length"] = len(raw_text) if isinstance(raw_text, str) else 0
            debug["final_source"] = ("message.content" if endpoint == "/api/chat" else "response") if isinstance(raw_text, str) and raw_text.strip() else None
            debug["raw_text_preview"] = "<omitted>" if isinstance(raw_text, str) else None
            debug["assessment_attempts"] = assessment_attempt + 1
            try:
                answer = _model_answer(payload, endpoint)
                human_description = str(answer.get("human_description") or "")[:240]
                vision_human = _confirmed_human_evidence(
                    answer.get("human_visible"), human_description,
                    answer.get("observed_evidence", answer.get("matched_anchors", [])),
                )
                missing = [field for field in required if field not in answer and
                           not (field == "subject_score" and "score" in answer)]
                if (visual_design.get("motif_literalization_policy") == "motif_only" and
                        not isinstance(answer.get("unrequested_literal_object_visible"), bool)):
                    missing.append("boolean unrequested_literal_object_visible")
                if _humans_prohibited(visual_design) and not isinstance(answer.get("human_visible"), bool):
                    missing.append("boolean human_visible")
                if (visual_design.get("environment_prohibited") and
                        not isinstance(answer.get("unsupported_scene_visible"), bool)):
                    missing.append("boolean unsupported_scene_visible")
                if (visual_design.get("environment_prohibited") and
                        answer.get("unsupported_scene_visible") is True and
                        not _supported_unsupported_scene_claim(answer)):
                    missing.append("supported unsupported_scene_evidence")
                if incompatible and not isinstance(answer.get("incompatible_treatment_visible"), bool):
                    missing.append("boolean incompatible_treatment_visible")
                if (visual_design.get("characters_prohibited") and
                        not isinstance(answer.get("character_visible"), bool) and
                        _confirmed_character_evidence(None, "", answer.get("observed_evidence")) is not True):
                    missing.append("boolean character_visible")
                if missing:
                    raise ValueError("Vision response lacks " + ", ".join(missing))
                for field in required:
                    _extract_numeric_score(answer.get(field, answer.get("score") if field == "subject_score" else None),
                                           field, [])
                if not isinstance(answer.get("observed_evidence", answer.get("matched_anchors", [])), list):
                    raise ValueError("Vision response lacks observed evidence")
                if (visual_design.get("characters_prohibited") and answer.get("character_visible") is True and
                        _confirmed_character_evidence(True, str(answer.get("character_description") or ""),
                                                      answer.get("observed_evidence")) is not True):
                    raise ValueError("Vision response lacks concrete depicted-character evidence")
                if (visual_design.get("motif_literalization_policy") == "motif_only" and
                        answer.get("unrequested_literal_object_visible") is True and
                        not (_supported_literal_object_claim(answer, visual_design) or
                             (isinstance(answer.get("unrequested_literal_object_evidence"), dict) and
                              _observed_reference_source(str(answer["unrequested_literal_object_evidence"].get(
                                  "object") or ""), visual_design)) or
                             _grounded_reference_motif_claim(answer, visual_design))):
                    if not assessment_attempt:
                        clarification = (" Recheck unrequested_literal_object_visible. If true, identify "
                                         "the visible object, its location, and why it comes only from a motif "
                                         "rather than the requested subject. If no such object is visible, return false.")
                        if endpoint == "/api/chat":
                            request["messages"][0]["content"] += clarification
                        else:
                            request["prompt"] += clarification
                        raise ValueError("Unsupported literal-object claim")
                    literal_evidence_unavailable = True
                if (not assessment_attempt and
                        _requires_prohibited_character_correction(answer.get("reason"), visual_design)):
                    correction = (" The prior explanation incorrectly treated absence of prohibited figures "
                                  "as a defect. Reassess these same pixels against the same brief. "
                                  "Do not require a prohibited character; return all required fields and scores.")
                    if endpoint == "/api/chat":
                        request["messages"][0]["content"] += correction
                    else:
                        request["prompt"] += correction
                    debug["semantic_contradiction_reassessment"] = True
                    continue
                break
            except (ValueError, TypeError) as error:
                if assessment_attempt:
                    raise
                code, fields = _vision_response_problem(error)
                debug["first_response_error_code"] = code
                debug["first_response_error_fields"] = fields
                field_description = ("boolean " + fields[0] if code.startswith("MISSING_") and
                                     code.endswith("_EVIDENCE") and fields else ", ".join(fields))
                correction = (" The previous response was incomplete or invalid: "
                              + ("missing " + field_description if fields else code.lower().replace("_", " "))
                              + ". Reassess the same image and return one complete JSON object with valid "
                                "numeric scores, observed_evidence, and all required JSON booleans.")
                if endpoint == "/api/chat":
                    request["messages"][0]["content"] += correction
                else:
                    request["prompt"] += correction

        debug[
            "http_status"
        ] = response.status_code

        debug[
            "response_content_type"
        ] = response.headers.get(
            "content-type",
            "",
        )[:80]

        debug[
            "response_shape"
        ] = (
            sorted(
                str(
                    key
                )
                for key
                in payload
            )[:20]
            if isinstance(
                payload,
                dict,
            )
            else type(
                payload
            ).__name__
        )

        if not isinstance(
            payload,
            dict,
        ):
            raise ValueError(
                "Ollama response must be an object"
            )

        message = (
            payload.get(
                "message"
            )
            if endpoint == "/api/chat"
            else None
        )

        raw_text = (
            message.get(
                "content"
            )
            if isinstance(
                message,
                dict,
            )
            else payload.get(
                "response"
            )
        )

        thinking = (
            message.get(
                "thinking"
            )
            if isinstance(
                message,
                dict,
            )
            else payload.get(
                "thinking"
            )
        )

        debug[
            "thinking_present"
        ] = bool(
            thinking
        )

        debug[
            "thinking_preview_length"
        ] = (
            len(
                thinking
            )
            if isinstance(
                thinking,
                str,
            )
            else 0
        )

        debug[
            "response_length"
        ] = (
            len(
                raw_text
            )
            if isinstance(
                raw_text,
                str,
            )
            else 0
        )

        debug[
            "final_source"
        ] = (
            (
                "message.content"
                if endpoint == "/api/chat"
                else "response"
            )
            if (
                isinstance(
                    raw_text,
                    str,
                )
                and raw_text.strip()
            )
            else None
        )

        if isinstance(
            raw_text,
            str,
        ):
            debug[
                "raw_text_preview"
            ] = "<omitted>"

        answer = (
            _model_answer(
                payload,
                endpoint,
            )
        )

        if (
            visual_design.get("motif_literalization_policy") == "motif_only"
            and not isinstance(answer.get("unrequested_literal_object_visible"), bool)
        ):
            raise ValueError(
                "Vision response lacks boolean unrequested_literal_object_visible"
            )

        if _humans_prohibited(visual_design) and not isinstance(answer.get("human_visible"), bool):
            raise ValueError("Vision response lacks boolean human_visible")
        if visual_design.get("environment_prohibited"):
            if not isinstance(answer.get("unsupported_scene_visible"), bool):
                raise ValueError("Vision response lacks boolean unsupported_scene_visible")
            if (answer["unsupported_scene_visible"] is True and
                    not _supported_unsupported_scene_claim(answer)):
                raise ValueError("Vision response lacks supported unsupported_scene_evidence")
        if incompatible and not isinstance(answer.get("incompatible_treatment_visible"), bool):
            raise ValueError("Vision response lacks boolean incompatible_treatment_visible")

        if (visual_design.get("characters_prohibited") and
                not isinstance(answer.get("character_visible"), bool) and
                _confirmed_character_evidence(None, "", answer.get("observed_evidence")) is not True):
            raise ValueError("Vision response lacks boolean character_visible")

        human_description = str(
            answer.get(
                "human_description"
            )
            or ""
        )[:240]
        vision_human = _confirmed_human_evidence(
            answer.get("human_visible"), human_description,
            answer.get("observed_evidence", answer.get("matched_anchors", [])),
        )
        debug["unconfirmed_human_report"] = answer.get("human_visible") is True and vision_human is not True

        scores = {}

        for field in (
            "subject_score",
            "atmosphere_score",
            "motif_score",
            "treatment_score",
            "audience_fit_score",
        ):
            raw_score = answer.get(
                field,
                (
                    answer.get(
                        "score"
                    )
                    if field == "subject_score"
                    else None
                ),
            )

            if raw_score is None:
                if field in required:
                    raise ValueError(
                        f"Vision response lacks {field}"
                    )

                scores[
                    field
                ] = None

                continue

            scores[
                field
            ] = _extract_numeric_score(
                raw_score,
                field,
                debug[
                    "score_parsing"
                ],
            )

        evidence = answer.get(
            "observed_evidence",
            answer.get(
                "matched_anchors",
                [],
            ),
        )

        if not isinstance(
            evidence,
            list,
        ):
            raise ValueError(
                "Vision response lacks observed evidence"
            )

        usability = answer.get(
            "background_usability_score"
        )

        if usability is not None:
            usability = (
                _extract_numeric_score(
                    usability,
                    "background_usability_score",
                    debug[
                        "score_parsing"
                    ],
                )
            )

    except (
        httpx.HTTPError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        code, fields = _vision_response_problem(error)
        if isinstance(error, httpx.HTTPError):
            code, fields = "TRANSPORT_ERROR", []
        debug["validation_error_code"] = code
        debug["validation_error_fields"] = fields
        debug[
            "parse_error"
        ] = (
            f"{type(error).__name__}: "
            f"{str(error)[:160]}"
        )

        return {
            **base,
            "reason": (
                "Vision check unavailable: "
                f"{type(error).__name__}"
            ),
            "vision_error_code": code,
            "vision_error_fields": fields,
            "vision_human_signal": vision_human,
            "human_description": human_description,
            "vision_debug": debug,
            "dimension_availability": {
                field: "UNAVAILABLE"
                for field
                in required
            } | ({"character_visible": "UNAVAILABLE"} if visual_design.get("characters_prohibited") else {}) | (
                {"human_visible": "UNAVAILABLE"} if _humans_prohibited(visual_design) else {}) | (
                {"unsupported_scene_visible": "UNAVAILABLE"} if visual_design.get("environment_prohibited") else {}) | (
                {"incompatible_treatment_visible": "UNAVAILABLE"} if incompatible else {}),
        }

    grounded_reference_motif = _grounded_reference_motif_claim(answer, visual_design)
    literal_evidence = answer.get("unrequested_literal_object_evidence") or {}
    reference_source = str(visual_design.get("reference_source") or "")
    authorized_reference_source = bool(
        visual_design.get("reference_source_literal_authorized") and reference_source
        and isinstance(literal_evidence, dict)
        and re.fullmatch(rf"(?:the\s+)?{re.escape(reference_source)}",
                         str(literal_evidence.get("object") or "").strip(), re.I))
    unauthorized_literal = (not literal_evidence_unavailable and
                            visual_design.get("motif_literalization_policy") == "motif_only"
                            and ((answer.get("unrequested_literal_object_visible") is True
                                  and not grounded_reference_motif and not authorized_reference_source) or
                                 (_supported_literal_object_claim(answer, visual_design) and
                                  not grounded_reference_motif and not authorized_reference_source) or
                                 (_supported_literal_observation_claim(answer, visual_design) and
                                  not grounded_reference_motif and not authorized_reference_source)))
    character_description = str(answer.get("character_description") or "")[:240]
    prohibited_character = bool(visual_design.get("characters_prohibited") and
                                _confirmed_character_evidence(answer.get("character_visible"),
                                                              character_description,
                                                              answer.get("observed_evidence")) is True)
    character_evidence = (character_description if _confirmed_character_evidence(True, character_description, []) is True else next(
        (str(item) for item in answer.get("observed_evidence", [])
         if isinstance(item, str) and _confirmed_character_evidence(None, "", [item]) is True), ""
    )) if prohibited_character else ""
    if unauthorized_literal:
        debug["unrequested_literal_object_visible"] = True

    failed = [
        field
        for field, limit
        in required.items()
        if scores[
            field
        ]
        < limit
    ]

    provenance = (
        visual_design.get(
            "semantic_provenance"
        )
        or {}
    )

    explicit_sources = {
        "USER_EXPLICIT",
        "GRILL_ME_CLARIFIED",
    }

    defining_treatment = bool(
        (
            treatment
            and provenance.get(
                "theme_reference_treatment",
                "USER_EXPLICIT",
            )
            in explicit_sources
        )
        or (
            motif_structure
            and provenance.get(
                "motif_structure_description",
                "USER_EXPLICIT",
            )
            in explicit_sources
        )
        or (
            motifs
            and provenance.get(
                "motif_descriptors",
                "USER_EXPLICIT",
            )
            in explicit_sources
        )
    )

    compound_failure = (
        defining_treatment
        and scores.get(
            "motif_score"
        )
        is not None
        and scores[
            "motif_score"
        ]
        < fidelity_threshold
    )

    hard_dimensions = [
        "subject_score"
    ]

    if defining_treatment:
        hard_dimensions.append(
            "motif_score"
        )
    if "treatment_score" in required:
        hard_dimensions.append("treatment_score")

    if (
        audience
        and (
            provenance.get(
                "audience_descriptors"
            )
            in explicit_sources
            or "audience_fit_score" in visual_design.get("hard_dimensions", [])
        )
    ):
        hard_dimensions.append(
            "audience_fit_score"
        )

    if (
        atmosphere
        and "atmosphere_score"
        in visual_design.get(
            "hard_dimensions",
            [],
        )
    ):
        hard_dimensions.append(
            "atmosphere_score"
        )

    hard_failed = [
        field
        for field
        in hard_dimensions
        if field
        in failed
        and (field not in {"subject_score", "treatment_score", "audience_fit_score"}
             or scores[field] < required[field] - 0.10)
    ]

    text_evidence = str(answer.get("text_evidence") or "")[:240].strip()
    text_signal = (answer.get("unrequested_text_visible") is True
                   and bool(re.search(r"\b(?:letters?|words?|numbers?|logos?|signage|glyphs?|"
                                      r"typography|writing|watermark)\b", text_evidence, re.I))
                   and bool(re.search(r"\b(?:upper|lower|left|right|middle|center|centre|"
                                      r"rows?|clusters?|lines?)\b", text_evidence, re.I)))
    # A concrete quoted phrase in an affirmative visible-text explanation is
    # evidence even if the model contradicts itself in its boolean field.
    visible_phrase = re.search(
        r"\b(?:visible|readable)\s+['\"]([A-Za-z]+(?:\s+[A-Za-z]+)+)['\"]\s+"
        r"(?:text|words?|lettering)\b", str(answer.get("reason") or ""), re.I)
    if visible_phrase:
        text_signal = True
        text_evidence = visible_phrase.group(0)[:240]
    requested_logo = re.search(
        r"\b(?:logo|emblem|insignia)s?\b",
        " ".join((subject, motif_structure, *motifs)), re.I,
    ) or re.search(r"\b(?:use|show|include|feature|add|depict)\s+(?:\w+\s+){0,3}(?:logo|emblem|insignia)s?\b",
                   treatment, re.I)
    if not requested_logo:
        for observation in evidence:
            if (isinstance(observation, str)
                    and re.search(r"\b(?:logo|emblem|insignia)s?\b(?![- ]like\b)", observation, re.I)
                    and re.search(r"\b(?:upper|lower|left|right|middle|center|centre|central|foreground|background)\b", observation, re.I)
                    and not re.search(r"\b(?:no|without|absent)\s+(?:visible\s+)?(?:logo|emblem|insignia)s?\b", observation, re.I)):
                text_signal = True
                text_evidence = observation[:240]
                break
    if text_signal:
        hard_failed.append("unrequested_text_visible")
    if unauthorized_literal:
        hard_failed.append("unrequested_literal_object_visible")
    if prohibited_character:
        hard_failed.append("character_visible")
    prohibited_human = _humans_prohibited(visual_design) and vision_human is True
    if prohibited_human:
        hard_failed.append("human_visible")
    unsupported_scene = bool(visual_design.get("environment_prohibited") and
                             (_supported_unsupported_scene_claim(answer) or
                              _corroborated_unsupported_scene_observation(answer)))
    if unsupported_scene:
        hard_failed.append("unsupported_scene_visible")
    incompatible_treatment = bool(incompatible and answer.get("incompatible_treatment_visible") is True)
    if incompatible_treatment:
        hard_failed.append("incompatible_treatment_visible")

    # A decorative background can satisfy its independently assessed brief even
    # when the model expects a literal event object in the subject dimension.
    # Keep the raw subject score and failed dimension visible for diagnostics.
    background_subject_consensus = (
        "subject_score" in hard_failed
        and re.search(r"\b(?:background|backdrop|abstract|decorative)\b", subject, re.I) is not None
        and not str(visual_design.get("authorized_literal_subject") or "").strip()
        and "atmosphere_score" in required
        and "motif_score" in required
        and all(scores[field] >= required[field] + 0.10
                for field in required if field != "subject_score")
        and usability is not None
        and usability >= fidelity_threshold + 0.10
        and any(isinstance(item, str) and item.strip() for item in evidence)
        and not any(field != "subject_score" for field in hard_failed)
        and not text_signal
        and not unauthorized_literal
        and not prohibited_character
        and not unsupported_scene
        and not incompatible_treatment
        and vision_human is not True
        and answer.get("incompatible_treatment_visible") is not True
    )
    abstract_background_fit = (
        "subject_score" in hard_failed
        and visual_design.get("characters_prohibited") is True
        and re.search(r"\b(?:background|backdrop)\b", subject, re.I) is not None
        and not str(visual_design.get("authorized_literal_subject") or "").strip()
        and any(isinstance(item, str) and re.search(r"\b(?:abstract|geometric|decorative)\b", item, re.I)
                for item in evidence)
        and re.search(r"\b(?:aligns?|matches?|suitable|appropriate|supports?)\b", str(answer.get("reason") or ""), re.I)
        and scores.get("motif_score") is not None
        and scores["motif_score"] >= required.get("motif_score", fidelity_threshold)
        and scores.get("audience_fit_score") is not None
        and scores["audience_fit_score"] >= required.get("audience_fit_score", fidelity_threshold)
        and usability is not None and usability >= fidelity_threshold - 0.15
        and not any(field != "subject_score" for field in hard_failed)
        and not text_signal and not unauthorized_literal and not prohibited_character
        and not unsupported_scene
        and not incompatible_treatment
        and vision_human is not True
        and answer.get("incompatible_treatment_visible") is not True
    )
    if background_subject_consensus or abstract_background_fit:
        hard_failed.remove("subject_score")

    # Only a real subject failure should become SUBJECT_DRIFT.
    #
    # A defining explicit motif can still be a hard semantic failure, but it
    # must remain MOTIF_DRIFT so retry compilation strengthens the motif
    # instead of unnecessarily rebuilding the whole requested subject.
    if prohibited_human:
        decision = "HUMAN"
    elif prohibited_character:
        decision = "CHARACTER"
    elif text_signal:
        decision = "TEXT_OR_LOGO"
    elif unauthorized_literal:
        decision = "UNREQUESTED_LITERAL_OBJECT"
    elif unsupported_scene:
        decision = "SUBJECT_DRIFT"
    elif incompatible_treatment:
        decision = "TREATMENT_DRIFT"
    elif (
        "subject_score"
        in hard_failed
    ):
        decision = (
            "SUBJECT_DRIFT"
        )

    elif "treatment_score" in hard_failed:
        decision = "TREATMENT_DRIFT"

    elif failed or literal_evidence_unavailable:
        decision = (
            "BRIEF_FIDELITY_DRIFT"
        )

    else:
        decision = (
            "pass"
        )

    worst = (
        hard_failed[
            0
        ]
        if hard_failed
        else (
            min(
                failed,
                key=lambda field: (
                    scores[
                        field
                    ]
                    / required[
                        field
                    ]
                ),
            )
            if failed
            else None
        )
    )

    return {
        **base,
        "checked": True,
        "score": scores[
            "subject_score"
        ],
        **scores,
        "decision": decision,
        "failure_category": ("HUMAN" if prohibited_human else
                             "CHARACTER" if prohibited_character else
                             "TEXT_OR_LOGO" if text_signal else
                             "UNREQUESTED_LITERAL_OBJECT" if unauthorized_literal else
                             "SUBJECT_DRIFT" if unsupported_scene else
                             "TREATMENT_DRIFT" if incompatible_treatment else
                             "BRIEF_FIDELITY_DRIFT" if background_subject_consensus or abstract_background_fit else
                             SEMANTIC_FAILURE_CATEGORIES[worst] if worst else None),
        "background_subject_consensus": {
            "applied": bool(background_subject_consensus or abstract_background_fit),
            "supporting_dimensions": [field for field in required
                                      if field != "subject_score" and
                                      scores[field] >= required[field] + 0.10],
        },
        "unrequested_literal_object_visible": None if literal_evidence_unavailable else unauthorized_literal,
        "character_visible": prohibited_character if visual_design.get("characters_prohibited") else None,
        "character_description": character_evidence,
        "unsupported_scene_visible": unsupported_scene if visual_design.get("environment_prohibited") else None,
        "unsupported_scene_evidence": answer.get("unsupported_scene_evidence") if unsupported_scene else None,
        "incompatible_treatment_visible": incompatible_treatment if incompatible else None,
        "literal_object_dimension_availability": ("NOT_REQUIRED" if visual_design.get("motif_literalization_policy") != "motif_only" else
                                                  "UNAVAILABLE" if literal_evidence_unavailable else
                                                  "FAIL" if unauthorized_literal else "PASS"),
        "vision_text_signal": text_signal,
        "vision_text_evidence": text_evidence if text_signal else "",
        "compound_fidelity_failure": (
            compound_failure
        ),
        "hard_dimensions": (
            hard_dimensions
        ),
        "hard_failed_dimensions": (
            hard_failed
        ),
        "failed_dimensions": (
            failed
        ),
        "background_usability_score": (
            usability
        ),
        "vision_human_signal": (
            vision_human
        ),
        "human_description": (
            human_description
        ),
        "dimension_availability": {
            field: (
                (
                    "FAIL"
                    if field
                    in failed
                    else "PASS"
                )
                if scores.get(
                    field
                )
                is not None
                else "UNAVAILABLE"
            )
            for field
            in required
        } | ({"unrequested_literal_object_visible": "UNAVAILABLE" if literal_evidence_unavailable else
              "FAIL" if unauthorized_literal else "PASS"}
             if visual_design.get("motif_literalization_policy") == "motif_only" else {}) | (
                 {"character_visible": "FAIL" if prohibited_character else "PASS"}
                 if visual_design.get("characters_prohibited") else {}) | (
                     {"human_visible": "FAIL" if prohibited_human else "PASS"}
                     if _humans_prohibited(visual_design) else {}) | (
                     {"unsupported_scene_visible": "FAIL" if unsupported_scene else "PASS"}
                     if visual_design.get("environment_prohibited") else {}) | (
                     {"incompatible_treatment_visible": "FAIL" if incompatible_treatment else "PASS"}
                     if incompatible else {}),
        "reason": ("Prohibited human: " + (human_description or next(
            (str(item) for item in evidence if isinstance(item, str) and item.strip()), "visible human evidence"))
                   if prohibited_human else
                     "Unsupported scene: " + str((answer.get("unsupported_scene_evidence") or {}).get(
                         "object_or_scene") or next((item for item in evidence if isinstance(item, str)), "scene evidence"))
                   if unsupported_scene else
                   "Incompatible treatment visible: " + incompatible if incompatible_treatment else
                   "Prohibited depicted character: " + character_evidence if prohibited_character else str(
            answer.get(
                "reason"
            )
            or ""
        ))[:300],
        "observed_evidence": [
            str(
                item
            )[:120]
            for item
            in evidence[:8]
        ],
        "model": (
            chosen_model
        ),
        "vision_debug": (
            debug
        ),
    }
