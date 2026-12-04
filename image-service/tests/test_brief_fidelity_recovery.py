"""Offline regressions for event fit and bounded OCR."""

import json
import hashlib
import inspect
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from app.config.settings import settings
from app.services.candidate_spec import build_candidate_spec
from app.services.comfyui_client import (
    _cached_text_evidence,
    _ocr_data,
    _OCR_CACHE,
    build_workflow,
    detect_text_evidence,
    effective_workflow_summary,
    validate_background,
)
from app.services.prompt_compiler import compile_candidate_prompt
from app.services.prompt_compiler import failure_category, runtime_retry_category
from app.services.sampling_profiles import profile_by_name
from app.services.subject_adherence import (
    _confirmed_character_evidence,
    _requires_prohibited_character_correction,
    assess_subject_adherence,
    hard_fidelity_failure,
)
from scripts.probe_native_candidate import classify_probe_failure
from tests.test_renderer_brief_matrix import fixture


class BriefFidelityRecoveryTests(unittest.TestCase):
    def test_concrete_nouns_match_persisted_distributed_reference_motifs(self):
        cases = (
            ("small distributed bat-like abstract motifs", "several small recognizable bats",
             "distributed throughout the background"),
            ("small distributed bat-like abstract motifs", "several small bat motifs",
             "distributed throughout the background"),
            ("small repeated spider-like motifs with web structures", "small spiders and web strands",
             "repeated around the perimeter"),
            ("small repeated wing-like forms", "several small wings", "distributed around the background"),
            ("repeated arch-like structural motifs along the outer edges", "repeating arches",
             "along both outer edges"),
        )
        for description, obj, location in cases:
            with self.subTest(description=description, obj=obj):
                design = {"primary_visual_subject": "decorative background",
                          "motif_literalization_policy": "motif_only",
                          "reference_source": "Clock Tower",
                          "reference_motifs": [{"description": description, "provenance": "USER_EXPLICIT"}],
                          "visual_semantics": {"motif_descriptors": [description]}}
                result, _ = self._assess(design, {
                    "subject_score": .95, "motif_score": .95,
                    "unrequested_literal_object_visible": True,
                    "unrequested_literal_object_evidence": {
                        "object": obj, "location": location,
                        "why_unrequested": "recognizable objects rather than abstract decoration"},
                })
                self.assertEqual(result["decision"], "pass")
                self.assertEqual(result["vision_debug"]["assessment_attempts"], 1)

    def test_concrete_noun_reference_motif_keeps_source_and_topology_gates(self):
        design = {"primary_visual_subject": "decorative background",
                  "motif_literalization_policy": "motif_only",
                  "reference_source": "Clock Tower",
                  "reference_source_literal_authorized": False,
                  "reference_motifs": [{"description": "small distributed bat-like abstract motifs",
                                        "provenance": "USER_EXPLICIT"}],
                  "visual_semantics": {"motif_descriptors": ["small distributed bat-like abstract motifs"]}}
        for obj, location in (("several small birds", "distributed throughout the background"),
                              ("one large central bat emblem", "central foreground"),
                              ("large central winged badge", "central foreground"),
                              ("Clock Tower standing centrally", "central foreground")):
            with self.subTest(obj=obj):
                result, _ = self._assess(design, {
                    "subject_score": .95, "motif_score": .95,
                    "unrequested_literal_object_visible": True,
                    "unrequested_literal_object_evidence": {
                        "object": obj, "location": location,
                        "why_unrequested": "unrequested literal object rather than the requested motif pattern"},
                })
                self.assertEqual(result["decision"], "UNREQUESTED_LITERAL_OBJECT")
        character_design = {**design, "characters_prohibited": True}
        character, _ = self._assess(character_design, {
            "subject_score": .95, "motif_score": .95, "character_visible": True,
            "character_description": "masked costumed humanoid figure standing in the foreground",
            "observed_evidence": ["masked costumed humanoid figure standing in the foreground"],
            "unrequested_literal_object_visible": False,
        })
        self.assertEqual(character["decision"], "CHARACTER")
        human, _ = self._assess({**design, "humans_prohibited": True}, {
            "subject_score": .95, "motif_score": .95,
            "human_visible": True, "human_description": "person standing in the center",
            "observed_evidence": ["person standing in the center"],
            "unrequested_literal_object_visible": False,
        })
        self.assertEqual(human["decision"], "HUMAN")

        fallback = {**design, "reference_motifs": [{
            "description": "small distributed bat-like abstract motifs", "provenance": "SAFE_FALLBACK"}]}
        ungrounded, _ = self._assess(fallback, {
            "subject_score": .95, "motif_score": .95,
            "unrequested_literal_object_visible": True,
            "unrequested_literal_object_evidence": {
                "object": "several small bats", "location": "distributed throughout the background",
                "why_unrequested": "unrequested literal objects rather than the requested motif pattern"},
        })
        self.assertEqual(ungrounded["decision"], "UNREQUESTED_LITERAL_OBJECT")

    def test_concrete_focal_clockwork_is_authorized_but_source_and_scene_are_not(self):
        design = {"primary_visual_subject": "abstract decorative background",
                  "motif_literalization_policy": "motif_only",
                  "reference_source": "Clock Tower",
                  "reference_source_literal_authorized": False,
                  "reference_motifs": [{"description": "central radiating clockwork motif",
                                        "provenance": "USER_EXPLICIT"}],
                  "visual_semantics": {"motif_descriptors": ["central radiating clockwork motif"]}}
        focal, _ = self._assess(design, {
            "subject_score": .95, "motif_score": .95,
            "unrequested_literal_object_visible": True,
            "unrequested_literal_object_evidence": {
                "object": "large radiating clockwork structure", "location": "center of image",
                "why_unrequested": "recognizable object rather than abstract decoration"},
        })
        self.assertNotEqual(focal["decision"], "UNREQUESTED_LITERAL_OBJECT")
        inferred, _ = self._assess({**design, "reference_motifs": [{
            "description": "central radiating clockwork motif", "provenance": "SEMANTIC_INFERENCE"}]}, {
            "subject_score": .95, "motif_score": .95,
            "unrequested_literal_object_visible": True,
            "unrequested_literal_object_evidence": {
                "object": "large radiating clockwork structure", "location": "center of image",
                "why_unrequested": "unrequested focal object rather than requested motif pattern"},
        })
        self.assertEqual(inferred["decision"], "UNREQUESTED_LITERAL_OBJECT")
        scene, _ = self._assess({**design, "environment_prohibited": True}, {
            "subject_score": .95, "motif_score": .95,
            "unsupported_scene_visible": True,
            "unsupported_scene_evidence": {
                "object_or_scene": "recognizable interior room", "location": "center of image",
                "why_unsupported": "not the requested abstract background scene"},
            "unrequested_literal_object_visible": True,
            "unrequested_literal_object_evidence": {
                "object": "large radiating clockwork structure", "location": "center of image",
                "why_unrequested": "recognizable object rather than abstract decoration"},
        })
        self.assertIn("unsupported_scene_visible", scene["hard_failed_dimensions"])

    def test_arch_motif_does_not_authorize_the_reference_landmark(self):
        design = {"primary_visual_subject": "abstract decorative background",
                  "motif_literalization_policy": "motif_only",
                  "reference_source": "Clock Tower",
                  "reference_source_literal_authorized": False,
                  "reference_motifs": [{"description": "repeated arch-like structural motifs along outer edges",
                                        "provenance": "USER_EXPLICIT"}],
                  "visual_semantics": {"motif_descriptors": ["repeated arch-like structural motifs along outer edges"]}}
        for obj, location, expected in (("repeating arches", "along both outer edges", "pass"),
                                        ("full Clock Tower building", "central foreground",
                                         "UNREQUESTED_LITERAL_OBJECT")):
            with self.subTest(obj=obj):
                result, _ = self._assess(design, {
                    "subject_score": .95, "motif_score": .95,
                    "unrequested_literal_object_visible": True,
                    "unrequested_literal_object_evidence": {
                        "object": obj, "location": location,
                        "why_unrequested": "unrequested source subject rather than requested motif pattern"},
                })
                self.assertEqual(result["decision"], expected)
        alternate = {**design, "reference_source": "Arch Tower"}
        source_variant, _ = self._assess(alternate, {
            "subject_score": .95, "motif_score": .95,
            "unrequested_literal_object_visible": True,
            "unrequested_literal_object_evidence": {
                "object": "several Arch-Tower structures", "location": "repeated along outer edges",
                "why_unrequested": "unrequested source subject rather than requested motif pattern"},
        })
        self.assertEqual(source_variant["decision"], "UNREQUESTED_LITERAL_OBJECT")

    def test_explicit_source_subject_and_focal_motif_have_separate_authorization(self):
        base = {"primary_visual_subject": "decorative background",
                "motif_literalization_policy": "motif_only",
                "reference_source": "Clock Tower",
                "visual_semantics": {"motif_descriptors": ["central radiating clockwork motif"]},
                "reference_motifs": [{"description": "central radiating clockwork motif",
                                      "provenance": "USER_EXPLICIT"}]}
        focal, _ = self._assess(base, {"subject_score": .95, "motif_score": .95,
            "unrequested_literal_object_visible": True,
            "unrequested_literal_object_evidence": {
                "object": "central radiating clockwork motif", "location": "central foreground",
                "why_unrequested": "recognizable requested motif pattern, not the source subject"}})
        self.assertNotEqual(focal["decision"], "UNREQUESTED_LITERAL_OBJECT")
        source_claim = {"subject_score": .95, "motif_score": .95,
                        "unrequested_literal_object_visible": True,
                        "unrequested_literal_object_evidence": {
                            "object": "Clock Tower", "location": "central foreground",
                            "why_unrequested": "literal source subject rather than requested motif pattern"}}
        denied, _ = self._assess(base, source_claim)
        self.assertEqual(denied["decision"], "UNREQUESTED_LITERAL_OBJECT")
        allowed, _ = self._assess({**base, "reference_source_literal_authorized": True}, source_claim)
        self.assertNotEqual(allowed["decision"], "UNREQUESTED_LITERAL_OBJECT")

    def test_grounded_reference_motif_is_distinct_from_source_character(self):
        design = {"primary_visual_subject": "abstract comic background",
                  "motif_literalization_policy": "motif_only",
                  "characters_prohibited": True,
                  "reference_motifs": [{"description": "small distributed bat-like abstract motifs",
                                        "provenance": "USER_EXPLICIT"}],
                  "visual_semantics": {"motif_descriptors": ["small distributed bat-like abstract motifs"]}}
        common = {"subject_score": .95, "motif_score": .95, "character_visible": False,
                  "unrequested_literal_object_visible": True}
        motif, _ = self._assess(design, {**common, "unrequested_literal_object_evidence": {
            "object": "several recognizable bat motifs", "location": "throughout the background",
            "why_unrequested": "the requested motif pattern is recognizable, not the subject"}})
        self.assertNotEqual(motif["decision"], "UNREQUESTED_LITERAL_OBJECT")
        unrelated, _ = self._assess(design, {**common, "unrequested_literal_object_evidence": {
            "object": "several recognizable bird objects", "location": "throughout the background",
            "why_unrequested": "not the requested motif pattern or subject"}})
        self.assertEqual(unrelated["decision"], "UNREQUESTED_LITERAL_OBJECT")
        emblem, _ = self._assess(design, {**common, "unrequested_literal_object_evidence": {
            "object": "central bat emblem", "location": "central foreground",
            "why_unrequested": "unrequested emblem rather than motif pattern or subject"}})
        self.assertEqual(emblem["decision"], "UNREQUESTED_LITERAL_OBJECT")
        character, _ = self._assess(design, {**common, "character_visible": True,
            "character_description": "masked costumed figure standing in foreground",
            "observed_evidence": ["masked costumed figure standing in foreground"],
            "unrequested_literal_object_visible": False})
        self.assertEqual(character["decision"], "CHARACTER")

    def test_inferred_reference_motif_is_supporting_not_source_authorization(self):
        design = {"primary_visual_subject": "abstract decorative background",
                  "motif_literalization_policy": "motif_only",
                  "reference_source": "a fictional hero",
                  "reference_motifs": [{"description": "small distributed wing-like motifs",
                                        "provenance": "SEMANTIC_INFERENCE"}],
                  "visual_semantics": {"motif_descriptors": ["small distributed wing-like motifs"]}}
        common = {"subject_score": .95, "motif_score": .95,
                  "unrequested_literal_object_visible": True}
        supporting, _ = self._assess(design, {**common, "unrequested_literal_object_evidence": {
            "object": "small wing motifs", "location": "distributed throughout background",
            "why_unrequested": "recognizable requested motif pattern rather than subject"}})
        self.assertNotEqual(supporting["decision"], "UNREQUESTED_LITERAL_OBJECT")
        source, _ = self._assess(design, {**common, "unrequested_literal_object_evidence": {
            "object": "the fictional hero", "location": "central foreground",
            "why_unrequested": "the inspiration source subject, not the motif pattern"}})
        self.assertEqual(source["decision"], "UNREQUESTED_LITERAL_OBJECT")

    def test_concrete_scene_observations_corroborate_false_scene_boolean(self):
        design = {"primary_visual_subject": "restrained abstract geometric background",
                  "environment_prohibited": True}
        common = {"subject_score": .95, "unsupported_scene_visible": False}
        scene, _ = self._assess(design, {**common,
            "observed_evidence": ["Symmetrical white walls forming a layered nested archway",
                                  "Receding steps and platforms beneath the background arch"],
            "reason": "Visible walls and steps form a recognizable interior scene, not the requested abstract background."})
        self.assertIn("unsupported_scene_visible", scene["hard_failed_dimensions"])
        abstract, _ = self._assess(design, {**common,
            "observed_evidence": ["Abstract arches and layered geometric curves in the background"],
            "reason": "Decorative abstract geometry matches the requested background."})
        self.assertNotIn("unsupported_scene_visible", abstract["hard_failed_dimensions"])

    def test_explicit_audience_uses_existing_hard_margin_and_retry_category(self):
        design = {"primary_visual_subject": "abstract comic background",
                  "visual_semantics": {"audience_descriptors": ["young guests"]},
                  "semantic_provenance": {"audience_descriptors": "USER_EXPLICIT"}}
        low, _ = self._assess(design, {"subject_score": .9, "audience_fit_score": .3})
        self.assertIn("audience_fit_score", low["hard_dimensions"])
        self.assertIn("audience_fit_score", low["hard_failed_dimensions"])
        self.assertEqual(low["failure_category"], "AUDIENCE_DRIFT")
        self.assertTrue(hard_fidelity_failure(low))
        self.assertEqual(runtime_retry_category("AUDIENCE_DRIFT"), "AUDIENCE_DRIFT")

        mild, _ = self._assess(design, {"subject_score": .9, "audience_fit_score": .5})
        self.assertIn("audience_fit_score", mild["failed_dimensions"])
        self.assertNotIn("audience_fit_score", mild["hard_failed_dimensions"])
        self.assertFalse(hard_fidelity_failure(mild))

        design["semantic_provenance"]["audience_descriptors"] = "SEMANTIC_INFERENCE"
        inferred, _ = self._assess(design, {"subject_score": .9, "audience_fit_score": .3})
        self.assertNotIn("audience_fit_score", inferred["hard_dimensions"])
        self.assertFalse(hard_fidelity_failure(inferred))

    def test_abstract_subject_consensus_keeps_explicit_audience_failure(self):
        design = {"primary_visual_subject": "abstract comic background",
                  "characters_prohibited": True,
                  "visual_semantics": {"motif_descriptors": ["layered angular geometry"],
                                       "atmosphere_descriptors": ["energetic"],
                                       "audience_descriptors": ["young guests"]},
                  "semantic_provenance": {"audience_descriptors": "USER_EXPLICIT"}}
        common = {"subject_score": .2, "motif_score": .9, "treatment_score": .9,
                  "atmosphere_score": .9, "background_usability_score": .9,
                  "character_visible": False, "human_visible": False,
                  "observed_evidence": ["layered abstract comic geometry"],
                  "reason": "The abstract forms align with the brief; no central figure is needed."}
        poor, _ = self._assess(design, {**common, "audience_fit_score": .2})
        self.assertIn("audience_fit_score", poor["hard_failed_dimensions"])
        self.assertFalse(poor["background_subject_consensus"]["applied"])
        self.assertTrue(hard_fidelity_failure(poor))
        strong, _ = self._assess(design, {**common, "audience_fit_score": .9})
        self.assertNotIn("audience_fit_score", strong["hard_failed_dimensions"])
        self.assertTrue(strong["background_subject_consensus"]["applied"])

    def test_abstract_source_motif_does_not_authorize_literal_objects(self):
        for motif, object_name in (("small bat-like abstract motifs", "several literal bats"),
                                   ("small bat-like abstract motifs", "several bats"),
                                   ("bird-inspired abstract line geometry", "multiple literal birds"),
                                   ("bird-inspired abstract line geometry", "multiple birds"),
                                   ("face-like decorative geometry", "several literal faces")):
            with self.subTest(motif=motif):
                design = {"primary_visual_subject": "abstract decorative background",
                          "motif_literalization_policy": "motif_only",
                          "visual_semantics": {"motif_descriptors": [motif]}}
                result, _ = self._assess(design, {
                    "subject_score": .9, "motif_score": .9,
                    "unrequested_literal_object_visible": True,
                    "unrequested_literal_object_evidence": {
                        "object": object_name,
                        "location": "distributed throughout the background",
                        "why_unrequested": ("literal source of the requested abstract motif, not the subject"
                                            if "literal" in object_name else
                                            "source object introduced by the requested motif, not the subject"),
                    },
                })
                self.assertEqual(result["decision"], "UNREQUESTED_LITERAL_OBJECT")

    def test_missing_prohibited_central_character_triggers_bounded_reassessment(self):
        design = {"primary_visual_subject": "abstract geometric background",
                  "characters_prohibited": True,
                  "visual_semantics": {"motif_descriptors": ["distributed angular geometry"]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            Image.new("RGB", (32, 32), "white").save(path)
            def response(score, reason):
                reply = Mock(status_code=200, headers={"content-type": "application/json"})
                reply.json.return_value = {"message": {"content": json.dumps({
                    "subject_score": score, "motif_score": .9, "atmosphere_score": .9,
                    "audience_fit_score": .9, "background_usability_score": .9,
                    "human_visible": False, "character_visible": False,
                    "observed_evidence": ["requested abstract geometric forms"],
                    "reason": reason,
                })}}
                return reply
            with patch("app.services.subject_adherence.httpx.post", side_effect=[
                response(.2, "Missing a central subject or character."),
                response(.9, "The requested abstract geometry matches the brief; no character is required."),
            ]) as send:
                result = assess_subject_adherence(path, design, model="minicpm-v4.5:latest")
        self.assertEqual(send.call_count, 2)
        self.assertNotEqual(result["decision"], "SUBJECT_DRIFT")
        self.assertTrue(result["vision_debug"].get("semantic_contradiction_reassessment"))

    def test_character_prohibition_does_not_excuse_missing_requested_forms(self):
        design = {"primary_visual_subject": "abstract cracked geometry background",
                  "characters_prohibited": True,
                  "visual_semantics": {"motif_descriptors": ["cracked forms"]}}
        result, _ = self._assess(design, {
            "subject_score": .2, "motif_score": .2, "atmosphere_score": .8,
            "audience_fit_score": .8, "background_usability_score": .8,
            "character_visible": False, "human_visible": False,
            "observed_evidence": ["smooth plain colour field"],
            "reason": "The requested cracked geometry and motif are absent.",
        })
        self.assertEqual(result["decision"], "SUBJECT_DRIFT")
        explicit, _ = self._assess({
            "primary_visual_subject": "a flower garden",
            "authorized_literal_subject": "flower garden",
            "characters_prohibited": True,
        }, {
            "subject_score": .2, "motif_score": .8, "atmosphere_score": .8,
            "audience_fit_score": .8, "background_usability_score": .8,
            "character_visible": False, "human_visible": False,
            "observed_evidence": ["plain abstract gradient"],
            "reason": "The requested garden is absent.",
        })
        self.assertEqual(explicit["decision"], "SUBJECT_DRIFT")

    def test_requested_literal_motifs_remain_valid(self):
        for motif, object_name in (("repeated stars", "several stars"),
                                   ("literal flowers", "distributed flowers")):
            with self.subTest(motif=motif):
                result, _ = self._assess({
                    "primary_visual_subject": "decorative background",
                    "motif_literalization_policy": "literal_allowed",
                    "visual_semantics": {"motif_descriptors": [motif]},
                }, {
                    "subject_score": .9, "motif_score": .9,
                    "unrequested_literal_object_visible": True,
                    "unrequested_literal_object_evidence": {
                        "object": object_name, "location": "distributed throughout the background",
                        "why_unrequested": "motif pattern rather than requested subject",
                    },
                })
                self.assertNotEqual(result["decision"], "UNREQUESTED_LITERAL_OBJECT")

    def test_character_absence_and_mixed_evidence_are_reconciled(self):
        for description in (
            "No depicted named characters, costumed figures, or humanoids.",
            "No visible fictional characters.",
            "No named characters, costumed figures, or humanoids are visible.",
        ):
            with self.subTest(description=description):
                self.assertIsNot(_confirmed_character_evidence(True, description, [description]), True)
        for description in (
            "A masked costumed figure is standing in the upper-left area.",
            "No background people are present, but a masked costumed figure is visible in the centre.",
            "No ordinary humans are present; however a humanoid character is standing on the right.",
            "There are no people in the background, except for one costumed child in the foreground.",
        ):
            with self.subTest(description=description):
                self.assertIs(_confirmed_character_evidence(True, description, [description]), True)

    def test_negated_character_description_does_not_reject_background(self):
        design = {"primary_visual_subject": "abstract geometric background",
                  "characters_prohibited": True}
        result, _ = self._assess(design, {
            "subject_score": .8, "motif_score": .9, "human_visible": False,
            "character_visible": True,
            "character_description": "No depicted named characters, costumed figures, or humanoids",
            "observed_evidence": ["Small distributed abstract motifs",
                                  "No depicted named characters, costumed figures, or humanoids"],
        })
        self.assertNotEqual(result["decision"], "CHARACTER")

    def test_correct_prohibited_character_absence_uses_one_assessment(self):
        design = {"primary_visual_subject": "abstract mechanical background",
                  "characters_prohibited": True}
        answer = {"subject_score": .95, "motif_score": .95, "human_visible": False,
                  "character_visible": False,
                  "observed_evidence": ["abstract mechanical geometry"],
                  "reason": "The image lacks human figures, as required by the brief."}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            Image.new("RGB", (32, 32), "white").save(path)
            response = Mock(status_code=200, headers={"content-type": "application/json"})
            response.json.return_value = {"message": {"content": json.dumps(answer)}}
            with patch("app.services.subject_adherence.httpx.post", return_value=response) as send:
                result = assess_subject_adherence(path, design, model="minicpm-v4.5:latest")
        self.assertEqual(send.call_count, 1)
        self.assertTrue(result["checked"])
        self.assertNotEqual(result["decision"], "SUBJECT_DRIFT")
        self.assertFalse(result["vision_debug"].get("semantic_contradiction_reassessment"))

    def test_correct_absence_wordings_do_not_request_reassessment(self):
        design = {"characters_prohibited": True}
        for reason in (
            "No characters are present, as required.",
            "Characters are correctly absent.",
            "The absence of people matches the brief.",
            "No humanoid is shown, consistent with the request.",
            "People are prohibited and none are visible.",
            "No person is present, which is correct for this background.",
        ):
            with self.subTest(reason=reason):
                self.assertFalse(_requires_prohibited_character_correction(reason, design))
        for reason in (
            "The image lacks the human figure required for the subject.",
            "A required character is missing.",
            "The expected humanoid subject is absent.",
            "The subject needs a visible person but none is present.",
            "A costumed character should be present.",
            "The requested human figure is missing.",
        ):
            with self.subTest(reason=reason):
                self.assertTrue(_requires_prohibited_character_correction(reason, design))

    def test_prohibited_character_absence_is_success_in_vision_contract(self):
        design = {"primary_visual_subject": "abstract mechanical background",
                  "characters_prohibited": True,
                  "visual_semantics": {"motif_descriptors": ["circular energy patterns"]}}
        result, prompt = self._assess(design, {
            "subject_score": .95, "motif_score": .95, "character_visible": False,
            "human_visible": False, "observed_evidence": ["abstract geometric energy forms"],
            "reason": "The image lacks human figures, as required by the brief.",
        })
        self.assertEqual(result["decision"], "pass")
        self.assertIs(result["vision_human_signal"], False)
        self.assertIn("absence of prohibited people", prompt)

    def test_distributed_requested_motif_is_not_a_literal_object(self):
        design = {"primary_visual_subject": "abstract decorative background",
                  "motif_literalization_policy": "motif_only",
                  "visual_semantics": {"motif_descriptors": ["small bat-like abstract motifs"]}}
        response = {"subject_score": .95, "motif_score": .95,
                    "unrequested_literal_object_visible": True,
                    "unrequested_literal_object_evidence": {
                        "object": "several small bat-like abstract motifs",
                        "location": "distributed throughout the background",
                        "why_unrequested": "motif pattern rather than requested subject",
                    },
                    "observed_evidence": ["several small bat-like abstract motifs distributed throughout the background"]}
        result, _ = self._assess(design, response)
        self.assertNotEqual(result["decision"], "UNREQUESTED_LITERAL_OBJECT")
        unrelated = dict(response, unrequested_literal_object_evidence={
            "object": "several bird-like decorative objects",
            "location": "distributed throughout the background",
            "why_unrequested": "motif pattern rather than requested subject",
        })
        rejected_unrelated, _ = self._assess(design, unrelated)
        self.assertEqual(rejected_unrelated["decision"], "UNREQUESTED_LITERAL_OBJECT")
        focal = dict(response, unrequested_literal_object_evidence={
            "object": "large isolated bat-shaped badge", "location": "central foreground",
            "why_unrequested": "focal emblem is not the requested motif pattern or subject",
        })
        rejected, _ = self._assess(design, focal)
        self.assertEqual(rejected["decision"], "UNREQUESTED_LITERAL_OBJECT")

    def test_whole_source_silhouettes_are_not_abstract_motifs(self):
        design = {"primary_visual_subject": "abstract decorative background",
                  "motif_literalization_policy": "motif_only",
                  "visual_semantics": {"motif_descriptors": ["small distributed bat-like abstract motifs"]}}
        cases = (
            ("multiple recognizable whole bat silhouettes", "distributed throughout the background", True),
            ("multiple bat silhouettes", "distributed throughout the background", True),
            ("one recognizable whole bat silhouette", "central foreground", True),
            ("distributed angular black shapes resembling wing geometry", "throughout the background", False),
            ("abstract bat-like negative-space motifs made from geometric wedges", "throughout the background", False),
            ("bat-like silhouettes formed from angular geometry", "throughout the background", False),
        )
        for obj, location, literal in cases:
            with self.subTest(obj=obj):
                result, _ = self._assess(design, {
                    "subject_score": .95, "motif_score": .95,
                    "unrequested_literal_object_visible": True,
                    "unrequested_literal_object_evidence": {
                        "object": obj, "location": location,
                        "why_unrequested": ("the brief requests an abstract motif pattern, not the source subject"
                                            if obj == "multiple bat silhouettes" else
                                            "the brief requests an abstract motif pattern, not a whole source object"
                                            if literal else "the brief requests an abstract motif pattern"),
                    },
                })
                self.assertEqual(result["decision"] == "UNREQUESTED_LITERAL_OBJECT", literal)

    def test_grounded_literal_evidence_overrides_conflicting_false_boolean(self):
        design = {"primary_visual_subject": "abstract decorative background",
                  "motif_literalization_policy": "motif_only",
                  "visual_semantics": {"motif_descriptors": ["small bird-like abstract motifs"]}}
        result, _ = self._assess(design, {
            "subject_score": .95, "motif_score": .95,
            "unrequested_literal_object_visible": False,
            "unrequested_literal_object_evidence": {
                "object": "several recognizable whole bird silhouettes",
                "location": "upper left and right background",
                "why_unrequested": "the requested motif was abstract; whole birds are not the subject",
            },
        })
        self.assertEqual(result["decision"], "UNREQUESTED_LITERAL_OBJECT")

    def test_located_observation_and_clear_literalization_reason_are_consistent_evidence(self):
        design = {"primary_visual_subject": "abstract decorative background",
                  "motif_literalization_policy": "motif_only",
                  "visual_semantics": {"motif_descriptors": ["distributed wing-like abstract motifs"]}}
        literal, _ = self._assess(design, {
            "subject_score": .95, "motif_score": .95,
            "unrequested_literal_object_visible": False,
            "observed_evidence": ["Central abstract wing shape in the foreground"],
            "reason": "The central wing shape is a literal standalone object rather than an abstract motif pattern.",
        })
        self.assertEqual(literal["decision"], "UNREQUESTED_LITERAL_OBJECT")
        abstract, _ = self._assess(design, {
            "subject_score": .95, "motif_score": .95,
            "unrequested_literal_object_visible": False,
            "observed_evidence": ["Distributed angular wing-like geometry in the background"],
            "reason": "The shapes are abstract motif patterns, not literal objects.",
        })
        self.assertEqual(abstract["decision"], "pass")
        negated, _ = self._assess(design, {
            "subject_score": .95, "motif_score": .95,
            "unrequested_literal_object_visible": False,
            "observed_evidence": ["Central abstract wing-like geometry in the background"],
            "reason": "The requested motif is not literalized; it remains geometric pattern structure.",
        })
        self.assertEqual(negated["decision"], "pass")

    def test_literal_source_claim_does_not_turn_abstract_geometry_into_an_object(self):
        design = {"primary_visual_subject": "abstract decorative background",
                  "motif_literalization_policy": "motif_only",
                  "visual_semantics": {"motif_descriptors": ["distributed bat-like abstract motifs"]}}
        for obj, rejected in (("distributed geometric bat-like shapes", False),
                              ("multiple recognisable literal bats", True),
                              ("realistic bats", True),
                              ("central bat emblem", True)):
            with self.subTest(obj=obj):
                result, _ = self._assess(design, {
                    "subject_score": .95, "motif_score": .95,
                    "unrequested_literal_object_visible": True,
                    "unrequested_literal_object_evidence": {
                        "object": obj, "location": "near the left and right edges",
                        "why_unrequested": "brief requested an abstract motif, not a literal subject object",
                    },
                })
                self.assertEqual(result["decision"] == "UNREQUESTED_LITERAL_OBJECT", rejected)

    def test_figurative_sculpture_is_human_evidence_but_abstract_sculpture_is_not(self):
        design = {"primary_visual_subject": "restrained abstract background",
                  "characters_prohibited": True}
        for observation in ("Marble statue of a man with visible torso and arms",
                            "Statue depicting two human figures",
                            "Human-shaped sculptural figure with head and legs",
                            "Human-shaped mannequin beside the background"):
            with self.subTest(observation=observation):
                result, _ = self._assess(design, {
                    "subject_score": .9, "human_visible": False, "character_visible": False,
                    "observed_evidence": [observation],
                })
                self.assertIs(result["vision_human_signal"], True)
        for observation in ("Abstract marble sculpture", "Non-figurative stone form",
                            "Geometric sculpture", "Abstract curved sculptural ribbons",
                            "No visible statue of a man"):
            with self.subTest(observation=observation):
                result, _ = self._assess(design, {
                    "subject_score": .9, "human_visible": False, "character_visible": False,
                    "observed_evidence": [observation],
                })
                self.assertIs(result["vision_human_signal"], False)

    def test_explicit_human_ban_makes_confirmed_people_a_hard_failure(self):
        design = {"primary_visual_subject": "restrained abstract background",
                  "negative_constraints": ["no people"],
                  "visual_semantics": {"motif_descriptors": ["soft layered forms"]}}
        for observation in ("three small people in the background",
                            "marble statue of a man with visible torso and arms"):
            with self.subTest(observation=observation):
                result, _ = self._assess(design, {
                    "subject_score": .95, "motif_score": .95,
                    "human_visible": True, "observed_evidence": [observation],
                })
                self.assertEqual(result["decision"], "HUMAN")
                self.assertEqual(result["failure_category"], "HUMAN")
                self.assertTrue(hard_fidelity_failure(result))

        accepted, _ = self._assess(design, {
            "subject_score": .95, "motif_score": .95, "human_visible": False,
            "observed_evidence": ["abstract layered forms with no people"],
        })
        self.assertEqual(accepted["decision"], "pass")
        contradictory, _ = self._assess(design, {
            "subject_score": .95, "motif_score": .95, "human_visible": False,
            "observed_evidence": ["three small people in the background"],
        })
        self.assertEqual(contradictory["decision"], "HUMAN")
        persisted_flag, _ = self._assess({"primary_visual_subject": "abstract background",
                                           "humans_prohibited": True}, {
            "subject_score": .95, "human_visible": True,
            "human_description": "three small people in the background",
        })
        self.assertEqual(persisted_flag["decision"], "HUMAN")

    def test_explicit_human_ban_requires_boolean_after_bounded_reassessment(self):
        design = {"primary_visual_subject": "abstract background",
                  "negative_constraints": ["no people"]}
        for response in ({"subject_score": .95},
                         {"subject_score": .95, "human_visible": "false"}):
            with self.subTest(response=response):
                result, _ = self._assess(design, response)
                self.assertEqual(result["decision"], "unavailable")
                self.assertFalse(result["checked"])
                self.assertEqual(result["vision_debug"]["assessment_attempts"], 2)

    def test_no_environment_contract_requires_grounded_scene_evidence(self):
        design = {"primary_visual_subject": "abstract layered marks",
                  "environment_prohibited": True}
        scene = {"object_or_scene": "large columned building interior",
                 "location": "background and both side edges",
                 "why_unsupported": "no environment or architectural scene was requested by the brief"}
        rejected, _ = self._assess(design, {
            "subject_score": .95, "unsupported_scene_visible": True,
            "unsupported_scene_evidence": scene,
        })
        self.assertEqual(rejected["decision"], "SUBJECT_DRIFT")
        self.assertIn("unsupported_scene_visible", rejected["hard_failed_dimensions"])
        self.assertTrue(hard_fidelity_failure(rejected))
        contradictory, _ = self._assess(design, {
            "subject_score": .95, "unsupported_scene_visible": False,
            "unsupported_scene_evidence": scene,
        })
        self.assertEqual(contradictory["decision"], "SUBJECT_DRIFT")

        for object_name in ("abstract geometric decoration", "soft layered texture"):
            with self.subTest(object_name=object_name):
                accepted, _ = self._assess(design, {
                    "subject_score": .95, "unsupported_scene_visible": False,
                    "observed_evidence": [object_name],
                })
                self.assertEqual(accepted["decision"], "pass")

        vague, _ = self._assess(design, {
            "subject_score": .95, "unsupported_scene_visible": True,
            "unsupported_scene_evidence": {"object_or_scene": "somewhat architectural",
                                           "location": "somewhere",
                                           "why_unsupported": "feels wrong"},
        })
        self.assertEqual(vague["decision"], "unavailable")

    def test_unsupported_scene_field_only_required_by_no_environment_contract(self):
        design = {"primary_visual_subject": "abstract layered marks",
                  "environment_prohibited": True}
        missing, _ = self._assess(design, {"subject_score": .95})
        self.assertEqual(missing["decision"], "unavailable")
        self.assertEqual(missing["vision_error_code"], "MISSING_SCENE_EVIDENCE")
        allowed, _ = self._assess({"primary_visual_subject": "columned hall",
                                   "environment_prohibited": False}, {"subject_score": .95})
        self.assertEqual(allowed["decision"], "pass")

    def test_candidate_spec_carries_only_explicit_no_environment_signal(self):
        document = fixture(9301, "formal gathering", "abstract layered marks",
                           "black", "white", "dominant", "none", "asymmetric")
        document["brief"]["grill_me_context"] = {
            "background_generation_summary": "Use user-provided visual cues; do not invent an environment.",
            "generation_constraints": ["no people"]}
        blocked = build_candidate_spec(document, "sdxl-1-0", "A")
        self.assertTrue(blocked.visual_design["environment_prohibited"])
        self.assertTrue(blocked.visual_design["humans_prohibited"])
        document["brief"]["background_inspiration"] = "Illustrated columned hall with layered depth"
        allowed_with_stale_summary = build_candidate_spec(document, "sdxl-1-0", "A")
        self.assertFalse(allowed_with_stale_summary.visual_design["environment_prohibited"])
        document["brief"]["grill_me_context"]["background_generation_summary"] = "Background artwork"
        allowed = build_candidate_spec(document, "sdxl-1-0", "A")
        self.assertFalse(allowed.visual_design["environment_prohibited"])
        document["brief"]["background_inspiration"] = "Abstract floral background with soft linework"
        abstract = build_candidate_spec(document, "sdxl-1-0", "A")
        self.assertTrue(abstract.visual_design["environment_prohibited"])
        document["brief"]["event_type"] = "Architecture celebration"
        self.assertTrue(build_candidate_spec(document, "sdxl-1-0", "A").visual_design["environment_prohibited"])

    def test_incompatible_treatment_signal_is_required_and_hard_when_present(self):
        design = {"primary_visual_subject": "quiet abstract background",
                  "visual_semantics": {"incompatible_treatments": ["high-energy action scene"]}}
        missing, _ = self._assess(design, {"subject_score": .95})
        self.assertEqual(missing["decision"], "unavailable")
        self.assertEqual(missing["vision_error_code"], "MISSING_TREATMENT_EVIDENCE")
        rejected, _ = self._assess(design, {
            "subject_score": .95, "incompatible_treatment_visible": True,
        })
        self.assertEqual(rejected["decision"], "TREATMENT_DRIFT")
        self.assertTrue(hard_fidelity_failure(rejected))
        accepted, _ = self._assess(design, {
            "subject_score": .95, "incompatible_treatment_visible": False,
        })
        self.assertEqual(accepted["decision"], "pass")

    def test_missing_character_field_repairs_second_assessment_and_reports_safe_reason(self):
        design = {"primary_visual_subject": "abstract decorative background",
                  "characters_prohibited": True}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            Image.new("RGB", (32, 32), "white").save(path)
            def response(body):
                result = Mock(status_code=200, headers={"content-type": "application/json"})
                result.json.return_value = {"message": {"content": json.dumps(body)}}
                return result
            base = {"subject_score": .95, "observed_evidence": ["abstract forms"],
                    "reason": "background matches", "human_visible": False}
            with patch("app.services.subject_adherence.httpx.post", side_effect=[
                response(base), response({**base, "character_visible": False})]) as send:
                repaired = assess_subject_adherence(path, design, model="minicpm-v4.5:latest")
                self.assertEqual(send.call_count, 2)
                self.assertTrue(repaired["checked"])
                second_prompt = send.call_args_list[1].kwargs["json"]["messages"][0]["content"]
                self.assertIn("missing boolean character_visible", second_prompt)
            with patch("app.services.subject_adherence.httpx.post", side_effect=[
                response(base), response(base)]) as send:
                unavailable = assess_subject_adherence(path, design, model="minicpm-v4.5:latest")
                self.assertEqual(send.call_count, 2)
                self.assertFalse(unavailable["checked"])
                self.assertEqual(unavailable["decision"], "unavailable")
                self.assertEqual(unavailable["vision_error_code"], "MISSING_CHARACTER_EVIDENCE")

    def test_prohibited_character_expectation_is_reassessed_on_same_image(self):
        design = {"primary_visual_subject": "abstract mechanical background",
                  "characters_prohibited": True,
                  "visual_semantics": {"motif_descriptors": ["circular energy patterns"]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            Image.new("RGB", (32, 32), "white").save(path)
            def response(subject_score, reason):
                result = Mock(status_code=200, headers={"content-type": "application/json"})
                result.json.return_value = {"message": {"content": json.dumps({
                    "subject_score": subject_score, "motif_score": .95,
                    "character_visible": False, "human_visible": False,
                    "observed_evidence": ["abstract mechanical geometry and circular patterns"],
                    "reason": reason,
                })}}
                return result
            with patch("app.services.subject_adherence.httpx.post", side_effect=[
                response(.2, "The image lacks literal human figures or characters required for the subject."),
                response(.95, "The abstract background matches; absent characters are required.")]) as send:
                result = assess_subject_adherence(path, design, model="minicpm-v4.5:latest")
                self.assertEqual(send.call_count, 2)
                self.assertNotEqual(result["decision"], "SUBJECT_DRIFT")
                self.assertEqual(result["subject_score"], .95)
                self.assertTrue(result["vision_debug"].get("semantic_contradiction_reassessment"))

    def test_vision_rubric_scores_background_fit_without_requiring_literal_event_scene(self):
        for subject in ("formal abstract geometry", "decorative flowers", "quiet floral forms"):
            with self.subTest(subject=subject):
                _, prompt = self._assess(
                    {"primary_visual_subject": subject,
                     "event_context": "a gathering",
                     "visual_semantics": {"motif_descriptors": [subject]}},
                    {"subject_score": .9, "motif_score": .9,
                     "atmosphere_score": .9, "human_visible": False})
                self.assertIn("visual background artwork", prompt)
                self.assertIn("Do not require visible attendees", prompt)
                self.assertIn("Judge visible subject", prompt)

    def test_vision_guidance_uses_generic_motif_and_figure_evidence(self):
        _, prompt = self._assess(
            {"primary_visual_subject": "repeated symbolic motif",
             "characters_prohibited": True},
            {"subject_score": .95, "character_visible": False,
             "character_description": "abstract linework"})
        self.assertIn("repeated symbolic motifs", prompt)
        self.assertIn("concrete body, costume or posture evidence", prompt)
        self.assertNotIn("web or bat patterns", prompt)
        policy = inspect.getsource(assess_subject_adherence).lower()
        for term in ("spider-man", "spiderman", "batman", "hulk", "superhero",
                     "web or bat patterns"):
            self.assertNotIn(term, policy)

    def test_explicit_character_constraint_reaches_frozen_candidate_and_retry(self):
        document = fixture(1, "celebration", "abstract geometry", "blue", "red", "dominant",
                           "style inspired", "asymmetric")
        document["brief"]["grill_me_context"] = {"generation_constraints": ["No people or characters"]}
        spec = build_candidate_spec(document, "sdxl-1-0", "A")
        self.assertTrue(spec.visual_design["characters_prohibited"])
        self.assertEqual(failure_category("CHARACTER: depicted costumed figure"), "CHARACTER")
        self.assertEqual(failure_category("CHARACTER: depicted humanoid figure"), "CHARACTER")
        self.assertEqual(runtime_retry_category("CHARACTER: depicted costumed figure"), "CHARACTER")

    def test_character_prohibition_requires_explicit_constraint_grammar(self):
        prohibitions = (
            "No people or characters", "Do not depict characters",
            "Do not show any fictional figures", "No humanoid figures",
            "No costumed figures", "No mascot figures", "Characters prohibited",
        )
        non_prohibitions = (
            "No text or logos", "Avoid buildings",
            "Use abstract character in the composition", "Batman-inspired colours",
            "Spider-Man-inspired web geometry", "Hulk-inspired fractured shapes",
            "strong character in the visual style",
            "No text or logos; characters are allowed",
            "No logos and use characters",
        )
        for constraint in prohibitions + non_prohibitions:
            with self.subTest(constraint=constraint):
                document = fixture(1, "celebration", "abstract geometry", "blue", "red",
                                   "dominant", "style inspired", "asymmetric")
                document["brief"]["grill_me_context"] = {"generation_constraints": [constraint]}
                spec = build_candidate_spec(document, "sdxl-1-0", "A")
                self.assertEqual(spec.visual_design["characters_prohibited"],
                                 constraint in prohibitions)

    def test_prohibited_depicted_character_is_a_hard_semantic_failure(self):
        design = {"primary_visual_subject": "abstract celebratory background",
                  "characters_prohibited": True}
        for evidence in ("masked costumed figure with raised arm at center",
                         "stylized comic humanoid with body and legs at left",
                         "fictional character with cape and flying pose in foreground",
                         "large superhero-like silhouette with body and outstretched arm"):
            with self.subTest(evidence=evidence):
                result, _ = self._assess(design, {
                    "subject_score": .95, "human_visible": False,
                    "character_visible": True, "character_description": evidence,
                    "unrequested_literal_object_visible": False})
                self.assertEqual(result["decision"], "CHARACTER")
                self.assertTrue(hard_fidelity_failure(result))

    def test_character_motifs_and_abstract_shapes_are_not_characters(self):
        design = {"primary_visual_subject": "abstract background", "characters_prohibited": True}
        for evidence in ("spider-web geometry", "bat-shaped abstract motif", "black and yellow shapes",
                         "foliage", "floral pattern", "architecture", "face-like decoration",
                         "human-like geometry", "sculpture-like form with a face pattern",
                         "abstract silhouette without body evidence"):
            with self.subTest(evidence=evidence):
                result, _ = self._assess(design, {"subject_score": .95,
                    "character_visible": False, "character_description": evidence})
                self.assertEqual(result["decision"], "pass")
        allowed, _ = self._assess({"primary_visual_subject": "illustrated character",
                                   "authorized_literal_subject": "illustrated character"},
                                  {"subject_score": .95, "character_visible": True,
                                   "character_description": "costumed figure at center"})
        self.assertEqual(allowed["decision"], "pass")

    def test_structured_character_evidence_overrides_inconsistent_boolean(self):
        design = {"primary_visual_subject": "abstract celebratory background",
                  "characters_prohibited": True}
        result, _ = self._assess(design, {"subject_score": 1.0, "human_visible": False,
            "character_visible": False, "observed_evidence": ["Heroic superhero figure in dynamic pose"],
            "unrequested_literal_object_visible": False})
        self.assertEqual(result["decision"], "CHARACTER")
        self.assertIn("figure", result["character_description"])
        missing, _ = self._assess(design, {"subject_score": .9,
            "observed_evidence": ["abstract web pattern"]})
        self.assertEqual(missing["decision"], "unavailable")
        self.assertTrue(hard_fidelity_failure(missing))
        malformed, _ = self._assess(design, {"subject_score": .9,
            "character_visible": "false", "observed_evidence": ["abstract web pattern"]})
        self.assertEqual(malformed["decision"], "unavailable")

    def test_inconsistent_literal_claim_retries_then_only_literal_dimension_is_unavailable(self):
        brief = {"primary_visual_subject": "layered abstract marks",
                 "motif_literalization_policy": "motif_only",
                 "visual_semantics": {"motif_descriptors": ["curved line pattern"]}}
        scores = {"subject_score": .95, "motif_score": .92,
                  "unrequested_literal_object_visible": True}
        result, _ = self._assess(brief, scores)
        self.assertEqual(result["subject_score"], .95)
        self.assertEqual(result["motif_score"], .92)
        self.assertEqual(result["literal_object_dimension_availability"], "UNAVAILABLE")
        self.assertEqual(result["vision_debug"]["assessment_attempts"], 2)
        self.assertNotEqual(result["decision"], "pass")
        self.assertNotEqual(result["decision"], "UNREQUESTED_LITERAL_OBJECT")
        self.assertFalse(hard_fidelity_failure(result))
        valid, _ = self._assess(brief, {**scores, "unrequested_literal_object_visible": False})
        self.assertEqual(valid["decision"], "pass")
        self.assertEqual(valid["literal_object_dimension_availability"], "PASS")

    def test_requested_literal_subject_is_not_unauthorized_motif_object(self):
        for subject, visible in (("flowers in a garden", "flowers"),
                                 ("foliage in a landscape", "foliage")):
            with self.subTest(subject=subject):
                brief = {"primary_visual_subject": subject,
                         "authorized_literal_subject": subject,
                         "motif_literalization_policy": "motif_only",
                         "visual_semantics": {"motif_descriptors": ["repeating organic pattern"]}}
                result, _ = self._assess(brief, {
                    "subject_score": .95, "motif_score": .91,
                    "unrequested_literal_object_visible": True,
                    "unrequested_literal_object_evidence": {
                        "object": visible, "location": "upper left",
                        "why_unrequested": "claimed to originate only from the motif"}})
                self.assertNotEqual(result["decision"], "UNREQUESTED_LITERAL_OBJECT")
                self.assertEqual(result["subject_score"], .95)

    def test_inspiration_word_does_not_authorize_its_literal_source_object(self):
        brief = {"primary_visual_subject": "bird-inspired abstract geometry",
                 "authorized_literal_subject": "",
                 "motif_literalization_policy": "motif_only"}
        result, _ = self._assess(brief, {
            "subject_score": .95, "unrequested_literal_object_visible": True,
            "unrequested_literal_object_evidence": {
                "object": "bird", "location": "upper left",
                "why_unrequested": "literal source of the pattern, absent from requested subject"}})
        self.assertEqual(result["decision"], "UNREQUESTED_LITERAL_OBJECT")

    def test_inconsistent_literal_claim_recovers_on_second_answer(self):
        brief = {"primary_visual_subject": "abstract forms",
                 "motif_literalization_policy": "motif_only"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            Image.new("RGB", (32, 32), "white").save(path)
            def response(value):
                result = Mock(status_code=200, headers={"content-type": "application/json"})
                result.json.return_value = {"message": {"content": json.dumps(value)}}
                return result
            scores = {"subject_score": .95, "observed_evidence": ["abstract forms"]}
            with patch("app.services.subject_adherence.httpx.post", side_effect=[
                response({**scores, "unrequested_literal_object_visible": True}),
                response({**scores, "unrequested_literal_object_visible": False})]) as send:
                result = assess_subject_adherence(path, brief, model="minicpm-v4.5:latest")
        self.assertEqual(send.call_count, 2)
        self.assertIn("Recheck unrequested_literal_object_visible",
                      send.call_args.kwargs["json"]["messages"][0]["content"])
        self.assertEqual(result["decision"], "pass")

    def test_inferred_audience_mood_is_diagnostic_but_explicit_hard_audience_rejects(self):
        brief = {"primary_visual_subject": "layered abstract landscape",
                 "audience_context": "families", "age_group": "children",
                 "visual_semantics": {"audience_descriptors": ["welcoming"]},
                 "semantic_provenance": {"audience_descriptors": "SEMANTIC_INFERENCE"}}
        scores = {"subject_score": .9, "audience_fit_score": .3}
        result, _ = self._assess(brief, scores)
        self.assertEqual(result["audience_fit_score"], .3)
        self.assertIn("audience_fit_score", result["failed_dimensions"])
        self.assertNotIn("audience_fit_score", result["hard_failed_dimensions"])
        self.assertFalse(hard_fidelity_failure(result))
        brief["hard_dimensions"] = ["audience_fit_score"]
        hard, _ = self._assess(brief, scores)
        self.assertIn("audience_fit_score", hard["hard_failed_dimensions"])
        self.assertTrue(hard_fidelity_failure(hard))

    def test_vision_human_requires_anatomy_or_posture_and_location(self):
        brief = {"primary_visual_subject": "architectural shapes"}
        base = {"subject_score": .9, "human_visible": True}
        for description in ("figure-like floral shape", "possible silhouette", "human-like geometry at left"):
            result, _ = self._assess(brief, {**base, "human_description": description})
            self.assertIsNone(result["vision_human_signal"])
            self.assertTrue(result["vision_debug"]["unconfirmed_human_report"])
        for description in ("standing person on the left", "small upright person beside doorway"):
            result, _ = self._assess(brief, {**base, "human_description": description})
            self.assertTrue(result["vision_human_signal"])

    def test_explicit_distant_people_report_is_confirmed_without_anatomy_detail(self):
        brief = {"primary_visual_subject": "architectural shapes"}
        descriptions = (
            "Two small, distant human figures: visible only as silhouettes, posture upright, "
            "location at far end of the hallway, facing away from the viewer.",
            "three small people at the end of the corridor",
            "several people in the background",
            "a distant person walking beside the doorway",
        )
        for description in descriptions:
            with self.subTest(description=description):
                result, _ = self._assess(brief, {
                    "subject_score": .9, "human_visible": True,
                    "human_description": description})
                self.assertTrue(result["vision_human_signal"])
                self.assertFalse(result["vision_debug"]["unconfirmed_human_report"])

        for description in (
            "face-like floral structure in the background",
            "human-like decorative pattern in the distance",
            "figure-like architecture at the far end",
            "weak isolated cascade hit beside the doorway",
        ):
            with self.subTest(description=description):
                result, _ = self._assess(brief, {
                    "subject_score": .9, "human_visible": True,
                    "human_description": description})
                self.assertIsNone(result["vision_human_signal"])

    def test_human_evidence_confirms_empty_description_without_ambiguous_shape_false_positive(self):
        brief = {"primary_visual_subject": "architectural shapes"}
        person, _ = self._assess(brief, {
            "subject_score": .9, "human_visible": True, "human_description": "",
            "observed_evidence": ["One person in a suit (formal, posture upright, walking in foreground)"],
        })
        self.assertTrue(person["vision_human_signal"])
        self.assertFalse(person["vision_debug"]["unconfirmed_human_report"])

        for evidence in (
            "face-like floral structure in the background",
            "figure-like architecture at the far end",
            "human-like geometry beside the doorway",
        ):
            with self.subTest(evidence=evidence):
                ambiguous, _ = self._assess(brief, {
                    "subject_score": .9, "human_visible": True, "human_description": "",
                    "observed_evidence": [evidence],
                })
                self.assertIsNone(ambiguous["vision_human_signal"])

    def test_split_human_evidence_and_clothed_child_are_confirmed(self):
        brief = {"primary_visual_subject": "abstract shapes"}
        for description, evidence in (
            ("A child is visible.", ["Visible face and upper body", "Standing near the lower centre"]),
            ("", ["Child (subject) with white shirt, red and blue cake"]),
        ):
            with self.subTest(description=description):
                result, _ = self._assess(brief, {
                    "subject_score": .9, "human_visible": True,
                    "human_description": description, "observed_evidence": evidence})
                self.assertIs(result["vision_human_signal"], True)
        for description, evidence in (
            ("", []),
            ("Face-like geometric decoration", ["abstract pattern in the lower centre"]),
        ):
            result, _ = self._assess(brief, {
                "subject_score": .9, "human_visible": True,
                "human_description": description, "observed_evidence": evidence})
            self.assertIsNone(result["vision_human_signal"])

    def test_centrally_located_figure_with_torso_is_confirmed(self):
        result, _ = self._assess(
            {"primary_visual_subject": "abstract formal background"},
            {"subject_score": .9, "human_visible": True,
             "human_description": "Visible torso and suit jacket. Subject occupies central vertical panel.",
             "observed_evidence": ["Stylized figure in suit and tie"]})
        self.assertIs(result["vision_human_signal"], True)

    def test_concrete_child_evidence_overrides_inconsistent_vision_booleans(self):
        brief = {"primary_visual_subject": "abstract celebration background",
                 "characters_prohibited": True}
        result, _ = self._assess(brief, {
            "subject_score": .5, "human_visible": False, "character_visible": False,
            "observed_evidence": [
                "Child in superhero costume (mask, cape, emblem on chest, belt with buckle)",
                "Yellow and black abstract paint splatters and dynamic shapes",
            ],
        })
        self.assertIs(result["vision_human_signal"], True)
        self.assertEqual(result["decision"], "CHARACTER")
        self.assertTrue(hard_fidelity_failure(result))

        abstract, _ = self._assess(brief, {
            "subject_score": .9, "human_visible": False, "character_visible": False,
            "observed_evidence": ["Abstract child-like geometry and decorative shield shapes"],
        })
        self.assertIs(abstract["vision_human_signal"], False)
        self.assertEqual(abstract["decision"], "pass")
        absent, _ = self._assess(brief, {
            "subject_score": .9, "human_visible": False, "character_visible": False,
            "observed_evidence": ["No child in costume is visible"],
        })
        self.assertEqual(absent["decision"], "pass")

    def test_located_unrequested_logo_is_not_accepted_as_abstract_motif(self):
        brief = {"primary_visual_subject": "abstract celebration background",
                 "visual_semantics": {"motif_descriptors": ["angular linework"]}}
        response = {"subject_score": .9, "motif_score": .9,
                    "unrequested_text_visible": False,
                    "observed_evidence": [
                        "Large central abstract logo combining letter shapes within a shield",
                    ]}
        result, _ = self._assess(brief, response)
        self.assertEqual(result["decision"], "TEXT_OR_LOGO")
        self.assertTrue(hard_fidelity_failure(result))

        for evidence in ("central abstract shield geometry", "decorative angular linework",
                         "central logo-like geometric pattern", "no logo in the center"):
            with self.subTest(evidence=evidence):
                clean, _ = self._assess(brief, dict(response, observed_evidence=[evidence]))
                self.assertEqual(clean["decision"], "pass")
        requested, _ = self._assess(
            dict(brief, primary_visual_subject="requested emblem artwork"), response)
        self.assertEqual(requested["decision"], "pass")
        prohibited, _ = self._assess(
            dict(brief, theme_reference_treatment="Use angular forms; no logos"), response)
        self.assertEqual(prohibited["decision"], "TEXT_OR_LOGO")

    def test_good_subject_with_weak_treatment_keeps_its_category(self):
        brief = {"primary_visual_subject": "layered city forms",
                 "theme_reference_treatment": "first-person movement through the city",
                 "semantic_provenance": {"theme_reference_treatment": "USER_EXPLICIT"}}
        result, _ = self._assess(brief, {"subject_score": .95, "treatment_score": .1,
                                          "motif_score": .9, "atmosphere_score": .9})
        self.assertEqual(result["subject_score"], .95)
        self.assertEqual(result["decision"], "TREATMENT_DRIFT")
        self.assertEqual(result["failure_category"], "TREATMENT_DRIFT")
        self.assertNotIn("subject_score", result["hard_failed_dimensions"])

    def test_malformed_json_once_then_valid_uses_same_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            Image.new("RGB", (32, 32), "white").save(path)
            def response(content):
                result = Mock(status_code=200, headers={"content-type": "application/json"})
                result.json.return_value = {"message": {"content": content}}
                return result
            valid = json.dumps({"subject_score": .9, "observed_evidence": ["correct forms"]})
            with patch("app.services.subject_adherence.httpx.post",
                       side_effect=[response("not json"), response(valid)]) as send:
                result = assess_subject_adherence(path, {"primary_visual_subject": "landscape"},
                                                  model="minicpm-v4.5:latest")
                self.assertEqual(send.call_count, 2)
                self.assertTrue(result["checked"])
                self.assertEqual(result["vision_debug"]["assessment_attempts"], 2)
            with patch("app.services.subject_adherence.httpx.post",
                       side_effect=[response("not json"), response("not json")]) as send:
                result = assess_subject_adherence(path, {"primary_visual_subject": "landscape"},
                                                  model="minicpm-v4.5:latest")
                self.assertEqual(send.call_count, 2)
                self.assertEqual(result["decision"], "unavailable")
                self.assertNotEqual(result.get("failure_category"), "SUBJECT_DRIFT")

    def test_borderline_artistic_scores_are_diagnostic_but_wrong_subject_is_hard(self):
        brief = {"primary_visual_subject": "layered river landscape",
                 "theme_reference_treatment": "first-person viewpoint through curved banks",
                 "semantic_provenance": {"theme_reference_treatment": "USER_EXPLICIT"},
                 "visual_semantics": {"motif_descriptors": ["fine light ripples"],
                                      "audience_descriptors": ["family guests"]}}
        for field in ("subject_score", "treatment_score", "audience_fit_score"):
            scores = {"subject_score": .9, "motif_score": .9, "audience_fit_score": .9,
                      "treatment_score": .9, field: .5}
            result, _ = self._assess(brief, scores)
            self.assertEqual(result["decision"], "BRIEF_FIDELITY_DRIFT")
            self.assertIn(field, result["failed_dimensions"])
            self.assertFalse(hard_fidelity_failure(result))
        wrong, _ = self._assess(brief, {"subject_score": .2, "motif_score": .9,
                                         "audience_fit_score": .9, "treatment_score": .9})
        self.assertEqual(wrong["decision"], "SUBJECT_DRIFT")
        self.assertTrue(hard_fidelity_failure(wrong))

    def test_background_subject_consensus_preserves_raw_score(self):
        brief = {"primary_visual_subject": "restrained memorial background",
                 "visual_semantics": {"atmosphere_descriptors": ["peaceful, dignified"],
                                      "motif_descriptors": ["abstract forms"],
                                      "audience_descriptors": ["family"]}}
        scores = {"subject_score": .2, "atmosphere_score": .8, "motif_score": .9,
                  "audience_fit_score": .8, "background_usability_score": .9}
        result, _ = self._assess(brief, scores)
        self.assertEqual(result["subject_score"], .2)
        self.assertEqual(result["decision"], "BRIEF_FIDELITY_DRIFT")
        self.assertFalse(hard_fidelity_failure(result))
        self.assertTrue(result["background_subject_consensus"]["applied"])

        for altered in ({"motif_score": .1}, {"atmosphere_score": .1},
                        {"background_usability_score": .1},
                        {"character_visible": True,
                         "character_description": "visible costumed humanoid figure"}):
            guarded = dict(scores, **altered)
            guarded_brief = dict(brief)
            if "character_visible" in altered:
                guarded_brief["characters_prohibited"] = True
            result, _ = self._assess(guarded_brief, guarded)
            self.assertTrue(hard_fidelity_failure(result), altered)
            self.assertFalse(result["background_subject_consensus"]["applied"], altered)

        literal, _ = self._assess(dict(brief, authorized_literal_subject="memorial wreath"), scores)
        self.assertEqual(literal["decision"], "SUBJECT_DRIFT")

    def test_abstract_character_free_background_does_not_require_literal_figure(self):
        brief = {"primary_visual_subject": "A themed background for a child's birthday",
                 "characters_prohibited": True,
                 "visual_semantics": {"motif_descriptors": ["dynamic geometric forms"]}}
        scores = {"subject_score": .4, "atmosphere_score": .5, "motif_score": .7,
                  "audience_fit_score": .7, "background_usability_score": .4,
                  "character_visible": False, "human_visible": False,
                  "observed_evidence": ["abstract geometric forms, no depicted figure"],
                  "reason": "The abstract background aligns with the birthday brief; no literal figure is present."}
        result, _ = self._assess(brief, scores)
        self.assertNotEqual(result["decision"], "SUBJECT_DRIFT")
        self.assertNotEqual(result["failure_category"], "SUBJECT_DRIFT")
        self.assertFalse(hard_fidelity_failure(result))
        self.assertEqual(result["subject_score"], .4)
        character, _ = self._assess(brief, dict(scores, character_visible=True,
            character_description="visible costumed humanoid figure with cape and body"))
        self.assertEqual(character["decision"], "CHARACTER")

    def test_subject_retry_keeps_character_free_background_abstract(self):
        document = fixture(1, "birthday", "abstract geometric background", "blue", "red",
                           "dominant", "geometric", "asymmetric")
        document["brief"]["grill_me_context"] = {"generation_constraints": ["No people or characters"]}
        for engine in ("flux-2", "sdxl-1-0", "sd-3-5-medium"):
            spec = build_candidate_spec(document, engine, "A")
            retry = compile_candidate_prompt(spec, 2, "SUBJECT_DRIFT: no literal figure", concise=True)
            self.assertNotIn("subject forms and visual anchors recognizable", retry.positive.casefold())
            self.assertNotIn("subject forms and visual anchors recognizable", retry.clip_l.casefold())
            self.assertIn("abstract", retry.positive.casefold())
        literal_document = fixture(1, "birthday", "a wedding cake", "blue", "red",
                                   "dominant", "realistic", "asymmetric")
        literal = build_candidate_spec(literal_document, "sdxl-1-0", "A")
        retry = compile_candidate_prompt(literal, 2, "SUBJECT_DRIFT: cake missing", concise=True)
        self.assertIn("subject forms and visual anchors recognizable", retry.positive.casefold())

    def test_vision_text_requires_concrete_evidence(self):
        brief = {"primary_visual_subject": "abstract layered marks"}
        scores = {"subject_score": .9, "unrequested_text_visible": True,
                  "text_evidence": "two rows of letter-like glyphs in the upper left"}
        result, prompt = self._assess(brief, scores)
        self.assertEqual(result["decision"], "TEXT_OR_LOGO")
        self.assertTrue(hard_fidelity_failure(result))
        self.assertIn("unrequested_text_visible", prompt)
        for evidence in ("", "abstract decorative lines"):
            result, _ = self._assess(brief, {**scores, "text_evidence": evidence})
            self.assertFalse(hard_fidelity_failure(result))

    def test_visible_quoted_phrase_in_vision_reason_cannot_pass_as_no_text(self):
        brief = {"primary_visual_subject": "abstract layered marks"}
        scores = {"subject_score": .9, "unrequested_text_visible": False,
                  "reason": "The visible 'HAPPY BIRTHDAY' text slightly reduces fidelity."}
        result, _ = self._assess(brief, scores)
        self.assertEqual(result["decision"], "TEXT_OR_LOGO")
        self.assertTrue(hard_fidelity_failure(result))
        harmless, _ = self._assess(brief, {**scores,
            "reason": "No visible text; the abstract marks remain decorative."})
        self.assertFalse(hard_fidelity_failure(harmless))

    def test_motif_only_retries_one_missing_boolean_then_fails_closed(self):
        brief = {"primary_visual_subject": "abstract layered marks",
                 "motif_literalization_policy": "motif_only",
                 "visual_semantics": {"motif_descriptors": ["curved strokes"]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            Image.new("RGB", (32, 32), "white").save(path)
            def response(body):
                result = Mock(status_code=200, headers={"content-type": "application/json"})
                result.json.return_value = {"message": {"content": json.dumps(body)}}
                return result
            scores = {"subject_score": .95, "motif_score": .95,
                      "observed_evidence": ["matching forms"], "reason": "brief fit"}
            with patch("app.services.subject_adherence.httpx.post",
                       side_effect=[response(scores), response({**scores, "unrequested_literal_object_visible": False})]) as send:
                result = assess_subject_adherence(path, brief, model="minicpm-v4.5:latest")
                self.assertEqual(send.call_count, 2)
                self.assertTrue(result["checked"])
            with patch("app.services.subject_adherence.httpx.post",
                       side_effect=[response(scores), response(scores)]) as send:
                result = assess_subject_adherence(path, brief, model="minicpm-v4.5:latest")
                self.assertEqual(send.call_count, 2)
                self.assertEqual(result["decision"], "unavailable")
                self.assertTrue(hard_fidelity_failure(result))

    def test_motif_only_requires_explicit_boolean_literal_object_signal(self):
        brief = {
            "primary_visual_subject": "abstract layered marks",
            "visual_semantics": {"motif_descriptors": ["feather-like strokes"]},
            "motif_literalization_policy": "motif_only",
            "authorized_literal_subject": "",
        }
        scores = {"subject_score": .95, "motif_score": .95}

        result, _ = self._assess(
            brief, {**scores, "unrequested_literal_object_visible": False}
        )
        self.assertTrue(result["checked"])
        self.assertNotEqual(result["decision"], "SUBJECT_DRIFT")

        for response in (
            scores,
            {**scores, "unrequested_literal_object_visible": None},
            {**scores, "unrequested_literal_object_visible": "false"},
            {**scores, "unrequested_literal_object_visible": 0},
        ):
            result, _ = self._assess(brief, response)
            self.assertFalse(result["checked"])
            self.assertEqual(result["decision"], "unavailable")
            self.assertEqual(result["dimension_availability"]["subject_score"], "UNAVAILABLE")

        result, _ = self._assess(
            {**brief, "motif_literalization_policy": "literal_allowed"}, scores
        )
        self.assertTrue(result["checked"])
        self.assertNotEqual(result["decision"], "unavailable")
        self.assertEqual(result["literal_object_dimension_availability"], "NOT_REQUIRED")

    def test_unrequested_literal_objects_fail_policy_without_changing_subject_score(self):
        scores = {"subject_score": .95, "motif_score": .95,
                  "unrequested_literal_object_visible": True,
                  "unrequested_literal_object_evidence": {
                      "object": "bird", "location": "upper left",
                      "why_unrequested": "literal object introduced from motif, absent from requested subject"}}
        for motif in ("feather-like strokes", "repeating scale texture"):
            brief = {"primary_visual_subject": "abstract layered marks",
                     "visual_semantics": {"motif_descriptors": [motif]},
                     "motif_literalization_policy": "motif_only",
                     "authorized_literal_subject": ""}
            result, prompt = self._assess(brief, scores)
            self.assertEqual(result["decision"], "UNREQUESTED_LITERAL_OBJECT")
            self.assertEqual(result["subject_score"], .95)
            self.assertEqual(result["motif_score"], .95)
            self.assertTrue(hard_fidelity_failure(result))
            self.assertIn("unrequested_literal_object_visible", prompt)
        scores["unrequested_literal_object_visible"] = False
        explicit = {"primary_visual_subject": "a bird perched on a branch",
                    "visual_semantics": {"motif_descriptors": ["feather pattern"]},
                    "motif_literalization_policy": "motif_only",
                    "authorized_literal_subject": "a bird perched on a branch"}
        result, prompt = self._assess(explicit, scores)
        self.assertFalse(hard_fidelity_failure(result))
        self.assertIn("a bird perched on a branch", prompt)

    def test_explicit_viewpoint_is_scored_independently_of_subject_and_motif(self):
        brief = {
            "primary_visual_subject": "layered city geometry",
            "theme_reference_treatment": "Solar Sentinel is moving through the city in first person view",
            "visual_design": {"theme_reference_treatment": "first-person viewpoint; movement through the city"},
            "semantic_provenance": {"theme_reference_treatment": "USER_EXPLICIT"},
        }
        scores = {"subject_score": .9, "atmosphere_score": .9, "motif_score": .9,
                  "audience_fit_score": .9, "treatment_score": .1}
        result, prompt = self._assess(brief, scores)
        self.assertEqual(result["decision"], "TREATMENT_DRIFT")
        self.assertTrue(hard_fidelity_failure(result))
        self.assertIn("treatment_score", prompt)
        scores["treatment_score"] = .9
        result, _ = self._assess(brief, scores)
        self.assertFalse(hard_fidelity_failure(result))

    def _assess(
        self,
        brief,
        scores,
    ):
        with tempfile.TemporaryDirectory() as directory:
            image = (
                Path(directory)
                / "candidate.png"
            )

            Image.new(
                "RGB",
                (
                    32,
                    32,
                ),
                "white",
            ).save(
                image
            )

            response = Mock(
                status_code=200,
                headers={
                    "content-type": (
                        "application/json"
                    )
                },
            )

            response.raise_for_status.return_value = (
                None
            )

            response.json.return_value = {
                "message": {
                    "content": json.dumps(
                        {
                            "observed_evidence": [
                                "visible forms"
                            ],
                            "reason": (
                                "brief fit"
                            ),
                            **scores,
                        }
                    )
                }
            }

            with patch(
                "app.services.subject_adherence.httpx.post",
                return_value=response,
            ) as send:
                result = (
                    assess_subject_adherence(
                        image,
                        brief,
                        model=(
                            "minicpm-v4.5:latest"
                        ),
                    )
                )

        prompt = (
            send.call_args
            .kwargs[
                "json"
            ][
                "messages"
            ][
                0
            ][
                "content"
            ]
        )

        self.assertNotIn(
            "correct colours",
            prompt,
        )

        return (
            result,
            prompt,
        )

    def test_visible_city_with_wrong_event_fit_fails(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            image = (
                Path(directory)
                / "candidate.png"
            )

            Image.new(
                "RGB",
                (
                    32,
                    32,
                ),
                "white",
            ).save(
                image
            )

            response = Mock(
                status_code=200,
                headers={
                    "content-type": (
                        "application/json"
                    )
                },
            )

            response.raise_for_status.return_value = (
                None
            )

            response.json.return_value = {
                "message": {
                    "content": json.dumps(
                        {
                            "subject_score": .85,
                            "atmosphere_score": .2,
                            "motif_score": .1,
                            "audience_fit_score": .15,
                            "observed_evidence": [
                                "dark city"
                            ],
                            "reason": (
                                "No playful mood or connected web motif"
                            ),
                        }
                    )
                }
            }

            brief = {
                "primary_visual_subject": (
                    "comic city"
                ),
                "event_context": (
                    "children's birthday"
                ),
                "audience_context": (
                    "children"
                ),
                "hard_dimensions": ["audience_fit_score"],
                "creative_description": (
                    "joyful playful celebration"
                ),
                "symbolic_motifs": [
                    "connected web geometry"
                ],
            }

            with patch(
                "app.services.subject_adherence.httpx.post",
                return_value=response,
            ):
                result = (
                    assess_subject_adherence(
                        image,
                        brief,
                        model=(
                            "minicpm-v4.5:latest"
                        ),
                    )
                )

        self.assertEqual(
            result[
                "decision"
            ],
            "BRIEF_FIDELITY_DRIFT",
        )

        self.assertTrue(
            hard_fidelity_failure(
                result
            )
        )

        self.assertEqual(
            result[
                "failure_category"
            ],
            "MOTIF_DRIFT",
        )

        self.assertIn(
            "motif_score",
            result[
                "hard_failed_dimensions"
            ],
        )

        self.assertIn(
            "audience_fit_score",
            result[
                "hard_failed_dimensions"
            ],
        )

        self.assertEqual(
            result[
                "subject_score"
            ],
            .85,
        )

        self.assertEqual(
            result[
                "motif_score"
            ],
            .1,
        )

    def test_missing_web_topology_fails_even_with_good_subject_and_mood(
        self,
    ):
        brief = {
            "primary_visual_subject": (
                "comic city"
            ),
            "event_context": (
                "children birthday"
            ),
            "creative_description": (
                "joyful playful celebration"
            ),
            "audience_context": (
                "children"
            ),
            "symbolic_motifs": [
                "connected web geometry"
            ],
            "visual_semantics": {
                "motif_structure_description": (
                    "connected radial strands with curved cross-links; "
                    "isolated rays are insufficient"
                )
            },
        }

        result, prompt = self._assess(
            brief,
            {
                "subject_score": .9,
                "atmosphere_score": .9,
                "motif_score": .1,
                "audience_fit_score": .9,
            },
        )

        self.assertEqual(
            result[
                "decision"
            ],
            "BRIEF_FIDELITY_DRIFT",
        )

        self.assertEqual(
            result[
                "failure_category"
            ],
            "MOTIF_DRIFT",
        )

        self.assertIn(
            "motif_score",
            result[
                "hard_failed_dimensions"
            ],
        )

        self.assertTrue(
            hard_fidelity_failure(
                result
            )
        )

        self.assertIn(
            "curved cross-links",
            prompt,
        )

        self.assertIn(
            "isolated rays",
            prompt,
        )

    def test_inferred_motif_is_diagnostic_for_simple_floral_subject(
        self,
    ):
        brief = {
            "primary_visual_subject": (
                "flowers"
            ),
            "visual_semantics": {
                "motif_descriptors": [
                    "soft petals"
                ]
            },
            "semantic_provenance": {
                "motif_descriptors": (
                    "SEMANTIC_INFERENCE"
                )
            },
        }

        result, _ = self._assess(
            brief,
            {
                "subject_score": .9,
                "atmosphere_score": .8,
                "motif_score": .2,
                "audience_fit_score": .8,
            },
        )

        self.assertEqual(
            result[
                "decision"
            ],
            "BRIEF_FIDELITY_DRIFT",
        )

        self.assertFalse(
            result[
                "compound_fidelity_failure"
            ]
        )

    def test_explicit_anchor_does_not_promote_inferred_motif(
        self,
    ):
        brief = {
            "background_inspiration": (
                "city with connected forms"
            ),
            "primary_visual_subject": (
                "city with connected forms"
            ),
            "visual_anchors": [
                "city skyline"
            ],
            "visual_semantics": {
                "motif_descriptors": [
                    "connected geometry"
                ]
            },
            "semantic_provenance": {
                "primary_visual_subject": (
                    "USER_EXPLICIT"
                ),
                "visual_anchors": (
                    "USER_EXPLICIT"
                ),
                "motif_descriptors": (
                    "SEMANTIC_INFERENCE"
                ),
            },
        }

        result, _ = self._assess(
            brief,
            {
                "subject_score": .9,
                "atmosphere_score": .8,
                "motif_score": .2,
                "audience_fit_score": .8,
            },
        )

        self.assertEqual(
            result[
                "decision"
            ],
            "BRIEF_FIDELITY_DRIFT",
        )

        self.assertEqual(
            result[
                "failure_category"
            ],
            "MOTIF_DRIFT",
        )

        self.assertFalse(
            result[
                "compound_fidelity_failure"
            ]
        )

    def test_explicit_treatment_promotes_missing_motif(
        self,
    ):
        brief = {
            "background_inspiration": (
                "city with connected forms"
            ),
            "primary_visual_subject": (
                "city with connected forms"
            ),
            "visual_anchors": [
                "city skyline"
            ],
            "theme_reference_treatment": (
                "connected web geometry"
            ),
            "visual_semantics": {
                "motif_descriptors": [
                    "connected geometry"
                ]
            },
            "semantic_provenance": {
                "primary_visual_subject": (
                    "USER_EXPLICIT"
                ),
                "visual_anchors": (
                    "USER_EXPLICIT"
                ),
                "motif_descriptors": (
                    "SEMANTIC_INFERENCE"
                ),
                "theme_reference_treatment": (
                    "USER_EXPLICIT"
                ),
            },
        }

        result, _ = self._assess(
            brief,
            {
                "subject_score": .9,
                "atmosphere_score": .8,
                "motif_score": .2,
                "audience_fit_score": .8,
            },
        )

        self.assertEqual(
            result[
                "decision"
            ],
            "BRIEF_FIDELITY_DRIFT",
        )

        self.assertEqual(
            result[
                "failure_category"
            ],
            "MOTIF_DRIFT",
        )

        self.assertTrue(
            result[
                "compound_fidelity_failure"
            ]
        )

        self.assertIn(
            "motif_score",
            result[
                "hard_failed_dimensions"
            ],
        )

        self.assertTrue(
            hard_fidelity_failure(
                result
            )
        )

    def test_ocr_timeout_is_bounded_and_explicit(
        self,
    ):
        with patch(
            "app.services.comfyui_client.pytesseract.image_to_data",
            side_effect=RuntimeError(
                "Tesseract process timeout"
            ),
        ) as ocr:
            result = (
                detect_text_evidence(
                    Image.new(
                        "RGB",
                        (
                            64,
                            64,
                        ),
                        "white",
                    )
                )
            )

        self.assertGreater(
            ocr.call_args.kwargs[
                "timeout"
            ],
            0,
        )

        self.assertEqual(
            result[
                "ocr_diagnostics"
            ][
                "timed_out_variants"
            ],
            [
                "original",
                "contrast",
                "threshold",
                "inverted",
            ],
        )

        self.assertEqual(
            result[
                "ocr_diagnostics"
            ][
                "decision"
            ],
            "OCR_UNAVAILABLE",
        )

    def test_exhausted_ocr_budget_starts_no_more_processes(
        self,
    ):
        diagnostics = {
            "attempted": [],
            "completed_variants": [],
            "timed_out_variants": [],
            "failed_variants": [],
            "failure_reasons": {},
            "_deadline": 0.0,
        }

        with patch(
            "app.services.comfyui_client.pytesseract.image_to_data"
        ) as ocr:
            self.assertIsNone(
                _ocr_data(
                    Image.new(
                        "L",
                        (
                            16,
                            16,
                        ),
                    ),
                    "--psm 11",
                    "original",
                    diagnostics,
                )
            )

        ocr.assert_not_called()

        self.assertEqual(
            diagnostics[
                "timed_out_variants"
            ],
            [
                "original"
            ],
        )

    def test_five_event_families_require_atmosphere_and_audience_when_given(
        self,
    ):
        cases = (
            (
                "black-tie gala",
                "refined formal ballroom",
                "adults",
                "formal",
            ),
            (
                "garden celebration",
                "warm organic garden",
                "families",
                "organic",
            ),
            (
                "modern awards",
                "prestigious contemporary abstraction",
                "adults",
                "prestigious",
            ),
            (
                "corporate conference",
                "professional polished stage",
                "professionals",
                "professional",
            ),
            (
                "memorial service",
                "dignified restrained memorial",
                "family",
                "dignified",
            ),
        )

        for (
            event,
            atmosphere,
            audience,
            expected,
        ) in cases:
            with self.subTest(
                event=event
            ):
                brief = {
                    "primary_visual_subject": (
                        "abstract forms"
                        if event
                        == "modern awards"
                        else event
                    ),
                    "event_context": (
                        event
                    ),
                    "creative_description": (
                        atmosphere
                    ),
                    "audience_context": (
                        audience
                    ),
                }

                result, prompt = (
                    self._assess(
                        brief,
                        {
                            "subject_score": .9,
                            "atmosphere_score": .9,
                            "audience_fit_score": .9,
                        },
                    )
                )

                self.assertEqual(
                    result[
                        "decision"
                    ],
                    "pass",
                )

                self.assertIn(
                    expected,
                    prompt,
                )

                wrong, _ = (
                    self._assess(
                        brief,
                        {
                            "subject_score": .9,
                            "atmosphere_score": .2,
                            "audience_fit_score": .9,
                        },
                    )
                )

                self.assertEqual(
                    wrong[
                        "decision"
                    ],
                    "BRIEF_FIDELITY_DRIFT",
                )

    def test_sdxl_child_mood_and_web_topology_are_explicit(
        self,
    ):
        document = fixture(
            401,
            "children birthday",
            "comic city web geometry",
            "royal blue",
            "red",
            "dominant",
            "none",
            "asymmetric",
        )

        document[
            "brief"
        ].update(
            creative_description=(
                "joyful playful celebration"
            ),
            audience_context=(
                "children"
            ),
            symbolic_motifs=[
                "connected web network"
            ],
        )

        document[
            "brief"
        ][
            "visual_semantics"
        ] = {
            "atmosphere_descriptors": [
                "joyful",
                "playful",
            ],
            "audience_descriptors": [
                "child-friendly",
                "children",
            ],
            "motif_structure_description": (
                "connected radial strands "
                "with curved cross-links "
                "and cross-link arcs"
            ),
            "incompatible_treatments": [
                "dystopian",
                "fractured perimeter",
            ],
            "scene_family": (
                "general"
            ),
        }

        direction = (
            document[
                "directions"
            ][
                0
            ][
                "direction"
            ]
        )

        direction[
            "composition_strategy"
        ] = (
            "dramatic atmospheric perspective "
            "with fractured perimeter and spikes"
        )

        prompt = (
            compile_candidate_prompt(
                build_candidate_spec(
                    document,
                    "sdxl-1-0",
                    "A",
                ),
                1,
            )
        )

        for field in (
            prompt.clip_l,
            prompt.clip_g,
        ):
            self.assertIn(
                "joyful",
                field,
            )

            self.assertIn(
                "child-friendly",
                field,
            )

            self.assertNotIn(
                "fractured perimeter",
                field,
            )

        self.assertIn(
            "cross-link arcs",
            prompt.clip_g,
        )

        self.assertIn(
            "dystopian",
            prompt.negative,
        )

    def test_sdxl_formal_and_botanical_mood_do_not_inherit_playful_city(
        self,
    ):
        for (
            event,
            scene,
            description,
            expected,
        ) in (
            (
                "black-tie gala",
                "ballroom columns",
                "refined formal luxury",
                "refined",
            ),
            (
                "garden celebration",
                "botanical garden",
                "warm organic garden",
                "organic",
            ),
            (
                "modern awards",
                "abstract sculptural geometry",
                "prestigious contemporary awards",
                "prestigious",
            ),
        ):
            with self.subTest(
                event=event
            ):
                document = fixture(
                    403,
                    event,
                    scene,
                    "purple",
                    "silver",
                    "dominant",
                    "none",
                    "asymmetric",
                )

                document[
                    "brief"
                ][
                    "creative_description"
                ] = description

                document[
                    "brief"
                ][
                    "visual_semantics"
                ] = {
                    "atmosphere_descriptors": [
                        description
                    ]
                }

                prompt = (
                    compile_candidate_prompt(
                        build_candidate_spec(
                            document,
                            "sdxl-1-0",
                            "A",
                        ),
                        1,
                    )
                )

                self.assertIn(
                    expected,
                    prompt.clip_g,
                )

                self.assertNotIn(
                    "child-friendly",
                    prompt.clip_g,
                )

                self.assertNotIn(
                    "web-like",
                    prompt.clip_g,
                )

    def test_ocr_same_sha_reuses_one_result(
        self,
    ):
        _OCR_CACHE.clear()

        image = Image.new(
            "RGB",
            (
                32,
                32,
            ),
            "white",
        )

        with patch(
            "app.services.comfyui_client.detect_text_evidence",
            return_value={
                "confirmed_tokens": []
            },
        ) as detect:
            first = (
                _cached_text_evidence(
                    image,
                    "same-sha",
                )
            )

            second = (
                _cached_text_evidence(
                    image,
                    "same-sha",
                )
            )

        self.assertIs(
            first,
            second,
        )

        self.assertEqual(
            detect.call_count,
            1,
        )

    def test_validator_rejects_ocr_timeout_and_reuses_source_sha(
        self,
    ):
        _OCR_CACHE.clear()

        evidence = {
            "confirmed_tokens": [],
            "text_detected": False,
            "tokens": [],
            "text_lines": [],
            "text_area_ratio": 0,
            "ocr_diagnostics": {
                "decision": (
                    "OCR_UNAVAILABLE"
                ),
                "timed_out_variants": [
                    "original"
                ],
            },
        }

        with tempfile.TemporaryDirectory() as directory:
            image = (
                Path(directory)
                / "candidate.png"
            )

            Image.new(
                "RGB",
                (
                    64,
                    64,
                ),
                "white",
            ).save(
                image
            )

            with (
                patch(
                    "app.services.comfyui_client.detect_text_evidence",
                    return_value=evidence,
                ) as ocr,
                patch(
                    "app.services.comfyui_client.detect_human_signals",
                    return_value={
                        "detected": False,
                        "people": [],
                        "faces": [],
                        "profiles": [],
                        "upper_bodies": [],
                    },
                ),
                patch(
                    "app.services.comfyui_client.boilerplate_metrics",
                    return_value={
                        "boilerplate_score": 0
                    },
                ),
                patch(
                    "app.services.comfyui_client.validate_visual_quality",
                    return_value={},
                ),
                patch(
                    "app.services.comfyui_client._valid_background_dimensions",
                    return_value={
                        (
                            64,
                            64,
                        )
                    },
                ),
            ):
                for _ in range(
                    2
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        "OCR_TIMEOUT",
                    ) as caught:
                        validate_background(
                            image
                        )

                    self.assertEqual(
                        caught.exception.diagnostics[
                            "primary_failure_category"
                        ],
                        "OCR_TIMEOUT",
                    )

                    self.assertEqual(
                        caught.exception.diagnostics[
                            "ocr_diagnostics"
                        ],
                        evidence[
                            "ocr_diagnostics"
                        ],
                    )

            self.assertEqual(
                ocr.call_count,
                4,
            )
            self.assertEqual([call.kwargs["timeout_seconds"] for call in ocr.call_args_list],
                             [settings.ocr_timeout_seconds,
                              min(settings.ocr_timeout_seconds * 2, 60.0)] * 2)

    def test_transient_ocr_timeout_revalidates_identical_png(self):
        _OCR_CACHE.clear()
        unavailable = {"confirmed_tokens": [], "text_detected": False,
                       "tokens": [], "text_lines": [], "text_area_ratio": 0,
                       "ocr_diagnostics": {"decision": "OCR_UNAVAILABLE",
                                           "timed_out_variants": ["original"]}}
        sufficient = {**unavailable, "ocr_diagnostics": {
            "decision": "OCR_PARTIAL_SUFFICIENT", "timed_out_variants": ["inverted"]}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            Image.new("RGB", (64, 64), "white").save(path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch("app.services.comfyui_client.detect_text_evidence",
                       side_effect=[unavailable, sufficient]) as ocr, \
                 patch("app.services.comfyui_client.detect_human_signals",
                       return_value={"detected": False, "people": [], "faces": [],
                                     "profiles": [], "upper_bodies": []}), \
                 patch("app.services.comfyui_client.boilerplate_metrics",
                       return_value={"boilerplate_score": 0}), \
                 patch("app.services.comfyui_client.validate_visual_quality", return_value={}), \
                 patch("app.services.comfyui_client._valid_background_dimensions",
                       return_value={(64, 64)}), \
                 patch("app.services.comfyui_client.logger.warning") as warning:
                result = validate_background(path)
                self.assertEqual(result["sha256"], digest)
                self.assertEqual(result["ocr_validation_sha256"], digest)
                self.assertEqual(result["ocr_validation_attempts"], 2)
                self.assertEqual(result["ocr_diagnostics"]["decision"], "OCR_PARTIAL_SUFFICIENT")
                self.assertEqual(ocr.call_count, 2)
                self.assertEqual([call.kwargs["timeout_seconds"] for call in ocr.call_args_list],
                                 [settings.ocr_timeout_seconds,
                                  min(settings.ocr_timeout_seconds * 2, 60.0)])
                self.assertTrue(any("event=ocr_infrastructure_retry" in call.args[0]
                                    for call in warning.call_args_list))
                self.assertEqual(validate_background(path)["sha256"], digest)
                self.assertEqual(ocr.call_count, 2)

    def test_readable_text_found_on_same_png_recheck_remains_hard_failure(self):
        unavailable = {"confirmed_tokens": [], "text_detected": False, "tokens": [],
                       "text_lines": [], "text_area_ratio": 0,
                       "ocr_diagnostics": {"decision": "OCR_UNAVAILABLE",
                                           "timed_out_variants": ["original"]}}
        readable = {**unavailable, "confirmed_tokens": ["WELCOME"],
                    "text_detected": True, "tokens": ["WELCOME"],
                    "ocr_diagnostics": {"decision": "complete", "timed_out_variants": []}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate.png"
            Image.new("RGB", (64, 64), "white").save(path)
            with patch("app.services.comfyui_client._cached_text_evidence",
                       side_effect=[unavailable, readable]) as ocr, \
                 patch("app.services.comfyui_client.detect_human_signals",
                       return_value={"detected": False, "people": [], "faces": [],
                                     "profiles": [], "upper_bodies": []}), \
                 patch("app.services.comfyui_client.boilerplate_metrics",
                       return_value={"boilerplate_score": 0}), \
                 patch("app.services.comfyui_client.validate_visual_quality", return_value={}), \
                 patch("app.services.comfyui_client._valid_background_dimensions",
                       return_value={(64, 64)}):
                with self.assertRaises(ValueError) as caught:
                    validate_background(path)
            self.assertEqual(caught.exception.diagnostics["primary_failure_category"], "TEXT")
            self.assertEqual(ocr.call_count, 2)
            self.assertEqual(ocr.call_args_list[0].args[1], ocr.call_args_list[1].args[1])

    def test_sd35_effective_workflow_wiring_and_profile(
        self,
    ):
        document = fixture(
            402,
            "garden celebration",
            "botanical garden",
            "green",
            "cream",
            "dominant",
            "none",
            "asymmetric",
        )

        compiled = (
            compile_candidate_prompt(
                build_candidate_spec(
                    document,
                    settings.engine_3_id,
                    "A",
                ),
                1,
            )
        )

        profile = profile_by_name(
            settings.engine_3_id,
            "alternate_sampler",
        )

        seed = 20261009

        workflow = build_workflow(
            settings.engine_3_id,
            compiled.positive,
            compiled.negative,
            seed,
            "probe/static",
            compiled_prompt=compiled,
            sampling_profile=profile,
        )

        audit = (
            effective_workflow_summary(
                workflow,
                settings.engine_3_id,
            )
        )

        self.assertEqual(
            audit[
                "checkpoint"
            ],
            settings.sd35_checkpoint,
        )

        self.assertEqual(
            (
                audit[
                    "clip_l"
                ],
                audit[
                    "clip_g"
                ],
                audit[
                    "t5"
                ],
            ),
            (
                settings.sd35_clip_l,
                settings.sd35_clip_g,
                settings.sd35_t5,
            ),
        )

        self.assertEqual(
            (
                audit[
                    "width"
                ],
                audit[
                    "height"
                ],
            ),
            (
                settings.sd35_generation_width,
                settings.sd35_generation_height,
            ),
        )

        self.assertEqual(
            audit[
                "seed"
            ],
            seed,
        )

        self.assertEqual(
            (
                audit[
                    "sampler"
                ],
                audit[
                    "scheduler"
                ],
                audit[
                    "cfg"
                ],
                audit[
                    "steps"
                ],
                audit[
                    "shift"
                ],
            ),
            (
                profile.sampler_name,
                profile.scheduler,
                profile.cfg,
                profile.steps,
                profile.shift,
            ),
        )

        self.assertEqual(
            audit[
                "positive_fields"
            ],
            {
                "clip_l": (
                    compiled.clip_l
                ),
                "clip_g": (
                    compiled.clip_g
                ),
                "t5xxl": (
                    compiled.t5
                ),
            },
        )

        self.assertEqual(
            audit[
                "positive_route"
            ],
            [
                "16",
                0,
            ],
        )

        self.assertEqual(
            audit[
                "negative_route"
            ],
            [
                "40",
                0,
            ],
        )

        self.assertEqual(
            audit[
                "vae"
            ],
            [
                "4",
                2,
            ],
        )

        baseline = profile_by_name(
            settings.engine_3_id,
            "official_baseline",
        )

        native = build_workflow(
            settings.engine_3_id,
            compiled.positive,
            compiled.negative,
            seed,
            "probe/native",
            compiled_prompt=compiled,
            sampling_profile=baseline,
        )

        native_audit = (
            effective_workflow_summary(
                native,
                settings.engine_3_id,
            )
        )

        self.assertIsNone(
            native_audit[
                "shift"
            ]
        )

        self.assertEqual(
            native_audit[
                "model_route"
            ],
            [
                "4",
                0,
            ],
        )

        self.assertEqual(
            audit[
                "model_route"
            ],
            [
                "4",
                0,
            ],
        )

        self.assertEqual(
            native_audit[
                "seed"
            ],
            seed,
        )

        self.assertEqual(
            audit[
                "positive_fields"
            ],
            native_audit[
                "positive_fields"
            ],
        )

        shifted_profile = (
            profile_by_name(
                settings.engine_3_id,
                "raster_rescue_trial",
            )
        )

        shifted = build_workflow(
            settings.engine_3_id,
            compiled.positive,
            compiled.negative,
            seed,
            "probe/shifted",
            compiled_prompt=compiled,
            sampling_profile=shifted_profile,
        )

        shifted_audit = (
            effective_workflow_summary(
                shifted,
                settings.engine_3_id,
            )
        )

        self.assertEqual(
            shifted_audit[
                "model_route"
            ],
            [
                "55",
                0,
            ],
        )

        self.assertEqual(
            shifted_audit[
                "shift"
            ],
            shifted_profile.shift,
        )

    def test_probe_failure_categories_stay_distinct(
        self,
    ):
        for category in (
            "OCR_TIMEOUT",
            "OCR_UNAVAILABLE",
            "VISION_UNAVAILABLE",
        ):
            self.assertEqual(
                classify_probe_failure(
                    {
                        "primary_failure_category": (
                            category
                        )
                    },
                    RuntimeError(
                        "failed"
                    ),
                ),
                category,
            )

        self.assertEqual(
            classify_probe_failure(
                {},
                TimeoutError(
                    "ComfyUI timed out"
                ),
            ),
            "COMFYUI_TIMEOUT",
        )


if __name__ == "__main__":
    unittest.main()
