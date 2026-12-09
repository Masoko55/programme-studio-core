from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import secrets
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path

import httpx
from PIL import Image

from app.config.settings import settings

from app.services.background_policy import (
    NAMED_COLOURS,
    _colour_family_members,
    requested_palette_names,
)

from app.engines.registry import (
    get_engine,
)

from app.services.comfyui_client import (
    ComfyUIClient,
    ComfyUIError,
    CandidateInvariantError,
    SubmissionRejected,
    SubmissionUncertain,
    _workflow_dimensions,
    write_json,
)
from app.services.atomic import write_bytes

from app.services.execution_plan import (
    build_execution_plan,
)

from app.services.gpu_lease import (
    GPULease,
)

from app.services.job_persistence import (
    load_image_job_state,
    persist_image_job_state,
    update_output,
)

from app.services.prompt_repository import (
    get_direction,
    load_prompts_document,
)
from app.services.candidate_spec import build_candidate_spec
from app.services.prompt_compiler import (CompiledPrompt, compile_candidate_prompt,
                                          compile_layer_prompt, failure_category, retry_stage)
from app.services.sampling_profiles import SamplingProfile, select_sampling_profile, summarize_failures
from app.services.layer_plan import LayerPlan, LayerSpec, build_layer_plan


logger = logging.getLogger(
    "uvicorn.error"
)


class ProgressiveInterruption(ComfyUIError):
    """A valid progressive chain can be revisited after infrastructure recovers."""


# ============================================================
# Candidate record helpers
# ============================================================


def _candidate_record(
    reference_number: str,
    engine_id: str,
    direction_id: str,
) -> dict:
    path = (
        settings.programme_data_path
        / reference_number
        / "backgrounds"
        / engine_id
        / (
            f"image-"
            f"{direction_id.lower()}"
            ".json"
        )
    )

    try:
        return json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )

    except (
        OSError,
        json.JSONDecodeError,
    ):
        return {}


def _pre_attempt_slot_is_clean(reference_number: str, output, record: dict) -> bool:
    """Confirm persisted state contains no candidate or accepted output."""
    path = (settings.programme_data_path / reference_number / "backgrounds"
            / output.engine_id / f"image-{output.direction_id.lower()}.json")
    if path.exists() and not record:
        return False
    return (
        output.status == "pending"
        and not any((output.output_path, output.sha256, output.seed,
                     output.prompt_id, output.workflow_sha256))
        and record.get("status") in (None, "pending")
        and record.get("attempt_count", 0) == 0
        and not any(record.get(key) for key in (
            "rejected_attempts", "failed_attempts", "generated_attempts",
            "candidate_history", "output_path", "sha256", "seed", "prompt_id",
        ))
    )


def _candidate_was_rejected(
    reference_number: str,
    engine_id: str,
    direction_id: str,
) -> bool:
    record = (
        _candidate_record(
            reference_number,
            engine_id,
            direction_id,
        )
    )

    return bool(
        record.get(
            "rejection_reason"
        )
    )


def _rejection_reason(
    reference_number: str,
    engine_id: str,
    direction_id: str,
) -> str:
    record = (
        _candidate_record(
            reference_number,
            engine_id,
            direction_id,
        )
    )

    return str(
        record.get(
            "rejection_reason"
        )
        or record.get(
            "error"
        )
        or ""
    )


# ============================================================
# General helpers
# ============================================================


def _normalise_colour(
    value: str | None,
) -> str:
    return (
        str(
            value
            or ""
        )
        .strip()
        .lower()
    )


# ============================================================
# Failure classification
# ============================================================


def _structured_failure_category(reason: str) -> str | None:
    """Use the validator's category when its reason includes one."""
    category, separator, _ = reason.partition(":")
    if separator and re.fullmatch(r"[A-Z][A-Z0-9_]+", category):
        return category
    return None


def _is_palette_failure(
    reason: str,
) -> bool:
    """
    Detect ONLY actual palette failures.

    Important:
    Do not match the generic words "colour" or "color".

    A visual-quality message such as:

        "smooth gradient or colour wash"

    is a quality failure, not a palette failure.
    """

    category = _structured_failure_category(reason)
    if category is not None:
        return category in {"PALETTE_OFF", "PALETTE_ROLE_DRIFT", "PRIMARY_MISSING", "SECONDARY_MISSING"}
    reason_lower = (
        reason.lower()
    )

    terms = (
        "palette_role_drift",
        "primary_missing",
        "secondary_missing",
        "requested primary colour is not meaningfully present",
        "required secondary colour is absent or too small",
        "off-palette",
        "off palette",
        "palette ratio",
        "palette drift",
        "left the requested black-and-white palette",
        "black-and-white palette",
        "monochrome ratio",
        "colours that were not requested",
        "colors that were not requested",
        "unrequested colour",
        "unrequested color",
        "unrequested neutral",
        "requested primary colour family",
        "requested primary color family",
        "requested secondary colour family",
        "requested secondary color family",
        "primary family ratio",
        "secondary family ratio",
    )

    return any(
        term
        in reason_lower
        for term
        in terms
    )


def _is_human_failure(
    reason: str,
) -> bool:
    category = _structured_failure_category(reason)
    if category is not None:
        return category in {"CHARACTER", "HUMAN"}
    reason_lower = (
        reason.lower()
    )

    terms = (
        "human",
        "person",
        "people",
        "face",
        "figure",
        "portrait",
        "body",
        "silhouette",
    )

    return any(
        term
        in reason_lower
        for term
        in terms
    )


def _is_text_failure(
    reason: str,
) -> bool:
    category = _structured_failure_category(reason)
    if category is not None:
        return category in {"TEXT", "TEXT_OR_LOGO"}
    reason_lower = (
        reason.lower()
    )

    terms = (
        "ocr",
        "readable text",
        "contains text",
        "letter",
        "word",
        "number",
        "logo",
    )

    return any(
        term
        in reason_lower
        for term
        in terms
    )


def _is_quality_failure(
    reason: str,
) -> bool:
    reason_lower = (
        reason.lower()
    )

    terms = (
        "visual quality",
        "scanline",
        "scan line",
        "raster",
        "banding",
        "moire",
        "glitch",
        "corrupt",
        "degenerate",
        "blank",
        "flat colour",
        "flat color",
        "flat or blank",
        "insufficient visual structure",
        "smooth gradient",
        "colour wash",
        "color wash",
        "high-frequency texture",
        "texture or noise",
        "coherent designed structure",
        "outer background area",
        "decorative structure",
        "central title/programme region",
        "central title/program region",
        "too visually dense",
        "excessive visual contrast",
        "fine repetitive",
    )

    return any(
        term
        in reason_lower
        for term
        in terms
    )


def _is_runtime_failure(
    reason: str,
) -> bool:
    reason_lower = (
        reason.lower()
    )

    terms = (
        "comfyui execution failed",
        "execution_error",
        "execution interrupted",
        "execution_interrupted",
        "generation timed out",
        "cuda",
        "out of memory",
        "allocation",
        "expected exactly one persisted",
        "comfyui rejected the workflow",
    )

    return any(
        term
        in reason_lower
        for term
        in terms
    )


# ============================================================
# Retry strength
# ============================================================


def _retry_strength_instruction(
    effective_retry: int,
) -> str:
    if (
        effective_retry
        >= 7
    ):
        return (
            "VERY STRICT RETRY. "
            "Several previous generations failed deterministic QA. "
            "Use the simplest coherent professional event background "
            "that satisfies every requirement literally. "
            "Prefer large intentional shapes, controlled composition "
            "and minimal unnecessary detail."
        )

    if (
        effective_retry
        >= 4
    ):
        return (
            "STRICT RETRY. "
            "Strengthen compliance beyond the previous attempt. "
            "Reduce unnecessary complexity and make every required "
            "constraint visually obvious."
        )

    if (
        effective_retry
        >= 2
    ):
        return (
            "ENHANCED RETRY. "
            "The previous candidate failed QA. "
            "Apply the required correction substantially more strongly."
        )

    return (
        "RETRY CORRECTION. "
        "The previous candidate failed deterministic QA. "
        "Correct the identified violation explicitly."
    )


# ============================================================
# Palette helpers
# ============================================================


def _allowed_palette_names(
    primary_colour: str | None,
    secondary_colour: str | None,
) -> set[str]:
    allowed = set()

    for name in (
        requested_palette_names(
            primary_colour,
            secondary_colour,
        )
    ):
        allowed.update(
            _colour_family_members(
                name
            )
        )

    return (
        allowed
    )


def _forbidden_palette_names(
    primary_colour: str | None,
    secondary_colour: str | None,
) -> list[str]:
    allowed = (
        _allowed_palette_names(
            primary_colour,
            secondary_colour,
        )
    )

    return sorted(
        name
        for name
        in NAMED_COLOURS
        if (
            name
            not in allowed
        )
    )


def _palette_negative_prompt(
    primary_colour: str | None,
    secondary_colour: str | None,
) -> str:
    forbidden = (
        _forbidden_palette_names(
            primary_colour,
            secondary_colour,
        )
    )

    if not forbidden:
        return (
            "colour drift, third colour family, "
            "multicolour palette, rainbow palette"
        )

    return (
        "unrequested colour family, colour drift, "
        "third colour family, multicolour palette, "
        "rainbow palette, "
        + ", ".join(
            forbidden
        )
    )


# ============================================================
# Initial engine prompts
# ============================================================


def _bounded_engine_prompt(
    prompt: str,
    limit: int,
) -> str:
    """Keep diffusion recovery prompts decisive instead of cumulative."""
    compact = " ".join(str(prompt or "").split())
    if len(compact) <= limit:
        return compact

    clauses = [
        clause.strip()
        for clause in re.split(r"(?<=[.!?])\s+|,\s*", compact)
        if clause.strip()
    ]
    selected = []
    seen = set()
    size = 0
    for clause in clauses:
        key = clause.casefold()
        if key in seen:
            continue
        separator = 2 if selected else 0
        if selected and size + separator + len(clause) > limit:
            continue
        if not selected and len(clause) > limit:
            selected.append(clause[:limit].rsplit(" ", 1)[0])
            break
        selected.append(clause)
        seen.add(key)
        size += separator + len(clause)

    # A separator is added after the size calculation above. Trim once more
    # here so the contract remains true even when the input contains unusual
    # punctuation or an overlong first clause.
    bounded = ", ".join(selected)
    if len(bounded) <= limit:
        return bounded

    return bounded[:limit].rsplit(" ", 1)[0].rstrip(",. ")


def _compact_engine_subject(
    prompt: str,
) -> str:
    """Keep the creative subject without overloading SDXL or SD3.5."""
    compact = " ".join(
        str(prompt or "").split()
    )

    if len(compact) <= 420:
        return compact

    return compact[:420].rsplit(" ", 1)[0]


def _native_visual_subject(
    prompt: str,
) -> str:
    """Extract the visual idea before translating it for a native model.

    Creative Direction appends layout and safety contracts to its general
    prompt. FLUX can follow that prose directly, while SDXL and SD3.5 produce
    more coherent images when their subject channel contains only the
    recognisable visual idea.
    """
    implementation_clauses = (
        "a4 portrait",
        "colour palette",
        "color palette",
        "primary colour",
        "primary color",
        "secondary colour",
        "secondary color",
        "central field",
        "outer edges",
        "lower corners",
        "layout contract",
        "theme references",
        "abstract geometry",
        "decoration at",
    )
    clauses = [
        " ".join(clause.split())
        for clause in re.split(r"[,;.!?]+", str(prompt or ""))
        if clause.strip()
    ]
    visual = [
        clause
        for clause in clauses
        if not any(
            marker in clause.casefold()
            for marker in implementation_clauses
        )
    ]
    subject = ", ".join(visual[:3])
    return _bounded_engine_prompt(
        subject or _compact_engine_subject(prompt),
        300,
    )


def _neutral_palette_structure_instruction(
    primary_colour: str | None,
    secondary_colour: str | None,
) -> str:
    """Prevent neutral palettes from degenerating into a blank colour wash."""
    colours = {
        _normalise_colour(primary_colour),
        _normalise_colour(secondary_colour),
    }
    if not (colours & {"black", "white"}):
        return ""

    if colours == {"black", "white"}:
        return (
            "Use crisp black architectural or geometric edge structures on "
            "clean white surfaces. Create hard visible boundaries at both side "
            "edges and lower corners. Do not create a plain grey or white wash. "
        )

    return (
        "Render white as clean bright paper-like shapes with clear boundaries, "
        "not cream, champagne, beige or a blank wash. Use the non-white requested "
        "colour for large edge-anchored structural forms and lower-corner detail. "
    )


def _initial_engine_prompts(
    engine_id: str,
    base_positive_prompt: str,
    base_negative_prompt: str,
    primary_colour: str | None,
    secondary_colour: str | None,
) -> tuple[
    str,
    str,
]:
    """Compile the shared creative brief into engine-specific conditioning."""
    if engine_id == settings.engine_1_id:
        return (
            base_positive_prompt,
            base_negative_prompt,
        )

    primary = _normalise_colour(primary_colour)
    secondary = _normalise_colour(secondary_colour)
    subject = _native_visual_subject(base_positive_prompt)
    palette = (
        f"Restricted {primary} and {secondary} palette. "
        f"{primary} dominant, with substantial {secondary} supporting forms. "
        if primary and secondary
        else "Restricted requested palette only. "
    )

    structure = (
        "Portrait decorative background with a deliberate perimeter "
        "composition: several large connected motifs at the side edges and "
        "lower corners, plus generous calm open space through the interior. "
        "Clean matte graphic illustration, stable silhouettes and clear "
        "shape boundaries."
    )

    if engine_id == settings.engine_3_id:
        # SD3.5 is sensitive to stacked prohibitions. Its encoders receive a
        # compact affirmative description ordered from subject to palette to
        # composition, so every conditioning channel sees the same intent.
        positive = (
            f"{subject}. {palette}{structure} "
            "Broad discrete forms; no fine texture."
        )
        negative = ""
    else:
        # SDXL benefits from a compact scene description and a conventional
        # negative tag list. Do not give it FLUX's long product-rule prose.
        positive = (
            f"{subject}. "
            f"{palette}"
            + _neutral_palette_structure_instruction(
                primary_colour,
                secondary_colour,
            )
            + structure
            + " Polished editorial graphic design with broad intentional forms."
        )
        negative = (
            _palette_negative_prompt(primary_colour, secondary_colour)
            + ", people, faces, characters, text, typography, logos, "
            "watermarks, metallic, chrome, photographic lighting, glow, "
            "bloom, scanlines, raster lines, moire, glitch, grain, "
            "noise field, full-page gradient, dense central detail, fine hatching"
        )

    return positive, negative


# ============================================================
# Palette-specific recovery
# ============================================================


def _standard_palette_instruction(
    primary_colour: str | None,
    secondary_colour: str | None,
    retry_number: int,
) -> str:
    primary = (
        _normalise_colour(
            primary_colour
        )
    )

    secondary = (
        _normalise_colour(
            secondary_colour
        )
    )

    if (
        primary
        and secondary
    ):
        if (
            retry_number
            >= 7
        ):
            return (
                "EXTREME PALETTE ENFORCEMENT. "
                f"Use only {primary} and {secondary}. "
                f"Make {primary} occupy most major surfaces. "
                f"Make {secondary} occupy clearly visible supporting "
                "regions in several areas. "
                "Every neutral or chromatic colour family that was not "
                "requested is forbidden. "
                "All shadows and highlights must remain tonal variations "
                "inside the requested colour families."
            )

        if (
            retry_number
            >= 4
        ):
            return (
                "STRICT PALETTE RECOVERY. "
                f"Use {primary} as the dominant visible colour across "
                "most large surfaces. "
                f"Use {secondary} as a substantial supporting colour. "
                "Do not introduce any third colour family. "
                "Do not use unrequested neutral highlights or shadows."
            )

        return (
            "STRICT COLOUR CORRECTION. "
            f"The primary colour is {primary}. "
            f"The secondary colour is {secondary}. "
            f"Make {primary} visibly dominant and {secondary} "
            "clearly visible in repeated supporting regions. "
            "Every additional colour family is forbidden."
        )

    if primary:
        return (
            "STRICT COLOUR CORRECTION. "
            f"Use {primary} as the only requested visible "
            "colour family."
        )

    return (
        "STRICT COLOUR CORRECTION. "
        "Obey the requested palette exactly."
    )


def _sd35_palette_instruction(
    primary_colour: str | None,
    secondary_colour: str | None,
    retry_number: int,
) -> str:
    primary = (
        _normalise_colour(
            primary_colour
        )
    )

    secondary = (
        _normalise_colour(
            secondary_colour
        )
    )

    if (
        primary
        and secondary
    ):
        if (
            retry_number
            >= 6
        ):
            return (
                "SD3.5 EMERGENCY PALETTE RECOVERY. "
                "Create a simple coherent event background with large "
                "clean colour regions. "
                f"Approximately 65 percent should read as {primary}. "
                f"Approximately 25 to 35 percent should read as {secondary}. "
                f"Use only {primary} and {secondary}. "
                "No third colour family. "
                "No unrequested neutral fills."
            )

        if (
            retry_number
            >= 3
        ):
            return (
                "SD3.5 STRICT TWO-COLOUR RECOVERY. "
                f"Make {primary} cover most major surfaces. "
                f"Make {secondary} clearly visible across multiple "
                "substantial supporting regions. "
                f"Use only {primary} and {secondary}."
            )

        return (
            "SD3.5 PALETTE CORRECTION. "
            f"Use a strong {primary} dominant base and clearly visible "
            f"{secondary} supporting regions."
        )

    if primary:
        return (
            "SD3.5 PALETTE CORRECTION. "
            f"Use the {primary} colour family."
        )

    return (
        "SD3.5 PALETTE CORRECTION. "
        "Use only the explicitly requested palette."
    )


# ============================================================
# Human / text recovery
# ============================================================


def _human_instruction(
    retry_number: int,
) -> tuple[
    str,
    str,
]:
    if (
        retry_number
        >= 4
    ):
        positive = (
            "STRICT HUMAN-FREE RECOVERY. "
            "Use only abstract geometry, environmental forms, patterns, "
            "architecture and ornamental shapes. "
            "Do not arrange shapes into heads, faces, torsos, limbs, "
            "bodies, silhouettes or character-like structures."
        )

    else:
        positive = (
            "STRICT HUMAN-FREE CORRECTION. "
            "Background only with abstract or environmental structure."
        )

    negative = (
        "person, people, human, human figure, man, woman, child, "
        "face, portrait, silhouette, body, head, arms, hands, legs, "
        "clothing, mannequin, character, hero, superhero, humanoid"
    )

    return (
        positive,
        negative,
    )


def _text_instruction() -> tuple[
    str,
    str,
]:
    return (
        (
            "STRICT TEXT-FREE CORRECTION. "
            "Use visual artwork only with no readable symbols."
        ),
        (
            "text, typography, words, letters, numbers, writing, "
            "logo, watermark, signage, labels, pseudo-text"
        ),
    )


# ============================================================
# Quality recovery
# ============================================================


def _quality_instruction(
    effective_retry: int,
) -> tuple[
    str,
    str,
]:
    if (
        effective_retry
        >= 7
    ):
        positive = (
            "MAXIMUM VISUAL-QUALITY RECOVERY. "
            "Use large coherent designed shapes around the outside "
            "of the page. "
            "Preserve a simple calm centre. "
            "Avoid micro-detail, fine repetitive line work, gradients "
            "and texture fields."
        )

    elif (
        effective_retry
        >= 4
    ):
        positive = (
            "STRICT VISUAL-QUALITY RECOVERY. "
            "Create meaningful decorative structure around the outer "
            "edges and lower portion of the page. "
            "Keep the central overlay region visually simple."
        )

    else:
        positive = (
            "VISUAL-QUALITY CORRECTION. "
            "Render a coherent designed event background with useful "
            "outer structure and a calm central region."
        )

    negative = (
        "scanlines, scan lines, horizontal scanlines, vertical scanlines, "
        "raster banding, repetitive horizontal lines, repetitive vertical "
        "lines, full-frame stripes, fine stripe field, digital interference, "
        "moire, glitch, corrupted texture, broken render, blank image, "
        "empty flat field, smooth full-page gradient, plain colour wash, "
        "featureless gradient, texture-only image, grain-only image, "
        "pixel noise, random noise field, unstructured noise, "
        "dense central architecture, dense central pattern, "
        "full-page decoration"
    )

    return (
        positive,
        negative,
    )


def _structural_quality_recovery_prompt(
    *,
    base_positive_prompt: str,
    reason: str,
    primary_colour: str | None,
    secondary_colour: str | None,
    engine_id: str,
    effective_retry: int,
) -> tuple[
    str,
    str,
]:
    """
    Replace the failed creative prompt with a deterministic
    composition-oriented recovery prompt.

    Routing priority is deliberate:

    1. raster / scanline / noise
    2. gradient / colour wash
    3. dense centre
    4. weak outer structure
    5. generic structural failure

    More specific failure modes must be checked before generic
    phrases such as "insufficient designed structure".
    """

    reason_lower = (
        reason.lower()
    )

    primary = (
        _normalise_colour(
            primary_colour
        )
        or "the requested primary colour"
    )

    secondary = (
        _normalise_colour(
            secondary_colour
        )
        or "the requested secondary colour"
    )

    engine_label = (
        "SDXL"
        if (
            engine_id
            == settings.engine_2_id
        )
        else "SD3.5"
    )

    palette_contract = (
        f"Use only the requested {primary} and {secondary} "
        "colour families. "
        f"Use {primary} as the dominant field and {secondary} "
        "as clearly visible supporting structural regions. "
    )

    common = (
        f"{_native_visual_subject(base_positive_prompt)}. "
        f"{engine_label} STRUCTURAL QUALITY RECOVERY. "
        "Create an A4 portrait decorative event background only. "
        f"{palette_contract}"
        "Use broad matte graphic forms. "
        "Keep all people, faces, characters, text, lettering, "
        "numbers and logos completely absent. "
        "Do not create metallic reflections, glow, bloom or "
        "photographic lighting. "
    )

    # ========================================================
    # 1. Raster / scanline / noise
    # ========================================================

    if (
        "scanline"
        in reason_lower
        or "scan line"
        in reason_lower
        or "raster"
        in reason_lower
        or "fine repetitive"
        in reason_lower
        or "high-frequency texture"
        in reason_lower
        or "texture or noise"
        in reason_lower
        or "moire"
        in reason_lower
        or "glitch"
        in reason_lower
        or "corrupted texture"
        in reason_lower
    ):
        positive = (
            common
            + (
                "RASTER AND NOISE RECOVERY. "
                "Use only large clean connected forms. "
                "Use broad polygonal architecture and large graphic "
                "decorative regions. "
                "Do not use repeated parallel lines. "
                "Do not use fine hatching. "
                "Do not use grain, pixel texture, noise, scanlines, "
                "raster effects, print-screen texture or moire. "
                "All major visual details must remain visible after "
                "slight blur. "
                "Keep the central region calm."
            )
        )

    # ========================================================
    # 2. Gradient / colour wash
    # ========================================================

    elif (
        "smooth gradient"
        in reason_lower
        or "colour wash"
        in reason_lower
        or "color wash"
        in reason_lower
        or "featureless gradient"
        in reason_lower
    ):
        positive = (
            common
            + (
                "GRADIENT FAILURE RECOVERY. "
                "Do not create a smooth blended full-page background. "
                "Build the image from large discrete matte shapes. "
                "Use clearly bounded architectural silhouettes, "
                "polygonal blocks, angular comic-inspired geometry and "
                "large edge-anchored forms. "
                "Create obvious visual structure along the left edge, "
                "right edge and lower corners. "
                "Use flat or gently tonal surfaces rather than continuous "
                "full-page colour blending. "
                "The centre should remain a simple stable field, not a "
                "featureless gradient. "
                "Use visible large-scale forms around the perimeter."
            )
        )

    # ========================================================
    # 3. Dense central overlay region
    # ========================================================

    elif (
        "central title/programme region"
        in reason_lower
        or "central title/program region"
        in reason_lower
        or "too visually dense"
        in reason_lower
        or "excessive visual contrast"
        in reason_lower
    ):
        positive = (
            common
            + (
                "CENTRAL SAFE-ZONE RECOVERY. "
                "Reserve the middle approximately 60 percent of the page "
                "width as a calm low-detail field. "
                "From roughly 20 percent to 80 percent of the page width, "
                "use mostly simple uninterrupted primary-colour surfaces. "
                "Do not place buildings, web geometry, speed lines, "
                "ornament, dense patterns or architectural detail "
                "through the central safe zone. "
                "Concentrate the designed structure inside narrow left "
                "and right edge zones and the lower 18 to 22 percent "
                "of the page. "
                "Create several large edge-anchored architectural or "
                "geometric forms rather than fine texture. "
                "The centre must immediately read as calm and available "
                "for later title and programme overlays."
            )
        )

    # ========================================================
    # 4. Weak outer structure
    # ========================================================

    elif (
        "outer background area"
        in reason_lower
        or "too little useful decorative structure"
        in reason_lower
        or "outer structural edge density"
        in reason_lower
    ):
        positive = (
            common
            + (
                "OUTER STRUCTURE RECOVERY. "
                "Add large clearly visible decorative forms to both "
                "side edges and both lower corners. "
                "Use several substantial architectural silhouettes, "
                "polygonal structures, comic-inspired geometry or "
                "large ornamental forms. "
                "The side-edge structures must extend vertically through "
                "a meaningful part of the page. "
                "The lower region must contain visible grounded structure. "
                "Do not solve this using a gradient or subtle texture. "
                "Use discrete shapes with clear boundaries. "
                "Keep the central region comparatively simple."
            )
        )

    # ========================================================
    # 5. Generic structural failure
    # ========================================================

    elif (
        "insufficient designed structure"
        in reason_lower
        or "insufficient visual structure"
        in reason_lower
        or "coherent designed structure"
        in reason_lower
    ):
        positive = (
            common
            + (
                "GENERAL STRUCTURAL RECOVERY. "
                "Create clearly visible designed structure using "
                "large geometric, architectural or ornamental forms. "
                "Place substantial decorative structure around both "
                "side edges and the lower region. "
                "Keep the central region simple and usable for overlays. "
                "Do not use only gradients, noise, raster textures or "
                "fine repetitive patterns."
            )
        )

    else:
        positive = (
            common
            + (
                "GENERAL STRUCTURAL RECOVERY. "
                "Create clearly designed outer decorative structure "
                "using large geometric or architectural forms. "
                "Keep the central region simple and usable for overlays. "
                "Avoid gradients, noise, raster textures and dense "
                "full-page patterns."
            )
        )

    if (
        effective_retry
        >= 6
    ):
        positive += (
            " Use fewer elements than previous attempts. "
            "Prefer approximately four to eight large intentional "
            "decorative structures instead of many small details."
        )

    negative = (
        ", ".join(
            value
            for value
            in (
                _palette_negative_prompt(
                    primary_colour,
                    secondary_colour,
                ),
                (
                    "person, people, human, face, body, silhouette, "
                    "character, superhero, text, typography, letters, "
                    "numbers, logo, watermark, signage, "
                    "smooth full-page gradient, plain colour wash, "
                    "featureless gradient, grain, grain-only image, "
                    "noise-only image, scanlines, raster lines, "
                    "horizontal line field, vertical line field, "
                    "moire, glitch, corrupted texture, "
                    "dense central architecture, dense central pattern, "
                    "full-page web pattern, full-page speed lines, "
                    "metallic, chrome, steel, reflective surface, "
                    "glow, bloom, photographic lighting"
                ),
            )
            if value
        )
    )

    return (
        positive,
        negative,
    )


# ============================================================
# Literal palette recovery
# ============================================================


def _minimal_two_colour_recovery_prompt(
    *,
    base_positive_prompt: str,
    primary_colour: str | None,
    secondary_colour: str | None,
    engine_id: str,
) -> tuple[
    str,
    str,
]:
    primary = (
        _normalise_colour(
            primary_colour
        )
        or "the requested primary colour"
    )

    secondary = (
        _normalise_colour(
            secondary_colour
        )
        or "the requested secondary colour"
    )

    engine_label = (
        "SDXL"
        if (
            engine_id
            == settings.engine_2_id
        )
        else "SD3.5"
    )

    positive = (
        f"{_native_visual_subject(base_positive_prompt)}. "
        f"{engine_label} STRICT LITERAL PALETTE RECOVERY. "
        "Create a clean A4 portrait abstract decorative event "
        "background with a calm central region and meaningful "
        "visual detail around the outer edges and lower corners. "
        f"Use {primary} across approximately 65 to 75 percent "
        "of the visible image. "
        f"Use {secondary} across approximately 20 to 30 percent "
        "of the visible image. "
        f"Create multiple large solid {secondary} areas. "
        f"Do not reduce {secondary} to tiny accents, thin lines, "
        "reflections or hidden shadows. "
        f"The central quiet region must stay inside the {primary} "
        "colour family. "
        "Use broad matte surfaces, simple graphic geometry and "
        "coherent architectural or environmental shapes. "
        "The outer edges and lower area must visibly contain "
        "designed structural forms. "
        "Do not generate only a smooth gradient. "
        "Do not generate only grain, texture or scanlines. "
        "Shadows must be darker tonal members of the requested families. "
        "Highlights must be lighter tonal members of the requested families. "
        "No third colour family. "
        "No unrequested neutral colour. "
        "No metallic surfaces. "
        "No chrome. "
        "No coloured illumination. "
        "No glow. "
        "No bloom. "
        "No iridescence. "
        "No photographic lighting. "
        "No people, faces, characters, humanoids, text, letters, "
        "numbers, logos or readable symbols."
    )

    negative = (
        ", ".join(
            value
            for value
            in (
                _palette_negative_prompt(
                    primary_colour,
                    secondary_colour,
                ),
                (
                    "metallic, chrome, steel, coloured lighting, "
                    "colourless reflection, reflective material, "
                    "glow, bloom, iridescent, holographic, "
                    "pearlescent, person, people, face, portrait, "
                    "human, character, superhero, text, typography, "
                    "letters, numbers, logo, watermark, signage, "
                    "scanlines, raster lines, raster field, moire, glitch, "
                    "corrupted texture, smooth full-page gradient, "
                    "plain colour wash, featureless gradient, "
                    "texture-only image, grain-only image, noise-only image"
                ),
            )
            if value
        )
    )

    return (
        positive,
        negative,
    )


# ============================================================
# Prompt strengthening
# ============================================================


def _append_missing_colour_recovery(positive_additions: list[str], reason: str, primary_colour: str | None, secondary_colour: str | None, effective_retry: int, engine_id: str) -> None:
    # ========================================================
    # Specific missing secondary colour
    # ========================================================

    reason_lower = (
        reason.lower()
    )

    if (
        "secondary"
        in reason_lower
        and secondary_colour
    ):
        secondary = (
            _normalise_colour(
                secondary_colour
            )
        )

        positive_additions.append(
            (
                "MANDATORY SECONDARY COLOUR REQUIREMENT. "
                f"Render {secondary} as actual visible surface colour "
                "in several substantial separate regions. "
                f"Do not hide {secondary} inside shadows, reflections, "
                "thin outlines or tiny accents. "
                f"Several large visible areas must immediately read "
                f"as {secondary}."
            )
        )

        if (
            effective_retry
            >= 6
            and engine_id
            in {
                settings.engine_2_id,
                settings.engine_3_id,
            }
        ):
            positive_additions.append(
                (
                    "SECONDARY COLOUR AREA RECOVERY. "
                    f"Dedicate roughly 25 to 35 percent of the image "
                    f"to large solid {secondary} surfaces. "
                    "Use separate blocks or structural regions rather "
                    "than thin lines."
                )
            )

    # ========================================================
    # Specific missing primary colour
    # ========================================================

    if (
        "primary"
        in reason_lower
        and primary_colour
    ):
        primary = (
            _normalise_colour(
                primary_colour
            )
        )

        positive_additions.append(
            (
                "MANDATORY PRIMARY COLOUR REQUIREMENT. "
                f"Render {primary} across large visible surfaces."
            )
        )



def _append_subject_recovery(positive_additions: list[str], negative_additions: list[str], human_failure: bool, text_failure: bool, quality_failure: bool, effective_retry: int) -> None:
    # ========================================================
    # Human correction
    # ========================================================

    if (
        human_failure
    ):
        (
            positive_human,
            negative_human,
        ) = (
            _human_instruction(
                effective_retry
            )
        )

        positive_additions.append(
            positive_human
        )

        negative_additions.append(
            negative_human
        )

    # ========================================================
    # Text correction
    # ========================================================

    if (
        text_failure
    ):
        (
            positive_text,
            negative_text,
        ) = (
            _text_instruction()
        )

        positive_additions.append(
            positive_text
        )

        negative_additions.append(
            negative_text
        )

    # ========================================================
    # Quality correction
    #
    # The replacement prompt above handles the main recovery.
    # This addition further reinforces the correction.
    # ========================================================

    if (
        quality_failure
    ):
        (
            positive_quality,
            negative_quality,
        ) = (
            _quality_instruction(
                effective_retry
            )
        )

        positive_additions.append(
            positive_quality
        )

        negative_additions.append(
            negative_quality
        )



def _append_palette_instruction(positive_additions: list[str], negative_additions: list[str], palette_failure: bool, engine_id: str, primary_colour: str | None, secondary_colour: str | None, effective_retry: int) -> None:
    # ========================================================
    # Palette correction
    # ========================================================

    if (
        palette_failure
    ):
        if (
            engine_id
            == settings.engine_3_id
        ):
            positive_additions.append(
                _sd35_palette_instruction(
                    primary_colour,
                    secondary_colour,
                    effective_retry,
                )
            )

        else:
            positive_additions.append(
                _standard_palette_instruction(
                    primary_colour,
                    secondary_colour,
                    effective_retry,
                )
            )

        negative_additions.append(
            _palette_negative_prompt(
                primary_colour,
                secondary_colour,
            )
        )



def _append_sdxl_palette_recovery(positive_additions: list[str], engine_id: str, palette_failure: bool, structural_recovery: bool, literal_palette_recovery: bool, effective_retry: int) -> None:
    # ========================================================
    # SDXL-specific palette correction
    # ========================================================

    if (
        engine_id
        == settings.engine_2_id
        and palette_failure
        and not structural_recovery
    ):
        if (
            effective_retry
            >= 3
            and not literal_palette_recovery
        ):
            positive_additions.append(
                (
                    "SDXL STRICT FLAT-COLOUR RECOVERY. "
                    "Remove realistic materials, reflective surfaces, "
                    "metallic appearance, cinematic illumination, "
                    "photographic shading and colourless highlights. "
                    "Use large matte colour regions with clean graphic "
                    "geometry."
                )
            )

        else:
            positive_additions.append(
                (
                    "SDXL PALETTE RECOVERY. "
                    "Strengthen the requested colours and remove "
                    "neutral highlights, neutral shading and metallic tones."
                )
            )



def _strengthen_prompts(
    base_positive_prompt: str,
    base_negative_prompt: str,
    reason: str,
    primary_colour: str | None,
    secondary_colour: str | None,
    retry_number: int,
    engine_id: str,
) -> tuple[
    str,
    str,
]:
    """Legacy offline comparison helper; production uses compile_candidate_prompt()."""
    (
        positive_prompt,
        negative_prompt,
    ) = (
        _initial_engine_prompts(
            engine_id,
            base_positive_prompt,
            base_negative_prompt,
            primary_colour,
            secondary_colour,
        )
    )

    positive_additions = []

    negative_additions = []

    palette_failure = (
        _is_palette_failure(
            reason
        )
    )

    human_failure = (
        _is_human_failure(
            reason
        )
    )

    text_failure = (
        _is_text_failure(
            reason
        )
    )

    quality_failure = (
        _is_quality_failure(
            reason
        )
    )

    runtime_failure = (
        _is_runtime_failure(
            reason
        )
    )

    effective_retry = (
        retry_number
    )

    positive_additions.append(
        _retry_strength_instruction(
            effective_retry
        )
    )

    # ========================================================
    # Structural quality recovery has priority.
    #
    # If the validator says the image is structurally bad,
    # replace the creative prompt with a deterministic structural
    # recovery prompt.
    #
    # Do NOT incorrectly convert a quality failure into palette
    # recovery merely because its error text mentions "colour".
    # ========================================================

    structural_recovery = bool(
        quality_failure
    )

    if (
        structural_recovery
    ):
        (
            positive_prompt,
            structural_negative,
        ) = (
            _structural_quality_recovery_prompt(
                base_positive_prompt=base_positive_prompt,
                reason=(
                    reason
                ),
                primary_colour=(
                    primary_colour
                ),
                secondary_colour=(
                    secondary_colour
                ),
                engine_id=(
                    engine_id
                ),
                effective_retry=(
                    effective_retry
                ),
            )
        )

        recovery_base_negative = (
            negative_prompt
            if engine_id in {settings.engine_2_id, settings.engine_3_id}
            else base_negative_prompt
        )
        negative_prompt = (
            ", ".join(
                value
                for value
                in (
                    recovery_base_negative.strip(
                        ", "
                    ),
                    structural_negative,
                )
                if value
            )
        )

        logger.info(
            "event=structural_quality_recovery "
            "engine=%s "
            "effective_retry=%s "
            "reason=%s",
            engine_id,
            effective_retry,
            reason,
        )

    # ========================================================
    # Literal palette recovery only when this is genuinely a
    # palette failure and NOT primarily a visual-quality failure.
    # ========================================================

    literal_palette_recovery = bool(
        palette_failure
        and not quality_failure
        and effective_retry
        >= 4
        and primary_colour
        and secondary_colour
    )

    if (
        literal_palette_recovery
    ):
        (
            positive_prompt,
            strict_negative_prompt,
        ) = (
            _minimal_two_colour_recovery_prompt(
                base_positive_prompt=(
                    base_positive_prompt
                ),
                primary_colour=(
                    primary_colour
                ),
                secondary_colour=(
                    secondary_colour
                ),
                engine_id=(
                    engine_id
                ),
            )
        )

        recovery_base_negative = (
            negative_prompt
            if engine_id in {settings.engine_2_id, settings.engine_3_id}
            else base_negative_prompt
        )
        negative_prompt = (
            ", ".join(
                value
                for value
                in (
                    recovery_base_negative.strip(
                        ", "
                    ),
                    strict_negative_prompt,
                )
                if value
            )
        )

        logger.info(
            "event=literal_palette_recovery "
            "engine=%s "
            "effective_retry=%s "
            "primary=%s "
            "secondary=%s",
            engine_id,
            effective_retry,
            primary_colour,
            secondary_colour,
        )

    _append_palette_instruction(
        positive_additions, negative_additions, palette_failure, engine_id,
        primary_colour, secondary_colour, effective_retry,
    )

    _append_sdxl_palette_recovery(
        positive_additions, engine_id, palette_failure, structural_recovery,
        literal_palette_recovery, effective_retry,
    )

    _append_subject_recovery(
        positive_additions, negative_additions, human_failure,
        text_failure, quality_failure, effective_retry,
    )

    # ========================================================
    # Runtime correction
    # ========================================================

    if (
        runtime_failure
    ):
        positive_additions.append(
            (
                "RUNTIME RECOVERY ATTEMPT. "
                "Use a simpler coherent composition with fewer "
                "intricate micro-details and larger clean regions."
            )
        )

        if (
            engine_id
            == settings.engine_3_id
        ):
            positive_additions.append(
                (
                    "SD3.5 RUNTIME RECOVERY. "
                    "Prefer broad geometric forms, restrained layering "
                    "and uncomplicated surfaces."
                )
            )

    _append_missing_colour_recovery(
        positive_additions, reason, primary_colour, secondary_colour,
        effective_retry, engine_id,
    )

    # ========================================================
    # Final combined prompt
    # ========================================================

    positive_prompt = (
        positive_prompt.rstrip(
            ". "
        )
        + ". "
        + " ".join(
            positive_additions
        )
    )

    negative_prompt = (
        ", ".join(
            value
            for value
            in (
                negative_prompt.strip(
                    ", "
                ),
                *negative_additions,
            )
            if value
        )
    )

    if engine_id == settings.engine_1_id:
        # Flux also loses the active correction when retry text accumulates.
        positive_prompt = _bounded_engine_prompt(positive_prompt, 1400)
        negative_prompt = _bounded_engine_prompt(negative_prompt, 1000)
    elif engine_id == settings.engine_3_id:
        # SD3.5's three text encoders are particularly sensitive to long,
        # repetitive correction stacks. A concise composition brief gives it
        # materially better structure than another layer of prohibitions.
        positive_prompt = _bounded_engine_prompt(positive_prompt, 900)
        negative_prompt = _bounded_engine_prompt(negative_prompt, 650)
    elif engine_id == settings.engine_2_id:
        # SDXL also needs a bounded current correction rather than history.
        positive_prompt = _bounded_engine_prompt(positive_prompt, 1600)
        negative_prompt = _bounded_engine_prompt(negative_prompt, 1400)

    return (
        positive_prompt,
        negative_prompt,
    )


# ============================================================
# Engine preparation
# ============================================================


async def _prepare_engine(
    client: ComfyUIClient,
    reference_number: str,
    output,
    current_engine: str | None,
) -> str:
    queue = (
        await client.request(
            "GET",
            "/queue",
        )
    ).json()

    entries = (
        queue.get(
            "queue_running",
            [],
        )
        + queue.get(
            "queue_pending",
            [],
        )
    )

    own_path = (
        settings.programme_data_path
        / reference_number
        / "backgrounds"
        / output.engine_id
        / (
            f"image-"
            f"{output.direction_id.lower()}"
            ".json"
        )
    )

    own = (
        json.loads(
            own_path.read_text(
                encoding="utf-8"
            )
        )
        if (
            own_path.exists()
        )
        else {}
    )

    if entries:
        if (
            not own
            or any(
                (
                    len(entry) <= 3
                    or entry[3].get("programme_request_id")
                    != own.get("request_id")
                )
                for entry
                in entries
            )
        ):
            raise ComfyUIError(
                "ComfyUI has another active job; "
                "retry later."
            )

    elif current_engine != output.engine_id:
        await (
            client.release_models()
        )

    return (
        output.engine_id
    )


# ============================================================
# Candidate generation
# ============================================================


def _resume_retry_context(existing: dict) -> tuple[int, str]:
    """Return zero-based retry and the failure it corrects after a restart."""
    status = existing.get("status")
    persisted_attempts = int(existing.get("attempt_count", 0))
    if status in {"rejected", "runtime_failed", "failed"}:
        start_retry = persisted_attempts
        reason = existing.get("rejection_reason") or existing.get("error") or ""
    elif status in {"prepared", "submitted"}:
        start_retry = max(0, persisted_attempts - 1)
        history = existing.get("rejected_attempts", []) + existing.get("failed_attempts", [])
        last = max(history, key=lambda item: item.get("attempt_count", 0)) if history else {}
        reason = last.get("rejection_reason") or last.get("error") or ""
        if start_retry and not reason:
            raise ValueError("In-flight retry has no previous failure context")
    else:
        start_retry, reason = 0, ""
    return start_retry, reason


def _ocr_infrastructure_failure(reason: str) -> bool:
    return reason.strip().upper().startswith((
        "OCR_TIMEOUT", "OCR_UNAVAILABLE", "OCR_PARTIAL_INSUFFICIENT",
    ))


async def _retry_candidate_after_error(state, output, reference_number: str, spec, retry_count: int, error: ComfyUIError) -> tuple[str, bool]:
    reason = (
        _rejection_reason(
            reference_number,
            output.engine_id,
            output.direction_id,
        )
        or str(
            error
        )
    )

    candidate_rejected = _candidate_was_rejected(
        reference_number, output.engine_id, output.direction_id,
    )
    if _ocr_infrastructure_failure(reason) and not candidate_rejected:
        raise error
    retryable = candidate_rejected or _is_runtime_failure(reason)

    if not retryable:
        raise error

    if (
        retry_count
        >= settings.max_candidate_retries
    ):
        update_output(
            state,
            output.engine_id,
            output.direction_id,
            "failed",
            error=(
                reason
            ),
        )

        logger.error(
            "event=candidate_exhausted "
            "reference=%s "
            "engine=%s "
            "direction=%s "
            "attempts=%s "
            "reason=%s",
            reference_number,
            output.engine_id,
            output.direction_id,
            (
                settings.max_candidate_retries
                + 1
            ),
            reason,
        )

        return reason, True

    next_retry = (
        retry_count
        + 1
    )
    logger.info(
        "event=retry_strategy_selected reference=%s engine=%s direction=%s "
        "attempt=%s direction_role=%s spec_sha256=%s "
        "failure_category=%s retry_stage=%s",
        reference_number, output.engine_id, output.direction_id,
        next_retry + 1, spec.direction_role, spec.spec_sha256,
        failure_category(reason), retry_stage(next_retry + 1),
    )

    delay_seconds = min(
        2
        ** retry_count,
        settings
        .max_candidate_retry_delay_seconds,
    )

    palette_failure = (
        _is_palette_failure(
            reason
        )
    )

    human_failure = (
        _is_human_failure(
            reason
        )
    )

    text_failure = (
        _is_text_failure(
            reason
        )
    )

    quality_failure = (
        _is_quality_failure(
            reason
        )
    )

    runtime_failure = (
        _is_runtime_failure(
            reason
        )
    )

    logger.warning(
        "event=candidate_retry "
        "reference=%s "
        "engine=%s "
        "direction=%s "
        "retry=%s/%s "
        "effective_retry=%s "
        "delay_seconds=%s "
        "reason=%s",
        reference_number,
        output.engine_id,
        output.direction_id,
        next_retry,
        settings.max_candidate_retries,
        next_retry,
        delay_seconds,
        reason,
    )

    logger.info(
        "event=prompt_strengthened "
        "reference=%s "
        "engine=%s "
        "direction=%s "
        "effective_retry=%s "
        "palette_failure=%s "
        "human_failure=%s "
        "text_failure=%s "
        "quality_failure=%s "
        "runtime_failure=%s",
        reference_number,
        output.engine_id,
        output.direction_id,
        next_retry,
        palette_failure,
        human_failure,
        text_failure,
        quality_failure,
        runtime_failure,
    )

    if (
        output.engine_id
        == settings.engine_2_id
        and (
            palette_failure
            or quality_failure
        )
    ):
        logger.info(
            "event=sdxl_recovery "
            "reference=%s "
            "direction=%s "
            "effective_retry=%s "
            "palette_failure=%s "
            "quality_failure=%s",
            reference_number,
            output.direction_id,
            next_retry,
            palette_failure,
            quality_failure,
        )

    if (
        output.engine_id
        == settings.engine_3_id
    ):
        logger.info(
            "event=sd35_recovery "
            "reference=%s "
            "direction=%s "
            "effective_retry=%s "
            "runtime_failure=%s "
            "palette_failure=%s "
            "quality_failure=%s",
            reference_number,
            output.direction_id,
            next_retry,
            runtime_failure,
            palette_failure,
            quality_failure,
        )

    await asyncio.sleep(
        delay_seconds
    )

    return reason, False


def _attempt_prompts(
    spec,
    output,
    attempt: int,
    previous_reason: str,
    base_prompts: tuple[str, str],
    current_prompts: tuple[str, str],
    palette: tuple[str | None, str | None],
    failure_history=None,
):
    compiled = compile_candidate_prompt(spec, attempt, previous_reason, concise=True,
                                        failure_history=failure_history)
    return compiled.positive, compiled.negative, compiled


async def _attempt_output_wave(
    *,
    state,
    document: dict,
    output,
    reference_number: str,
    primary_colour: str | None,
    secondary_colour: str | None,
) -> tuple[
    bool,
    int,
]:
    direction = (
        get_direction(
            document,
            output.direction_id,
        )
    )

    spec = build_candidate_spec(document, output.engine_id, output.direction_id)
    existing = _candidate_record(reference_number, output.engine_id, output.direction_id)
    start_retry, previous_reason = _resume_retry_context(existing)
    if start_retry >= settings.max_candidate_retries + 1:
        update_output(state, output.engine_id, output.direction_id, "failed",
                      error="Candidate attempt budget exhausted")
        return False, 0
    logger.info(
        "event=candidate_spec_created reference=%s engine=%s direction=%s "
        "direction_role=%s spec_sha256=%s",
        reference_number, output.engine_id, output.direction_id,
        spec.direction_role, spec.spec_sha256,
    )

    base_positive_prompt = (
        direction[
            "positive_prompt"
        ]
    )

    base_negative_prompt = (
        direction.get(
            "negative_prompt",
            "",
        )
    )

    # All engines compile directly from the same immutable candidate contract.
    positive_prompt, negative_prompt = "", ""

    for retry_count in range(start_retry, min(settings.max_candidate_retries, 8) + 1):
        attempt = retry_count + 1
        # Persisted rejection history is the source of unresolved dimensions,
        # including when a process resumes between attempts.
        history = summarize_failures(_candidate_record(
            reference_number, output.engine_id, output.direction_id,
        ))
        positive_prompt, negative_prompt, compiled = _attempt_prompts(
            spec, output, attempt, previous_reason,
            (base_positive_prompt, base_negative_prompt),
            (positive_prompt, negative_prompt),
            (primary_colour, secondary_colour),
            history,
        )
        category = compiled.failure_category if compiled else failure_category(previous_reason)
        stage = compiled.retry_stage if compiled else retry_stage(attempt)
        # Re-read the slot before every attempt: the previous rejection was
        # persisted by ComfyUIClient, including across process restarts.
        profile = select_sampling_profile(output.engine_id, attempt, history)
        logger.info(
            "event=sampling_profile_selected reference=%s engine=%s direction=%s "
            "attempt=%s stage=%s profile=%s failure_history=%s",
            reference_number, output.engine_id, output.direction_id,
            attempt, stage, profile.name if profile else "engine_default", history.counts,
        )
        logger.info(
            "event=spec_lock_verified reference=%s engine=%s direction=%s "
            "attempt=%s direction_role=%s spec_sha256=%s",
            reference_number, output.engine_id, output.direction_id,
            attempt, spec.direction_role, spec.spec_sha256,
        )
        logger.info(
            "event=candidate_prompt_compiled reference=%s engine=%s direction=%s "
            "attempt=%s direction_role=%s spec_sha256=%s failure_category=%s retry_stage=%s",
            reference_number, output.engine_id, output.direction_id,
            attempt, spec.direction_role, spec.spec_sha256, category, stage,
        )
        try:
            result = (
                await get_engine(
                    output.engine_id
                ).generate(
                    reference_number=(
                        reference_number
                    ),
                    direction_id=(
                        output.direction_id
                    ),
                    positive_prompt=(
                        positive_prompt
                    ),
                    negative_prompt=(
                        negative_prompt
                    ),
                    compiled_prompt=compiled,
                    spec_sha256=spec.spec_sha256,
                    direction_role=spec.direction_role,
                    retry_stage=stage,
                    failure_category=category,
                    sampling_profile=profile,
                )
            )

            output.seed = (
                result[
                    "seed"
                ]
            )

            output.prompt_id = (
                result[
                    "prompt_id"
                ]
            )

            output.workflow_sha256 = (
                result[
                    "workflow_sha256"
                ]
            )

            update_output(
                state,
                output.engine_id,
                output.direction_id,
                "complete",
                result[
                    "output_path"
                ],
                result[
                    "sha256"
                ],
            )

            logger.info(
                "event=candidate_complete "
                "reference=%s "
                "engine=%s "
                "direction=%s "
                "reused=%s",
                reference_number,
                output.engine_id,
                output.direction_id,
                result[
                    "reused"
                ],
            )

            return (
                True,
                0 if result["reused"] else 1,
            )

        except ComfyUIError as error:
            previous_reason, exhausted = await _retry_candidate_after_error(
                state, output, reference_number, spec, retry_count, error,
            )
            if exhausted:
                return False, 0

    return (
        False,
        0,
    )


MAX_PROGRESSIVE_FINAL_ATTEMPTS = 9
MAX_PROGRESSIVE_INTERMEDIATE_EXECUTIONS = 9
MAX_PROGRESSIVE_REPLAY_EXECUTIONS = 9


def _progressive_paths(reference_number: str, engine_id: str, direction_id: str):
    directory = settings.programme_data_path / reference_number / "backgrounds" / engine_id
    stem = f"image-{direction_id.lower()}"
    return directory, directory / f"{stem}.progressive.json"


def _layer_record_path(directory: Path, direction_id: str, layer_id: int,
                       final_layer_id: int = 4) -> Path:
    suffix = f".layer-{layer_id}" if layer_id != final_layer_id else ""
    return directory / f"image-{direction_id.lower()}{suffix}.json"


def _accepted_layer_snapshot(result: dict, spec_sha256: str) -> dict:
    """Retain only the accepted inputs needed to rebuild discarded canvas pixels."""
    return {"spec_sha256": spec_sha256, "sha256": result["sha256"], "seed": result["seed"],
            "attempt_count": result.get("attempt_count"),
            "workflow_sha256": result["workflow_sha256"],
            "compiled_prompt": result["compiled_prompt"],
            "sampling_profile": result["sampling_profile"],
            "retry_stage": result.get("retry_stage") or "initial",
            "failure_category": result.get("failure_category") or "INITIAL",
            "final_validation": result["final_validation"]}


def _accepted_replay_inputs(snapshot: dict, spec, layer: LayerSpec) -> tuple[CompiledPrompt, SamplingProfile | None]:
    if (not isinstance(snapshot, dict) or snapshot.get("spec_sha256") != spec.spec_sha256
            or not re.fullmatch(r"[0-9a-f]{64}", str(snapshot.get("sha256") or ""))
            or type(snapshot.get("seed")) is not int or not 0 <= snapshot["seed"] < 2**63
            or not re.fullmatch(r"[0-9a-f]{64}", str(snapshot.get("workflow_sha256") or ""))
            or not isinstance(snapshot.get("compiled_prompt"), dict)
            or "sampling_profile" not in snapshot
            or snapshot.get("sampling_profile") is not None
            and not isinstance(snapshot.get("sampling_profile"), dict)
            or not isinstance(snapshot.get("final_validation"), dict)
            or snapshot["final_validation"].get("decision") != "accepted"):
        raise CandidateInvariantError(f"Accepted layer {layer.layer_id} cannot be replayed safely")
    saved = snapshot["compiled_prompt"]
    fields = ("positive", "negative", "clip_l", "clip_g", "t5")
    if any(key not in saved for key in fields):
        raise CandidateInvariantError("Accepted layer prompt is incomplete")
    compiled = CompiledPrompt(
        positive=saved["positive"], negative=saved["negative"], clip_l=saved["clip_l"],
        clip_g=saved["clip_g"], t5=saved["t5"],
        failure_category=snapshot["failure_category"], retry_stage=snapshot["retry_stage"],
        spec_sha256=spec.spec_sha256,
        negative_prompt_channel_active=saved.get("negative_prompt_channel_active", True),
        negative_semantics_preserved=saved.get("negative_semantics_preserved", True),
        incompatible_treatments=tuple(saved.get("incompatible_treatments") or ()),
        semantic_contract_sha256=spec.semantic_contract_sha256,
        conditioning_coverage=saved.get("conditioning_coverage") or {},
        engine_capabilities=saved.get("engine_capabilities") or {},
        truncated=bool(saved.get("truncated", False)),
        retry_strength_level=saved.get("retry_strength_level") or "BASE",
    )
    profile = snapshot["sampling_profile"]
    try:
        selected = (SamplingProfile(**{key: profile[key] for key in
                                      ("name", "steps", "cfg", "sampler_name", "scheduler", "shift")})
                    if profile is not None else None)
    except (KeyError, TypeError, ValueError) as error:
        raise CandidateInvariantError("Accepted layer sampling profile is incomplete") from error
    return compiled, selected


def _verified_working_image(path: Path, expected_sha256: str, engine_id: str) -> Path:
    """Verify the live canvas without making its path durable."""
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise CandidateInvariantError("Working canvas SHA-256 mismatch")
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise CandidateInvariantError("Working canvas is not PNG")
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            if image.size != _workflow_dimensions(engine_id):
                raise CandidateInvariantError("Working canvas dimensions changed")
    except OSError as error:
        raise CandidateInvariantError("Working canvas PNG is corrupt") from error
    return path


def _discard_legacy_intermediate_pixels(directory: Path, direction_id: str) -> None:
    """Old durable layer pixels are not a source for a new canvas session."""
    for layer_id in (1, 2, 3):
        for path in directory.glob(f"image-{direction_id.lower()}.layer-{layer_id}*.png"):
            path.unlink(missing_ok=True)
        record_path = _layer_record_path(directory, direction_id, layer_id)
        if record_path.is_file():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if any(record.get(key) for key in (
                    "output_path", "rejected_image_path", "raw_image_path", "source_image_path")):
                record.update(output_path=None, rejected_image_path=None,
                              raw_image_path=None, source_image_path=None)
                write_json(record_path, record)


def _cleanup_completed_layer_json(directory: Path, direction_id: str,
                                  plan: LayerPlan, final_layer_id: int) -> None:
    """Remove only disposable progressive layer records after completion."""
    for item in plan.layers:
        if item.layer_id == final_layer_id:
            continue
        _layer_record_path(directory, direction_id, item.layer_id, final_layer_id).unlink(
            missing_ok=True)


def _retry_completed_progressive_cleanup(*, document: dict, output,
                                         reference_number: str) -> bool:
    """Retry local cleanup for a verified completed candidate without engines."""
    directory, state_path = _progressive_paths(
        reference_number, output.engine_id, output.direction_id)
    if not state_path.is_file():
        return False
    spec = build_candidate_spec(document, output.engine_id, output.direction_id)
    plan = build_layer_plan(spec)
    final_layer_id = plan.layers[-1].layer_id
    plan_record = [{"layer_id": item.layer_id, "name": item.name,
                    "active_dimensions": list(item.active_dimensions), "denoise": item.denoise}
                   for item in plan.layers]
    chain = json.loads(state_path.read_text(encoding="utf-8"))
    if (chain.get("candidate_spec_sha256") != spec.spec_sha256
            or chain.get("engine_id") != output.engine_id
            or chain.get("direction_id") != output.direction_id
            or chain.get("layer_plan") != plan_record):
        raise CandidateInvariantError("Completed progressive cleanup identity mismatch")
    final_path = directory / f"image-{output.direction_id.lower()}.png"
    final_record_path = _layer_record_path(directory, output.direction_id,
                                           final_layer_id, final_layer_id)
    final_record = json.loads(final_record_path.read_text(encoding="utf-8")) \
        if final_record_path.is_file() else {}
    if final_record.get("status") != "complete" or not final_path.is_file():
        return False
    if hashlib.sha256(final_path.read_bytes()).hexdigest() != final_record.get("sha256"):
        raise CandidateInvariantError("Completed progressive image SHA-256 mismatch")
    _cleanup_completed_layer_json(directory, output.direction_id, plan, final_layer_id)
    return True


@contextmanager
def _working_canvas(chain: dict, state_path: Path, final_path: Path):
    """Own live pixels and remove active-canvas claims when they are released."""
    with TemporaryDirectory(prefix="programme-canvas-") as scratch_name:
        try:
            yield Path(scratch_name)
        finally:
            if not final_path.is_file():
                chain["last_accepted_image_path"] = None
                write_json(state_path, chain)


async def _reconcile_previous_session(client: ComfyUIClient, chain: dict,
                                      directory: Path, direction_id: str,
                                      state_path: Path) -> None:
    """Resolve possible submission before allocating a fresh four-layer canvas."""
    if not chain["executions"]:
        return
    last = chain["executions"][-1]
    layer_id = last.get("layer_id")
    layer_ids = {item.get("layer_id") for item in chain.get("layer_plan", [])}
    if type(layer_id) is not int or layer_id not in layer_ids:
        raise CandidateInvariantError("Progressive execution layer is malformed")
    final_layer_id = (chain.get("layer_plan") or [{}])[-1].get("layer_id", 4)
    record_path = _layer_record_path(directory, direction_id, layer_id, final_layer_id)
    record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
    current = record.get("generation_execution_number") == last["number"]
    if last.get("status") == "reserved" and not current:
        chain["executions"].pop()
        chain["generation_execution_count"] -= 1
        write_json(state_path, chain)
        return
    if last.get("status") == "in_flight" and not current:
        raise ProgressiveInterruption("Unresolved diffusion submission requires reconciliation")
    needs_reconciliation = record.get("status") in {"prepared", "submitted"} or (
        record.get("status") == "runtime_failed"
        and record.get("prompt_id")
        and (record.get("remote_status") or {}).get("status_str") != "error"
    )
    if not current or not needs_reconciliation:
        return
    prompt_id = record.get("prompt_id")
    try:
        if not prompt_id:
            request_id = record.get("request_id")
            if not request_id:
                raise CandidateInvariantError("In-flight submission request ID is missing")
            prompt_id = await client.recover_submission(request_id)
            if not prompt_id:
                raise ProgressiveInterruption("Submission outcome remains unknown")
            record["prompt_id"] = prompt_id
            record["status"] = "submitted"
            write_json(record_path, record)
        await client._wait_for_generation(prompt_id, record, record_path)
    except ComfyUIError as error:
        if isinstance(error, (ProgressiveInterruption, CandidateInvariantError)):
            raise
        if (record.get("remote_status") or {}).get("status_str") != "error":
            raise ProgressiveInterruption(str(error)) from error
    record["status"] = "session_ended"
    record["output_path"] = None
    write_json(record_path, record)
    last["status"] = "reconciled"
    last["prompt_id"] = prompt_id
    write_json(state_path, chain)


async def _attempt_progressive_output(*, state, document: dict, output,
                                      reference_number: str) -> tuple[bool, int]:
    """Build the active layer plan in one bounded, disposable canvas session."""
    spec = build_candidate_spec(document, output.engine_id, output.direction_id)
    plan = build_layer_plan(spec)
    layer_ids = [item.layer_id for item in plan.layers]
    if (not layer_ids or len(layer_ids) != len(set(layer_ids))
            or any(type(layer_id) is not int for layer_id in layer_ids)):
        raise CandidateInvariantError("Progressive layer plan is empty or has duplicate IDs")
    final_layer_id = plan.layers[-1].layer_id
    plan_record = [{"layer_id": item.layer_id, "name": item.name,
                    "active_dimensions": list(item.active_dimensions), "denoise": item.denoise}
                   for item in plan.layers]
    directory, state_path = _progressive_paths(reference_number, output.engine_id, output.direction_id)
    directory.mkdir(parents=True, exist_ok=True)
    final_path = directory / f"image-{output.direction_id.lower()}.png"
    final_record_path = _layer_record_path(
        directory, output.direction_id, final_layer_id, final_layer_id)
    if state_path.is_file():
        chain = json.loads(state_path.read_text(encoding="utf-8"))
        if (chain.get("candidate_spec_sha256") != spec.spec_sha256
                or chain.get("engine_id") != output.engine_id
                or chain.get("direction_id") != output.direction_id
                or chain.get("layer_plan") != plan_record):
            raise CandidateInvariantError("Progressive candidate identity changed")
        existing_final = json.loads(final_record_path.read_text(encoding="utf-8")) \
            if final_record_path.is_file() else {}
        if existing_final.get("status") == "complete" and final_path.is_file():
            if (existing_final.get("candidate_spec_sha256") != spec.spec_sha256
                    or existing_final.get("engine_id") not in (None, output.engine_id)
                    or existing_final.get("direction_id") not in (None, output.direction_id)):
                raise CandidateInvariantError("Completed progressive output identity mismatch")
            if hashlib.sha256(final_path.read_bytes()).hexdigest() != existing_final.get("sha256"):
                raise CandidateInvariantError("Final progressive image SHA-256 mismatch")
            update_output(state, output.engine_id, output.direction_id, "complete",
                          str(final_path), existing_final["sha256"])
            try:
                _cleanup_completed_layer_json(directory, output.direction_id, plan, final_layer_id)
            except OSError as error:
                logger.warning("event=progressive_cleanup_failed reference=%s engine=%s direction=%s reason=%s",
                               reference_number, output.engine_id, output.direction_id, str(error)[:200])
            return True, 0
    else:
        chain = {
            "reference_number": reference_number, "engine_id": output.engine_id,
            "direction_id": output.direction_id, "candidate_spec_sha256": spec.spec_sha256,
            "last_accepted_layer_id": None, "last_accepted_image_sha256": None,
            "chain_seed": secrets.randbits(63), "generation_execution_count": 0,
            "progressive_accounting_version": 2,
            "intermediate_execution_count": 0, "final_image_attempt_count": 0,
            "replay_execution_count": 0,
            "executions": [], "accepted_layers": {}, "layer_plan": plan_record,
        }
        write_json(state_path, chain)
    count = chain.get("generation_execution_count")
    intermediate_count = chain.get("intermediate_execution_count", 0)
    final_count = chain.get("final_image_attempt_count", 0)
    replay_count = chain.get("replay_execution_count", 0)
    accepted = chain.get("last_accepted_layer_id")
    accounting_version = chain.get("progressive_accounting_version")
    if accounting_version not in (None, 2):
        raise CandidateInvariantError("Unsupported progressive accounting version")
    current_accounting = accounting_version == 2
    if current_accounting:
        required_counters = ("generation_execution_count", "intermediate_execution_count",
                             "final_image_attempt_count", "replay_execution_count")
        if any(key not in chain for key in required_counters):
            raise CandidateInvariantError("Current progressive accounting is incomplete")
    elif chain.get("accepted_layers") and chain.get("executions"):
        raise CandidateInvariantError(
            "Legacy progressive accounting is ambiguous; manual reconciliation required"
        )
    if (not current_accounting and isinstance(chain.get("executions"), list)
            and type(count) is int and count == len(chain["executions"])
            and type(final_count) is int and type(replay_count) is int
            and count != intermediate_count + final_count + replay_count):
        # Older durable chains did not persist component counters. Their
        # execution entries provide enough evidence to recover the split.
        final_count = sum(
            item.get("layer_id") == final_layer_id
            for item in chain["executions"] if isinstance(item, dict)
        )
        intermediate_count = count - final_count - replay_count
        chain.update(intermediate_execution_count=intermediate_count,
                     final_image_attempt_count=final_count,
                     replay_execution_count=replay_count)
    accepted_is_legacy_empty = not current_accounting and accepted == 0
    plan_layer_ids = {item["layer_id"] for item in plan_record}
    if (current_accounting
            and any(not isinstance(item.get("is_replay"), bool)
                    or not isinstance(item.get("is_final"), bool)
                    for item in chain.get("executions", []) if isinstance(item, dict))):
        raise CandidateInvariantError("Progressive execution classification is incomplete")
    if (type(count) is not int or count < 0
            or type(intermediate_count) is not int or not 0 <= intermediate_count <= MAX_PROGRESSIVE_INTERMEDIATE_EXECUTIONS
            or type(final_count) is not int or not 0 <= final_count <= MAX_PROGRESSIVE_FINAL_ATTEMPTS
            or type(replay_count) is not int or not 0 <= replay_count <= MAX_PROGRESSIVE_REPLAY_EXECUTIONS
            or count != (intermediate_count + final_count + replay_count)
            or (accepted is not None and not accepted_is_legacy_empty
                and (type(accepted) is not int or accepted not in plan_layer_ids))
            or type(chain.get("chain_seed")) is not int
            or not 0 <= chain["chain_seed"] < 2**63
            or not isinstance(chain.get("executions"), list)
            or not isinstance(chain.get("accepted_layers", {}), dict)
            or len(chain["executions"]) != count
            or any(not isinstance(item, dict) or item.get("number") != number
                   for number, item in enumerate(chain["executions"], start=1))):
        raise CandidateInvariantError("Progressive candidate state is malformed")
    if current_accounting:
        final_position = len(plan.layers) - 1
        derived = {"intermediate": 0, "final": 0, "replay": 0}
        for entry in chain["executions"]:
            layer_position = next(
                (index for index, item in enumerate(plan.layers)
                 if item.layer_id == entry["layer_id"]), None)
            if layer_position is None or not isinstance(entry.get("is_replay"), bool):
                raise CandidateInvariantError("Progressive execution ledger is invalid")
            expected_final = layer_position == final_position
            if entry.get("is_final") is not expected_final:
                raise CandidateInvariantError("Progressive final-layer classification is invalid")
            derived["replay" if entry["is_replay"] else "final" if expected_final else "intermediate"] += 1
        if (intermediate_count != derived["intermediate"]
                or final_count != derived["final"]
                or replay_count != derived["replay"]
                or count != len(chain["executions"])
                or count != sum(derived.values())):
            raise CandidateInvariantError("Progressive accounting counters disagree with ledger")
    final_path = directory / f"image-{output.direction_id.lower()}.png"
    final_record_path = _layer_record_path(
        directory, output.direction_id, final_layer_id, final_layer_id)
    final_record = json.loads(final_record_path.read_text(encoding="utf-8")) if final_record_path.is_file() else {}
    if final_record.get("status") == "complete":
        if final_path.is_file():
            if hashlib.sha256(final_path.read_bytes()).hexdigest() != final_record.get("sha256"):
                raise CandidateInvariantError("Final progressive image SHA-256 mismatch")
            update_output(state, output.engine_id, output.direction_id, "complete",
                          str(final_path), final_record["sha256"])
            try:
                _cleanup_completed_layer_json(
                    directory, output.direction_id, plan, final_layer_id)
            except OSError as error:
                logger.warning(
                    "event=progressive_cleanup_failed reference=%s engine=%s direction=%s reason=%s",
                    reference_number, output.engine_id, output.direction_id, str(error)[:200],
                )
            return True, 0
        final_record.update(status="session_ended", output_path=None)
        write_json(final_record_path, final_record)

    generated = False
    async with ComfyUIClient() as client:
        await _reconcile_previous_session(client, chain, directory, output.direction_id, state_path)
        _discard_legacy_intermediate_pixels(directory, output.direction_id)
        accepted_id = None if accepted_is_legacy_empty else chain.get("last_accepted_layer_id")
        accepted_position = next(
            (index for index, item in enumerate(plan.layers) if item.layer_id == accepted_id), -1)
        replay_layers = {
            str(item.layer_id): chain.get("accepted_layers", {}).get(str(item.layer_id))
            for item in plan.layers[:accepted_position + 1]
        }
        if any(snapshot is None for snapshot in replay_layers.values()):
            raise CandidateInvariantError("Accepted progressive history is incomplete")
        if (replay_layers and chain.get("last_accepted_image_sha256") !=
                replay_layers[str(accepted_id)].get("sha256")):
            raise CandidateInvariantError("Accepted progressive SHA-256 history changed")
        if accepted_position >= 0:
            logger.info(
                "event=progressive_canvas_rebuild reference=%s engine=%s direction=%s "
                "previous_accepted_layer=%s execution_count=%s",
                reference_number, output.engine_id, output.direction_id,
                accepted_id, chain["generation_execution_count"],
            )
        chain["last_accepted_image_path"] = None
        write_json(state_path, chain)
        with _working_canvas(chain, state_path, final_path) as scratch:
            working_path: Path | None = None
            working_sha: str | None = None
            for layer in plan.layers:
                historical = replay_layers.get(str(layer.layer_id))
                if historical is not None:
                    _accepted_replay_inputs(historical, spec, layer)
                source_path = working_path
                source_sha = working_sha
                attempts_in_session = 0
                record_path = _layer_record_path(
                    directory, output.direction_id, layer.layer_id, final_layer_id)
                while True:
                    prior_bytes = record_path.read_bytes() if record_path.is_file() else None
                    prior = json.loads(prior_bytes) if prior_bytes is not None else {}
                    reservation = chain["executions"][-1] if chain["executions"] else {}
                    pending_reservation = (
                        reservation.get("status") == "reserved"
                        and reservation.get("layer_id") == layer.layer_id
                        and prior.get("generation_execution_number") != reservation.get("number")
                    )
                    is_final_layer = layer.layer_id == final_layer_id
                    is_replay = historical is not None
                    budget_key = (
                        "replay_execution_count" if is_replay
                        else "final_image_attempt_count" if is_final_layer
                        else "intermediate_execution_count"
                    )
                    budget_limit = {
                        "replay_execution_count": MAX_PROGRESSIVE_REPLAY_EXECUTIONS,
                        "final_image_attempt_count": MAX_PROGRESSIVE_FINAL_ATTEMPTS,
                        "intermediate_execution_count": MAX_PROGRESSIVE_INTERMEDIATE_EXECUTIONS,
                    }[budget_key]
                    if not pending_reservation and chain[budget_key] >= budget_limit:
                        update_output(state, output.engine_id, output.direction_id, "failed",
                                      error=f"Progressive {budget_key} exhausted")
                        return False, 0
                    reason = prior.get("rejection_reason") or prior.get("error") or ""
                    if pending_reservation:
                        execution_number = reservation["number"]
                        seed = reservation["seed"]
                    else:
                        execution_number = chain["generation_execution_count"] + 1
                        seed = (historical["seed"] if historical is not None and attempts_in_session == 0
                                else chain["chain_seed"] if attempts_in_session == 0 else secrets.randbits(63))
                        if attempts_in_session:
                            used_seeds = {item.get("seed") for item in chain["executions"]}
                            while seed in used_seeds:
                                seed = (seed + 1) % (2**63)
                        chain["generation_execution_count"] = execution_number
                        chain[budget_key] += 1
                        chain["executions"].append({
                            "number": execution_number, "layer_id": layer.layer_id,
                            "layer_position": plan.layers.index(layer) + 1,
                            "layer_count": len(plan.layers), "is_final": is_final_layer,
                            "is_replay": is_replay, "seed": seed, "status": "reserved",
                        })
                        write_json(state_path, chain)
                    history = summarize_failures(prior or None)
                    attempt = int(prior.get("attempt_count", 0)) + 1
                    prompt_attempt = attempt if reason else 1
                    try:
                        if historical is not None:
                            compiled, profile = _accepted_replay_inputs(historical, spec, layer)
                        else:
                            compiled = compile_layer_prompt(spec, layer, prompt_attempt, reason,
                                                            failure_history=history)
                            profile = select_sampling_profile(output.engine_id, prompt_attempt, history)
                        result = await client.generate_image(
                            reference_number, output.engine_id, output.direction_id,
                            compiled.positive, compiled.negative, compiled_prompt=compiled,
                            spec_sha256=spec.spec_sha256, direction_role=spec.direction_role,
                            retry_stage=compiled.retry_stage, failure_category=compiled.failure_category,
                            sampling_profile=profile, seed_override=seed, layer=layer,
                            source_image_path=source_path, source_image_sha256=source_sha,
                            generation_execution_number=execution_number,
                            chain_seed_before=chain["chain_seed"], working_directory=scratch,
                            fresh_canvas=historical is not None or attempts_in_session == 0,
                            replay_expected_sha256=historical["sha256"] if historical else None,
                            replay_workflow_sha256=historical["workflow_sha256"] if historical else None,
                            replay_validation=historical["final_validation"] if historical else None,
                            final_layer=layer == plan.layers[-1],
                            final_layer_id=final_layer_id,
                            layer_position=plan.layers.index(layer) + 1,
                            layer_count=len(plan.layers),
                            source_layer_id=(
                                plan.layers[plan.layers.index(layer) - 1].layer_id
                                if plan.layers.index(layer) else None
                            ),
                        )
                    except (ComfyUIError, OSError, ValueError) as error:
                        failed = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
                        current = failed.get("generation_execution_number") == execution_number
                        unsubmitted = isinstance(error, SubmissionRejected) or (
                            not current and not isinstance(error, SubmissionUncertain))
                        if unsubmitted:
                            if isinstance(error, SubmissionRejected) and current:
                                if prior_bytes is None:
                                    record_path.unlink(missing_ok=True)
                                else:
                                    write_bytes(record_path, prior_bytes)
                            if chain["executions"][-1].get("number") != execution_number:
                                raise CandidateInvariantError("Unsubmitted reservation changed") from error
                            chain["executions"].pop()
                            chain["generation_execution_count"] -= 1
                            chain[budget_key] -= 1
                            write_json(state_path, chain)
                            logger.warning(
                                "event=progressive_reservation_rolled_back reference=%s engine=%s "
                                "direction=%s layer=%s execution=%s reason=%s",
                                reference_number, output.engine_id, output.direction_id,
                                layer.layer_id, execution_number, str(error)[:200],
                            )
                            if isinstance(error, (CandidateInvariantError, ValueError)):
                                raise
                            raise ProgressiveInterruption(str(error)) from error
                        if isinstance(error, CandidateInvariantError):
                            raise
                        entry = chain["executions"][-1]
                        entry.update(status=failed.get("status", "in_flight") if current else "in_flight",
                                     prompt_id=failed.get("prompt_id"),
                                     workflow_sha256=failed.get("workflow_sha256"),
                                     failure_category=failed.get("failure_category"))
                        write_json(state_path, chain)
                        confirmed_failure = (
                            failed.get("status") == "rejected"
                            or (failed.get("status") == "runtime_failed"
                                and (failed.get("remote_status") or {}).get("status_str") == "error")
                        )
                        if not current or not failed.get("prompt_id") or not confirmed_failure:
                            logger.warning(
                                "event=progressive_submission_unresolved reference=%s engine=%s "
                                "direction=%s layer=%s execution=%s reason=%s",
                                reference_number, output.engine_id, output.direction_id,
                                layer.layer_id, execution_number, str(error)[:200],
                            )
                            raise ProgressiveInterruption(str(error)) from error
                        if historical is not None:
                            raise ProgressiveInterruption(
                                "Accepted layer replay failed without changing its historical seed"
                            ) from error
                        attempts_in_session += 1
                        if chain[budget_key] >= budget_limit:
                            update_output(state, output.engine_id, output.direction_id, "failed",
                                          error=failed.get("rejection_reason") or str(error))
                            return False, 0
                        continue
                    canvas = Path(result["working_image_path"])
                    _verified_working_image(canvas, result["sha256"], output.engine_id)
                    if historical is not None and result["sha256"] != historical["sha256"]:
                        raise CandidateInvariantError("Replayed accepted layer changed pixels")
                    if source_path is not None:
                        source_path.unlink(missing_ok=True)
                    working_path = canvas
                    working_sha = result["sha256"]
                    generated = generated or not result.get("reused")
                    chain["executions"][-1].update(
                        status="accepted", prompt_id=result.get("prompt_id"),
                        workflow_sha256=result.get("workflow_sha256"),
                        attempt_count=result.get("attempt_count"), sha256=working_sha,
                    )
                    chain.setdefault("accepted_layers", {})[str(layer.layer_id)] = (
                        historical if historical is not None
                        else _accepted_layer_snapshot(result, spec.spec_sha256))
                    chain.update(last_accepted_layer_id=layer.layer_id,
                                 last_accepted_image_sha256=working_sha, chain_seed=result["seed"])
                    write_json(state_path, chain)
                    break

            assert working_path is not None and working_sha is not None
            _verified_working_image(working_path, working_sha, output.engine_id)
            write_bytes(final_path, working_path.read_bytes())
            final_record = json.loads(final_record_path.read_text(encoding="utf-8"))
            final_record["output_path"] = str(final_path)
            write_json(final_record_path, final_record)
            output.seed = final_record["seed"]
            output.prompt_id = final_record["prompt_id"]
            output.workflow_sha256 = final_record["workflow_sha256"]
            update_output(state, output.engine_id, output.direction_id, "complete",
                          str(final_path), working_sha)
            try:
                _cleanup_completed_layer_json(
                    directory, output.direction_id, plan, final_layer_id)
            except OSError as error:
                logger.warning(
                    "event=progressive_cleanup_failed reference=%s engine=%s direction=%s reason=%s",
                    reference_number, output.engine_id, output.direction_id, str(error)[:200],
                )
    return True, int(generated)


# ============================================================
# Job execution
# ============================================================


def _finalize_generation_status(state, generated: int, stopped_for_max_outputs: bool) -> None:
    completed = (
        state.completed_outputs
    )

    failed = sum(
        1
        for output
        in state.outputs
        if (
            output.status
            == "failed"
        )
    )

    pending = sum(
        1
        for output
        in state.outputs
        if (
            output.status
            == "pending"
        )
    )

    if (
        stopped_for_max_outputs
        and pending
        > 0
    ):
        state.status = (
            "processing"
        )

        state.current_stage = (
            "generation_paused"
        )

        state.error = (
            f"Generation paused after "
            f"{generated} new outputs; "
            f"{completed}/"
            f"{state.total_outputs} "
            "candidates complete."
        )

    elif pending > 0:
        state.status = "processing"
        state.current_stage = "generation_pending"
        state.error = (
            f"{completed}/{state.total_outputs} background candidates completed; "
            f"{failed} failed; {pending} remain pending."
        )

    elif (
        completed
        > 0
    ):
        state.status = (
            "awaiting_selection"
        )

        if (
            completed
            == state.total_outputs
        ):
            state.current_stage = (
                "backgrounds_complete"
            )

            state.error = None

        else:
            state.current_stage = (
                "backgrounds_complete_with_failures"
            )

            state.error = (
                f"{completed}/"
                f"{state.total_outputs} "
                "background candidates completed; "
                f"{failed} failed; "
                f"{pending} remain pending."
            )

    else:
        state.status = (
            "failed"
        )

        state.current_stage = (
            "generation_failed"
        )

        state.error = (
            "No valid background candidates "
            "were produced."
        )

    persist_image_job_state(
        state
    )



async def execute_image_job(
    reference_number: str,
    max_outputs: int | None = None,
):
    async with GPULease():
        state = (
            load_image_job_state(
                reference_number
            )
        )

        document = (
            load_prompts_document(
                reference_number
            )
        )

        brief = (
            document.get(
                "brief",
                {},
            )
        )

        primary_colour = (
            brief.get(
                "primary_colour"
            )
        )

        secondary_colour = (
            brief.get(
                "secondary_colour"
            )
        )

        expected = [
            (
                step[
                    "engine_id"
                ],
                step[
                    "direction"
                ],
            )
            for step
            in (
                build_execution_plan(
                    document
                )[
                    "execution_order"
                ]
            )
        ]

        actual = [
            (
                output.engine_id,
                output.direction_id,
            )
            for output
            in state.outputs
        ]

        if (
            actual
            != expected
        ):
            raise ValueError(
                "Historical engine plan differs from the "
                "current configuration. Preserve this job "
                "and create a new reference number."
            )

        # Completed candidates need only local artifact maintenance. Run this
        # before any state transition or Ollama/engine preparation so
        # cleanup-only visits remain entirely local.
        for output in state.outputs:
            if output.status == "complete":
                try:
                    _retry_completed_progressive_cleanup(
                        document=document, output=output,
                        reference_number=reference_number)
                except OSError as error:
                    logger.warning(
                        "event=progressive_cleanup_failed reference=%s engine=%s direction=%s reason=%s",
                        reference_number, output.engine_id, output.direction_id, str(error)[:200],
                    )

        eligible_outputs = [
            output for output in state.outputs
            if output.status not in {"complete", "failed"}
        ]
        if not eligible_outputs:
            _finalize_generation_status(state, generated=0, stopped_for_max_outputs=False)
            return

        state.status = "processing"
        state.current_stage = "generating_backgrounds"
        state.error = None
        persist_image_job_state(state)

        try:
            # ====================================================
            # Ollama must release GPU memory first
            # ====================================================

            async with httpx.AsyncClient(
                timeout=60
            ) as http:
                response = (
                    await http.get(
                        settings
                        .ollama_base_url
                        + "/api/ps"
                    )
                )

                response.raise_for_status()

                if (
                    response.json()
                    .get(
                        "models"
                    )
                ):
                    raise RuntimeError(
                        "Ollama has resident models; "
                        "unload them before image generation."
                    )

            async with (
                ComfyUIClient()
                as client
            ):
                generated = 0

                current_engine = None

                stopped_for_max_outputs = (
                    False
                )

                try:
                    # ============================================
                    # SINGLE WAVE ONLY
                    #
                    # 1 initial attempt
                    # + 8 retries
                    # = 9 attempts maximum
                    #
                    # No second +9 recovery cycle.
                    # ============================================

                    for output in (
                        state.outputs
                    ):
                        if (
                            output.status
                            in {
                                "complete",
                                "failed",
                            }
                        ):
                            continue

                        try:
                            preparing_engine = True
                            current_engine = await _prepare_engine(
                                client, reference_number, output, current_engine)
                            preparing_engine = False
                            state.current_stage = f"{output.engine_id}:{output.direction_id}"
                            persist_image_job_state(state)
                            _, newly_generated = await _attempt_progressive_output(
                                state=state, document=document, output=output,
                                reference_number=reference_number,
                            )
                        except Exception as error:
                            logger.exception("Candidate slot failed: %s/%s", output.direction_id, output.engine_id)
                            record = _candidate_record(reference_number, output.engine_id, output.direction_id)
                            resumable_preparation = (
                                preparing_engine
                                and isinstance(error, ComfyUIError)
                                and _pre_attempt_slot_is_clean(reference_number, output, record)
                            )
                            resumable_progressive = isinstance(error, ProgressiveInterruption)
                            if resumable_progressive:
                                logger.warning(
                                    "event=progressive_output_resumable reference=%s engine=%s "
                                    "direction=%s reason=%s",
                                    reference_number, output.engine_id, output.direction_id,
                                    str(error)[:200],
                                )
                            elif isinstance(error, CandidateInvariantError):
                                logger.error(
                                    "event=progressive_invariant_failed reference=%s engine=%s "
                                    "direction=%s reason=%s",
                                    reference_number, output.engine_id, output.direction_id,
                                    str(error)[:200],
                                )
                            if int(record.get("attempt_count") or 0) < 9:
                                logger.error(
                                    "event=candidate_stopped_early reference=%s engine=%s direction=%s "
                                    "attempt=%s category=%s reason=%s stop_policy=infrastructure_or_invariant",
                                    reference_number, output.engine_id, output.direction_id,
                                    record.get("attempt_count", 0), failure_category(str(error)), str(error)[:300],
                                )
                            update_output(state, output.engine_id, output.direction_id,
                                          "pending" if resumable_preparation or resumable_progressive else "failed",
                                          error=str(error)[:300])
                            current_engine = None
                            newly_generated = 0

                        generated += (
                            newly_generated
                        )

                        if (
                            max_outputs
                            is not None
                            and generated
                            >= max_outputs
                        ):
                            stopped_for_max_outputs = (
                                True
                            )

                            break

                finally:
                    try:
                        queue = (await client.request("GET", "/queue")).json()
                        if not queue.get("queue_running") and not queue.get("queue_pending"):
                            await client.release_models()
                    except Exception:
                        logger.exception("Unable to release idle renderer models")

            _finalize_generation_status(state, generated, stopped_for_max_outputs)

            return (
                state
            )

        except Exception as error:
            state.status = (
                "failed"
            )

            state.current_stage = (
                "generation_failed"
            )

            state.error = (
                str(
                    error
                )
            )

            persist_image_job_state(
                state
            )

            raise
