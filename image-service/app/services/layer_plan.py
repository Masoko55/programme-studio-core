"""Deterministic stages for building one immutable candidate progressively."""

from __future__ import annotations

from dataclasses import dataclass

from app.config.settings import settings
from app.services.candidate_spec import CandidateSpec


@dataclass(frozen=True, slots=True)
class LayerSpec:
    layer_id: int
    name: str
    active_dimensions: tuple[str, ...]
    denoise: float | None


@dataclass(frozen=True, slots=True)
class LayerPlan:
    candidate_spec_sha256: str
    layers: tuple[LayerSpec, ...]


def build_layer_plan(spec: CandidateSpec) -> LayerPlan:
    """Keep order and activation independent of the brief's event or theme."""
    foundation = ("subject", "event_context", "palette", "palette_relationship",
                  "composition", "focal")
    identity = foundation + ("flow", "mass", "viewpoint", "depth", "perimeter",
                             "safe_regions", "motif", "treatment", "visual_anchors")
    finish = identity + ("atmosphere", "audience", "materials", "lighting")
    return LayerPlan(spec.spec_sha256, (
        LayerSpec(1, "foundation", foundation, None),
        LayerSpec(2, "identity_and_motifs", identity, settings.layer_2_denoise),
        LayerSpec(3, "depth_and_finish", finish, settings.layer_3_denoise),
        LayerSpec(4, "final_integration", finish + ("background_usability",), settings.layer_4_denoise),
    ))


def validation_design(visual_design: dict, layer: LayerSpec) -> dict:
    """Project only future positive requirements; retain every hard prohibition."""
    design = {**visual_design}
    semantics = dict(design.get("visual_semantics") or {})
    if "motif" not in layer.active_dimensions:
        semantics.update(motif_descriptors=[], motif_structure_description="")
        design.update(symbolic_motifs=[], environmental_motifs=[],
                      theme_reference_treatment="", visual_anchors=[])
    if "depth" not in layer.active_dimensions:
        design.update(depth_strategy="", border_or_perimeter_strategy="",
                      title_safe_region_strategy="", programme_safe_region_strategy="")
    if "atmosphere" not in layer.active_dimensions:
        semantics["atmosphere_descriptors"] = []
        design.update(creative_description="", mood="")
    if "audience" not in layer.active_dimensions:
        semantics["audience_descriptors"] = []
        design.update(audience_context="", age_group="")
    design["visual_semantics"] = semantics
    return design
