import json
import unittest
from unittest.mock import patch

import httpx

from app.schemas.grill_me import GrillMeAnswers, GrillMeForm, GrillMeSession, ProgrammeItem
from app.services.creative_direction import (
    background_design_summary,
    background_positive_requirements,
    build_creative_direction_prompt,
    reference_visual_language,
)
from app.services.grill_me_semantic import _safe_context, review_creative_context
from app.services.grill_me_service import (apply_clarifications, create_session_from_form,
                                           evaluate_session, freeze_for_generation)
from app.services.semantic_contract import build_semantic_contract, resolve_palette_relationship


class GrillMeBackgroundInspirationTests(unittest.TestCase):
    def test_explicit_age_group_overrides_contradictory_review(self):
        answers = {"event_type": "Black-tie gala", "age_group": "Adults"}
        reviewed = {"visual_semantics": {"audience_descriptors": ["young children"]}}
        context = _safe_context(reviewed, answers)
        self.assertEqual(context["visual_semantics"]["audience_descriptors"], ["Adults"])
        self.assertEqual(context["semantic_provenance"]["audience_descriptors"], "USER_EXPLICIT")
        contract = build_semantic_contract({**answers, "visual_semantics": context["visual_semantics"],
                                            "grill_me_context": context})
        self.assertEqual(contract["audience_descriptors"], ["Adults"])
        self.assertEqual(contract["semantic_provenance"]["audience_descriptors"], "USER_EXPLICIT")

    def test_audience_source_precedence_and_empty_values(self):
        cases = (
            ({"age_group": " Children aged 7 to 10 "}, ["children ages 7–10"],
             ["Children aged 7 to 10"], "USER_EXPLICIT"),
            ({"event_type": "Birthday party"}, ["families and young guests"],
             ["families and young guests"], "SEMANTIC_INFERENCE"),
            ({"age_group": "   ", "audience_context": ""}, ["families"],
             ["families"], "SEMANTIC_INFERENCE"),
            ({"audience_context": "Adults and children"}, ["young adults"],
             ["Adults and children"], "USER_EXPLICIT"),
            ({"visual_semantics": {"audience_descriptors": ["parents and children"]},
              "age_group": "Adults"}, ["young adults"],
             ["parents and children"], "USER_EXPLICIT"),
            ({"age_group": "Adults", "audience_context": "Adults and children"},
             ["young adults"], ["Adults and children"], "USER_EXPLICIT"),
            ({"visual_semantics": {"audience_descriptors": []}, "age_group": "Adults"},
             ["young adults"], ["Adults"], "USER_EXPLICIT"),
            ({"visual_semantics": {"audience_descriptors": ["  "]}},
             ["families"], ["families"], "SEMANTIC_INFERENCE"),
        )
        for answers, reviewed_audience, expected, source in cases:
            with self.subTest(answers=answers):
                context = _safe_context(
                    {"visual_semantics": {"audience_descriptors": reviewed_audience}}, answers)
                self.assertEqual(context["visual_semantics"]["audience_descriptors"], expected)
                self.assertEqual(context["semantic_provenance"]["audience_descriptors"], source)

    def test_explicit_age_group_outranks_reviewed_audience_provenance(self):
        answers = {"event_type": "Children birthday party", "age_group": "Children aged 7 to 10"}
        reviewed = {"visual_semantics": {
            "audience_descriptors": ["children ages 7–10"],
            "atmosphere_descriptors": ["warm"],
            "motif_descriptors": ["angular forms"],
            "material_descriptors": ["paper"],
            "texture_descriptors": ["soft grain"],
            "scene_family": "abstract",
        }}
        context = _safe_context(reviewed, answers)
        provenance = context["semantic_provenance"]
        self.assertEqual(provenance["audience_descriptors"], "USER_EXPLICIT")
        for key in ("atmosphere_descriptors", "motif_descriptors",
                    "material_descriptors", "texture_descriptors"):
            self.assertEqual(provenance[key], "SEMANTIC_INFERENCE")
        brief = {**answers, "visual_semantics": context["visual_semantics"],
                 "grill_me_context": context}
        contract = build_semantic_contract(brief)
        self.assertEqual(contract["semantic_provenance"]["audience_descriptors"],
                         "USER_EXPLICIT")

    def test_review_only_audience_keeps_inferred_provenance(self):
        context = _safe_context({"visual_semantics": {
            "audience_descriptors": ["families and young guests"]}},
            {"event_type": "Birthday party"})
        self.assertEqual(context["semantic_provenance"]["audience_descriptors"],
                         "SEMANTIC_INFERENCE")

    def test_explicit_audience_context_keeps_explicit_provenance(self):
        context = _safe_context({"visual_semantics": {
            "audience_descriptors": ["adults and children"]}},
            {"event_type": "Family gathering", "audience_context": "Adults and children"})
        self.assertEqual(context["semantic_provenance"]["audience_descriptors"],
                         "USER_EXPLICIT")

    @staticmethod
    def _review_failure(answers, malformed=False):
        if malformed:
            with patch("app.services.grill_me_semantic.httpx.Client") as client:
                client.return_value.__enter__.return_value.post.return_value.json.return_value = {"response": "{"}
                return review_creative_context(answers)
        with patch("app.services.grill_me_semantic.httpx.Client",
                   side_effect=httpx.ConnectError("offline")):
            return review_creative_context(answers)

    def test_review_failure_uses_visual_detail_without_subject_vocabulary(self):
        detailed = ("Overlapping translucent membranes bend across one another, "
                    "alternating dense intersections with large open areas and strong directional depth.")
        for answers in ({"creative_description": detailed},
                        {"background_inspiration": detailed}):
            with self.subTest(answers=answers):
                context = self._review_failure(answers)
                self.assertFalse(context["reference_detected"])
                self.assertFalse(context["reference_needs_clarification"])
                self.assertNotIn("background_inspiration",
                                 {item["field"] for item in context["clarification_questions"]})
                for required in ("background only", "no people", "no characters", "no logos",
                                 "no readable text", "leave quiet areas for later overlays"):
                    self.assertIn(required, context["generation_constraints"])

    def test_review_failure_asks_for_background_only_when_detail_is_vague(self):
        for answers in ({"creative_description": "Make it nice and exciting."},
                        {"theme": "Future Connections"},
                        {"background_inspiration": "Monolith-inspired background"}):
            with self.subTest(answers=answers):
                context = self._review_failure(answers)
                self.assertEqual([item["field"] for item in context["clarification_questions"]],
                                 ["background_inspiration"])
                self.assertFalse(context["reference_detected"])

    def test_review_failure_keeps_unresolved_reference_distinct_from_confirmed(self):
        generic = self._review_failure({"theme": "vintage-inspired"})
        self.assertFalse(generic["reference_detected"])
        self.assertFalse(generic["reference_needs_clarification"])
        for name in ("Crimson Oracle-inspired", "Solar-Sentinel-inspired"):
            with self.subTest(name=name):
                unresolved = self._review_failure({"theme": name})
                self.assertFalse(unresolved["reference_detected"])
                self.assertIsNone(unresolved["reference_name"])
                self.assertEqual(unresolved["reference_type"], "none")
                self.assertTrue(unresolved["reference_needs_clarification"])
                self.assertEqual([item["field"] for item in unresolved["clarification_questions"]],
                                 ["theme_reference_treatment"])
                self.assertNotIn(name.split("-inspired")[0],
                                 unresolved["clarification_questions"][0]["question"])

    def test_review_failure_respects_explicit_reference_treatment(self):
        treatment = ("Use only the blue and red colour relationship, restrained radial line patterns "
                     "and energetic diagonal movement without depicting any person or character.")
        context = self._review_failure({"theme": "Crimson Oracle-inspired",
                                        "theme_reference_treatment": treatment}, malformed=True)
        self.assertFalse(context["reference_detected"])
        self.assertFalse(context["reference_needs_clarification"])
        self.assertEqual(context["clarification_questions"], [])
        self.assertEqual(context["reference_rendering_mode"], "safe_treatment_only")

    def test_unresolved_reference_treatment_reaches_prompt_without_identity(self):
        treatment = ("Use burgundy and ivory with concentric motifs and flowing directional "
                     "movement. Do not depict any person or character.")
        cases = (
            {"theme": "Crimson Oracle-inspired"},
            {"background_inspiration": "Crimson Oracle-inspired background with layered motion"},
            {"creative_description": "A celebration inspired by Crimson Oracle"},
            {"theme": "Crimson Oracle-inspired",
             "background_inspiration": "Crimson Oracle-inspired background with layered motion",
             "creative_description": "A celebration inspired by Crimson Oracle"},
        )
        for source in cases:
            with self.subTest(source=source):
                answers = {**source, "theme_reference_treatment": treatment}
                context = self._review_failure(answers)
                self.assertFalse(context["reference_detected"])
                self.assertIsNone(context["reference_name"])
                self.assertEqual(context["reference_type"], "none")
                self.assertFalse(context["reference_needs_clarification"])
                brief = {**answers, "event_type": "celebration", "age_group": "family",
                         "primary_colour": "burgundy", "secondary_colour": "ivory",
                         "grill_me_context": context, "visual_semantics": context["visual_semantics"]}
                prompt = build_creative_direction_prompt(brief, "A", "visual designer")
                self.assertNotIn("Crimson Oracle", prompt)
                for trait in ("burgundy", "ivory", "concentric motifs", "flowing directional movement"):
                    self.assertIn(trait, prompt)

    def test_unresolved_reference_preserves_safe_background_and_freeze_handoff(self):
        treatment = ("Use burgundy and ivory with concentric motifs and flowing directional "
                     "movement. Do not depict any person or character.")
        answers = GrillMeAnswers(
            event_type="celebration", theme="Crimson Oracle-inspired", age_group="family",
            primary_colour="burgundy", secondary_colour="ivory",
            creative_description="Soft flowing geometry", title_preference="Welcome",
            event_date="2026-10-15", start_time="10:00",
            background_inspiration="Layered translucent arches with diagonal depth",
            theme_reference_treatment=treatment,
            programme=[ProgrammeItem(time="10:00", title="Arrival")],
        )
        context = self._review_failure(answers.model_dump())
        session = GrillMeSession(session_id="test", status="ready", answers=answers,
                                creative_context=context)
        hydrated = GrillMeSession.model_validate_json(session.model_dump_json())
        with (patch("app.services.grill_me_service.load_session", return_value=hydrated),
              patch("app.services.grill_me_service.evaluate_session", return_value=[]),
              patch("app.services.grill_me_service._save")):
            _, background, _ = freeze_for_generation("test", "ABCDEF-123456")
        self.assertEqual(background["grill_me_context"]["reference_rendering_mode"],
                         "safe_treatment_only")
        self.assertNotIn("Crimson Oracle", str(background))
        self.assertIn("Layered translucent arches", str(background))
        self.assertIn("concentric motifs", build_creative_direction_prompt(
            background, "B", "visual designer"))

    def test_unresolved_reference_clarification_persists_rendering_mode(self):
        treatment = ("Use burgundy and ivory with concentric motifs and flowing directional "
                     "movement. Do not depict any person or character.")
        answers = GrillMeAnswers(
            event_type="celebration", theme="Crimson Oracle-inspired", age_group="family",
            primary_colour="burgundy", secondary_colour="ivory",
            creative_description="Soft flowing geometry", title_preference="Welcome",
            event_date="2026-10-15", start_time="10:00",
            background_inspiration="Layered translucent arches with diagonal depth",
            programme=[ProgrammeItem(time="10:00", title="Arrival")],
        )
        session = GrillMeSession(session_id="test", status="clarification_required", answers=answers,
                                creative_context=self._review_failure(answers.model_dump()))
        self.assertTrue(session.creative_context["reference_needs_clarification"])
        with (patch("app.services.grill_me_service.load_session", return_value=session),
              patch("app.services.grill_me_service._save", side_effect=lambda value: value),
              patch("app.services.grill_me_service.review_creative_context",
                    side_effect=self._review_failure)):
            updated = apply_clarifications("test", {"theme_reference_treatment": treatment})
        hydrated = GrillMeSession.model_validate_json(updated.model_dump_json())
        self.assertFalse(hydrated.creative_context["reference_needs_clarification"])
        self.assertEqual(hydrated.creative_context["reference_rendering_mode"],
                         "safe_treatment_only")

    def test_semantic_visual_structure_resolves_background_without_noun_lookup(self):
        context = _safe_context({"visual_semantics": {
            "motif_descriptors": ["interlocking translucent membranes"],
            "motif_structure_description": "folded layers around open cavities",
        }}, {"theme": "Future Connections"})
        self.assertNotIn("background_inspiration",
                         {item["field"] for item in context["clarification_questions"]})

    def test_successful_review_keeps_dynamic_reference_authoritative(self):
        answers = {"theme": "Crimson Oracle-inspired"}
        review = {"reference_detected": True, "reference_name": "Crimson Oracle",
                  "reference_type": "character"}
        with patch("app.services.grill_me_semantic.httpx.Client") as client:
            client.return_value.__enter__.return_value.post.return_value.json.return_value = {
                "response": json.dumps(review)}
            context = review_creative_context(answers)
        self.assertTrue(context["reference_detected"])
        self.assertEqual(context["reference_name"], "Crimson Oracle")
        self.assertTrue(context["reference_needs_clarification"])
        self.assertIn("theme_reference_treatment",
                      {item["field"] for item in context["clarification_questions"]})

    def test_scene_family_needs_environment_evidence(self):
        cases = (
            ("abstract interlocking marks", "architectural-interior", .96, "general"),
            ("an interior of layered mineral forms", "architectural-interior", .91, "architectural-interior"),
            ("abstract marks across an organic landscape", "organic", .91, "organic"),
            ("quiet orbital motifs", "architectural-interior", .42, "general"),
        )
        for inspiration, inferred, confidence, expected in cases:
            with self.subTest(inspiration=inspiration):
                context = _safe_context({"visual_semantics": {"scene_family": inferred},
                                         "semantic_confidence": {"scene_family": confidence},
                                         "background_generation_summary": "Render a grand architectural interior"},
                                        {"background_inspiration": inspiration})
                self.assertEqual(context["visual_semantics"]["scene_family"], expected)
                if expected == "general":
                    self.assertNotIn("grand architectural interior",
                                     context["background_generation_summary"])
        explicit = _safe_context({}, {"background_inspiration": "inside a vaulted hall",
                                      "visual_semantics": {"scene_family": "architectural-interior"}})
        self.assertEqual(explicit["visual_semantics"]["scene_family"], "architectural-interior")
        grounded_outdoor = _safe_context(
            {"visual_semantics": {"scene_family": "organic"},
             "scene_family_evidence": "mountain meadow",
             "semantic_confidence": {"scene_family": .94}},
            {"background_inspiration": "an outdoor mountain meadow under drifting clouds"})
        self.assertEqual(grounded_outdoor["visual_semantics"]["scene_family"], "organic")
        motif_reference = _safe_context(
            {"visual_semantics": {"scene_family": "architectural-interior"},
             "semantic_confidence": {"scene_family": .99}},
            {"background_inspiration": "abstract linked marks",
             "theme_reference_treatment": "interior-inspired line pattern only"})
        self.assertEqual(motif_reference["visual_semantics"]["scene_family"], "general")

    def test_downgraded_scene_keeps_inferred_cues_at_lower_authority(self):
        context = _safe_context(
            {"visual_semantics": {"scene_family": "architectural-interior",
                                  "motif_descriptors": ["soft layered marks"]},
             "semantic_confidence": {"scene_family": .98}},
            {"creative_description": "a calm abstract background"},
        )
        self.assertEqual(context["visual_semantics"]["scene_family"], "general")
        self.assertEqual(context["semantic_provenance"]["motif_descriptors"], "SEMANTIC_INFERENCE")
        summary = context["background_generation_summary"]
        self.assertIn("bounded inferred supporting cues", summary)
        self.assertNotIn("supplied visual motifs", summary)
        self.assertIn("do not invent an environment", summary)

    def test_named_reference_keeps_explicit_viewpoint_and_movement_without_assets(self):
        answers = {"theme_reference_treatment": "Solar Sentinel is moving through the city in first person view"}
        review = {"reference_detected": True, "reference_name": "Solar Sentinel",
                  "visual_semantics": {"composition_affinities": ["Solar Sentinel character", "metallic armour"]}}
        context = _safe_context(review, answers)
        affinities = context["visual_semantics"]["composition_affinities"]
        self.assertTrue(any("first-person" in item for item in affinities))
        self.assertTrue(any("traversal" in item for item in affinities))
        self.assertFalse(any("Solar Sentinel" in item or "armour" in item for item in affinities))

    def test_vague_reference_does_not_authorize_inferred_traits(self):
        answers = {"theme_reference_treatment": "Solar Sentinel inspired visual traits",
                   "background_inspiration": "Solar Sentinel inspired background"}
        review = {
            "reference_detected": True, "reference_name": "Solar Sentinel",
            "reference_type": "character", "reference_needs_clarification": True,
            "visual_semantics": {
                "motif_descriptors": ["interconnected radial patterns", "Solar Sentinel logo",
                                      "Solar Sentinel emblem", "Solar Sentinel character",
                                      "Solar Sentinel mask", "exact costume"],
                "material_descriptors": ["cardboard and paper"],
                "texture_descriptors": ["smooth glossy finish"],
                "lighting_descriptors": ["dramatic rim light"],
                "composition_affinities": ["symmetrical and balanced"],
                "scene_family": "abstract",
            },
            "semantic_confidence": {"motif_descriptors": .8, "material_descriptors": .7},
        }
        context = _safe_context(review, answers)
        self.assertTrue(context["reference_detected"])
        self.assertEqual((context["reference_name"], context["reference_type"]),
                         ("Solar Sentinel", "character"))
        self.assertTrue(context["reference_needs_clarification"])
        semantics = context["visual_semantics"]
        self.assertEqual(semantics["motif_descriptors"], [])
        for key in ("material_descriptors", "texture_descriptors", "lighting_descriptors",
                    "composition_affinities"):
            self.assertEqual(semantics[key], [])
            self.assertNotIn(key, context["semantic_confidence"])
        self.assertEqual(semantics["scene_family"], "general")
        self.assertEqual(context["semantic_provenance"]["motif_descriptors"], "SAFE_FALLBACK")
        self.assertNotIn("motif_descriptors", context["semantic_confidence"])

    def test_explicit_reference_visual_detail_survives(self):
        answers = {
            "theme_reference_treatment": "Use frosted glass textures, sweeping arc geometry and cool rim lighting",
            "visual_semantics": {"material_descriptors": ["frosted glass"],
                                 "texture_descriptors": ["frosted glass textures"],
                                 "motif_descriptors": ["sweeping arc geometry"],
                                 "lighting_descriptors": ["cool rim lighting"]},
        }
        context = _safe_context({"reference_detected": True, "reference_name": "Clockwork Falcon",
                                 "reference_type": "character",
                                 "visual_semantics": {"composition_affinities": ["symmetrical composition"]}}, answers)
        for key, expected in answers["visual_semantics"].items():
            self.assertEqual(context["visual_semantics"][key], expected)
            self.assertEqual(context["semantic_provenance"][key], "USER_EXPLICIT")
        self.assertEqual(context["visual_semantics"]["composition_affinities"], [])

    def test_background_constraints_remove_final_artwork_instructions(self):
        constraints = ["Clear readable programme text", "include title text",
                       "programme wording should be readable", "show the event title",
                       "add a logo", "background only", "no readable text", "no people",
                       "soft atmospheric depth", "gentle directional lighting"]
        context = _safe_context({"generation_constraints": constraints}, {})
        for item in constraints[:5]:
            self.assertNotIn(item, context["generation_constraints"])
        for item in ("background only", "no people", "no characters", "no logos",
                     "no readable text", "leave quiet areas for later overlays",
                     "soft atmospheric depth", "gentle directional lighting"):
            self.assertIn(item, context["generation_constraints"])

    def test_user_colour_relationship_is_preserved_from_visual_description(self):
        for primary, secondary, relationship in (
            ("green", "cream", "green dominant with cream supporting"),
            ("black", "white", "mostly black with white accents"),
            ("red", "blue", "red should be the main colour"),
            ("navy", "gold", "navy background with small gold details"),
        ):
            with self.subTest(relationship=relationship):
                brief = {
                    "primary_colour": primary,
                    "secondary_colour": secondary,
                    "creative_description": relationship,
                    "palette_mode": "dominant",
                }
                phrase, source = resolve_palette_relationship(brief)
                self.assertEqual((phrase, source), (relationship, "user_explicit"))
                brief.update(
                    palette_relationship=phrase,
                    palette_relationship_source=source,
                )
                self.assertEqual(
                    build_semantic_contract(brief)["semantic_provenance"][
                        "palette_relationship"
                    ],
                    "USER_EXPLICIT",
                )

        _, source = resolve_palette_relationship(
            {
                "primary_colour": "navy",
                "secondary_colour": "white",
                "creative_description": "A luminous architectural hall",
            }
        )
        self.assertEqual(source, "default")

        _, source = resolve_palette_relationship(
            {
                "primary_colour": "navy",
                "secondary_colour": "white",
                "creative_description": "The main hall has navy and white walls",
            }
        )
        self.assertEqual(source, "default")

    def test_default_palette_relationship_provenance(self):
        brief = {
            "primary_colour": "navy",
            "secondary_colour": "white",
            "palette_relationship": (
                "requested colours dominate with natural tonal variation"
            ),
            "palette_relationship_source": "default",
        }
        contract = build_semantic_contract(brief)
        self.assertEqual(
            contract["semantic_provenance"]["palette_relationship"],
            "SAFE_FALLBACK",
        )

        brief["palette_relationship_source"] = "user"
        contract = build_semantic_contract(brief)
        self.assertEqual(
            contract["semantic_provenance"]["palette_relationship"],
            "USER_EXPLICIT",
        )

    def test_accessibility_stays_in_final_composition(self):
        session = GrillMeSession(
            session_id="test",
            status="ready",
            answers=GrillMeAnswers(
                event_type="garden gathering",
                theme="flowers",
                age_group="family",
                primary_colour="green",
                secondary_colour="cream",
                creative_description="soft garden",
                title_preference="Welcome",
                event_date="2026-10-15",
                start_time="10:00",
                accessibility_preferences=["clear readable programme text"],
                programme=[ProgrammeItem(time="10:00", title="Arrival")],
            ),
        )

        with (
            patch(
                "app.services.grill_me_service.load_session",
                return_value=session,
            ),
            patch(
                "app.services.grill_me_service.evaluate_session",
                return_value=[],
            ),
            patch("app.services.grill_me_service._save"),
        ):
            _, background, final = freeze_for_generation(
                "test",
                "ABCDEF-123456",
            )

        self.assertNotIn("accessibility_preferences", background)
        self.assertNotIn("clear readable programme text", str(background))
        self.assertIn(
            "clear readable programme text",
            final["accessibility_preferences"],
        )

    def test_semantic_review_preserves_unfamiliar_descriptors(self):
        context = _safe_context(
            {
                "visual_semantics": {
                    "atmosphere_descriptors": [
                        "quietly luminous",
                        "meditative",
                        "weightless",
                    ],
                    "motif_structure_description": (
                        "irregular nested mineral clusters"
                    ),
                    "incompatible_treatments": [
                        "harsh metallic glare"
                    ],
                    "scene_family": "abstract",
                }
            },
            {
                "event_type": "unfamiliar gathering",
                "theme": "mineral forms",
                "creative_description": (
                    "quietly luminous, meditative and weightless"
                ),
            },
        )

        semantics = context["visual_semantics"]
        self.assertEqual(
            semantics["atmosphere_descriptors"],
            ["quietly luminous", "meditative", "weightless"],
        )
        self.assertEqual(
            semantics["motif_structure_description"],
            "irregular nested mineral clusters",
        )
        self.assertEqual(
            semantics["incompatible_treatments"],
            ["harsh metallic glare"],
        )
        self.assertEqual(semantics["scene_family"], "general")
        self.assertEqual(
            context["semantic_provenance"]["atmosphere_descriptors"],
            "SEMANTIC_INFERENCE",
        )
        self.assertNotIn(
            "atmosphere_descriptors",
            context["semantic_confidence"],
        )

    def test_generic_brief_gets_one_plain_language_background_question(self):
        context = _safe_context(
            {},
            {
                "event_type": "birthday party",
                "theme": "celebration",
                "creative_description": "fun and joyful",
            },
        )

        questions = context["clarification_questions"]
        self.assertEqual(
            questions[-1]["field"],
            "background_inspiration",
        )
        self.assertIn(
            "What would you like people to see",
            questions[-1]["question"],
        )

    def test_background_question_replaces_redundant_theme_question(self):
        context = _safe_context(
            {
                "clarification_questions": [
                    {
                        "field": "theme",
                        "question": "What should the theme look like?",
                    },
                ],
            },
            {
                "event_type": "birthday party",
                "theme": "City adventure",
                "creative_description": "fun and joyful",
            },
        )

        self.assertEqual(
            [
                item["field"]
                for item in context["clarification_questions"]
            ],
            ["background_inspiration"],
        )

    def test_semantic_review_detects_reference_across_fields(self):
        answers = {
            "event_type": "Children birthday party",
            "theme": "Superheroes",
            "age_group": "Children aged 7 to 10",
            "primary_colour": "blue",
            "secondary_colour": "red",
            "creative_description": (
                "A kids party for a kid who is into superheroes, "
                "most especially spiderman."
            ),
            "background_inspiration": (
                "A spiderman inspired theme for a kid's birthday"
            ),
            "theme_reference_treatment": None,
        }

        context = _safe_context({"reference_detected": True, "reference_name": "Spiderman",
                                 "reference_type": "character"}, answers)

        self.assertTrue(context["reference_detected"])
        self.assertEqual(context["reference_name"], "Spiderman")
        self.assertEqual(context["reference_type"], "character")
        self.assertTrue(context["reference_needs_clarification"])
        self.assertEqual(
            context["clarification_questions"][0]["field"],
            "theme_reference_treatment",
        )
        self.assertIn(
            "Spiderman",
            context["clarification_questions"][0]["question"],
        )

    def test_generic_inspired_language_does_not_become_character_reference(self):
        context = _safe_context(
            {},
            {
                "event_type": "garden gathering",
                "theme": "botanical",
                "creative_description": (
                    "A calm nature inspired garden celebration"
                ),
                "background_inspiration": (
                    "A nature inspired botanical pattern"
                ),
            },
        )

        self.assertFalse(context["reference_detected"])
        self.assertEqual(context["reference_type"], "none")

    def test_unreviewed_inspired_name_does_not_imply_character(self):
        context = _safe_context({}, {"theme": "Crimson Oracle-inspired",
                                     "background_inspiration": "Crimson Oracle-inspired motifs"})
        self.assertFalse(context["reference_detected"])
        self.assertIsNone(context["reference_name"])
        reviewed = _safe_context({"reference_detected": True, "reference_name": "Crimson Oracle",
                                  "reference_type": "character"},
                                 {"theme": "Crimson Oracle-inspired"})
        self.assertTrue(reviewed["reference_detected"])
        self.assertEqual(reviewed["reference_name"], "Crimson Oracle")

    def test_novel_event_uses_semantic_review_without_name_lookup(self):
        answers = {"event_type": "Community Innovation Exchange"}
        provided = _safe_context({}, answers)
        self.assertEqual(provided["event_type_status"], "provided")
        self.assertEqual(provided["event_type_interpretation"], answers["event_type"])
        self.assertFalse(provided["well_known_event_type"])
        reviewed = _safe_context({"event_type_status": "clear",
                                  "event_type_interpretation": "A community innovation gathering",
                                  "well_known_event_type": True}, answers)
        self.assertEqual(reviewed["event_type_status"], "known")
        self.assertEqual(reviewed["event_type_interpretation"], "A community innovation gathering")
        self.assertTrue(reviewed["well_known_event_type"])

    def test_existing_reference_detection_is_not_overwritten(self):
        context = _safe_context(
            {
                "reference_detected": True,
                "reference_name": "Existing Reference",
                "reference_type": "franchise",
            },
            {
                "event_type": "birthday party",
                "theme": "Superheroes",
                "creative_description": (
                    "A superhero celebration"
                ),
                "background_inspiration": (
                    "A spiderman inspired theme"
                ),
                "theme_reference_treatment": (
                    "web geometry and energetic city movement"
                ),
            },
        )

        self.assertEqual(
            context["reference_name"],
            "Existing Reference",
        )
        self.assertEqual(
            context["reference_type"],
            "franchise",
        )
        self.assertFalse(
            context["reference_needs_clarification"],
        )

    def test_inspiration_is_used_by_direction_prompt_helpers(self):
        brief = {
            "background_inspiration": (
                "A moonlit botanical garden with oversized paper flowers"
            ),
            "asset_type": "none",
        }

        self.assertIn(
            "moonlit botanical garden",
            background_design_summary(brief),
        )
        self.assertIn(
            "moonlit botanical garden",
            background_positive_requirements(brief),
        )

    def test_spider_man_theme_uses_safe_web_visual_language(self):
        traits = reference_visual_language(
            {
                "theme": "Spider-Man birthday",
                "theme_reference_treatment": (
                    "web geometry and city energy"
                ),
            }
        )

        self.assertIn("web geometry", traits)
        self.assertNotIn("Spider-Man", traits)

    def test_asset_sessions_ask_for_placement_before_other_asset_choices(self):
        answers = GrillMeAnswers(
            event_type="birthday party",
            theme="garden celebration",
            age_group="children",
            primary_colour="blue",
            secondary_colour="red",
            creative_description="joyful and bright",
            background_inspiration="a storybook flower garden",
            event_date="2030-01-01",
            start_time="14:00",
            title_preference="Mia's party",
            venue="The garden hall",
            programme=[
                ProgrammeItem(
                    time="14:00",
                    title="Welcome",
                )
            ],
            asset_type="headshot",
        )

        session = GrillMeSession(
            session_id="test",
            status="reviewing",
            answers=answers,
        )

        fields = [
            question.field
            for question in evaluate_session(session)
        ]

        self.assertEqual(
            fields[:3],
            [
                "asset_placement",
                "headshot_shape",
                "rights_and_consent_confirmed",
            ],
        )


class MandatorySemanticInteractionTests(unittest.TestCase):
    @staticmethod
    def complete_form():
        return GrillMeForm(
            event_type="family celebration", theme="garden gathering", age_group="family",
            primary_colour="green", secondary_colour="cream",
            creative_description="A warm, peaceful garden gathering for family.",
            background_inspiration="Layered foliage around a quiet open centre.",
            theme_reference_treatment="Soft organic shapes and natural texture.",
            event_date="2030-01-01", start_time="14:00", title_preference="Welcome",
            venue="Garden hall", programme=[ProgrammeItem(time="14:00", title="Arrival")],
            output_language="en",
        )

    @staticmethod
    def review(answers):
        return _safe_context({"clarification_questions": []}, answers)

    def test_complete_brief_requires_one_non_destructive_confirmation(self):
        saved = {}
        def save(session):
            saved["session"] = GrillMeSession.model_validate_json(session.model_dump_json())
            return session
        with patch("app.services.grill_me_service.review_creative_context", side_effect=self.review), \
             patch("app.services.grill_me_service._save", side_effect=save), \
             patch("app.services.grill_me_service.load_session", side_effect=lambda _id: saved["session"]):
            session = create_session_from_form(self.complete_form())
            original = session.answers.model_dump()
            self.assertEqual([q.field for q in evaluate_session(session)],
                             ["visual_direction_confirmation"])
            self.assertEqual(session.status, "clarification_required")
            with self.assertRaisesRegex(ValueError, "GRILL_ME_INCOMPLETE"):
                freeze_for_generation(session.session_id, "ABCDEF-123456")
            clarified = apply_clarifications(session.session_id, {
                "visual_direction_confirmation": "Keep it exactly as described."})
            self.assertTrue(clarified.semantic_clarification_completed)
            self.assertEqual(clarified.answers.model_dump(), original)
            self.assertEqual(evaluate_session(clarified), [])
            self.assertEqual(clarified.status, "ready")
            _, background, _ = freeze_for_generation(session.session_id, "ABCDEF-123456")
            self.assertNotIn("Keep it exactly as described", json.dumps(background))
            for field in ("creative_description", "background_inspiration", "theme_reference_treatment"):
                self.assertEqual(background[field], original[field])


if __name__ == "__main__":
    unittest.main()
