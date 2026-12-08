"""Synthetic colour blocks distinguish requested shading from third hues."""

import unittest

import numpy as np
from PIL import Image, ImageDraw

from app.services.background_policy import NAMED_COLOURS, _palette_role_metrics, validate_palette


BLUE_SHADE = (32, 24, 48)
RED_SHADE = (56, 16, 40)


def blocks(*colours):
    pixels = np.zeros((176, 128, 3), dtype=np.uint8)
    for index, colour in enumerate(colours):
        start = index * 128 // len(colours)
        stop = (index + 1) * 128 // len(colours)
        pixels[:, start:stop] = NAMED_COLOURS.get(colour, colour) if isinstance(colour, str) else colour
    return Image.fromarray(pixels)


def assess(image, mode="dominant"):
    return validate_palette(image, "blue", "red", mode=mode,
                            relationship="requested colours dominate with natural tonal variation",
                            quality_result={})


def patterned_rendering(tone):
    pixels = np.asarray(blocks("green", "green", "green", "cream")).copy()
    for x in range(4, 92, 12):
        pixels[:, x:x + 3] = tone
    return Image.fromarray(pixels)


class PaletteTonalFamilyTests(unittest.TestCase):
    def test_distributed_high_contrast_secondary_linework_is_visible(self):
        image = Image.new("RGB", (128, 176), NAMED_COLOURS["blue"])
        draw = ImageDraw.Draw(image)
        for offset in (0, 35, 70):
            draw.line((0, 32 + offset, 127, 100 + offset), fill=NAMED_COLOURS["cyan"], width=1)
        result = validate_palette(image, "blue", "cyan", mode="dominant",
                                  relationship_source="default", quality_result={})
        self.assertLess(result["secondary_ratio"], .04)
        self.assertTrue(result["secondary_presence"])

        scattered = np.asarray(Image.new("RGB", (128, 176), NAMED_COLOURS["blue"])).copy()
        random = np.random.default_rng(7)
        indexes = random.choice(128 * 176, 450, replace=False)
        scattered.reshape(-1, 3)[indexes] = NAMED_COLOURS["cyan"]
        with self.assertRaisesRegex(ValueError, "PALETTE_ROLE_DRIFT"):
            validate_palette(Image.fromarray(scattered), "blue", "cyan", mode="dominant",
                             relationship_source="default", quality_result={})

    def test_pale_secondary_and_quiet_neutral_space_preserve_palette_roles(self):
        image = blocks(*(["green"] * 35 + ["cream"] * 15 + ["white"] * 50))
        result = validate_palette(image, "green", "cream", mode="dominant",
                                  relationship_source="default", quality_result={})
        self.assertLess(result["requested_chromatic_ratio"], .60)
        self.assertGreater(result["primary_chromatic_mass"], result["secondary_chromatic_mass"])
        with self.assertRaisesRegex(ValueError, "PALETTE_ROLE_DRIFT"):
            validate_palette(blocks(*(["green"] * 12 + ["cream"] * 4 + ["white"] * 84)),
                             "green", "cream", mode="dominant",
                             relationship_source="default", quality_result={})

    def test_fragmented_bright_green_derivative_keeps_green_family(self):
        pixels = np.asarray(blocks("green", "green", "purple", "purple")).copy()
        for x in range(3, 62, 8):
            pixels[:, x:x + 3] = (11, 248, 0)
        result = validate_palette(Image.fromarray(pixels), "green", "purple",
                                  mode="dominant", quality_result={})
        self.assertLess(result["off_palette_ratio"], .05)
        self.assertGreater(result["primary_ratio"], .45)
        self.assertGreater(result["secondary_ratio"], .40)

        independent = np.asarray(blocks("green", "green", "purple", "purple")).copy()
        independent[:, 16:48] = NAMED_COLOURS["lime"]
        with self.assertRaisesRegex(ValueError, "not requested"):
            validate_palette(Image.fromarray(independent), "green", "purple",
                             mode="dominant", quality_result={})
        for named in ("lime", "mint green"):
            with self.subTest(named=named):
                requested = validate_palette(blocks(named, named, "purple"), named, "purple",
                                             mode="dominant", quality_result={})
                self.assertGreater(requested["primary_ratio"], .60)
                with self.assertRaisesRegex(ValueError, "not requested"):
                    validate_palette(blocks("green", named, "purple"), "green", "purple",
                                     mode="dominant", quality_result={})

    def test_bounded_adjacent_rendering_contributes_to_requested_chromatic_mass(self):
        pixels = np.empty((176, 128, 3), dtype=np.uint8)
        pixels[:, :72] = NAMED_COLOURS["green"]
        pixels[:, 72:86] = NAMED_COLOURS["purple"]
        pixels[:, 86:] = (150, 150, 150)
        for x in (5, 17, 29, 41, 53):
            pixels[:, x:x + 3] = (99, 145, 71)
        result = validate_palette(Image.fromarray(pixels), "green", "purple",
                                  mode="dominant", quality_result={})
        self.assertLessEqual(result["off_palette_ratio"], .05)
        self.assertGreaterEqual(result["requested_chromatic_ratio"], .60)
        self.assertGreaterEqual(result["requested_colour_family_counts"]["green"] / pixels.shape[0] / pixels.shape[1], .50)

    def test_disconnected_adjacent_tone_remains_unrequested(self):
        pixels = np.empty((176, 128, 3), dtype=np.uint8)
        pixels[:, :64] = NAMED_COLOURS["green"]
        pixels[:, 64:80] = NAMED_COLOURS["purple"]
        pixels[:, 80:] = (150, 150, 150)
        pixels[20:100, 100:125] = (99, 145, 71)
        with self.assertRaisesRegex(ValueError, "not requested"):
            validate_palette(Image.fromarray(pixels), "green", "purple",
                             mode="dominant", quality_result={})

    def test_required_two_chromatic_roles_are_not_trace_accents(self):
        for counts in ({"green": 488, "purple": 38},
                       {"red": 96, "gold": 483}):
            with self.subTest(counts=counts), self.assertRaisesRegex(ValueError, "PALETTE_ROLE_DRIFT"):
                primary, secondary = tuple(counts)
                _palette_role_metrics(primary, secondary, counts, 1000, "",
                                      "dominant", None, "default")

    def test_default_flexible_secondary_accepts_visible_non_trace_presence(self):
        metrics = _palette_role_metrics(
            "red", "gold", {"red": 900, "gold": 45}, 1000,
            "requested colours dominate with natural tonal variation",
            "dominant", None, "default",
        )
        self.assertTrue(metrics["secondary_presence"])
        self.assertEqual(metrics["secondary_minimum"], .04)
        self.assertEqual(metrics["dominance_relationship"], "FLEXIBLE")
        with self.assertRaisesRegex(ValueError, "PALETTE_ROLE_DRIFT"):
            _palette_role_metrics("red", "gold", {"red": 900, "gold": 38}, 1000,
                                  "requested colours dominate with natural tonal variation",
                                  "dominant", None, "default")

    def test_explicit_two_chromatic_relationship_keeps_strict_secondary_floor(self):
        with self.assertRaisesRegex(ValueError, "PALETTE_ROLE_DRIFT"):
            _palette_role_metrics(
                "red", "gold", {"red": 900, "gold": 45}, 1000,
                "red dominant with gold supporting accent",
                "dominant", None, "user_explicit",
            )

    def test_two_chromatic_dominant_palette_has_requested_visual_mass(self):
        pixels = np.empty((176, 128, 3), dtype=np.uint8)
        pixels[:, :38] = NAMED_COLOURS["green"]
        pixels[:, 38:76] = NAMED_COLOURS["purple"]
        pixels[:, 76:] = (150, 150, 150)
        with self.assertRaisesRegex(ValueError, "PALETTE_ROLE_DRIFT"):
            validate_palette(Image.fromarray(pixels), "green", "purple", quality_result={})

    def test_meaningful_two_chromatic_roles_and_neutral_support_pass(self):
        for primary, secondary, counts in (
            ("green", "purple", {"green": 380, "purple": 320}),
            ("red", "gold", {"red": 420, "gold": 280}),
        ):
            with self.subTest(primary=primary):
                metrics = _palette_role_metrics(primary, secondary, counts, 1000, "",
                                                "dominant", None, "default")
                self.assertTrue(metrics["secondary_presence"])
                self.assertTrue(metrics["dominance_relationship_passed"])
        for primary, secondary, counts, relationship, mode, palette in (
            ("pink", "white", {"pink": 250, "white": 500}, "", "dominant", None),
            ("black", "white", {"black": 450, "white": 500}, "", "achromatic", None),
            ("green", "purple", {"green": 700, "purple": 0}, "", "dominant",
             [{"role": "primary"}, {"role": "optional"}]),
            ("green", None, {"green": 700}, "", "monochrome", None),
            ("green", "purple", {"green": 340, "purple": 360}, "balanced green and purple",
             "dominant", None),
            ("red", "gold", {"red": 250, "gold": 450}, "gold dominant", "dominant", None),
        ):
            with self.subTest(primary=primary, secondary=secondary, relationship=relationship):
                _palette_role_metrics(primary, secondary, counts, 1000, relationship,
                                      mode, palette, "user_explicit")

    def test_distributed_requested_blend_is_not_a_declared_colour(self):
        pixels = np.empty((176, 128, 3), dtype=np.uint8)
        pixels[:, :64] = NAMED_COLOURS["green"]
        pixels[:, 64:] = NAMED_COLOURS["cream"]
        for x in range(4, 124, 12):
            pixels[16:128, x:x + 2] = (162, 195, 146)
        result = validate_palette(Image.fromarray(pixels), "green", "cream",
                                  quality_result={})
        self.assertGreater(result["requested_palette_blend_ratio"], .05)
        self.assertLess(result["off_palette_ratio"], .01)
        self.assertLess(result["primary_ratio"] + result["secondary_ratio"], .96)

    def test_broad_pale_secondary_can_support_chromatic_primary(self):
        image = blocks(*(["green"] * 40 + ["cream"] * 60))
        result = validate_palette(image, "green", "cream", mode="dominant",
                                  relationship="green dominant with cream supporting",
                                  relationship_source="user_explicit", quality_result={})
        self.assertTrue(result["dominance_relationship_passed"])
        self.assertLess(result["primary_ratio"], result["secondary_ratio"])

    def test_tiny_primary_and_similarly_chromatic_reverse_area_still_fail(self):
        for primary, secondary, primary_share in (("green", "cream", 10), ("blue", "red", 40)):
            with self.subTest(primary=primary), self.assertRaisesRegex(ValueError, "PALETTE_ROLE_DRIFT"):
                validate_palette(blocks(*([primary] * primary_share + [secondary] * (100 - primary_share))),
                                 primary, secondary, relationship=f"{primary} dominant with {secondary} supporting",
                                 relationship_source="user_explicit", quality_result={})

    def test_default_chromatic_palette_rejects_neutral_visual_majority(self):
        image = blocks(*(["blue"] * 39 + ["red"] * 6 + ["white"] * 55))
        with self.assertRaisesRegex(ValueError, "PALETTE_ROLE_DRIFT"):
            assess(image)

    def test_requested_colour_majority_still_passes(self):
        image = blocks(*(["blue"] * 60 + ["red"] * 15 + ["white"] * 25))
        result = assess(image)
        self.assertGreater(result["requested_chromatic_ratio"], result["structural_neutral_ratio"])

    def test_large_blue_and_red_shadows_count_as_requested_families(self):
        for image in (blocks("blue", "red", "navy", "burgundy"),
                      blocks("blue", "red", BLUE_SHADE, RED_SHADE),
                      blocks("blue", "red", BLUE_SHADE, "maroon")):
            with self.subTest(image=image.getpixel((16, 16))):
                result = assess(image)
                self.assertLess(result["off_palette_ratio"], .01)
                self.assertGreater(result["primary_colour_ratio"], .24)
                self.assertGreater(result["secondary_colour_ratio"], .24)

    def test_dark_requested_pigments_keep_their_family(self):
        for primary, shade in (("royal blue", "navy"), ("red", "maroon"),
                               ("green", "forest green")):
            with self.subTest(primary=primary):
                result = validate_palette(blocks(primary, shade, "cream"), primary, "cream",
                                          mode="dominant", quality_result={})
                self.assertLess(result["off_palette_ratio"], .01)
                self.assertGreater(result["primary_ratio"], .6)

    def test_muted_requested_pigment_keeps_family_without_admitting_third_hue(self):
        olive_shade = (112, 128, 64)
        result = validate_palette(blocks("green", olive_shade, "cream"), "green", "cream",
                                  mode="dominant", quality_result={})
        self.assertLess(result["off_palette_ratio"], .01)
        self.assertGreater(result["primary_ratio"], .6)
        with self.assertRaises(ValueError) as invalid:
            validate_palette(blocks("green", "orange", "cream"), "green", "cream",
                             mode="dominant", quality_result={})
        self.assertGreater(invalid.exception.palette_metrics["largest_unrequested_region_ratio"], .035)

    def test_darker_muted_pigment_direction_does_not_admit_warm_third_colour(self):
        muted_shade = (116, 124, 75)
        result = validate_palette(blocks("green", muted_shade, "cream"), "green", "cream",
                                  mode="dominant", quality_result={})
        self.assertLess(result["off_palette_ratio"], .01)
        for third in ("brown", "gold", "orange", "peach"):
            with self.subTest(third=third), self.assertRaises(ValueError):
                validate_palette(blocks("green", third, "cream"), "green", "cream",
                                 mode="dominant", quality_result={})

    def test_lit_pigment_and_shaded_light_pigment_follow_requested_chromatic_direction(self):
        image = blocks("green", (144, 160, 96), (160, 160, 112), "cream")
        result = validate_palette(image, "green", "cream", mode="dominant", quality_result={})
        self.assertLess(result["off_palette_ratio"], .01)
        self.assertGreater(result["primary_ratio"], .4)
        self.assertGreater(result["secondary_ratio"], .4)

        for third in ("orange", "peach", "brown", "gold", "purple", "lavender", "cyan", "blue", "red"):
            with self.subTest(third=third), self.assertRaises(ValueError) as rejected:
                validate_palette(blocks("green", "cream", third), "green", "cream",
                                 mode="dominant", quality_result={})
            self.assertGreater(rejected.exception.palette_metrics["largest_unrequested_region_ratio"], .035)

        deeper_cream_shadow = (176, 176, 112)
        deeper = validate_palette(blocks("green", "green", deeper_cream_shadow, "cream"),
                                  "green", "cream", mode="dominant", quality_result={})
        self.assertLess(deeper["off_palette_ratio"], .01)

    def test_pale_warm_cream_is_credited_before_structural_neutral(self):
        result = validate_palette(blocks("green", (248, 245, 234)), "green", "cream",
                                  mode="dominant", quality_result={})
        self.assertGreater(result["secondary_ratio"], .45)
        self.assertLess(result["structural_neutral_ratio"], .05)

    def test_unrelated_hues_and_strict_palettes_remain_guarded(self):
        for primary, secondary, third in (("green", "cream", "purple"),
                                          ("royal blue", "red", "green")):
            with self.subTest(third=third), self.assertRaises(ValueError) as raised:
                validate_palette(blocks(primary, secondary, third), primary, secondary,
                                 mode="dominant", quality_result={})
            self.assertGreater(raised.exception.palette_metrics["largest_unrequested_region_ratio"], .035)
        with self.assertRaises(ValueError):
            validate_palette(blocks("royal blue", "red", "green"), "royal blue", "red",
                             mode="strict", quality_result={})

    def test_navy_white_architectural_palette_remains_valid(self):
        result = validate_palette(blocks("navy", "white"), "navy", "white",
                                  mode="dominant", quality_result={})
        self.assertLess(result["off_palette_ratio"], .01)
        self.assertGreater(result["primary_ratio"], .4)
        self.assertGreater(result["secondary_ratio"], .4)

    def test_small_tonal_variation_remains_accepted(self):
        result = assess(blocks("blue", "red", "blue", "red", BLUE_SHADE, RED_SHADE))
        self.assertLess(result["off_palette_ratio"], .01)

    def test_coherent_unrelated_third_colours_still_fail(self):
        for third in ("green", "orange", "purple"):
            with self.subTest(third=third), self.assertRaisesRegex(ValueError, "not requested"):
                assess(blocks("blue", "red", third))

    def test_dominant_tolerance_keeps_neutrals_but_rejects_material_third_colours(self):
        neutral = assess(blocks(*(["blue"] * 55 + ["red"] * 20 + ["white"] * 15 +
                                  ["grey"] * 5 + ["black"] * 5)))
        self.assertGreater(neutral["structural_neutral_ratio"], .1)
        self.assertLess(neutral["unrequested_chromatic_ratio"], .02)

        pixels = np.asarray(blocks(*(["blue"] * 50 + ["red"] * 50))).copy()
        pixels[20:40, 20:52] = NAMED_COLOURS["yellow"]
        small = assess(Image.fromarray(pixels))
        self.assertGreater(small["unrequested_chromatic_ratio"], .02)
        self.assertLess(small["unrequested_chromatic_ratio"], .05)

        pixels[20:52, 20:52] = NAMED_COLOURS["yellow"]
        with self.assertRaisesRegex(ValueError, "not requested") as raised:
            assess(Image.fromarray(pixels))
        self.assertGreater(raised.exception.palette_metrics["largest_unrequested_region_ratio"], .035)

        scattered = np.asarray(blocks(*(["blue"] * 50 + ["red"] * 50))).copy()
        for x in range(8, 120, 14):
            scattered[12:32, x:x + 8] = NAMED_COLOURS["yellow"]
        with self.assertRaisesRegex(ValueError, "not requested") as raised:
            assess(Image.fromarray(scattered))
        self.assertGreater(raised.exception.palette_metrics["unrequested_chromatic_ratio"], .05)

    def test_saturated_tonal_derivative_keeps_requested_family_for_named_and_hex_colour(self):
        pigment = (45, 150, 80)
        lit_pigment = (59, 226, 19)
        for primary in ("green", "#2d9650"):
            with self.subTest(primary=primary):
                result = validate_palette(blocks(pigment, "purple", lit_pigment),
                                          primary, "purple", mode="dominant", quality_result={})
                self.assertLess(result["unrequested_chromatic_ratio"], .02)
                self.assertGreater(result["primary_ratio"], .6)

    def test_close_pigment_direction_keeps_shaded_tones_for_named_and_hex_colour(self):
        for primary in ("green", "#2d9650"):
            with self.subTest(primary=primary):
                result = validate_palette(blocks((45, 150, 80), "cream", (48, 116, 44)),
                                          primary, "cream", mode="dominant", quality_result={})
                self.assertLess(result["unrequested_chromatic_ratio"], .02)
                self.assertGreater(result["primary_ratio"], .6)

    def test_distributed_requested_transitions_remain_bounded_without_role_credit(self):
        pixels = np.asarray(blocks(*(["green"] * 50 + ["cream"] * 50))).copy()
        for x in range(4, 124, 12):
            pixels[16:112, x:x + 4] = (162, 195, 146)
        result = validate_palette(Image.fromarray(pixels), "green", "cream",
                                  mode="dominant", quality_result={})
        self.assertGreater(result["requested_palette_blend_ratio"], .12)
        self.assertLess(result["unrequested_chromatic_ratio"], .02)
        self.assertLess(result["primary_ratio"] + result["secondary_ratio"], .90)

    def test_bounded_adjacent_pigment_rendering_is_credited_to_requested_family(self):
        for primary in ("green", "#2d9650", "rgb(45, 150, 80)"):
            with self.subTest(primary=primary):
                result = validate_palette(patterned_rendering((99, 145, 71)), primary, "cream",
                                          mode="dominant", quality_result={})
                self.assertLess(result["off_palette_ratio"], .05)
                self.assertGreaterEqual(result["primary_ratio"], .70)
                self.assertGreater(result["secondary_ratio"], .20)

    def test_unrelated_colours_do_not_gain_fragmented_pigment_allowance(self):
        for third in ("blue", "magenta", "yellow"):
            with self.subTest(third=third), self.assertRaisesRegex(ValueError, "not requested"):
                validate_palette(patterned_rendering(NAMED_COLOURS[third]), "green", "cream",
                                 mode="dominant", quality_result={})
        with self.assertRaisesRegex(ValueError, "not requested"):
            validate_palette(blocks("green", (99, 145, 71), "cream"), "green", "cream",
                             mode="dominant", quality_result={})

    def test_adjacent_rendering_does_not_change_strict_or_presence_rules(self):
        with self.assertRaisesRegex(ValueError, "not requested"):
            validate_palette(patterned_rendering((99, 145, 71)), "green", "cream",
                             mode="strict", quality_result={})
        pixels = np.full((176, 128, 3), (99, 145, 71), dtype=np.uint8)
        pixels[::12, :] = NAMED_COLOURS["cream"]
        pixels[:, ::64] = NAMED_COLOURS["green"]
        with self.assertRaisesRegex(ValueError, "not requested"):
            validate_palette(Image.fromarray(pixels), "green", "cream",
                             mode="dominant", quality_result={})

    def test_explicit_strict_palette_retains_stricter_gate(self):
        with self.assertRaisesRegex(ValueError, "not requested"):
            assess(blocks("blue", "red", BLUE_SHADE, RED_SHADE), mode="strict")


if __name__ == "__main__":
    unittest.main()
