"""Unit tests for the synthetic OCR generator, training config and value-free diagnostics.

All inputs are synthetic; no real receipts, OCR outputs or ground-truth files are touched.
Runs on Windows without WSL, Cairo or Paddle because synth_gen loads native libs lazily.
"""
import random
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import diag_ocr
import synth_gen


def _word(text, left=0, top=0, right=None, bottom=None):
    if right is None:
        right = left + max(10, 10 * len(text))
    if bottom is None:
        bottom = top + 20
    return {"text": text, "left": left, "top": top, "right": right, "bottom": bottom}


class TestSynthGen(unittest.TestCase):
    def test_imports_cleanly_without_native_libs(self):
        self.assertIs(synth_gen._NATIVE, None)
        self.assertTrue(callable(synth_gen._load_native_libs))
        self.assertTrue(callable(synth_gen.render_crop))
        self.assertTrue(callable(synth_gen.render_chevron_crop))
        self.assertTrue(callable(synth_gen.plan_text_params))
        self.assertTrue(callable(synth_gen.plan_chevron_params))
        self.assertTrue(callable(synth_gen.compute_ink_crop_geometry))

    def test_fmt_money_no_three_decimal_digits(self):
        rng = random.Random(1234)
        pattern = re.compile(r"^(?:\d{1,3}(?:,\d{3})*|\d+)\.\d{2}$")
        for _ in range(500):
            val = synth_gen.fmt_money(rng)
            self.assertNotRegex(val, r"0\.00[1-9]")
            self.assertRegex(val, pattern)
        self.assertEqual(synth_gen.fmt_money(rng, zero_bias=1.0), "0.00")

    def test_cat0_emits_literal_00n_tax_flags(self):
        rng = random.Random(4242)
        exact = 0
        flags = set()
        bad = 0
        for _ in range(2000):
            s = synth_gen.gen_string(rng, 0)
            if s == "0.00N":
                exact += 1
            if re.search(r"0\.00[1-9]", s):
                bad += 1
            for flag in ("0.00T", "0.00B"):
                if flag in s:
                    flags.add(flag)
        self.assertGreaterEqual(exact, 100)
        self.assertTrue("0.00T" in flags or "0.00B" in flags)
        self.assertEqual(bad, 0)

    def test_v4_2_pools_and_fonts_restored(self):
        self.assertEqual(synth_gen.CAT_WEIGHTS, (22, 20, 22, 13, 16, 10))
        self.assertEqual(len(synth_gen.FONTS), 18)
        self.assertEqual(len(synth_gen.MONO_FONTS), 5)
        self.assertEqual(len(synth_gen.THAI_ITEMS), 86)
        self.assertEqual(len(synth_gen.THAI_MODS), 24)
        self.assertEqual(len(synth_gen.THAI_PLACES), 32)
        self.assertEqual(len(synth_gen.ENG_WORDS_N), 88)
        self.assertEqual(len(synth_gen.PAYMENT_PHRASES), 91)
        self.assertEqual(len(synth_gen.BANK_SLIP_LABELS), 42)
        self.assertEqual(len(synth_gen.THAI_SARA_E_CONTRAST), 50)
        self.assertEqual(len(synth_gen.THAI_UU_VS_U_CONTRAST), 50)
        self.assertEqual(len(synth_gen.THAI_TALL_MARKS), 41)
        self.assertIn("Leelawadee UI", synth_gen.FONT_POOL)
        self.assertIn("Tahoma", synth_gen.FONT_POOL)
        self.assertIn("Consolas", synth_gen.MONO_POOL)
        self.assertIn("Courier New", synth_gen.MONO_POOL)

        rng = random.Random(20261242)
        found_seven = False
        for _ in range(300):
            if "7-Eleven" in synth_gen.gen_string(rng, 1):
                found_seven = True
                break
        self.assertTrue(found_seven)

        rng = random.Random(20261242)
        seen_net = False
        seen_true = False
        for _ in range(2000):
            txt = synth_gen.gen_string(rng, 2)
            if re.fullmatch(r"ยอดสุทธิ \d+ ชิ้น(?: [\d,]+\.\d{2})?", txt):
                seen_net = True
            if txt == "ทรูวอลเล็ท7App":
                seen_true = True
            if seen_net and seen_true:
                break
        self.assertTrue(seen_net)
        self.assertTrue(seen_true)

    def test_plan_text_params_invariants(self):
        rng = random.Random(555)
        always_zero = [
            (0, "Order details"),
            (1, "Order details"),
            (3, "a b"),
            (4, "x y"),
            (5, "x y"),
            (0, "สาขา"),
            (1, "สาขา"),
            (2, "ทรู"),
            (3, "ที่"),
            (4, "วันที่"),
            (5, "ที่"),
            (2, "12.50"),
            (2, "7-Eleven"),
            (3, "7-Eleven"),
            (4, "7-Eleven"),
            (5, "7-Eleven"),
        ]
        for cat, txt in always_zero:
            for _ in range(20):
                params = synth_gen.plan_text_params(rng, cat, txt)
                self.assertEqual(params["ls_pango"], 0, (cat, txt))

        ls_pos = 0
        for _ in range(200):
            if synth_gen.plan_text_params(rng, 0, "12.50")["ls_pango"] > 0:
                ls_pos += 1
        self.assertGreater(ls_pos, 0)
        ls_pos = 0
        for _ in range(300):
            if synth_gen.plan_text_params(rng, 1, "Coupon")["ls_pango"] > 0:
                ls_pos += 1
        self.assertGreater(ls_pos, 0)

        rng2 = random.Random(888)
        zero_count = 0
        for _ in range(400):
            params = synth_gen.plan_text_params(rng2, 1, "7-Eleven")
            if params["ls_pango"] == 0:
                zero_count += 1
            self.assertGreaterEqual(params["x_scale"], 0.78)
            self.assertLessEqual(params["x_scale"], 1.24)
        frac_zero = zero_count / 400
        self.assertGreaterEqual(frac_zero, 0.55)
        self.assertLessEqual(frac_zero, 0.90)

        for i in range(300):
            cat = i % 6
            params = synth_gen.plan_text_params(rng, cat, "Order details")
            pad = params["pad"]
            self.assertIsInstance(pad, tuple)
            self.assertEqual(len(pad), 4)
            for v in pad:
                self.assertIsInstance(v, int)
            top, bot, left, right = pad
            self.assertGreaterEqual(top, 2)
            self.assertLessEqual(top, 6)
            self.assertGreaterEqual(bot, 0)
            self.assertLessEqual(bot, 4)
            self.assertGreaterEqual(left, 1)
            self.assertLessEqual(left, 5)
            self.assertGreaterEqual(right, 1)
            self.assertLessEqual(right, 5)
            self.assertIsInstance(params["font_pt"], int)
            self.assertGreaterEqual(params["font_pt"], 17)
            self.assertLessEqual(params["font_pt"], 29)
            for key in ("fg", "bg"):
                self.assertEqual(len(params[key]), 3)
                for c in params[key]:
                    self.assertGreaterEqual(c, 0)
                    self.assertLessEqual(c, 255)

    def test_compute_ink_crop_geometry_tight_ink(self):
        geom = synth_gen.compute_ink_crop_geometry(
            2, 14, 80, 18, 0, 0, 84, 46, 1.0, (3, 2, 2, 2)
        )
        self.assertEqual(geom["crop_h"], 21)
        self.assertEqual(geom["dst_h"], 26)
        self.assertEqual(geom["crop_w"], 83)
        self.assertLess(geom["dst_h"], 46)

        scaled = synth_gen.compute_ink_crop_geometry(
            2, 14, 80, 18, 0, 0, 84, 46, 1.25, (3, 2, 2, 2)
        )
        self.assertEqual(scaled["crop_w"], geom["crop_w"])
        self.assertEqual(scaled["dst_w"], int(round(geom["crop_w"] * 1.25)) + 4)
        self.assertEqual(scaled["dst_h"], geom["dst_h"])

    def test_pick_colors_covers_modes(self):
        rng = random.Random(31337)
        light = tint = colored = dark = 0
        colored_palette = {
            (15, 130, 65),
            (195, 35, 35),
            (25, 90, 180),
            (78, 42, 132),
            (80, 80, 85),
        }
        tint_palette = {
            (235, 245, 238),
            (234, 242, 252),
            (242, 244, 247),
            (252, 248, 234),
            (246, 240, 250),
        }
        for _ in range(500):
            fg, bg = synth_gen.pick_colors(rng)
            self.assertEqual(len(fg), 3)
            self.assertEqual(len(bg), 3)
            for c in (*fg, *bg):
                self.assertIsInstance(c, int)
                self.assertGreaterEqual(c, 0)
                self.assertLessEqual(c, 255)
            if bg in tint_palette:
                tint += 1
            elif fg in colored_palette:
                colored += 1
            elif bg[0] <= 45 and fg[0] >= 220:
                dark += 1
            elif fg[0] == fg[1] == fg[2] and bg[0] >= 238:
                light += 1
        self.assertGreater(light, 0)
        self.assertGreater(tint, 0)
        self.assertGreater(colored, 0)
        self.assertGreater(dark, 0)

    def test_plan_chevron_params(self):
        rng = random.Random(777)
        chars = set()
        modes = set()
        for _ in range(400):
            spec = synth_gen.plan_chevron_params(rng)
            chars.add(spec["char"])
            modes.add(spec["mode"])
            self.assertIn(spec["char"], ("<", ">"))
            self.assertEqual(spec["text"], spec["char"])
            for rgb in (spec["fg"], spec["bg"]):
                self.assertEqual(len(rgb), 3)
                for c in rgb:
                    self.assertIsInstance(c, int)
                    self.assertGreaterEqual(c, 0)
                    self.assertLessEqual(c, 255)
            if spec["mode"] == "drawn":
                self.assertGreaterEqual(spec["dst_h"], 36)
                self.assertLessEqual(spec["dst_h"], 68)
                self.assertEqual(spec["dst_w"], max(24, int(round(spec["dst_h"] * spec["ar"]))))
                ratio = spec["dst_w"] / spec["dst_h"]
                self.assertGreaterEqual(ratio, 0.68)
                self.assertLessEqual(ratio, 1.15)
                self.assertGreater(spec["chev_h"], 0)
                self.assertGreater(spec["chev_w"], 0)
                self.assertGreater(spec["stroke_w"], 0)
                self.assertIn(spec["cap"], (0, 1, 2))
                self.assertIn(spec["join"], (0, 1))
                for key in ("chev_h", "chev_w", "cx", "cy", "stroke_w", "cap", "join"):
                    self.assertIn(key, spec)
            else:
                self.assertEqual(spec["mode"], "font")
                self.assertIn(spec["font"], synth_gen.FONT_POOL)
                self.assertIsInstance(spec["font_pt"], int)
                self.assertGreaterEqual(spec["font_pt"], 20)
                self.assertLessEqual(spec["font_pt"], 34)
                self.assertGreaterEqual(spec["x_scale"], 0.85)
                self.assertLessEqual(spec["x_scale"], 1.20)
                self.assertEqual(spec["ls_pango"], 0)
                pad = spec["pad"]
                self.assertIsInstance(pad, tuple)
                self.assertEqual(len(pad), 4)
                for v in pad:
                    self.assertIsInstance(v, int)
                self.assertGreaterEqual(pad[0], 4)
                self.assertLessEqual(pad[0], 12)
                self.assertGreaterEqual(pad[1], 4)
                self.assertLessEqual(pad[1], 12)
                self.assertGreaterEqual(pad[2], 6)
                self.assertLessEqual(pad[2], 14)
                self.assertGreaterEqual(pad[3], 6)
                self.assertLessEqual(pad[3], 14)
        self.assertEqual(chars, {"<", ">"})
        self.assertEqual(modes, {"drawn", "font"})

    def test_plan_split_tasks_and_cli_fail_closed(self):
        allowed = set("0123456789.N-Eleven ")
        tasks = synth_gen._plan_split_tasks(Path("out"), "train", 12, 2, 20261242, allowed)
        self.assertEqual(sum(1 for t in tasks if t[0] == "chev"), 2)
        for t in tasks:
            if t[0] == "text":
                self.assertLessEqual(len(t[2]), 25)
                self.assertTrue(all(ch in allowed for ch in t[2]))
        with self.assertRaises(ValueError):
            synth_gen._plan_split_tasks(Path("out"), "train", 5, 6, 1, None)
        with self.assertRaises(SystemExit) as ctx:
            synth_gen.main(["--dict", "nonexistent_dict_file_xyz.txt", "--train", "1", "--val", "0", "--chev-train", "0", "--chev-val", "0"])
        self.assertNotEqual(ctx.exception.code, 0)


class TestDiagOcr(unittest.TestCase):
    def test_decimal_splits_intact_and_split_classes(self):
        pages = [
            [_word("25.00"), _word("0.001"), _word("0.00")],
            [_word("25"), _word("."), _word("00")],
            [_word("25."), _word("00")],
            [_word("25"), _word(".50")],
            [_word("0.OON")],
        ]
        counts = diag_ocr.count_decimal_splits(pages)
        self.assertEqual(counts["norm_price"], 2)
        self.assertEqual(counts["zero_00n"], 0)
        self.assertEqual(counts["oon"], 1)
        self.assertEqual(counts["lone_dot"], 1)
        self.assertEqual(counts["trail_dot"], 1)
        self.assertEqual(counts["lead_dot"], 1)

    def test_decimal_splits_commas_00n_and_oon(self):
        counts = diag_ocr.count_decimal_splits(
            [[
                _word("0.00N"),
                _word("1,250.00"),
                _word(".00N"),
                _word("0.OON"),
                _word("0.001"),
            ]]
        )
        self.assertEqual(counts["norm_price"], 2)
        self.assertEqual(counts["zero_00n"], 1)
        self.assertEqual(counts["lead_dot"], 1)
        self.assertEqual(counts["oon"], 1)

    def test_seven_headers_exact_vs_corrupt(self):
        self.assertEqual(
            diag_ocr.count_seven_headers([[_word("7-Eleven")]]),
            {"exact_7_eleven": 1, "other": 0},
        )
        self.assertEqual(
            diag_ocr.count_seven_headers([[_word("17-Eleven")]]),
            {"exact_7_eleven": 0, "other": 1},
        )
        self.assertEqual(
            diag_ocr.count_seven_headers([[_word("7-Eleveท")]]),
            {"exact_7_eleven": 0, "other": 1},
        )

    def test_net_and_payment_classes(self):
        expected = "ทรูวอลเล็ท"

        def page(pay_text, net_text="ยอดสุทธิ 3 ชิ้น 35.00"):
            return [_word(net_text, top=0), _word(pay_text, top=40)]

        pages = [
            (page("ทรูวอลเล็ท"), expected),
            (page("ทรูวอลLล็ท"), expected),
            (page("ทรุวอลเล็ท"), expected),
            (page("เงินสด", net_text="ยอดสุทธิ 3 ชิ้น35.00"), expected),
        ]
        counts = diag_ocr.count_net_and_payment(pages)
        self.assertEqual(counts["pay_exact"], 1)
        self.assertEqual(counts["e_to_L"], 1)
        self.assertEqual(counts["uu_to_u"], 1)
        self.assertEqual(counts["pay_other"], 1)
        self.assertEqual(counts["net_ok"], 3)
        self.assertEqual(counts["net_glued"], 1)

    def test_net_and_payment_no_false_positive_substring(self):
        pages = [
            ([_word("ยอดสุทธิ 3 ชิ้น 35.00", top=0), _word("CALL", top=40)], "ALL"),
        ]
        counts = diag_ocr.count_net_and_payment(pages)
        self.assertEqual(counts["pay_exact"], 0)
        self.assertEqual(counts["e_to_L"], 0)
        self.assertEqual(counts["uu_to_u"], 0)
        self.assertEqual(counts["pay_other"], 1)

    def test_net_and_payment_combined_e_and_uu_confusions(self):
        pages = [
            ([
                _word("ยอดสุทธิ 3 ชิ้น 35.00", top=0),
                _word("ทรุวอลLล็ท", top=40),
            ], "ทรูวอลเล็ท"),
        ]
        counts = diag_ocr.count_net_and_payment(pages)
        self.assertEqual(counts["e_to_L"], 1)
        self.assertEqual(counts["uu_to_u"], 1)
        self.assertEqual(counts["pay_other"], 0)

    def test_net_and_payment_exact_with_trailing_amount(self):
        expected = "ทรูวอลเล็ท7App 35.00"
        pages = [([_word(expected, top=40)], expected)]
        counts = diag_ocr.count_net_and_payment(pages)
        self.assertEqual(counts["pay_exact"], 1)

    def test_lm_chevron_classes(self):
        def page(left_text, order_left=80, has_order=True):
            words = []
            if left_text is not None:
                words.append(_word(left_text, left=order_left - 20, right=order_left - 5))
            if has_order:
                words.append(_word("Order", left=order_left, right=order_left + 50))
                words.append(_word("details", left=order_left + 55, right=order_left + 120))
            return words

        pages = [
            page("<"),
            page("L"),
            page(None),
            page("Call"),
            [_word("Something else")],
        ]
        counts = diag_ocr.count_lm_chevrons(pages)
        self.assertEqual(counts["ltgt"], 1)
        self.assertEqual(counts["upper1"], 1)
        self.assertEqual(counts["none"], 1)
        self.assertEqual(counts["other"], 1)
        self.assertEqual(counts["noOrder"], 1)

    def test_lm_chevron_prefers_order_details_anchor(self):
        pages = [
            [
                _word("L", left=75, top=0, right=95),
                _word("Order", left=100, top=0, right=150),
                _word("No.", left=155, top=0, right=180),
                _word("<", left=75, top=40, right=95),
                _word("Order", left=100, top=40, right=150),
                _word("details", left=155, top=40, right=220),
            ],
            [
                _word("L", left=75, top=0, right=95),
                _word("Order No.", left=100, top=0, right=190),
                _word("<", left=75, top=40, right=95),
                _word("Order details", left=100, top=40, right=220),
            ],
        ]
        counts = diag_ocr.count_lm_chevrons(pages)
        self.assertEqual(counts["ltgt"], 2)
        self.assertEqual(counts["upper1"], 0)

    def test_lm_chevron_missing_or_zero_height_coords_fail_closed(self):
        pages = [
            [{"text": "<"}, {"text": "Order"}, {"text": "details"}],
            [
                {"text": "<", "left": 0, "top": 10, "right": 10, "bottom": 10},
                {"text": "Order", "left": 20, "top": 10, "right": 60, "bottom": 10},
            ],
        ]
        counts = diag_ocr.count_lm_chevrons(pages)
        self.assertEqual(counts["ltgt"], 0)
        self.assertEqual(counts["none"], 2)


if __name__ == "__main__":
    unittest.main()
