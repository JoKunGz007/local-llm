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

    def test_plan_text_params_letter_spacing_invariant(self):
        multiword_ls = 0
        thai_ls = 0
        ascii_single_ls = 0
        for i in range(500):
            cat = i % 6
            rng = random.Random(1000 + i)
            txt = synth_gen.gen_string(rng, cat)
            params = synth_gen.plan_text_params(rng, cat, txt)
            self.assertGreaterEqual(params["ls_pango"], 0.0)
            self.assertGreaterEqual(params["font_pt"], 17.0)
            self.assertLessEqual(params["font_pt"], 29.0)
            if " " in txt and params["ls_pango"] > 0:
                multiword_ls += 1
            if not synth_gen.is_pure_ascii(txt) and params["ls_pango"] > 0:
                thai_ls += 1
            if (
                txt
                and " " not in txt
                and synth_gen.is_pure_ascii(txt)
                and params["ls_pango"] > 0
            ):
                ascii_single_ls += 1
        self.assertEqual(multiword_ls, 0)
        self.assertEqual(thai_ls, 0)
        self.assertGreater(ascii_single_ls, 0)

    def test_gen_string_covers_seven_header_and_net_units(self):
        rng = random.Random(20261242)
        found_seven = False
        for _ in range(300):
            if "7-Eleven" in synth_gen.gen_string(rng, 1):
                found_seven = True
                break
        self.assertTrue(found_seven)

        rng = random.Random(20261243)
        found_net = False
        for _ in range(400):
            txt = synth_gen.gen_string(rng, 2)
            if re.fullmatch(r"ยอดสุทธิ \d+ ชิ้น(?: \d+\.\d{2})?", txt):
                found_net = True
                break
        self.assertTrue(found_net)

        rng = random.Random(20261244)
        for _ in range(300):
            val = synth_gen.fmt_money(rng)
            self.assertRegex(val, r"^(?:0\.00\d|\d+\.\d{2})$")
        for _ in range(50):
            self.assertRegex(synth_gen.fmt_money(rng, zero_bias=1.0), r"^0\.00\d$")
        seen_zero_line = False
        for _ in range(400):
            if re.search(r"0\.00\d", synth_gen.gen_string(rng, 0)):
                seen_zero_line = True
                break
        self.assertTrue(seen_zero_line)

    def test_plan_chevron_params(self):
        rng = random.Random(777)
        chars = set()
        modes = set()
        for _ in range(200):
            spec = synth_gen.plan_chevron_params(rng)
            chars.add(spec["char"])
            modes.add(spec["mode"])
            self.assertIn(spec["char"], ("<", ">"))
            self.assertEqual(spec["text"], spec["char"])
            if spec["mode"] == "drawn":
                self.assertGreaterEqual(spec["dst_h"], 36)
                self.assertLessEqual(spec["dst_h"], 68)
                self.assertEqual(spec["dst_w"], max(24, round(spec["dst_h"] * spec["ar"])))
                ratio = spec["dst_w"] / spec["dst_h"]
                self.assertGreaterEqual(ratio, 0.68)
                self.assertLessEqual(ratio, 1.15)
                for key in ("chev_h", "chev_w", "cx", "cy", "stroke_w", "cap", "join"):
                    self.assertIn(key, spec)
            else:
                self.assertEqual(spec["mode"], "font")
                self.assertIn("font", spec)
        self.assertEqual(chars, {"<", ">"})
        self.assertEqual(modes, {"drawn", "font"})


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
