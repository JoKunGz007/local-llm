"""Unit tests for thai-ocr helper scripts (synthetic inputs only; never touches real data)."""
import contextlib
import fractions
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError:  # system python may not have paddle/numpy installed
    np = None

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ocr_run
import qr_check
import score_proxy
import second_pass


class _ArrayLike:
    """Minimal sequence whose bool() raises ValueError like numpy.ndarray."""

    def __init__(self, items):
        self._items = list(items)

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        return self._items[idx]

    def __iter__(self):
        return iter(self._items)

    def __bool__(self):
        raise ValueError("The truth value of an array with more than one element is ambiguous")


class TestOcrRun(unittest.TestCase):
    def test_split_word_boxes_basic(self):
        words = ocr_run.split_word_boxes("Total 125.00 THB", 10, 20, 170, 40)
        self.assertEqual([w["text"] for w in words], ["Total", "125.00", "THB"])
        for w in words:
            self.assertEqual(set(w.keys()), {"text", "left", "top", "right", "bottom"})
            self.assertEqual(w["top"], 20)
            self.assertEqual(w["bottom"], 40)
            self.assertGreaterEqual(w["left"], 10)
            self.assertLessEqual(w["right"], 170)
            self.assertLess(w["left"], w["right"])
        for prev, curr in zip(words, words[1:]):
            self.assertLessEqual(prev["right"], curr["left"])

    def test_split_word_boxes_edge_cases(self):
        self.assertEqual(ocr_run.split_word_boxes("   \t ", 10, 20, 100, 40), [])
        single = ocr_run.split_word_boxes("125.00", 10, 20, 100, 40)
        self.assertEqual(single, [{"text": "125.00", "left": 10, "top": 20, "right": 100, "bottom": 40}])
        narrow = ocr_run.split_word_boxes("aa bb cc", 0, 0, 5, 10)
        self.assertEqual([w["text"] for w in narrow], ["aa", "bb", "cc"])
        for prev, curr in zip(narrow, narrow[1:]):
            self.assertLess(prev["left"], prev["right"])
            self.assertLessEqual(prev["right"], curr["left"])
        self.assertLess(narrow[-1]["left"], narrow[-1]["right"])
        self.assertLessEqual(narrow[-1]["right"], 5)

    def test_box_floor_ceil_and_scale(self):
        b = ocr_run.box([[10.9, 20.9], [50.1, 40.1]], scale=1.0)
        self.assertEqual((b["left"], b["top"], b["right"], b["bottom"]), (10, 20, 51, 41))
        b_scaled = ocr_run.box([[21.8, 41.8], [100.2, 80.2]], scale=2.0)
        self.assertEqual(
            (b_scaled["left"], b_scaled["top"], b_scaled["right"], b_scaled["bottom"]),
            (10, 20, 51, 41),
        )

    def test_box_1d_numbers_real_and_ndarray_like(self):
        box_1d = _ArrayLike([fractions.Fraction(10, 1), fractions.Fraction(20, 1), fractions.Fraction(50, 1), fractions.Fraction(40, 1)])
        b = ocr_run.box(box_1d)
        self.assertEqual(b, {"left": 10, "top": 20, "right": 50, "bottom": 40})
        self.assertEqual(ocr_run.box([10, 20.5, 50, 40.2]), {"left": 10, "top": 20, "right": 50, "bottom": 41})
        if np is not None:
            for dtype in (np.int32, np.int64, np.float32):
                arr = np.array([10, 20, 50, 40], dtype=dtype)
                self.assertEqual(ocr_run.box(arr), {"left": 10, "top": 20, "right": 50, "bottom": 40})

    def test_paddle_word_extraction_native_fallback_and_conf(self):
        res_native = {
            "rec_texts": ["Total 125.00", "low conf"],
            "rec_polys": [
                [[10, 20], [170, 20], [170, 40], [10, 40]],
                [[10, 50], [170, 50], [170, 70], [10, 70]],
            ],
            "rec_scores": [0.95, 0.30],
            "text_word": [["Total", " ", "125.00"], ["low", " ", "conf"]],
            "text_word_region": [
                [
                    [[10, 20], [60, 20], [60, 40], [10, 40]],
                    [[60, 20], [70, 20], [70, 40], [60, 40]],
                    [[70, 20], [170, 20], [170, 40], [70, 40]],
                ],
                [
                    [[10, 50], [50, 50], [50, 70], [10, 70]],
                    [[50, 50], [60, 50], [60, 70], [50, 70]],
                    [[60, 50], [170, 50], [170, 70], [60, 70]],
                ],
            ],
        }
        words = ocr_run.extract_paddle_words(res_native, scale=1.0, word_split=True, min_conf=0.5)
        self.assertEqual([w["text"] for w in words], ["Total", "125.00"])
        self.assertEqual(words[0], {"text": "Total", "left": 10, "top": 20, "right": 60, "bottom": 40})

        res_line = {
            "rec_texts": ["Total 125.00 THB"],
            "rec_polys": [[[10, 20], [170, 20], [170, 40], [10, 40]]],
            "rec_scores": [0.9],
        }
        split_words = ocr_run.extract_paddle_words(res_line, scale=1.0, word_split=True, min_conf=0.0)
        self.assertEqual([w["text"] for w in split_words], ["Total", "125.00", "THB"])
        legacy_words = ocr_run.extract_paddle_words(res_line, scale=1.0, word_split=False, min_conf=0.0)
        self.assertEqual(legacy_words, [{"text": "Total 125.00 THB", "left": 10, "top": 20, "right": 170, "bottom": 40}])

    def test_paddle_word_extraction_ndarray_and_1d_boxes_with_none(self):
        # ndarray-like text_word_region raising ValueError on bool()
        res_ndarray = {
            "rec_texts": ["Total 125.00"],
            "rec_polys": [[[10, 20], [170, 20], [170, 40], [10, 40]]],
            "rec_scores": [0.95],
            "text_word": [["Total", " ", "125.00"]],
            "text_word_region": _ArrayLike(
                [_ArrayLike([[10, 20, 60, 40], [60, 20, 70, 40], [70, 20, 170, 40]])]
            ),
        }
        words = ocr_run.extract_paddle_words(res_ndarray, scale=1.0, word_split=True, min_conf=0.0)
        self.assertEqual(
            words,
            [
                {"text": "Total", "left": 10, "top": 20, "right": 60, "bottom": 40},
                {"text": "125.00", "left": 70, "top": 20, "right": 170, "bottom": 40},
            ],
        )

        # text_word_boxes fallback containing 1D Real boxes and a None entry
        res_boxes_none = {
            "rec_texts": ["Total 125.00", "Fallback line"],
            "rec_polys": [
                [[10, 20], [170, 20], [170, 40], [10, 40]],
                [[10, 50], [170, 50], [170, 70], [10, 70]],
            ],
            "rec_scores": [0.95, 0.90],
            "text_word": [["Total", " ", "125.00"], ["Fallback", "line"]],
            "text_word_region": None,
            "text_word_boxes": [
                [
                    _ArrayLike([fractions.Fraction(10, 1), fractions.Fraction(20, 1), fractions.Fraction(60, 1), fractions.Fraction(40, 1)]),
                    [60, 20, 70, 40],
                    [70, 20, 170, 40],
                ],
                None,
            ],
        }
        words_boxes = ocr_run.extract_paddle_words(res_boxes_none, scale=1.0, word_split=True, min_conf=0.0)
        self.assertEqual([w["text"] for w in words_boxes], ["Total", "125.00", "Fallback", "line"])
        if np is not None:
            res_real_np = {
                "rec_texts": ["Total 125.00"],
                "rec_polys": [np.array([[10, 20], [170, 20], [170, 40], [10, 40]], dtype=np.int32)],
                "rec_scores": np.array([0.95], dtype=np.float32),
                "text_word": [["Total", " ", "125.00"]],
                "text_word_region": np.array([[[10, 20, 60, 40], [60, 20, 70, 40], [70, 20, 170, 40]]], dtype=np.int32),
            }
            np_words = ocr_run.extract_paddle_words(res_real_np, scale=1.0, word_split=True, min_conf=0.0)
            self.assertEqual([w["text"] for w in np_words], ["Total", "125.00"])

    def test_easyocr_word_extraction_split_legacy_and_conf(self):
        raw = [
            ([[10, 20], [170, 20], [170, 40], [10, 40]], "Total 125.00 THB", 0.9),
            ([[10, 50], [100, 50], [100, 70], [10, 70]], "Noise", 0.2),
        ]
        split_words = ocr_run.extract_easyocr_words(raw, word_split=True, min_conf=0.5)
        self.assertEqual([w["text"] for w in split_words], ["Total", "125.00", "THB"])
        legacy_words = ocr_run.extract_easyocr_words(raw, word_split=False, min_conf=0.5)
        self.assertEqual(legacy_words, [{"text": "Total 125.00 THB", "left": 10, "top": 20, "right": 170, "bottom": 40}])

    def test_resume_merges_timing_and_aligns_warmup(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "paddle"
            out.mkdir(parents=True)
            existing = {
                "device": "cpu",
                "peak_vram_mb": None,
                "subjects": {
                    "slips": {"images": 5, "median_s": 0.4, "max_s": 0.8},
                },
                "words": {
                    "slips": 50,
                },
            }
            (out / "timing.json").write_text(json.dumps(existing), encoding="utf-8")
            (out / "slips").mkdir()
            (out / "slips" / "s1.jpg.json").write_text("[]", encoding="utf-8")

            items = [
                ("slips", Path("s1.jpg")),
                ("cards", Path("c1.jpg")),
                ("cards", Path("c2.jpg")),
                ("cards", Path("c3.jpg")),
            ]

            def fake_read(p):
                return [{"text": "w", "left": 0, "top": 0, "right": 10, "bottom": 10}] * 4

            summary, words_map = ocr_run.run_images(
                items=items,
                out=out,
                read_fn=fake_read,
                resume=True,
                device="cpu",
                peak_vram_fn=lambda: None,
            )
            saved = json.loads((out / "timing.json").read_text(encoding="utf-8"))
            self.assertIn("slips", saved["subjects"])
            self.assertEqual(saved["subjects"]["slips"]["images"], 5)
            self.assertEqual(saved["words"]["slips"], 50)
            self.assertEqual(saved["subjects"]["cards"]["images"], 3)
            self.assertEqual(saved["words"]["cards"], 12)
            self.assertEqual(summary["cards"]["images"], words_map["cards"] // 4)

            # Resuming when all images already exist preserves existing timing.json without wiping
            ocr_run.run_images(
                items=items,
                out=out,
                read_fn=fake_read,
                resume=True,
                device="cpu",
                peak_vram_fn=lambda: None,
            )
            saved_again = json.loads((out / "timing.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_again, saved)

    def test_resume_merges_existing_subject_and_skips_single_warmup(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "paddle"
            (out / "slips").mkdir(parents=True)
            existing = {
                "device": "cpu",
                "peak_vram_mb": None,
                "subjects": {"slips": {"images": 5, "median_s": 0.4, "max_s": 0.8}},
                "words": {"slips": 50},
            }
            (out / "timing.json").write_text(json.dumps(existing), encoding="utf-8")
            (out / "slips" / "s1.jpg.json").write_text("[]", encoding="utf-8")

            def fake_read(p):
                return [{"text": "w", "left": 0, "top": 0, "right": 10, "bottom": 10}] * 4

            # n_new == 1 for existing subject (first image is warmup): do not blend 2.5s warmup into median_s/max_s
            with mock.patch("ocr_run.time.perf_counter", side_effect=[0.0, 2.5]):
                summary1, words1 = ocr_run.run_images(
                    items=[("slips", Path("s1.jpg")), ("slips", Path("s2.jpg"))],
                    out=out,
                    read_fn=fake_read,
                    resume=True,
                    device="cpu",
                    peak_vram_fn=lambda: None,
                )
            self.assertEqual(summary1["slips"]["images"], 6)
            self.assertEqual(words1["slips"], 54)
            self.assertEqual(summary1["slips"]["median_s"], 0.4)
            self.assertEqual(summary1["slips"]["max_s"], 0.8)

            # n_new == 3 for existing subject: first is warmup (2.5s), next two are 0.6s -> approximate merge labeled
            with mock.patch("ocr_run.time.perf_counter", side_effect=[0.0, 2.5, 3.0, 3.6, 4.0, 4.6]):
                summary2, words2 = ocr_run.run_images(
                    items=[
                        ("slips", Path("s1.jpg")),
                        ("slips", Path("s2.jpg")),
                        ("slips", Path("s3.jpg")),
                        ("slips", Path("s4.jpg")),
                        ("slips", Path("s5.jpg")),
                    ],
                    out=out,
                    read_fn=fake_read,
                    resume=True,
                    device="cpu",
                    peak_vram_fn=lambda: None,
                )
            self.assertEqual(summary2["slips"]["images"], 9)
            self.assertEqual(words2["slips"], 66)
            # (0.4 * 6 + 0.6 * 3) / 9 = 0.4666 -> 0.47
            self.assertEqual(summary2["slips"]["median_s"], 0.47)
            self.assertEqual(summary2["slips"]["max_s"], 0.8)
            self.assertTrue(summary2["slips"].get("median_approx"))

    def test_parse_crop_pad(self):
        self.assertEqual(ocr_run.parse_crop_pad(""), (0, 0, 0))
        self.assertEqual(ocr_run.parse_crop_pad("0"), (0, 0, 0))
        self.assertEqual(ocr_run.parse_crop_pad("4"), (4, 4, 0))
        self.assertEqual(ocr_run.parse_crop_pad("4,2"), (4, 2, 0))
        self.assertEqual(ocr_run.parse_crop_pad("4, 2, 1"), (4, 2, 1))
        for bad in ("-1,2,0", "4,-2", "1,2,3,4", "abc"):
            with self.assertRaises(ValueError):
                ocr_run.parse_crop_pad(bad)

    def test_pad_quad_for_crop_clamps_and_preserves_rot90(self):
        if np is None:
            self.skipTest("numpy not installed")
        # Axis-aligned quad near top edge: top clamps to 0, bottom expands +2, original untouched
        quad = [[10.0, 2.0], [110.0, 2.0], [110.0, 22.0], [10.0, 22.0]]
        padded, rot = ocr_run.pad_quad_for_crop(quad, pad_top=4, pad_bot=2, pad_x=0, h_img=100, w_img=200)
        self.assertFalse(rot)
        self.assertEqual(quad[0][1], 2.0)  # caller input not mutated
        self.assertEqual(padded[0].tolist(), [10.0, 0.0])
        self.assertEqual(padded[1].tolist(), [110.0, 0.0])
        self.assertEqual(padded[2].tolist(), [110.0, 24.0])
        self.assertEqual(padded[3].tolist(), [10.0, 24.0])

        # Narrow digit box (10x12, ratio 1.2 < 1.5): adding vertical padding (20/10=2.0) must NOT trigger rot90
        narrow = [[20.0, 20.0], [30.0, 20.0], [30.0, 32.0], [20.0, 32.0]]
        _, rot_narrow = ocr_run.pad_quad_for_crop(narrow, pad_top=4, pad_bot=4, pad_x=0, h_img=100, w_img=100)
        self.assertFalse(rot_narrow)

        # Truly vertical box (10x20, ratio 2.0 >= 1.5) still sets rot90=True
        tall = [[20.0, 20.0], [30.0, 20.0], [30.0, 40.0], [20.0, 40.0]]
        _, rot_tall = ocr_run.pad_quad_for_crop(tall, pad_top=4, pad_bot=2, pad_x=0, h_img=100, w_img=100)
        self.assertTrue(rot_tall)

    def test_attach_paddle_crop_pad(self):
        class DummyCropper:
            det_box_type = "quad"

        class DummyInner:
            def __init__(self):
                self._crop_by_polys = DummyCropper()

        class DummyPipe:
            def __init__(self):
                self._pipeline = DummyInner()

        class DummyOCR:
            def __init__(self):
                self.paddlex_pipeline = DummyPipe()

        dummy = DummyOCR()
        orig = dummy.paddlex_pipeline._pipeline._crop_by_polys
        self.assertFalse(ocr_run.attach_paddle_crop_pad(dummy, 0, 0, 0))
        self.assertIs(dummy.paddlex_pipeline._pipeline._crop_by_polys, orig)

        self.assertTrue(ocr_run.attach_paddle_crop_pad(dummy, 4, 2, 0))
        wrapped = dummy.paddlex_pipeline._pipeline._crop_by_polys
        self.assertIsInstance(wrapped, ocr_run._PaddedCropByPolys)
        self.assertIs(wrapped.orig, orig)
        self.assertEqual((wrapped.pad_top, wrapped.pad_bot, wrapped.pad_x), (4, 2, 0))


class TestSecondPass(unittest.TestCase):
    def test_mask_blind_digits_and_multiline(self):
        m25 = second_pass.mask("1" * 25)
        m26 = second_pass.mask("1" * 26)
        self.assertEqual(m25, m26)
        self.assertNotIn("25", m25)
        self.assertNotIn("26", m26)

        m_two = second_pass.mask("a\nb")
        m_four = second_pass.mask("1\n2\n3\n4")
        self.assertEqual(m_two, m_four)
        self.assertNotIn("2 lines", m_two)
        self.assertNotIn("4 lines", m_four)
        self.assertEqual(second_pass.mask(None), "null")

    def test_norm_preserves_newlines_and_none_vs_empty(self):
        self.assertNotEqual(second_pass.norm("a\nb"), second_pass.norm("a b"))
        self.assertNotEqual(second_pass.norm(None), second_pass.norm(""))
        self.assertEqual(second_pass.norm("  a   b \r\n  c  "), "a b\nc")

    def test_truth_path_prefers_draft(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            gt = base / "ground_truth"
            gt.mkdir()
            (gt / "slips.jsonl").write_text('{"file": "main.jpg"}\n', encoding="utf-8")
            self.assertEqual(second_pass.truth_path("slips", base=base).name, "slips.jsonl")
            (gt / "slips.draft.jsonl").write_text('{"file": "draft.jpg"}\n', encoding="utf-8")
            self.assertEqual(second_pass.truth_path("slips", base=base).name, "slips.draft.jsonl")

    def test_compare_flags_missing_keys(self):
        rows = [{"file": "a.jpg", "amount": "10.00", "date": "2026-01-01"}]
        reads = {"0": {"amount": "10.00"}}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            same, diff, missing = second_pass.compare_readings(rows, reads)
        out = buf.getvalue()
        self.assertEqual((same, diff, missing), (1, 0, 1))
        self.assertIn("MISSING", out)
        self.assertIn("date", out)


class TestScoreProxy(unittest.TestCase):
    def test_pieces_preserves_negative_sign(self):
        self.assertEqual(score_proxy.pieces("discounts", "Discount -10.00"), ["-10.00"])
        self.assertEqual(score_proxy.pieces("discounts", "Discount - 10.00"), ["-10.00"])
        got = score_proxy.pieces("discounts", "Item-10.00\n-฿25.50")
        self.assertEqual(got, ["-10.00", "-฿25.50"])
        self.assertEqual([score_proxy.norm(p) for p in got], ["-10.00", "-25.50"])

    def test_pieces_tracks_skipped_lines_lacking_amount(self):
        skipped = []
        got = score_proxy.pieces("items", "Free delivery\nItem A 25.00\nNotes only", skipped=skipped)
        self.assertEqual(got, ["25.00"])
        self.assertEqual(len(skipped), 2)

    def test_units_in_digits(self):
        self.assertIn("units", score_proxy.DIGITS)

    def test_boundary_preservation_prevents_cross_word_join(self):
        words = [
            {"text": "10", "left": 0, "top": 0, "right": 20, "bottom": 10},
            {"text": "00", "left": 25, "top": 0, "right": 45, "bottom": 10},
            {"text": "20", "left": 0, "top": 20, "right": 20, "bottom": 30},
            {"text": "50", "left": 0, "top": 40, "right": 20, "bottom": 50},
        ]
        joined = score_proxy.norm(score_proxy.join_words(words))
        self.assertNotIn("1000", joined)
        self.assertNotIn("2050", joined)
        self.assertIn("10 00", joined)
        self.assertIn("20\n50", joined)

    def test_score_subject_reports_skipped_and_digits(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "ground_truth").mkdir()
            (base / "out" / "mockeng" / "seven").mkdir(parents=True)
            gt_row = {"file": "r1.jpg", "units": "3", "items": "No price line\nCoffee 45.00", "discounts": "Disc -5.00"}
            (base / "ground_truth" / "seven.jsonl").write_text(json.dumps(gt_row) + "\n", encoding="utf-8")
            ocr_words = [
                {"text": "3", "left": 0, "top": 0, "right": 10, "bottom": 10},
                {"text": "Coffee", "left": 0, "top": 20, "right": 40, "bottom": 30},
                {"text": "45.00", "left": 50, "top": 20, "right": 90, "bottom": 30},
                {"text": "Disc", "left": 0, "top": 40, "right": 30, "bottom": 50},
                {"text": "-5.00", "left": 40, "top": 40, "right": 80, "bottom": 50},
            ]
            (base / "out" / "mockeng" / "seven" / "r1.jpg.json").write_text(json.dumps(ocr_words), encoding="utf-8")
            res = score_proxy.score_subject("mockeng", "seven", ["units", "items", "discounts"], base_dir=base)
            self.assertEqual(res["found"], 3)
            self.assertEqual(res["total"], 3)
            self.assertEqual(res["dfound"], 1)
            self.assertEqual(res["dtotal"], 1)
            self.assertEqual(res["skipped_lines"], 1)


class TestQrCheck(unittest.TestCase):
    def test_tlv_malformed_returns_empty_without_exception(self):
        self.assertEqual(qr_check.tlv("00XXbad"), {})
        self.assertEqual(qr_check.tlv("0099abc"), {})
        self.assertEqual(qr_check.tlv("0002abX"), {})
        self.assertEqual(qr_check.tlv(""), {})
        self.assertEqual(qr_check.tlv("00120002ab0202cd"), {"00": "0002ab0202cd"})
        self.assertEqual(qr_check.tlv(qr_check.tlv("00120002ab0202cd")["00"]).get("02"), "cd")

    def test_write_jsonl_atomic(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "slips.jsonl"
            qr_check.write_jsonl_atomic(target, [{"file": "a.jpg", "qr_reference": "REF1"}])
            self.assertEqual(json.loads(target.read_text(encoding="utf-8").strip()), {"file": "a.jpg", "qr_reference": "REF1"})

            with mock.patch("qr_check.os.replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    qr_check.write_jsonl_atomic(target, [{"file": "b.jpg"}])
            # Original content remains untouched and temp file was cleaned up
            self.assertEqual(json.loads(target.read_text(encoding="utf-8").strip()), {"file": "a.jpg", "qr_reference": "REF1"})
            self.assertEqual([p.name for p in Path(tmp).iterdir()], ["slips.jsonl"])


if __name__ == "__main__":
    unittest.main()
