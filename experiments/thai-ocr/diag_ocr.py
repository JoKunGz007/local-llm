"""Value-free diagnostics for thai-ocr OCR run outputs.

Usage: python experiments/thai-ocr/diag_ocr.py <out_tag> [<out_tag> ...]
Reads experiments/thai-ocr/out/<tag>/{seven,lineman_dec2026}/*.json and
ground_truth/seven.jsonl. Prints only counts and char-confusion class totals;
never prints raw OCR text or ground-truth strings.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

_PRICE_RE = re.compile(r"^[\d,]+\.\d{2}N?$")
_ZERO_00N_RE = re.compile(r"^0\.00N$")
_OON_RE = re.compile(r"OO")
_TRAIL_DOT_RE = re.compile(r"^\d+\.$")
_LEAD_DOT_RE = re.compile(r"^\.\d{2}N?$")
_SQUASH_RE = re.compile(r"[\s\u200b]+")
_NET_OK_RE = re.compile(r"^ยอดสุทธิ\s*\d+\s*ช\S{0,2}น(?=\s)")
_ORDER_RE = re.compile(r"\bOrder\b")
_TRAIL_EXPECTED_AMOUNT_RE = re.compile(r"\s*[\d,]+\.\d{2}\s*$")
_TRAIL_LINE_AMOUNT_RE = re.compile(r"[\d,]+\.?\s*\.?\d{2}$")


def count_decimal_splits(word_lists: list[list[dict]]) -> dict:
    """Count intact prices and split-decimal failure classes across pages."""
    out = {k: 0 for k in ("norm_price", "zero_00n", "oon", "lone_dot", "trail_dot", "lead_dot")}
    for words in word_lists:
        for w in words:
            t = (w.get("text") or "").strip()
            if not t:
                continue
            if _ZERO_00N_RE.fullmatch(t):
                out["zero_00n"] += 1
            if _PRICE_RE.fullmatch(t):
                out["norm_price"] += 1
            out["oon"] += len(_OON_RE.findall(t))
            if t == ".":
                out["lone_dot"] += 1
            elif _TRAIL_DOT_RE.fullmatch(t):
                out["trail_dot"] += 1
            elif _LEAD_DOT_RE.fullmatch(t):
                out["lead_dot"] += 1
    return out


def count_seven_headers(word_lists: list[list[dict]]) -> dict:
    """Count pages with an exact '7-Eleven' header word vs all other pages."""
    exact = other = 0
    for words in word_lists:
        if any((w.get("text") or "").strip() == "7-Eleven" for w in words):
            exact += 1
        else:
            other += 1
    return {"exact_7_eleven": exact, "other": other}


def _squash(s: str) -> str:
    return _SQUASH_RE.sub("", s or "")


def group_lines(words: list[dict]) -> list[list[dict]]:
    """Group words into y-aligned lines; without coordinates keep input as one line."""
    if not words:
        return []
    try:
        entries = []
        for idx, w in enumerate(words):
            top = float(w["top"])
            bottom = float(w["bottom"])
            left = float(w.get("left", 0.0))
            entries.append((top, left, idx, w, bottom, max(0.0, bottom - top)))
    except (KeyError, TypeError, ValueError):
        return [list(words)]
    entries.sort(key=lambda item: (item[0], item[1], item[2]))
    lines: list[dict] = []
    for top, left, idx, w, bottom, h in entries:
        cy = (top + bottom) / 2.0
        placed = None
        for line in lines:
            members = line["members"]
            ln_cy = line["cy_sum"] / len(members)
            ln_h = line["h_sum"] / len(members)
            ref_h = min(h, ln_h) if h > 0 and ln_h > 0 else max(h, ln_h)
            if abs(cy - ln_cy) <= max(8.0, ref_h * 0.6):
                placed = line
                break
        if placed is None:
            placed = {"members": [], "cy_sum": 0.0, "h_sum": 0.0}
            lines.append(placed)
        placed["members"].append((left, top, idx, w))
        placed["cy_sum"] += cy
        placed["h_sum"] += h
    result = []
    for line in lines:
        members = sorted(line["members"], key=lambda item: (item[0], item[1], item[2]))
        result.append([item[3] for item in members])
    return result


def _line_no_ws(line: list[dict]) -> str:
    return _SQUASH_RE.sub("", "".join((w.get("text") or "").strip() for w in line))


def _line_text(line: list[dict]) -> str:
    return " ".join((w.get("text") or "").strip() for w in line).strip()


def count_net_and_payment(pages_with_expected: list[tuple[list[dict], str]]) -> dict:
    """Classify payment matches and net-units lines per page; values stay in memory."""
    out = {
        "pay_exact": 0,
        "e_to_L": 0,
        "uu_to_u": 0,
        "pay_other": 0,
        "net_ok": 0,
        "net_glued": 0,
    }
    for words, expected in pages_with_expected:
        lines = group_lines(words)
        stripped_expected = _TRAIL_EXPECTED_AMOUNT_RE.sub("", expected or "").strip()
        exp_sq = _squash(stripped_expected)
        if not exp_sq:
            continue
        line_heads = [
            _TRAIL_LINE_AMOUNT_RE.sub("", _line_no_ws(line)) for line in lines
        ]
        if any(head == exp_sq for head in line_heads):
            out["pay_exact"] += 1
        else:
            exp_chars = set(exp_sq)
            threshold = max(3, len(exp_chars) - 3)
            best_head = None
            best_shared = -1
            for head in line_heads:
                if len(head) < 4:
                    continue
                shared = len(set(head) & exp_chars)
                if shared > best_shared:
                    best_shared = shared
                    best_head = head
            if best_head is not None and best_shared >= threshold:
                e_hit = "L" in best_head and "เ" in exp_sq
                u_hit = (
                    "\u0e38" in best_head
                    and "\u0e39" in exp_sq
                    and "\u0e39" not in best_head
                )
                if e_hit:
                    out["e_to_L"] += 1
                if u_hit:
                    out["uu_to_u"] += 1
                if not (e_hit or u_hit):
                    out["pay_other"] += 1
            else:
                out["pay_other"] += 1
        line_texts = [_line_text(line) for line in lines]
        if any(_NET_OK_RE.search(t) for t in line_texts):
            out["net_ok"] += 1
        elif any("ยอดสุทธิ" in t for t in line_texts):
            out["net_glued"] += 1
    return out


def _same_line(a: dict, b: dict) -> bool:
    try:
        top = max(float(a["top"]), float(b["top"]))
        bot = min(float(a["bottom"]), float(b["bottom"]))
        ha = float(a["bottom"]) - float(a["top"])
        hb = float(b["bottom"]) - float(b["top"])
    except (KeyError, TypeError, ValueError):
        return False
    min_h = min(ha, hb)
    if min_h <= 0:
        return False
    return (bot - top) >= 0.4 * min_h


def _left_of(a: dict, b: dict) -> bool:
    try:
        return float(a.get("right", 0.0)) <= float(b.get("left", 0.0)) + 4.0
    except (TypeError, ValueError):
        return False


def _find_order_anchor(words: list[dict]):
    first = None
    for w in words:
        text = w.get("text") or ""
        m = _ORDER_RE.search(text)
        if not m:
            continue
        if first is None:
            first = (w, m)
        if "details" in text[m.end():].lower():
            return w, m
        for other in words:
            if other is w:
                continue
            if (
                "details" in (other.get("text") or "").lower()
                and _same_line(w, other)
                and _left_of(w, other)
            ):
                return w, m
    if first is not None:
        return first
    return None, None


def _classify_chevron(words: list[dict]) -> str:
    target, match = _find_order_anchor(words)
    if target is None:
        return "noOrder"

    prefix = (target.get("text") or "")[:match.start()].strip()
    if prefix:
        if prefix in ("<", ">"):
            return "ltgt"
        if re.fullmatch(r"[A-Z]", prefix):
            return "upper1"

    left = []
    for w in words:
        if w is target:
            continue
        text = (w.get("text") or "").strip()
        if text and _same_line(w, target) and _left_of(w, target):
            left.append(w)
    if not left:
        return "none"
    try:
        closest = max(left, key=lambda x: float(x.get("right", 0.0)))
    except (TypeError, ValueError):
        closest = left[-1]
    text = (closest.get("text") or "").strip()
    if text in ("<", ">"):
        return "ltgt"
    if re.fullmatch(r"[A-Z]", text):
        return "upper1"
    return "other"


def count_lm_chevrons(word_lists: list[list[dict]]) -> dict:
    """Classify the glyph left of 'Order' on each LINE MAN page."""
    out = {k: 0 for k in ("ltgt", "upper1", "none", "other", "noOrder")}
    for words in word_lists:
        out[_classify_chevron(words)] += 1
    return out


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _seven_pages(tag_dir: Path) -> list[tuple[list[dict], str]]:
    gt_path = HERE / "ground_truth" / "seven.jsonl"
    pages: list[tuple[list[dict], str]] = []
    if not gt_path.is_file():
        return pages
    for line in gt_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        expected = ""
        for key in ("payment", "payment_method", "payment_method_name", "pay", "method"):
            val = row.get(key)
            if isinstance(val, str) and val.strip():
                expected = val
                break
        files = row.get("file") or row.get("files") or []
        if isinstance(files, str):
            files = [files]
        for fname in files:
            path = tag_dir / "seven" / f"{fname}.json"
            if path.is_file():
                pages.append((_load_json(path), expected))
    return pages


def _all_pages(folder: Path) -> list[list[dict]]:
    if not folder.is_dir():
        return []
    pages = []
    for path in sorted(folder.glob("*.json")):
        if path.name == "timing.json":
            continue
        try:
            pages.append(_load_json(path))
        except (OSError, ValueError):
            continue
    return pages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Value-free OCR diagnostics (counts only)")
    parser.add_argument("tags", nargs="+", help="out/<tag> directory names to diagnose")
    args = parser.parse_args(argv)
    for tag in args.tags:
        tag_dir = HERE / "out" / tag
        seven_pages = _seven_pages(tag_dir)
        seven_words = [words for words, _ in seven_pages]
        lm_pages = _all_pages(tag_dir / "lineman_dec2026")
        splits = count_decimal_splits(seven_words)
        headers = count_seven_headers(seven_words)
        netpay = count_net_and_payment(
            [(words, expected) for words, expected in seven_pages if (expected or "").strip()]
        )
        chev = count_lm_chevrons(lm_pages)
        print(
            f"{tag}  seven_pages={len(seven_words)}  "
            f"headers exact_7_eleven={headers['exact_7_eleven']} other={headers['other']}  "
            f"prices norm_price={splits['norm_price']} zero_00n={splits['zero_00n']} oon={splits['oon']} "
            f"lone_dot={splits['lone_dot']} trail_dot={splits['trail_dot']} lead_dot={splits['lead_dot']}  "
            f"payment pay_exact={netpay['pay_exact']} e_to_L={netpay['e_to_L']} "
            f"uu_to_u={netpay['uu_to_u']} pay_other={netpay['pay_other']}  "
            f"net net_ok={netpay['net_ok']} net_glued={netpay['net_glued']}  "
            f"lm_pages={len(lm_pages)}  chevrons ltgt={chev['ltgt']} upper1={chev['upper1']} "
            f"none={chev['none']} other={chev['other']} noOrder={chev['noOrder']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
