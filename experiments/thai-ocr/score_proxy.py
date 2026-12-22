"""Rough early score: does each answer-key value appear in an engine's text for that image?

This is a PROXY, not the real measure. The real measure runs the finance app's own parsers over
out/<engine>/ (that script lives in the finance repo, D-113). A value can be present here and still
be unparseable there, e.g. when it is merged into the wrong line.

Usage: python score_proxy.py easyocr [paddle ...]
Prints counts only, never values.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
FIELDS = {
    "slips": ["date", "time", "reference", "from_account", "to_account", "amount", "fee"],
    "cards": ["amount", "balance", "own_account", "date", "time", "counterparty"],
    "seven": ["date", "time", "receipt_no", "store_code", "items", "subtotal", "discounts", "net", "units", "tid", "r_line"],
    "lineman": ["order_no", "datetime", "dishes", "food", "delivery_fee", "discounts", "total"],
}
# fields a field-level measure cares about most: the digits
DIGITS = {"amount", "fee", "balance", "date", "time", "reference", "from_account", "to_account", "own_account",
          "receipt_no", "net", "subtotal", "units", "tid", "order_no", "datetime", "food", "delivery_fee", "total"}
# fields the finance app actually reads from OCR text: lib/slip-ocr.ts reads only the amount and the
# printed date; the reference comes from the slip's QR and accounts are never read (checked 2026-10-04)
APP = {"slips": {"amount", "date"}}

_AMOUNT_RE = re.compile(r"(?:-\s*[฿$]?\s*)?\d[\d,]*\.\d\d")


def norm(s: str) -> str:
    # casefold: the key masks account digits as both x and X, and case never decides a value here;
    # keep space and newline boundaries so separate tokens/lines do not merge into false matches.
    cleaned = re.sub(r"[,฿]", "", s).replace("\r\n", "\n").replace("\r", "\n").casefold()
    return "\n".join(re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n"))


def join_words(words: list[dict]) -> str:
    """Reconstruct OCR text preserving word (' ') and line ('\\n') boundaries."""
    parts = []
    prev = None
    for w in words:
        txt = w.get("text", "")
        if not txt:
            continue
        if prev is not None:
            if "top" in w and "bottom" in w and "top" in prev and "bottom" in prev:
                mid_y = (w["top"] + w["bottom"]) / 2
                prev_mid_y = (prev["top"] + prev["bottom"]) / 2
                same_line = prev["top"] <= mid_y <= prev["bottom"] or w["top"] <= prev_mid_y <= w["bottom"]
                parts.append(" " if same_line else "\n")
            else:
                parts.append(" ")
        parts.append(txt)
        prev = w
    return "".join(parts)


def pieces(field, value, skipped=None):
    # multi-line fields are scored line by line; each line's money figure must appear
    if "\n" in value or field in ("items", "discounts", "dishes"):
        out = []
        for line in value.split("\n"):
            if not line.strip():
                continue
            matches = _AMOUNT_RE.findall(line)
            if matches:
                out.append(re.sub(r"\s+", "", matches[-1]))
            elif skipped is not None:
                skipped.append(line)
        return out
    return [value]


def score_subject(engine: str, subject: str, fields: list[str], base_dir: Path = HERE) -> dict:
    found = total = dfound = dtotal = afound = atotal = 0
    missing_files = 0
    skipped_lines: list[str] = []
    for line in (base_dir / "ground_truth" / f"{subject}.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        path = base_dir / "out" / engine / subject / f"{row['file']}.json"
        if not path.exists():
            missing_files += 1
            continue
        text = norm(join_words(json.loads(path.read_text(encoding="utf-8"))))
        for f in fields:
            if not row.get(f):
                continue
            for piece in pieces(f, row[f], skipped=skipped_lines):
                hit = norm(piece) in text
                found += hit
                total += 1
                if f in DIGITS:
                    dfound += hit
                    dtotal += 1
                if f in APP.get(subject, ()):
                    afound += hit
                    atotal += 1
    return {
        "found": found,
        "total": total,
        "dfound": dfound,
        "dtotal": dtotal,
        "afound": afound,
        "atotal": atotal,
        "missing_files": missing_files,
        "skipped_lines": len(skipped_lines),
    }


def main(argv: list[str] | None = None) -> None:
    engines = sys.argv[1:] if argv is None else argv
    pct = lambda a, b: f"{a}/{b} {100 * a / b:3.0f}%" if b else "-"
    for engine in engines:
        print(f"\n{engine}  (proxy: value appears in the image's text)")
        print(f"  {'subject':8} {'all fields':>14} {'digit fields':>14} {'app fields':>14}")
        for subject, fields in FIELDS.items():
            s = score_subject(engine, subject, fields)
            extra = ""
            if s["missing_files"]:
                extra += f"  ({s['missing_files']} rows without output)"
            if s["skipped_lines"]:
                extra += f"  ({s['skipped_lines']} lines skipped, no \\d.\\d\\d)"
            print(
                f"  {subject:8} {pct(s['found'], s['total']):>14} "
                f"{pct(s['dfound'], s['dtotal']):>14} {pct(s['afound'], s['atotal']):>14}{extra}"
            )


if __name__ == "__main__":
    main()
