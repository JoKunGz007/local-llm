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
          "receipt_no", "net", "subtotal", "tid", "order_no", "datetime", "food", "delivery_fee", "total"}
# fields the finance app actually reads from OCR text: lib/slip-ocr.ts reads only the amount and the
# printed date; the reference comes from the slip's QR and accounts are never read (checked 2026-10-04)
APP = {"slips": {"amount", "date"}}


def norm(s: str) -> str:
    # casefold: the key masks account digits as both x and X, and case never decides a value here
    return re.sub(r"[\s,฿]", "", s).casefold()


def pieces(field, value):
    # multi-line fields are scored line by line; each line's money figure must appear
    if "\n" in value or field in ("items", "discounts", "dishes"):
        return [re.findall(r"\d[\d,]*\.\d\d", line)[-1] for line in value.split("\n") if re.search(r"\d\.\d\d", line)]
    return [value]


for engine in sys.argv[1:]:
    print(f"\n{engine}  (proxy: value appears in the image's text)")
    print(f"  {'subject':8} {'all fields':>14} {'digit fields':>14} {'app fields':>14}")
    for subject, fields in FIELDS.items():
        found = total = dfound = dtotal = afound = atotal = 0
        missing_files = 0
        for line in (HERE / "ground_truth" / f"{subject}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            path = HERE / "out" / engine / subject / f"{row['file']}.json"
            if not path.exists():
                missing_files += 1
                continue
            text = norm("".join(w["text"] for w in json.loads(path.read_text(encoding="utf-8"))))
            for f in fields:
                if not row.get(f):
                    continue
                for piece in pieces(f, row[f]):
                    hit = norm(piece) in text
                    found += hit; total += 1
                    if f in DIGITS:
                        dfound += hit; dtotal += 1
                    if f in APP.get(subject, ()):
                        afound += hit; atotal += 1
        pct = lambda a, b: f"{a}/{b} {100 * a / b:3.0f}%" if b else "-"
        extra = f"  ({missing_files} rows without output)" if missing_files else ""
        print(f"  {subject:8} {pct(found, total):>14} {pct(dfound, dtotal):>14} {pct(afound, atotal):>14}{extra}")
