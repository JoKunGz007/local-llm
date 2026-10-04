"""Check each slip's hand-read reference against the reference in its QR code.

Writes `qr_reference` into ground_truth/slips.jsonl and prints only match counts and file names,
never values. QR grammar (finance repo D-053): nested EMVCo TLV, tag 00 holds inner tag 02 = reference.
"""
import json
from pathlib import Path

import cv2

HERE = Path(__file__).parent
TRUTH = HERE / "ground_truth" / "slips.jsonl"
IMAGES = HERE.parents[1] / "data" / "receipts_sample"


def tlv(s: str) -> dict[str, str]:
    out, i = {}, 0
    while i + 4 <= len(s):
        tag, n = s[i : i + 2], int(s[i + 2 : i + 4])
        out[tag] = s[i + 4 : i + 4 + n]
        i += 4 + n
    return out


def decode(path: Path) -> str | None:
    img = cv2.imread(str(path))
    det = cv2.QRCodeDetector()
    for scale in (1, 2):
        im = img if scale == 1 else cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        text, _, _ = det.detectAndDecode(im)
        if text:
            return text
    return None


rows = [json.loads(line) for line in TRUTH.read_text(encoding="utf-8").splitlines() if line.strip()]
match, differ, unread = [], [], []
for row in rows:
    payload = decode(IMAGES / row["file"])
    ref = tlv(tlv(payload).get("00", "")).get("02") if payload else None
    row["qr_reference"] = ref
    if ref is None:
        unread.append(row["file"])
    elif ref == row["reference"]:
        match.append(row["file"])
    else:
        differ.append(row["file"])

TRUTH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
print(f"match {len(match)}  differ {len(differ)}  unread {len(unread)}  of {len(rows)}")
for name in differ:
    print("differ:", name)
for name in unread:
    print("unread:", name)
