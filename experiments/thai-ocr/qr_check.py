"""Check each slip's hand-read reference against the reference in its QR code.

Writes `qr_reference` into ground_truth/slips.jsonl and prints only match counts and file names,
never values. QR grammar (finance repo D-053): nested EMVCo TLV, tag 00 holds inner tag 02 = reference.
"""
import json
import os
import tempfile
from pathlib import Path

import cv2

HERE = Path(__file__).parent
TRUTH = HERE / "ground_truth" / "slips.jsonl"
IMAGES = HERE.parents[1] / "data" / "receipts_sample"


def tlv(s: str) -> dict[str, str]:
    """Parse EMVCo 2-digit tag/length TLV string; return {} on malformed input."""
    if not isinstance(s, str) or not s:
        return {}
    out, i = {}, 0
    while i < len(s):
        if i + 4 > len(s):
            return {}
        tag, len_str = s[i : i + 2], s[i + 2 : i + 4]
        if not (tag.isascii() and tag.isdigit() and len_str.isascii() and len_str.isdigit()):
            return {}
        n = int(len_str)
        if i + 4 + n > len(s):
            return {}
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


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def main() -> None:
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

    write_jsonl_atomic(TRUTH, rows)
    print(f"match {len(match)}  differ {len(differ)}  unread {len(unread)}  of {len(rows)}")
    for name in differ:
        print("differ:", name)
    for name in unread:
        print("unread:", name)


if __name__ == "__main__":
    main()
