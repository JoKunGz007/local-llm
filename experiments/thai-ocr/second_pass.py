"""Tools for a second, independent read of the answer key (D-006). Everything it touches is real data:
printed values go to the reviewer's context only; results go to gitignored ground_truth/.

  python second_pass.py tiles   <subject> <i> <j> <tile_dir>  # cut images into tiles; print field names + format masks (blind)
  python second_pass.py show    <subject> <i> <j>             # print drafted values (non-blind)
  python second_pass.py compare <subject> <readings.json>     # {"<row>": {field: value}} vs draft: print mismatches only
"""
import json
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
IMAGES = HERE.parents[1] / "data" / "receipts_sample"
FOLDER = {"slips": "", "cards": "line", "seven": "7-11", "lineman": "food_delivery/lineman"}
SKIP = {"file", "unsure", "qr_reference"}


def load(subject):
    path = HERE / "ground_truth" / f"{subject}.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def fields(row):
    return [k for k in row if k not in SKIP and not k.startswith("_")]


def mask(v):
    """Show a value's shape, not its content: digits -> 9, Thai -> ก, Latin -> a/A."""
    if v is None:
        return "null"
    if not isinstance(v, str):
        return type(v).__name__
    lines = v.split("\n")
    m = re.sub(r"[0-9]", "9", lines[0])
    m = re.sub(r"[฀-๿]", "ก", m)
    m = re.sub(r"[a-z]", "a", m)
    m = re.sub(r"[A-Z]", "A", m)
    m = re.sub(r"ก{3,}", "ก…", m)[:60]
    return m + (f"   ({len(lines)} lines, one per line)" if len(lines) > 1 else "")


def norm(v):
    return re.sub(r"\s+", " ", str(v)).strip() if v not in (None, "") else ""


cmd, subject = sys.argv[1], sys.argv[2]
rows = load(subject)

if cmd == "tiles":
    i, j, out = int(sys.argv[3]), int(sys.argv[4]), Path(sys.argv[5])
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    cut = {}
    for n in range(i, min(j, len(rows))):
        r = rows[n]
        if r["file"] not in cut:
            im = Image.open(IMAGES / FOLDER[subject] / r["file"]).convert("RGB")
            w, h = im.size
            step, names, top = (1000 if w > 800 else 1300), [], 0
            while True:
                name = f"{n:02d}_{len(names)}.png"
                im.crop((0, top, w, min(h, top + step))).save(out / name)
                names.append(name)
                if top + step >= h:
                    break
                top += step - 80
            cut[r["file"]] = names
        same = [m for m in range(len(rows)) if rows[m]["file"] == r["file"]]
        print(f"row {n}  tiles {cut[r['file']]}" + (f"  (image shared by rows {same})" if len(same) > 1 else ""))
        for k in fields(r):
            print(f"   {k}: {mask(r[k])}")
elif cmd == "show":
    for n in range(int(sys.argv[3]), min(int(sys.argv[4]), len(rows))):
        print(n, json.dumps({k: rows[n][k] for k in ["file", *fields(rows[n]), "unsure"] if k in rows[n]}, ensure_ascii=False))
elif cmd == "compare":
    reads = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    same = diff = 0
    for n, got in sorted(reads.items(), key=lambda x: int(x[0])):
        r = rows[int(n)]
        for k in fields(r):
            if k not in got:
                continue
            if norm(got[k]) == norm(r[k]):
                same += 1
            else:
                diff += 1
                print(f"row {n} {k}\n   draft: {r[k]!r}\n   read:  {got[k]!r}")
    print(f"{same} fields agree, {diff} differ")
else:
    sys.exit(__doc__)
