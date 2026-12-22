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


def truth_path(subject: str, base: Path | None = None) -> Path:
    gt_dir = (base or HERE) / "ground_truth"
    draft = gt_dir / f"{subject}.draft.jsonl"
    return draft if draft.exists() else gt_dir / f"{subject}.jsonl"


def load(subject: str, base: Path | None = None):
    path = truth_path(subject, base=base)
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def fields(row):
    return [k for k in row if k not in SKIP and not k.startswith("_")]


def mask(v):
    """Return a blind coarse placeholder without leaking digit, character, or line counts."""
    if v is None:
        return "null"
    if not isinstance(v, str):
        return type(v).__name__
    if "\n" in v:
        return "<multiline>"
    stripped = v.strip()
    if not stripped:
        return "<empty>"
    if re.fullmatch(r"[0-9]+", stripped):
        return "<digits>"
    return "<text>"


def norm(v):
    """Normalize horizontal whitespace while preserving line breaks and None vs empty string."""
    if v is None:
        return None
    lines = [
        re.sub(r"[^\S\n]+", " ", line).strip()
        for line in str(v).replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    return "\n".join(line for line in lines if line)


def compare_readings(rows, reads) -> tuple[int, int, int]:
    same = diff = missing = 0
    for n, got in sorted(reads.items(), key=lambda x: int(x[0])):
        r = rows[int(n)]
        for k in fields(r):
            if k not in got:
                missing += 1
                print(f"row {n} {k} MISSING")
                continue
            if norm(got[k]) == norm(r[k]):
                same += 1
            else:
                diff += 1
                print(f"row {n} {k}\n   draft: {r[k]!r}\n   read:  {got[k]!r}")
    print(f"{same} fields agree, {diff} differ, {missing} missing")
    return same, diff, missing


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    if len(args) < 2:
        sys.exit(__doc__)
    cmd, subject = args[0], args[1]
    rows = load(subject)

    if cmd == "tiles":
        i, j, out = int(args[2]), int(args[3]), Path(args[4])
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
        for n in range(int(args[2]), min(int(args[3]), len(rows))):
            print(n, json.dumps({k: rows[n][k] for k in ["file", *fields(rows[n]), "unsure"] if k in rows[n]}, ensure_ascii=False))
    elif cmd == "compare":
        reads = json.loads(Path(args[2]).read_text(encoding="utf-8"))
        compare_readings(rows, reads)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
