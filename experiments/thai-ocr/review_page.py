"""Build a local review page: each screenshot beside its drafted answers, for the owner to check.

Usage: python review_page.py slips|cards|seven|lineman [field,field]
With fields given, the page shows only those (written to <subject>_<fields>_review.html).
Reads ground_truth/<subject>.jsonl, writes ground_truth/<subject>_review.html (both gitignored).
The page's "Download" button saves the checked answers as <subject>.checked.json.
Keyboard: A ticks every field on the current screenshot and moves on; rows with `unsure` fields come first.
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
IMAGES = HERE.parents[1] / "data" / "receipts_sample"
SKIP = {"file", "unsure", "qr_reference"}
FOLDER = {"slips": "", "cards": "line", "seven": "7-11", "lineman": "food_delivery/lineman"}

subject = sys.argv[1]
only = sys.argv[2].split(",") if len(sys.argv) > 2 else []
tag = subject + ("_" + "_".join(only) if only else "")
truth = HERE / "ground_truth" / f"{subject}.jsonl"
page = HERE / "ground_truth" / f"{tag}_review.html"
rows = [json.loads(line) for line in truth.read_text(encoding="utf-8").splitlines() if line.strip()]
for row in rows:
    row["_img"] = Path(os.path.relpath(IMAGES / FOLDER[subject] / row["file"], page.parent)).as_posix()

HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Review: SUBJECT</title>
<style>
body{font:15px system-ui,sans-serif;margin:0;background:#f4f4f5;color:#111}
header{position:sticky;top:0;background:#fff;border-bottom:1px solid #ddd;padding:10px 16px;display:flex;gap:16px;align-items:center;z-index:1;flex-wrap:wrap}
.keys{color:#555;font-size:13px}kbd{border:1px solid #bbb;border-bottom-width:2px;border-radius:3px;padding:0 4px;font-size:12px;background:#fafafa}
.card{display:flex;gap:20px;background:#fff;margin:16px;padding:16px;border-radius:8px;align-items:flex-start;border:3px solid transparent;scroll-margin-top:70px}
.card.cur{border-color:#2563eb}.card.done{background:#f3fbf4}.card.done.cur{border-color:#16a34a}
.card img{max-height:80vh;max-width:45vw;border:1px solid #ddd;cursor:zoom-in}
.card img.big{max-height:none;max-width:none;cursor:zoom-out}
table{border-collapse:collapse}td{padding:4px 8px;vertical-align:middle}
input[type=text],textarea{font:inherit;width:26em;padding:3px 5px}textarea{font-size:13px}
tr.ok input[type=text],tr.ok textarea{background:#e7f7ea}input[type=text]:read-only,textarea:read-only{cursor:default}input:not([readonly])[type=text],textarea:not([readonly]){outline:2px solid #2563eb}
tr.doubt td:first-child{color:#b45309;font-weight:600}tr.doubt:not(.ok) input[type=text],tr.doubt:not(.ok) textarea{background:#fff4e0;outline:2px solid #f59e0b}
.qr{color:#15803d;font-size:12px}.flag{color:#b45309;font-size:13px;margin-left:8px}h3{margin:0 0 8px}
button{font:inherit;padding:6px 14px}.all{margin-top:10px;background:#16a34a;color:#fff;border:0;border-radius:5px}
</style></head><body>
<header><b>SUBJECT</b><span id="progress"></span>
<span class="keys"><kbd>A</kbd> all correct &amp; next &nbsp; <kbd>J</kbd>/<kbd>K</kbd> or <kbd>&darr;</kbd>/<kbd>&uarr;</kbd> next/prev &nbsp; <kbd>U</kbd> untick card &nbsp; double-click a field to edit (editing ticks it), <kbd>Esc</kbd> to finish</span>
<span style="flex:1"></span><button onclick="save()">Download checked answers</button></header>
<main id="main"></main>
<script>
let rows = DATA; const skip = SKIP, only = ONLY, KEY = 'review-TAG-VERSION';  // VERSION = hash of the drafted data: a rebuilt page never resumes stale values
try {  // resume ticks and edits after a refresh (this browser only)
  const saved = JSON.parse(localStorage.getItem(KEY) || 'null');
  if (saved && saved.length === rows.length && saved.every((r, i) => r.file === rows[i].file)) rows = saved;
} catch (e) {}
const persist = () => { try { localStorage.setItem(KEY, JSON.stringify(rows)); } catch (e) {} };
const fields = r => Object.keys(r).filter(k => !skip.includes(k) && !k.startsWith('_') && (!only.length || only.includes(k)));
const main = document.getElementById('main');
rows.forEach(r => { r._ok = r._ok || {}; });
// Rows with doubtful fields first; the saved file keeps the original order.
const order = rows.map((r, i) => i).sort((a, b) => ((rows[b].unsure || []).length > 0) - ((rows[a].unsure || []).length > 0) || a - b);
const cards = [];
order.forEach((i, n) => {
  const r = rows[i], doubt = r.unsure || [], ticks = [];
  const card = document.createElement('div'); card.className = 'card';
  const img = document.createElement('img'); img.src = r._img; img.onclick = () => img.classList.toggle('big');
  const box = document.createElement('div');
  box.innerHTML = `<h3>${n + 1}. ${r.file}${doubt.length ? `<span class="flag">check: ${doubt.join(', ')}</span>` : ''}</h3>`;
  const t = document.createElement('table');
  fields(r).forEach(k => {
    const tr = document.createElement('tr');
    const qrOk = k === 'reference' && r.qr_reference && r.qr_reference === r.reference;
    if (qrOk) r._ok[k] = true;
    const multi = typeof r[k] === 'string' && r[k].includes('\\n');
    tr.innerHTML = `<td>${k}</td><td>${multi ? `<textarea rows="${r[k].split('\\n').length}"></textarea>` : '<input type="text">'}</td><td><label><input type="checkbox"> correct</label>${qrOk ? ' <span class="qr">matches QR</span>' : ''}</td>`;
    const inp = tr.querySelector('input[type=text], textarea'), cb = tr.querySelector('input[type=checkbox]');
    inp.value = r[k] ?? ''; cb.checked = !!r._ok[k];
    // read-only until double-clicked, so a shortcut key can't type into a field you were only reading
    inp.readOnly = true; inp.title = 'double-click to edit';
    inp.ondblclick = () => { inp.readOnly = false; inp.focus(); };
    inp.onblur = () => { inp.readOnly = true; };
    const paint = () => { tr.className = (doubt.includes(k) ? 'doubt ' : '') + (cb.checked ? 'ok' : ''); refresh(); };
    const set = v => { cb.checked = v; r._ok[k] = v; paint(); };
    inp.oninput = () => { r[k] = inp.value === '' ? null : inp.value; r._edited = true; set(true); persist(); };
    inp.onfocus = () => select(n, false);
    cb.onchange = () => { set(cb.checked); persist(); };
    ticks.push(set); paint(); t.appendChild(tr);
  });
  const all = document.createElement('button'); all.className = 'all'; all.textContent = 'All correct (A)';
  all.onclick = () => { select(n, false); approve(); };
  box.append(t, all); card.append(img, box); main.appendChild(card);
  card.onclick = e => { if (e.target === card || e.target === box) select(n, false); };
  cards.push({card, r, ticks});
});
let cur = 0;
function select(n, scroll = true) {
  cur = Math.max(0, Math.min(cards.length - 1, n));
  cards.forEach((c, j) => c.card.classList.toggle('cur', j === cur));
  if (scroll) cards[cur].card.scrollIntoView({behavior: 'smooth', block: 'start'});
}
function isDone(c) { return fields(c.r).every(k => c.r._ok[k]); }
function approve() {
  cards[cur].ticks.forEach(set => set(true)); persist();
  const next = cards.findIndex((c, j) => j > cur && !isDone(c));
  select(next === -1 ? cur + 1 : next);
}
function refresh() {
  if (!cards.length) return;
  let done = 0, all = 0;
  rows.forEach(r => fields(r).forEach(k => { all++; if (r._ok[k]) done++; }));
  cards.forEach(c => c.card.classList.toggle('done', isDone(c)));
  const cd = cards.filter(isDone).length;
  document.getElementById('progress').textContent = `${cd} / ${cards.length} screenshots done \u00b7 ${done} / ${all} fields`;
}
document.addEventListener('keydown', e => {
  const typing = /^(INPUT|TEXTAREA)$/.test(e.target.tagName) && e.target.type !== 'checkbox' && !e.target.readOnly;
  if (e.key === 'Escape') { e.target.blur && e.target.blur(); return; }
  if (typing || e.ctrlKey || e.metaKey || e.altKey) return;
  const k = e.key.toLowerCase();
  if (k === 'a') approve();
  else if (k === 'j' || e.key === 'ArrowDown') select(cur + 1);
  else if (k === 'k' || e.key === 'ArrowUp') select(cur - 1);
  else if (k === 'u') { cards[cur].ticks.forEach(set => set(false)); persist(); }
  else return;
  e.preventDefault();
});
function save() {
  const out = rows.map(({_img, ...r}) => r);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: 'application/json'}));
  a.download = 'TAG.checked.json'; a.click();
}
refresh();
const first = cards.findIndex(c => !isDone(c));
select(first === -1 ? 0 : first, first > 0);
</script></body></html>"""

version = hashlib.sha1(json.dumps(rows, ensure_ascii=False).encode()).hexdigest()[:10]
html = (HTML.replace("VERSION", version).replace("TAG", tag).replace("ONLY", json.dumps(only)).replace("SUBJECT", subject)
        .replace("SKIP", json.dumps(sorted(SKIP)))
        .replace("DATA", json.dumps(rows, ensure_ascii=False)))
page.write_text(html, encoding="utf-8")
print(f"wrote {page.relative_to(HERE)} ({len(rows)} rows)")
