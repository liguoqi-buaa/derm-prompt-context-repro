"""Patient-level dev/test split for PAD-UFES-20.

Why only two splits:
  Every model in this study is frozen and evaluated zero-shot, so no training
  split is needed. The former train share is folded into test, which raises the
  evaluation set from 332 to roughly 1,600 images and improves the power of the
  malignant-group sensitivity estimates (MEL especially is scarce).

Discipline:
  1. Group by patient_id. Never split images at random: near-duplicate images
     from the same patient would inflate performance.
  2. Stratification key = the patient's most severe diagnosis
     (MEL > SCC > BCC > ACK > SEK > NEV).
  3. dev is used to choose prompts and configuration; test is scored once, for
     the final results, and never participates in any selection.
"""
import csv, json, random, collections, pathlib

import os
ROOT = pathlib.Path(os.environ.get("PAD_UFES_ROOT", pathlib.Path.cwd() / "data"))
META = pathlib.Path(os.environ.get("PAD_UFES_META", ROOT / "raw" / "PAD-UFES-20" / "metadata.csv"))
OUT = pathlib.Path(os.environ.get("PAD_UFES_SPLIT_OUT", pathlib.Path.cwd() / "splits"))
SEED = 42
RATIO = {"dev": 0.30, "test": 0.70}
SEVERITY = {"MEL": 0, "SCC": 1, "BCC": 2, "ACK": 3, "SEK": 4, "NEV": 5}
MALIGNANT = {"MEL", "SCC", "BCC"}

rows = list(csv.DictReader(open(META, encoding="utf-8")))
by_pat = collections.defaultdict(list)
for r in rows:
    by_pat[r["patient_id"]].append(r)

def worst_label(pid):
    labs = {r["diagnostic"] for r in by_pat[pid]}
    return sorted(labs, key=lambda x: SEVERITY.get(x, 9))[0]

groups = collections.defaultdict(list)
for pid in by_pat:
    groups[worst_label(pid)].append(pid)

rng = random.Random(SEED)
assign = {}
for lab in sorted(groups):
    pats = sorted(groups[lab])
    rng.shuffle(pats)
    n = len(pats)
    n_dev = max(1, int(round(n * RATIO["dev"]))) if n > 1 else 0
    for i, p in enumerate(pats):
        assign[p] = "dev" if i < n_dev else "test"

OUT.mkdir(parents=True, exist_ok=True)
summary = {}
for sp in ("dev", "test"):
    sel = [r for r in rows if assign[r["patient_id"]] == sp]
    with open(OUT / f"{sp}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(sel)
    cnt = collections.Counter(r["diagnostic"] for r in sel)
    summary[sp] = {
        "images": len(sel),
        "patients": len({r["patient_id"] for r in sel}),
        "lesions": len({r["lesion_id"] for r in sel}),
        "by_class": dict(sorted(cnt.items())),
        "malignant_images": sum(v for k, v in cnt.items() if k in MALIGNANT),
    }

meta = {"seed": SEED, "ratio": RATIO, "split_key": "patient_id",
        "stratify_by": "worst diagnosis per patient",
        "note": "models are frozen; no training split needed",
        "summary": summary}
(OUT / "split_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

print(json.dumps(summary, indent=2, ensure_ascii=False))
a = {r["patient_id"] for r in rows if assign[r["patient_id"]] == "dev"}
b = {r["patient_id"] for r in rows if assign[r["patient_id"]] == "test"}
assert not (a & b), "patient leakage!"
print(f"OK no overlap | dev_patients={len(a)} test_patients={len(b)} total={len(a|b)}")
print(f"WARN rare class MEL in test = {summary['test']['by_class'].get('MEL',0)} (CI will be wide; report malignancy-group recall as primary)")
