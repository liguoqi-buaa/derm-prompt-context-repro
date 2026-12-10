"""Compare a fresh reproduction run against the archived results.

Reports, per experiment and model, how many per-case probabilities match to
1e-6 and how far the AUROC moves. A reproduction that disagrees on D_meta_shuf
only is expected if the shuffled-arm derangement saw a different row set; this
script prints which arms disagree so that distinction is visible rather than
assumed.
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

ARCH = Path(__file__).resolve().parents[1] / "release" / "derm-k0k2-frozen-vlm" / "results"
FRESH = Path("/home/lgq/derm_repro/full")


def load(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    return {(r["img_id"], r["arm"]): r for r in rows}


def auroc(pairs):
    """AUC with mid-ranks, matching derm_common.auroc."""
    pos = sorted(p for p, y in pairs if y == 1)
    neg = sorted(p for p, y in pairs if y == 0)
    if not pos or not neg:
        return float("nan")
    import bisect
    s = 0.0
    for p in pos:
        lo = bisect.bisect_left(neg, p)
        hi = bisect.bisect_right(neg, p)
        s += lo + 0.5 * (hi - lo)
    return s / (len(pos) * len(neg))


def compare(arch_csv, fresh_csv, label):
    a = load(arch_csv)
    b = load(fresh_csv)
    common = set(a) & set(b)
    if not common:
        print(f"  {label}: no overlapping keys")
        return
    mism = defaultdict(int)
    same = 0
    for k in common:
        if abs(float(a[k]["p_malignant"]) - float(b[k]["p_malignant"])) < 1e-6:
            same += 1
        else:
            mism[k[1]] += 1
    arms = sorted({k[1] for k in common})
    print(f"  {label}: {same}/{len(common)} identical  (arms: {len(arms)})")
    if mism:
        for arm, n in sorted(mism.items()):
            print(f"      differs: {arm}  {n}")

    # AUROC per arm, archival vs fresh
    mag = lambda r: 1 if r["diagnostic"] in ("MEL", "BCC", "SCC") else 0
    print("      arm           archived   fresh     delta")
    for arm in arms:
        ka = [k for k in common if k[1] == arm]
        ga = [(float(a[k]["p_malignant"]), mag(a[k])) for k in ka]
        gb = [(float(b[k]["p_malignant"]), mag(b[k])) for k in ka]
        ua, ub = auroc(ga), auroc(gb)
        print(f"      {arm:<14}{ua:8.4f}  {ub:8.4f}  {ub - ua:+.4f}")


def main():
    pairs = [
        ("K0/results_qwen2_5_vl_3b_20261126_150136.csv", "k0", "qwen2_5_vl_3b", "K0 / Qwen2.5-VL-3B"),
        ("K0/results_qwen3_vl_8b_20261126_150548.csv", "k0", "qwen3_vl_8b", "K0 / Qwen3-VL-8B"),
        ("K2/results_qwen2_5_vl_3b_20261126_155003.csv", "k2", "qwen2_5_vl_3b", "K2 / Qwen2.5-VL-3B"),
        ("K2/results_qwen3_vl_8b_20261126_155334.csv", "k2", "qwen3_vl_8b", "K2 / Qwen3-VL-8B"),
    ]
    for arch_rel, exp, model, label in pairs:
        ap = ARCH / arch_rel
        if not ap.exists():
            print(f"{label}: archived file missing ({arch_rel})")
            continue
        cands = sorted((FRESH / exp).glob(f"results_{model}_*.csv"))
        if not cands:
            print(f"{label}: no fresh output")
            continue
        print(f"\n=== {label} ===")
        print(f"  fresh file: {cands[-1].name}")
        compare(ap, cands[-1], label)


if __name__ == "__main__":
    main()
