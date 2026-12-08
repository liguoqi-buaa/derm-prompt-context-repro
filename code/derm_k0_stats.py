"""K0 paired statistics: patient-level bootstrap + Holm correction.

Primary judgment (pre-registered; see the study protocol, section 3.5):
  B_meta_raw - A_visual > 0 AND Holm p<0.05  -> PASS_K0
  AND B - D > 0 (rules out 'any text helps')
  AND B - F > 0 (NEW, strictest: F has the SAME scaffold/length/image, only
                 the clinical VALUES are blank; B-F isolates pure content)

Diagnostic comparisons (reported, not used as the gate):
  C - A, D - A, E - A (metadata alone)
  F - A  (generic text/format effect: does an empty scaffold move ranking?)
  C - F, D - F (content vs blank, for the curated/shuffled variants)

Generic-shift audit: per-arm mean p_malignant. If F reproduces B's upward
shift in MEAN score but NOT in AUROC, the shift is a non-ranking artifact.

Usage:
  python derm_k0_stats.py --csv experiments/derm/K0/results_<model>_<stamp>.csv
"""
import argparse
import csv
import json
import os
import random
from datetime import datetime

MALIGNANT = {"MEL", "SCC", "BCC"}
ARMS = ["A_visual", "B_meta_raw", "C_meta_curated", "D_meta_shuf", "E_meta_only", "F_empty_ctx"]
COMPARES = [
    ("B_meta_raw-A_visual", "B_meta_raw", "A_visual", True),
    ("B_meta_raw-D_meta_shuf", "B_meta_raw", "D_meta_shuf", True),
    ("B_meta_raw-F_empty_ctx", "B_meta_raw", "F_empty_ctx", True),
    ("C_meta_curated-A_visual", "C_meta_curated", "A_visual", False),
    ("F_empty_ctx-A_visual", "F_empty_ctx", "A_visual", False),
    ("C_meta_curated-F_empty_ctx", "C_meta_curated", "F_empty_ctx", False),
    ("D_meta_shuf-F_empty_ctx", "D_meta_shuf", "F_empty_ctx", False),
    ("D_meta_shuf-A_visual", "D_meta_shuf", "A_visual", False),
    ("E_meta_only-A_visual", "E_meta_only", "A_visual", False),
]


def auroc(y, s):
    """Mann-Whitney U, ties averaged. y=1 malignant."""
    pairs = sorted(zip(s, y))
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    pos = [r for r, (_, yy) in zip(ranks, pairs) if yy == 1]
    npos = len(pos)
    nneg = n - npos
    if npos == 0 or nneg == 0:
        return float("nan")
    u = sum(pos) - npos * (npos + 1) / 2.0
    return u / (npos * nneg)


def read(path):
    by_arm = {a: {} for a in ARMS}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            arm = r["arm"]
            if arm not in by_arm:
                continue
            by_arm[arm][r["img_id"]] = {
                "patient": r["patient_id"],
                "y": 1 if r["diagnostic"] in MALIGNANT else 0,
                "p": float(r["p_malignant"]),
            }
    # keep only images present in ALL arms (paired)
    common = None
    for a in by_arm:
        common = set(by_arm[a]) if common is None else common & set(by_arm[a])
    common = sorted(common)
    return by_arm, common


def stats(path, n_boot, seed):
    by_arm, ids = read(path)
    rng = random.Random(seed)
    # patient groups: one bootstrap unit per patient
    groups = {}
    for iid in ids:
        pid = by_arm["A_visual"][iid]["patient"]
        groups.setdefault(pid, []).append(iid)
    pids = sorted(groups)
    print("paired images", len(ids), "patients", len(pids),
          "malignant", sum(by_arm["A_visual"][i]["y"] for i in ids))

    base = {a: auroc([by_arm[a][i]["y"] for i in ids],
                     [by_arm[a][i]["p"] for i in ids]) for a in ARMS}
    print("\nAUROC (paired n=%d):" % len(ids))
    for a in ARMS:
        print("  %-18s %.4f" % (a, base[a]))

    deltas = {}
    for name, a, b, _ in COMPARES:
        deltas[name] = base[a] - base[b]

    boot = {name: [] for name, _, _, _ in COMPARES}
    for _ in range(n_boot):
        pick = [pids[rng.randrange(len(pids))] for _ in range(len(pids))]
        sample = [iid for pid in pick for iid in groups[pid]]
        auc = {a: auroc([by_arm[a][i]["y"] for i in sample],
                        [by_arm[a][i]["p"] for i in sample]) for a in ARMS}
        for name, a, b, _ in COMPARES:
            boot[name].append(auc[a] - auc[b])

    def pval(name):
        v = boot[name]
        d = deltas[name]
        # two-sided bootstrap p: proportion of resamples on the other side of 0
        if d >= 0:
            return max(1.0 / len(v), sum(1 for x in v if x <= 0) / len(v))
        return max(1.0 / len(v), sum(1 for x in v if x >= 0) / len(v))

    raw = {name: pval(name) for name, _, _, _ in COMPARES}
    # Holm on the PRIMARY comparisons only (pre-registered family, now 3)
    primary = [name for name, _, _, isp in COMPARES if isp]
    order = sorted(primary, key=lambda n: raw[n])
    holm = {}
    running = 0.0
    m = len(primary)
    for rank, name in enumerate(order):
        running = max(running, (m - rank) * raw[name])
        holm[name] = min(1.0, running)

    # Generic-shift audit: per-armMEAN p_malignant and malignant-vs-benign gap.
    # If F shows the same upward shift as B in mean but not in AUROC, the
    # shift is a non-ranking artifact.
    print("\nGeneric-shift audit (mean p_malignant):")
    for a in ARMS:
        ps = [by_arm[a][i]["p"] for i in ids]
        ys = [by_arm[a][i]["y"] for i in ids]
        mp = sum(p for p, y in zip(ps, ys) if y == 1) / max(1, sum(ys))
        mn = sum(p for p, y in zip(ps, ys) if y == 0) / max(1, len(ys) - sum(ys))
        print("  %-18s mean=%.4f  mean(malig)=%.4f  mean(benign)=%.4f  gap=%+.4f" %
              (a, sum(ps) / len(ps), mp, mn, mp - mn))

    print("\nPaired contrasts (patient-level bootstrap %d, Holm on %d primary):" %
          (n_boot, len(primary)))
    for name, a, b, isp in COMPARES:
        v = sorted(boot[name])
        lo, hi = v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]
        tag = "PRIMARY" if isp else "diag"
        print("  %-28s d=%+.4f CI[%+.4f,%+.4f] p=%.3f %s p_holm=%s" %
              (name, deltas[name], lo, hi, raw[name], tag,
               "%.3f" % holm[name] if name in holm else "-"))

    passed = (deltas["B_meta_raw-A_visual"] > 0 and
              holm.get("B_meta_raw-A_visual", 1.0) < 0.05 and
              deltas["B_meta_raw-D_meta_shuf"] > 0 and
              deltas["B_meta_raw-F_empty_ctx"] > 0 and
              holm.get("B_meta_raw-F_empty_ctx", 1.0) < 0.05)
    verdict = "PASS_K0" if passed else "NO_PASS_K0"
    print("\nVERDICT", verdict)

    out = {
        "csv": os.path.basename(path), "n_images": len(ids), "n_patients": len(pids),
        "n_boot": n_boot, "seed": seed, "auroc": base, "delta": deltas,
        "p_raw": raw, "p_holm_primary": holm, "verdict": verdict,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    outp = os.path.join(os.path.dirname(path), "K0_stats_%s.json" % os.path.basename(path).replace("results_", "").replace(".csv", ""))
    with open(outp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
    print("->", outp)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    stats(a.csv, a.n_boot, a.seed)
