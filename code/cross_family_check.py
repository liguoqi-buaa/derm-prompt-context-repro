"""Cross-family consistency check for the InternVL3.5-8B replication.

Reads the per-case scores of InternVL3.5-8B alongside the two Qwen runs and
reports, for each experiment, whether the three substantive contrasts point the
same way across model families.

What this does NOT do
---------------------
It does not pool the models. Each model is scored on the same 200 images, so the
comparison is between three independent sets of paired contrasts, not between
groups of patients. Pooling would require a mixed model that treats model as a
random effect, which is a different analysis and is not attempted here.

Contrasts checked (direction only; magnitude is expected to differ)
  K0: C-F > 0   content beats empty scaffold
      D-F < 0   wrong content is worse than no content
      B-D > 0   patient-linked content beats permuted content
  K2: G-A <= 0  textbook rules do not help
      I-C < 0   rules appended to facts hurt
      G-J > 0   correct rules beat reversed rules
"""
import csv
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

EXPECT = {
    "K0": [("C_meta_curated", "F_empty_ctx", ">", "+", "content beats scaffold"),
           ("D_meta_shuf", "F_empty_ctx", "<", "-", "wrong content worse than none"),
           ("B_meta_raw", "D_meta_shuf", ">", "+", "real facts beat permuted")],
    "K2": [("G_book_abcd", "A_visual", "<=", "-", "textbook rules do not help"),
           ("I_meta_abcd", "C_meta_curated", "<", "-", "rules on top of facts hurt"),
           ("G_book_abcd", "J_rules_inv", ">", "+", "correct rules beat reversed")],
}


def auc(y, s):
    y = np.asarray(y, int)
    s = np.asarray(s, float)
    m = ~np.isnan(s)
    y, s = y[m], s[m]
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = np.argsort(allv, kind="mergesort")
    sv = allv[order]
    ranks = np.empty(len(sv))
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1
        i = j + 1
    r = np.empty(len(sv))
    r[order] = ranks
    return (r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def load(path):
    score, lab, pid = defaultdict(dict), {}, {}
    for row in csv.DictReader(open(path, encoding="utf-8")):
        score[row["arm"]][row["img_id"]] = float(row["p_malignant"])
        lab[row["img_id"]] = 1 if row["diagnostic"].strip() in ("MEL", "SCC", "BCC") else 0
        pid[row["img_id"]] = row["patient_id"]
    return score, lab, pid


def boot_diff(y, sa, sb, byp, plist, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        pick = rng.choice(plist, size=len(plist), replace=True)
        idx = np.concatenate([byp[p] for p in pick])
        d.append(auc(y[idx], sa[idx]) - auc(y[idx], sb[idx]))
    d = np.array(d)
    p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(lo), float(hi), float(p)


def analyse(exp, model_files):
    print("=" * 78)
    print(f"### {exp}")
    print("=" * 78)
    per_model = {}
    for label, path in model_files:
        if not os.path.exists(path):
            print(f"  [missing] {label}: {path}")
            continue
        score, lab, pid = load(path)
        arms = sorted(score)
        imgs = sorted(set.intersection(*[set(score[a]) for a in arms]))
        y = np.array([lab[i] for i in imgs])
        aa = {a: auc(y, [score[a][i] for i in imgs]) for a in arms}
        byp = defaultdict(list)
        for k, i in enumerate(imgs):
            byp[pid[i]].append(k)
        plist = list(byp)
        print(f"\n  [{label}]  n={len(imgs)}  malignant={int(y.sum())}")
        print("    arm AUROC: " + "  ".join(f"{a.split('_')[0]}={aa[a]:.4f}" for a in arms))
        res = {}
        for a, b, op, want, desc in EXPECT[exp]:
            if a not in aa or b not in aa:
                continue
            est = aa[a] - aa[b]
            lo, hi, p = boot_diff(y, np.array([score[a][i] for i in imgs]),
                                  np.array([score[b][i] for i in imgs]), byp, plist)
            ok = (est > 0) if want == "+" else (est <= 0)
            res[f"{a}-{b}"] = (est, lo, hi, p, ok)
            print(f"    {a[:1]}-{b[:1]:<2} {est:+.4f} [{lo:+.4f},{hi:+.4f}] p={p:.4f} "
                  f"{'SAME' if ok else 'FLIP'}  ({desc})")
        per_model[label] = res

    # direction agreement
    if len(per_model) >= 2:
        print("\n  --- direction agreement ---")
        keys = sorted({k for r in per_model.values() for k in r})
        for k in keys:
            dirs = [("+" if per_model[m][k][0] > 0 else "-") for m in per_model if k in per_model[m]]
            agree = len(set(dirs)) == 1
            print(f"    {k:<24} {' '.join(dirs):<12} {'ALL SAME' if agree else 'FLIPPED'}")
    return per_model


def main(root):
    k0files = [("Qwen2.5-VL-3B", os.path.join(root, "K0/results_qwen2_5_vl_3b_20261126_150136.csv")),
               ("Qwen3-VL-8B", os.path.join(root, "K0/results_qwen3_vl_8b_20261126_150548.csv"))]
    k2files = [("Qwen2.5-VL-3B", os.path.join(root, "K2/results_qwen2_5_vl_3b_20261126_155003.csv")),
               ("Qwen3-VL-8B", os.path.join(root, "K2/results_qwen3_vl_8b_20261126_155334.csv"))]
    for f in sorted(glob.glob(os.path.join(root, "K0_int/results_internvl3_5_8b_*.csv"))
                    + glob.glob(os.path.join(root, "K0/results_internvl3_5_8b_*.csv"))):
        k0files.append(("InternVL3.5-8B", f))
    for f in sorted(glob.glob(os.path.join(root, "K2_int/results_internvl3_5_8b_*.csv"))
                    + glob.glob(os.path.join(root, "K2/results_internvl3_5_8b_*.csv"))):
        k2files.append(("InternVL3.5-8B", f))
    analyse("K0", k0files)
    print()
    analyse("K2", k2files)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "experiments/derm")
