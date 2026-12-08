"""K2 paired statistics: textbook rules vs clinical facts vs inverted placebo.

Pre-registered contrasts (before seeing results):
  PRIMARY family (Holm-corrected together):
    C_meta_curated - A_visual        clinical facts reproduce K0 main effect
    G_book_abcd    - A_visual        textbook ABCD rule helps
    G_book_abcd    - J_rules_inv     ABCD content (not scaffold/length) drives it

  DIAGNOSTIC (reported, not gated):
    H_book_7point  - A_visual
    I_meta_abcd    - C_meta_curated  does adding rules to facts help?
    I_meta_abcd    - G_book_abcd
    H_book_7point  - J_rules_inv
    C_meta_curated - J_rules_inv

Interpretation gate (written before the run):
  * If G-A>0 significant AND G-J>0 significant:
        textbook rules carry real content; then compare G-A vs C-A magnitude.
  * If G-A ~ 0 but C-A>0:
        clinical facts win; the contribution is "image-external structured
        facts" rather than "textbook rules" -- a cleaner, narrower claim.
  * If G-J>0 but both G-A and C-A ~ 0:
        only the inverted placebo is broken; re-check rule text.
"""
import argparse
import csv
import json
import os
import random
from datetime import datetime

MALIGNANT = {"MEL", "SCC", "BCC"}
ARMS = ["A_visual", "C_meta_curated", "G_book_abcd",
        "H_book_7point", "I_meta_abcd", "J_rules_inv"]
COMPARES = [
    ("C_meta_curated-A_visual", "C_meta_curated", "A_visual", True),
    ("G_book_abcd-A_visual", "G_book_abcd", "A_visual", True),
    ("G_book_abcd-J_rules_inv", "G_book_abcd", "J_rules_inv", True),
    ("H_book_7point-A_visual", "H_book_7point", "A_visual", False),
    ("I_meta_abcd-C_meta_curated", "I_meta_abcd", "C_meta_curated", False),
    ("I_meta_abcd-G_book_abcd", "I_meta_abcd", "G_book_abcd", False),
    ("H_book_7point-J_rules_inv", "H_book_7point", "J_rules_inv", False),
    ("C_meta_curated-J_rules_inv", "C_meta_curated", "J_rules_inv", False),
]


def auroc(y, s):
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
    common = None
    for a in ARMS:
        common = set(by_arm[a]) if common is None else common & set(by_arm[a])
    common = sorted(common)
    return by_arm, common


def stats(path, n_boot, seed):
    by_arm, ids = read(path)
    rng = random.Random(seed)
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

    deltas = {name: base[a] - base[b] for name, a, b, _ in COMPARES}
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
        if d >= 0:
            return max(1.0 / len(v), sum(1 for x in v if x <= 0) / len(v))
        return max(1.0 / len(v), sum(1 for x in v if x >= 0) / len(v))

    raw = {name: pval(name) for name, _, _, _ in COMPARES}
    primary = [name for name, _, _, isp in COMPARES if isp]
    order = sorted(primary, key=lambda n: raw[n])
    holm = {}
    running = 0.0
    m = len(primary)
    for rank, name in enumerate(order):
        running = max(running, (m - rank) * raw[name])
        holm[name] = min(1.0, running)

    print("\nPaired contrasts (patient bootstrap %d, Holm on %d primary):" %
          (n_boot, len(primary)))
    for name, a, b, isp in COMPARES:
        v = sorted(boot[name])
        lo, hi = v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]
        tag = "PRIMARY" if isp else "diag"
        print("  %-30s d=%+.4f CI[%+.4f,%+.4f] p=%.3f %s p_holm=%s" %
              (name, deltas[name], lo, hi, raw[name], tag,
               "%.3f" % holm[name] if name in holm else "-"))

    c_a = deltas["C_meta_curated-A_visual"]
    g_a = deltas["G_book_abcd-A_visual"]
    g_j = deltas["G_book_abcd-J_rules_inv"]
    if g_a > 0 and holm.get("G_book_abcd-A_visual", 1) < 0.05 and \
       g_j > 0 and holm.get("G_book_abcd-J_rules_inv", 1) < 0.05:
        verdict = "BOOK_RULES_CONTENT_POSITIVE"
        if c_a > g_a:
            verdict += "_BUT_FACTS_STRONGER"
    elif c_a > 0 and holm.get("C_meta_curated-A_visual", 1) < 0.05 and \
            abs(g_a) < 0.02:
        verdict = "FACTS_WIN_BOOK_RULES_NULL"
    else:
        verdict = "INCONCLUSIVE"
    print("\nVERDICT", verdict)

    out = {
        "csv": os.path.basename(path), "n_images": len(ids), "n_patients": len(pids),
        "n_boot": n_boot, "seed": seed, "auroc": base, "delta": deltas,
        "p_raw": raw, "p_holm_primary": holm, "verdict": verdict,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    outp = os.path.join(os.path.dirname(path),
                        "K2_stats_%s.json" % os.path.basename(path).replace("results_", "").replace(".csv", ""))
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
