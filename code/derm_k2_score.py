"""K2: textbook dermoscopy rules vs structured clinical facts (frozen VLM).

Question
--------
K0 showed that injecting the PAD-UFES-20 clinical FACTS that a VLM cannot see
in the photo improves malignant ranking (content-specific triangle C-F>0,
B-D>0, D-F<0). The obvious reviewer question is: "why not just inject the
existing textbook rules (ABCD / 7-point)?" This experiment answers it with
the SAME 200 test images, same model and same constrained-logit scoring path.

It is zero-ethics: no human participants, no labels collected from doctors,
only public de-identified images + published textbook rule text.

Paired arms (same 200 images, seed 42, patient-level, balanced):
  A_visual        original prompt, no context                (baseline = K0_A)
  C_meta_curated  13 doctor-relevant clinical facts          (K0 main, reused)
  G_book_abcd     ABCD rule text (TDS formula + threshold)
  H_book_7point   7-point checklist text (major/minor + cut-off)
  I_meta_abcd     curated facts + ABCD rule (combination)
  J_rules_inv     ABCD cues INVERTED (placebo: wrong content,
                  same structure/length as G)

Key controls
------------
* C_meta_curated is built with the EXACT K0 build_context(CURATED), so its
  prompt is byte-identical to K0_C; this is a one-time path-consistency check,
  not a re-run of old numbers.
* J_rules_inv keeps the ABCD scaffold/length but reverses every cue direction
  (symmetry/smooth border/fewer colours/small diameter -> malignant). If G>0
  and J<0, the effect is driven by rule CONTENT, not by "any rule text".
* All context arms share HEAD + "Clinical information: " + ctx + TAIL, so the
  text-format effect is constant; context is inserted BEFORE the fixed tail
  "Answer: the lesion is", leaving the logit extraction position unchanged.

Usage:
  python derm_k2_score.py --model qwen2_5_vl_3b --n 200 --seed 42
  python derm_k2_score.py --model qwen3_vl_8b  --n 200 --seed 42
"""
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime

import derm_common as dc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_logits as sl

from PIL import Image, ImageOps

PROMPT_VERSION = "k2_rules_v1"
MAX_CTX_TOKENS = 280

HEAD = "This is a photograph of a skin lesion taken with a smartphone. "
TAIL = " Is the lesion malignant (skin cancer) or benign? Answer: the lesion is"

# Reuse K0's curated field set verbatim so C_meta_curated is byte-identical.
CURATED = ["age", "gender", "fitspatrick", "region", "diameter_1", "diameter_2",
           "skin_cancer_history", "itch", "grew", "hurt", "changed", "bleed",
           "elevation"]
YESNO = {"skin_cancer_history", "itch", "grew", "hurt", "changed", "bleed",
         "elevation"}
BARRED = {"patient_id", "lesion_id", "img_id", "diagnostic", "biopsed"}

# Published textbook rules, paraphrased as short decision text.
# ABCD: Stolz et al. 1994 (TDS = 1.3A + 0.1B + 0.5C + 0.5D, cut-off 5.45).
ABCD = ("ABCD rule: Asymmetry (the two halves do not match), Border abrupt "
        "cutoff, more than four Colors, Diameter over six millimetres. "
        "Weighted score TDS equals 1.3 times A plus 0.1 times B plus 0.5 "
        "times C plus 0.5 times D; a score above 5.45 indicates malignancy.")
SEVEN_POINT = ("Seven-point checklist: major features (two points each) are "
               "atypical pigment network, blue-white structures and vascular "
               "pattern; minor features (one point each) are irregular "
               "streaks, irregular blotches, regression structures and thick "
               "arborizing vessels; three points or more suggests excision.")
# Same ABCD scaffold/length, every cue reversed -> wrong content, no label leak.
ABCD_INV = ("ABCD rule: Asymmetry (the two halves do not match), Border abrupt "
            "cutoff, more than four Colors, Diameter over six millimetres. "
            "Symmetry between halves, smoothly fading borders, fewer than "
            "four colours and a diameter under six millimetres indicate "
            "malignancy; a low weighted score above all others is suspicious.")


def fmt_field(key, val):
    v = (val or "").strip()
    if not v or v.lower() in ("nan", "none", "not reported"):
        return None
    if key in YESNO:
        yes = v.lower() in ("true", "1", "yes", "t")
        label = {"skin_cancer_history": "personal history of skin cancer",
                 "itch": "itching", "grew": "lesion growing", "hurt": "pain",
                 "changed": "lesion changed", "bleed": "bleeding",
                 "elevation": "elevated lesion"}.get(key, key)
        return "%s: %s" % (label, "yes" if yes else "no")
    if key == "age":
        return "age %s" % v
    if key == "gender":
        return "sex %s" % ("female" if v.upper() == "F" else "male" if v.upper() == "M" else v)
    if key == "fitspatrick":
        return "Fitzpatrick skin type %s" % v
    if key == "region":
        return "lesion on %s" % v.lower()
    if key in ("diameter_1", "diameter_2"):
        return None
    return "%s %s" % (key, v.lower())


def build_context(row, keys=CURATED):
    parts = []
    d1, d2 = (row.get("diameter_1") or "").strip(), (row.get("diameter_2") or "").strip()
    if d1 or d2:
        parts.append("lesion diameters %s and %s mm" % (d1 or "not reported", d2 or "not reported"))
    for k in keys:
        if k in ("diameter_1", "diameter_2") or k in BARRED or k not in row:
            continue
        p = fmt_field(k, row.get(k))
        parts.append(p if p else "%s not reported" % k.replace("_", " "))
    return parts


def fit_context(parts, tokenizer):
    """Join phrases, drop lowest-priority tail phrases until within budget."""
    while parts:
        ctx = ". ".join(parts) + "."
        n = len(tokenizer.encode(ctx, add_special_tokens=False))
        if n <= MAX_CTX_TOKENS:
            return ctx, n
        parts = parts[:-1]
    ctx = "clinical information not reported."
    return ctx, len(tokenizer.encode(ctx, add_special_tokens=False))


def fit_raw(text, tokenizer):
    n = len(tokenizer.encode(text, add_special_tokens=False))
    if n > MAX_CTX_TOKENS:
        raise ValueError("context %d tokens exceeds budget %d" % (n, MAX_CTX_TOKENS))
    return text, n


def make_prompt(ctx):
    # TAIL starts with a leading space; no extra space here, else K0_C differs.
    return HEAD + "Clinical information: " + ctx + TAIL


def ctx_sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def run(args):
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    rows = dc.read_split(seed=args.seed, n=args.n, balanced=True)
    outdir = dc.ensure_out("K2")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    sl.PROMPT_ORIGINAL = sl.PROMPT
    sc = sl.build_scorer(args.model)
    tok = sc.proc.tokenizer
    side = sl.tb.plan(1.0)[args.model]["input"][0]

    fixed = {}
    for name, text in (("G_book_abcd", ABCD),
                       ("H_book_7point", SEVEN_POINT),
                       ("J_rules_inv", ABCD_INV)):
        fixed[name] = fit_raw(text, tok)

    csv_path = os.path.join(outdir, "results_%s_%s.csv" % (args.model, stamp))
    fields = ["img_id", "patient_id", "diagnostic", "arm", "p_malignant",
              "n_ctx_tokens", "ctx_sha256", "prompt_version", "prompt_sha256",
              "model", "canvas_side", "seed"]
    fh = open(csv_path, "w", newline="", encoding="utf-8")
    w = csv.DictWriter(fh, fieldnames=fields)
    w.writeheader()

    t0 = time.time()
    for i, r in enumerate(rows):
        img_id = r["img_id"]
        full = dc.load_rgb(img_id)
        canvas = ImageOps.pad(full.convert("RGB"), (side, side),
                              color=(0, 0, 0), method=Image.LANCZOS)

        curated, ncur = fit_context(build_context(r), tok)
        ctxs = {
            "C_meta_curated": (curated, ncur),
            "I_meta_abcd": fit_raw(curated + " " + ABCD, tok),
        }
        for name in fixed:
            ctxs[name] = fixed[name]

        for arm in arms:
            if arm == "A_visual":
                prompt = sl.PROMPT_ORIGINAL
                ctx, nctx, csha = "", 0, "-"
            else:
                ctx, nctx = ctxs[arm]
                csha = ctx_sha(ctx)
                prompt = make_prompt(ctx)
            sl.PROMPT = prompt
            p = sc.score([canvas])
            w.writerow({
                "img_id": img_id, "patient_id": r["patient_id"],
                "diagnostic": r["diagnostic"], "arm": arm,
                "p_malignant": "%.8f" % p, "n_ctx_tokens": nctx,
                "ctx_sha256": csha, "prompt_version": PROMPT_VERSION,
                "prompt_sha256": ctx_sha(prompt), "model": args.model,
                "canvas_side": side, "seed": args.seed,
            })
        if (i + 1) % 10 == 0:
            fh.flush()
            print("  %d/%d images, %.0fs" % (i + 1, len(rows), time.time() - t0), flush=True)
    fh.close()

    meta = {
        "experiment": "K2_textbook_rules_vs_clinical_facts",
        "model": args.model, "arms": arms, "n_images": len(rows),
        "seed": args.seed, "canvas_side": side, "prompt_version": PROMPT_VERSION,
        "max_ctx_tokens": MAX_CTX_TOKENS, "head": HEAD, "tail": TAIL,
        "abcd_text": ABCD, "seven_point_text": SEVEN_POINT,
        "inverted_text": ABCD_INV,
        "ctx_tokens": {k: v[1] for k, v in fixed.items()},
        "csv": os.path.basename(csv_path),
        "elapsed_s": round(time.time() - t0, 1),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    mp = os.path.join(outdir, "run_meta_%s_%s.json" % (args.model, stamp))
    dc.dump_json(mp, meta)
    print("DONE", csv_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2_5_vl_3b")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", default="A_visual,C_meta_curated,G_book_abcd,H_book_7point,I_meta_abcd,J_rules_inv")
    run(ap.parse_args())
