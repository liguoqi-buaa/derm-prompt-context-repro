"""K0: clinical-metadata knowledge injection on frozen Qwen VLMs.

Question
--------
After D1/D2 showed that reallocating pixels ALREADY in the image gives no gain
(all four model x intervention combinations null), this tests a genuinely
different mechanism: inject information the VLM cannot see in the photograph
(the PAD-UFES-20 clinical metadata that the CMPB line never used).

Six paired arms on the SAME 200 test images (seed 42, patient-level, balanced),
so this is directly comparable with D1/D2 A_native (AUROC should reproduce
0.5968 for 3B within floating noise).

  A_visual       original PROMPT, no context          (baseline = D1 A_native)
  B_meta_raw     ALL clinical fields, natural language (main test)
  C_meta_curated only doctor-relevant fields           (structured knowledge)
  D_meta_shuf    curated fields from a DIFFERENT patient (placebo: text present
                 but content wrong)
  E_meta_only    curated fields + BLANK black image    (diagnostic upper bound:
                 how much discriminative power does metadata alone carry?)
  F_empty_ctx    SAME field scaffolding as C, but every value "not reported" +
                 REAL image                           ( isolating the generic
                 text/format effect from the CONTENT effect)

Why F exists: K0 showed a systematic upward shift in p_malignant whenever ANY
text was injected (B>A in 200/200; C>B in 0/200). AUROC is a ranking metric so
a constant shift should not change it -- but a reviewer will ask. F keeps the
exact prompt length/field structure of the clinical context while carrying NO
clinical facts. If F reproduces the upward shift but NOT the AUROC gain, the
shift is proven to be a non-ranking artifact and B-A / B-D reflect content.

Injection safety
----------------
score_logits.py reads the module-level PROMPT at call time and takes the logit
at the LAST token position, which is " is" in the fixed tail
"... Answer: the lesion is". We ONLY insert context BEFORE that tail, so the
next-token comparison (malignant vs benign) is unchanged. A_visual uses the
byte-identical original PROMPT.

Barred fields (never injected): patient_id, lesion_id, img_id, diagnostic,
biopsed (biopsed is a label proxy: 100% of malignant lesions were biopsied).

Usage:
  python derm_k0_score.py --model qwen2_5_vl_3b --n 200 --seed 42
  python derm_k0_score.py --model qwen3_vl_8b  --n 200 --seed 42
"""
import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime

import derm_common as dc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_logits as sl

from PIL import Image

PROMPT_VERSION = "k0_ctx_v1"
MAX_CTX_TOKENS = 120

HEAD = "This is a photograph of a skin lesion taken with a smartphone. "
HEAD_BLANK = ("No diagnostic image is available (the black frame is empty). ")
TAIL = " Is the lesion malignant (skin cancer) or benign? Answer: the lesion is"

# Doctor-relevant subset: the fields a dermatologist would actually use.
CURATED = ["age", "gender", "fitspatrick", "region", "diameter_1", "diameter_2",
           "skin_cancer_history", "itch", "grew", "hurt", "changed", "bleed",
           "elevation"]
# Everything else that is clinical (used only by B_meta_raw).
EXTRA = ["cancer_history", "smoke", "drink", "pesticide", "has_piped_water",
         "has_sewage_system", "background_father", "background_mother"]
BARRED = {"patient_id", "lesion_id", "img_id", "diagnostic", "biopsed"}
YESNO = {"skin_cancer_history", "cancer_history", "smoke", "drink", "pesticide",
         "has_piped_water", "has_sewage_system", "itch", "grew", "hurt",
         "changed", "bleed", "elevation"}


def fmt_field(key, val):
    """Turn one raw CSV value into a short clinical phrase."""
    v = (val or "").strip()
    if not v or v.lower() in ("nan", "none", "not reported"):
        return None
    if key in YESNO:
        yes = v.lower() in ("true", "1", "yes", "t")
        label = {
            "skin_cancer_history": "personal history of skin cancer",
            "cancer_history": "history of cancer",
            "smoke": "smoker", "drink": "alcohol use", "pesticide": "pesticide exposure",
            "has_piped_water": "piped water", "has_sewage_system": "sewage system",
            "itch": "itching", "grew": "lesion growing", "hurt": "pain",
            "changed": "lesion changed", "bleed": "bleeding", "elevation": "elevated lesion",
        }.get(key, key)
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
        return None  # handled together below
    if key == "background_father":
        return "father background %s" % v.lower()
    if key == "background_mother":
        return "mother background %s" % v.lower()
    return "%s %s" % (key, v.lower())


def build_context(row, keys):
    """Ordered phrase list; missing values become explicit 'not reported'."""
    parts = []
    d1, d2 = (row.get("diameter_1") or "").strip(), (row.get("diameter_2") or "").strip()
    if "diameter_1" in keys and (d1 or d2):
        parts.append("lesion diameters %s and %s mm" % (d1 or "not reported", d2 or "not reported"))
    for k in keys:
        if k in ("diameter_1", "diameter_2"):
            continue
        if k not in row or k in BARRED:
            continue
        p = fmt_field(k, row.get(k))
        parts.append(p if p else "%s not reported" % k.replace("_", " "))
    return parts


def fit_context(parts, tokenizer):
    """Join phrases, drop lowest-priority tail phrases until <= MAX_CTX_TOKENS."""
    while parts:
        ctx = ". ".join(parts) + "."
        n = len(tokenizer.encode(ctx, add_special_tokens=False))
        if n <= MAX_CTX_TOKENS:
            return ctx, n
        parts = parts[:-1]
    ctx = "clinical information not reported."
    return ctx, len(tokenizer.encode(ctx, add_special_tokens=False))


def build_empty_context(keys, tokenizer):
    """F arm: same field scaffolding as the curated context, every value blank.

    build_context already renders a missing value as "<field> not reported",
    so an all-empty row gives a context with the SAME number of phrases, the
    SAME field order and nearly the SAME token length as C_meta_curated -- but
    with zero clinical facts. This isolates 'text/format present' from 'content
    present': any AUROC shift shared by F and B is a generic text effect; only
    the B - F residual is attributable to clinical content.
    """
    empty_row = {k: "" for k in keys}
    return fit_context(build_context(empty_row, keys), tokenizer)


def make_prompt(arm, ctx):
    if arm == "A_visual":
        return sl.PROMPT_ORIGINAL
    if arm == "E_meta_only":
        return HEAD_BLANK + "Clinical information: " + ctx + TAIL
    return HEAD + "Clinical information: " + ctx + TAIL


def ctx_sha(ctx):
    return hashlib.sha256(ctx.encode("utf-8")).hexdigest()[:16]


def run(args):
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    rows = dc.read_split(seed=args.seed, n=args.n, balanced=True)
    outdir = dc.ensure_out("K0")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Preserve the original prompt object BEFORE any patching.
    sl.PROMPT_ORIGINAL = sl.PROMPT

    sc = sl.build_scorer(args.model)
    tok = sc.proc.tokenizer
    side = sl.tb.plan(1.0)[args.model]["input"][0]
    blank = Image.new("RGB", (side, side), (0, 0, 0))

    # F arm: fixed scaffold, no facts, REAL image. Built once (identical for
    # all images); paired on the same canvas as A/B/C/D.
    empty_ctx = build_empty_context(CURATED, tok)

    # Deterministic derangement for the placebo arm: each image receives a
    # DIFFERENT patient's curated context (never its own).
    rng = random.Random(args.seed + 9001)
    perm = list(range(len(rows)))
    for attempt in range(100):
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(len(rows))):
            break
    else:
        perm = perm[1:] + perm[:1]  # cyclic shift always has no fixed point
    assert all(perm[i] != i for i in range(len(rows)))

    csv_path = os.path.join(outdir, "results_%s_%s.csv" % (args.model, stamp))
    fields = ["img_id", "patient_id", "diagnostic", "arm", "p_malignant",
              "n_ctx_tokens", "ctx_sha256", "prompt_version", "prompt_sha256",
              "model", "canvas_side", "seed"]
    fh = open(csv_path, "w", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=fields)
    writer.writeheader()

    t0 = time.time()
    n_done = 0
    for i, r in enumerate(rows):
        img_id = r["img_id"]
        full = dc.load_rgb(img_id)
        # Reuse D1's exact native canvas construction.
        from PIL import ImageOps
        canvas = ImageOps.pad(full.convert("RGB"), (side, side),
                              color=(0, 0, 0), method=Image.LANCZOS)

        ctxs = {}
        ctxs["B_meta_raw"] = fit_context(build_context(r, CURATED + EXTRA), tok)
        ctxs["C_meta_curated"] = fit_context(build_context(r, CURATED), tok)
        other = rows[perm[i]]
        ctxs["D_meta_shuf"] = fit_context(build_context(other, CURATED), tok)
        ctxs["E_meta_only"] = ctxs["C_meta_curated"]
        # F is image-independent: build once before the loop (see below).
        if "F_empty_ctx" in arms:
            ctxs["F_empty_ctx"] = empty_ctx

        for arm in arms:
            if arm == "A_visual":
                prompt = sl.PROMPT_ORIGINAL
                ctx, nctx, csha = "", 0, "-"
            else:
                ctx, nctx = ctxs[arm]
                csha = ctx_sha(ctx)
                prompt = make_prompt(arm, ctx)
            sl.PROMPT = prompt  # read at call time by QwenScorer.score
            imgs = [blank] if arm == "E_meta_only" else [canvas]
            p = sc.score(imgs)
            writer.writerow({
                "img_id": img_id, "patient_id": r["patient_id"],
                "diagnostic": r["diagnostic"], "arm": arm,
                "p_malignant": "%.8f" % p, "n_ctx_tokens": nctx,
                "ctx_sha256": csha, "prompt_version": PROMPT_VERSION,
                "prompt_sha256": ctx_sha(prompt), "model": args.model,
                "canvas_side": side, "seed": args.seed,
            })
            n_done += 1
        if (i + 1) % 10 == 0:
            fh.flush()
            print("  %d/%d images, %d scores, %.0fs" %
                  (i + 1, len(rows), n_done, time.time() - t0), flush=True)
    fh.close()

    meta = {
        "experiment": "K0_clinical_metadata_injection",
        "model": args.model, "arms": arms, "n_images": len(rows),
        "seed": args.seed, "canvas_side": side, "prompt_version": PROMPT_VERSION,
        "max_ctx_tokens": MAX_CTX_TOKENS,
        "head": HEAD, "head_blank": HEAD_BLANK, "tail": TAIL,
        "curated_fields": CURATED, "extra_fields": EXTRA, "barred_fields": sorted(BARRED),
        "empty_ctx": "same CURATED scaffold, all values 'not reported', real image",
        "empty_ctx_text": empty_ctx[0], "empty_ctx_tokens": empty_ctx[1],
        "shuffle": "deterministic derangement, seed+9001",
        "csv": os.path.basename(csv_path),
        "elapsed_s": round(time.time() - t0, 1),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    meta_path = os.path.join(outdir, "run_meta_%s_%s.json" % (args.model, stamp))
    dc.dump_json(meta_path, meta)
    print("DONE", csv_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2_5_vl_3b")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--arms", default="A_visual,B_meta_raw,C_meta_curated,D_meta_shuf,E_meta_only,F_empty_ctx")
    run(ap.parse_args())
