"""Shared helpers for the D0/D1 lesion-guided token-reallocation experiment.

Design notes
------------
- The PAD-UFES-20 release has NO bounding boxes. Zenodo 10.5281/zenodo.16535327
  holds non-expert lesion masks but is unreachable here (local proxy 502 on
  zenodo.org; remote host IP throttled with HTTP 403). So D0 builds
  *unsupervised pseudo-boxes* from the image itself.
- Everything is deterministic given a seed and the input rgb sha256, so a run
  can be re-derived. We record both in every output.

Boxes are (x0, y0, x1, y1) in original image pixel coordinates.
"""
import hashlib
import json
import os
import random

import cv2
import numpy as np
from PIL import Image

# Paths are resolved from environment variables so the code runs outside the
# original machine. Set PAD_UFES_ROOT to the directory holding the PAD-UFES-20
# release (expects data/raw/PAD-UFES-20/all_images/imgs_part_{1,2,3}/).
PAD_UFES_ROOT = os.environ.get("PAD_UFES_ROOT", os.path.join(os.getcwd(), "data"))
SPLIT = os.environ.get("PAD_UFES_SPLIT", os.path.join(os.getcwd(), "splits", "test.csv"))
IMG_DIRS = [os.path.join(PAD_UFES_ROOT, "raw", "PAD-UFES-20", "all_images", f"imgs_part_{i}")
            for i in (1, 2, 3)]
MALIGNANT = {"MEL", "SCC", "BCC"}
OUT = os.environ.get("DERM_OUT", os.path.join(os.getcwd(), "outputs"))


def img_path(img_id):
    for d in IMG_DIRS:
        p = os.path.join(d, img_id)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(img_id)


def load_rgb(img_id):
    return Image.open(img_path(img_id)).convert("RGB")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def iou(a, b):
    x0 = max(a[0], b[0]); y0 = max(a[1], b[1])
    x1 = min(a[2], b[2]); y1 = min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    inter = (x1 - x0) * (y1 - y0)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def bbox_from_mask(mask, min_area_frac=0.01):
    """Largest connected component -> bbox. Returns None if too small."""
    h, w = mask.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, bw, bh, area = stats[idx]
    if area < min_area_frac * h * w:
        return None
    return (int(x), int(y), int(x + bw), int(y + bh))


def _thumb_for_analysis(pil, max_side=640):
    """Downscale before GrabCut/HSV.

    PAD images reach 3474x3476; GrabCut at full resolution takes minutes.
    At 640 px with 4 iterations we keep enough detail for a stable box while
    finishing in ~1.5 s/image. The VLM sees only a 756x756 canvas downstream.
    """
    w, h = pil.size
    scale = min(1.0, max_side / max(w, h))
    if scale == 1.0:
        return pil, 1.0
    return pil.resize((max(1, int(w * scale)), max(1, int(h * scale))),
                      Image.LANCZOS), scale


def _map_box_back(box, scale, orig_w, orig_h):
    if box is None:
        return None
    x0, y0, x1, y1 = box
    return (int(max(0, x0 / scale)), int(max(0, y0 / scale)),
            int(min(orig_w, x1 / scale)), int(min(orig_h, y1 / scale)))


def box_grabcut(pil):
    """GrabCut seeded with a centred 60% rectangle (no external annotation)."""
    small, scale = _thumb_for_analysis(pil)
    rgb = np.array(small)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    rect = (int(0.20 * w), int(0.20 * h), int(0.60 * w), int(0.60 * h))
    mask = np.zeros((h, w), np.uint8)
    bgd = np.zeros((1, 65), np.float64)
    fgd = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, mask, rect, bgd, fgd, 4, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    fg = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)
    return _map_box_back(bbox_from_mask(fg), scale, pil.width, pil.height)


def box_hsv(pil):
    """Saturation-driven candidate: largest connected component of a high-S mask.

    Skin lesions on phone photos are usually more saturated/pigmented than the
    surrounding skin. This is a deliberately crude, annotation-free prior.
    """
    small, scale = _thumb_for_analysis(pil)
    rgb = np.array(small)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, w = hsv.shape[:2]
    s = hsv[:, :, 1].astype(np.float32)
    v = hsv[:, :, 2].astype(np.float32)
    # adaptive threshold: mean + 0.5 std, clipped to a sane range
    thr = float(np.clip(s.mean() + 0.5 * s.std(), 35, 130))
    m = ((s > thr) & (v > 30)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return _map_box_back(bbox_from_mask(m > 0), scale, pil.width, pil.height)


MASK_DIR = os.environ.get("DERM_MASK_DIR",
                      os.path.join(PAD_UFES_ROOT, "masks", "lesion_masks"))


def mask_path(img_id):
    """Zenodo 10.5281/zenodo.16535327: PAT_x_y_z_mask.png."""
    stem = img_id.replace(".png", "")
    p = os.path.join(MASK_DIR, stem + "_mask.png")
    return p if os.path.exists(p) else None


def box_mask(img_id):
    """Bounding box of the largest connected lesion region in the TRUE mask."""
    p = mask_path(img_id)
    if p is None:
        return None
    m = np.array(Image.open(p).convert("L")) > 127
    if not m.any():
        return None
    return bbox_from_mask(m, min_area_frac=0.005)


def box_center(pil, frac=0.5):
    w, h = pil.size
    side = int(min(w, h) * frac)
    cx, cy = w // 2, h // 2
    half = side // 2
    return (max(0, cx - half), max(0, cy - half),
            min(w, cx + half), min(h, cy + half))


def read_split(seed=42, n=0, balanced=True):
    """Deterministic subsample of the patient-level test.csv.

    We keep one row per patient to avoid near-duplicate leakage, and by default
    balance malignant/benign for a tighter AUROC interval (disclosed choice).
    """
    import csv
    with open(SPLIT, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    rng = random.Random(seed)
    rng.shuffle(rows)
    seen = set()
    pos, neg = [], []
    for r in rows:
        if r["patient_id"] in seen:
            continue
        seen.add(r["patient_id"])
        (pos if r["diagnostic"] in MALIGNANT else neg).append(r)
    if balanced:
        k = min(len(pos), len(neg))
        pos, neg = pos[:k], neg[:k]
    out = pos + neg
    rng.shuffle(out)
    if n:
        out = out[:n]
    return out


def ensure_out(*parts):
    d = os.path.join(OUT, *parts)
    os.makedirs(d, exist_ok=True)
    return d


def dump_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
    print("  ->", path)
