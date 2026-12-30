# -*- coding: utf-8 -*-
"""K-47 acceptance set generator (parent-session, 2026-12-30).

Replaces the lost ad-hoc generators that produced gate2a/hairclose/shadowclose
images (they were never persisted -> acceptance artifacts were unreproducible,
violating playbook 9.3). Durable now:

  python make_acceptance_set.py            # all views, all products
  python make_acceptance_set.py front      # one view

Products per view (all written next to sources in refs/):
  flatpipe-<view>-gate2a-compare.png  OUTPUT|INPUT at native resolution
  hairclose-<view>-gate2a.png         hair-region crop x2 NEAREST, both panels
  shadowclose-left-gate2a.png         shadow band rows (from QC window), both panels

Geometry is anchored per run (playbook 9.1): hair crop = mask hair-class bbox
+20% margin; shadow rows = qc shadow_band window_rows. No hardcoded pixel boxes.

Three-fold verification (rev212) is done by the parent after generation:
mtime ordering, panel==source pixel check (native panels are pasted from the
loaded source arrays; x2 crops are verified by block uniformity), visual pass.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(os.path.dirname(HERE))
REFS = os.path.join(WORKTREE, "out", "char", "p01", "refs")
sys.path.insert(0, HERE)
import maskread  # noqa: E402

MK = json.load(open(os.path.join(HERE, "flatpipe-palette.json"), encoding="utf-8"))["mask_keys"]
VIEWS = ("front", "back", "left", "right")
LABEL_H = 24


def latest_n1(view):
    c = glob.glob(os.path.join(REFS, "orthof-%s-flat-n1-*.png" % view))
    if not c:
        raise SystemExit("no n1 input for " + view)
    return max(c, key=os.path.getmtime)


def hair_bbox(view):
    """hair-class bbox from canonical mask + 20% margin (geometry-anchored)."""
    mp = os.path.join(HERE, "masks", "canonical", "mask-%s-orthof.png" % view)
    seg, idmap, _, _ = maskread.read(mp, MK)
    ys, xs = np.where(seg == idmap["hair"])
    if len(ys) < 100:
        raise SystemExit("hair class empty for " + view)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    mx = int(0.2 * max(y1 - y0, x1 - x0)) + 8
    return (max(0, x0 - mx), max(0, y0 - mx),
            min(seg.shape[1], x1 + mx), min(seg.shape[0], y1 + mx))


def labeled_panel(arr, text):
    """RGB array -> panel with black label bar on top."""
    h, w = arr.shape[:2]
    canvas = Image.new("RGB", (w, h + LABEL_H), (0, 0, 0))
    canvas.paste(Image.fromarray(arr.astype(np.uint8)), (0, LABEL_H))
    d = ImageDraw.Draw(canvas)
    d.text((6, 5), text, fill=(255, 255, 0))
    return canvas


def save_pair(out_arr, in_arr, out_text, in_text, dest, scale=1):
    # versioning rule (VERSIONS.md): archive before overwrite, never in place
    if os.path.exists(dest):
        import time
        import shutil
        runid = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        adir = os.path.join(REFS, "_archive", "versions", runid + "-pre-accset")
        os.makedirs(adir, exist_ok=True)
        shutil.copy2(dest, os.path.join(adir, os.path.basename(dest)))
    o = out_arr if scale == 1 else np.asarray(
        Image.fromarray(out_arr.astype(np.uint8)).resize(
            (out_arr.shape[1] * scale, out_arr.shape[0] * scale), Image.NEAREST))
    i = in_arr if scale == 1 else np.asarray(
        Image.fromarray(in_arr.astype(np.uint8)).resize(
            (in_arr.shape[1] * scale, in_arr.shape[0] * scale), Image.NEAREST))
    po, pi = labeled_panel(o, out_text), labeled_panel(i, in_text)
    W = po.width + pi.width + 12
    H = max(po.height, pi.height)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    canvas.paste(po, (0, 0))
    canvas.paste(pi, (po.width + 12, 0))
    canvas.save(dest)
    return dest


def load(view, name):
    p = os.path.join(REFS, name % view)
    if not os.path.exists(p):
        raise SystemExit("missing " + p)
    return np.asarray(Image.open(p).convert("RGB")).astype(int)


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    made = []
    for v in VIEWS:
        if only and v != only:
            continue
        out = load(v, "flatpipe-%s-orthof.png")
        inp = np.asarray(Image.open(latest_n1(v)).convert("RGB")).astype(int)
        if out.shape != inp.shape:
            raise SystemExit("shape mismatch %s: %s vs %s" % (v, out.shape, inp.shape))
        # 1) full compare, native resolution (pixel-verifiable)
        made.append(save_pair(out, inp, "OUTPUT flatpipe-%s" % v, "INPUT n1 flat" ,
                              os.path.join(REFS, "flatpipe-%s-gate2a-compare.png" % v)))
        # 2) hairclose: mask-anchored crop x2
        x0, y0, x1, y1 = hair_bbox(v)
        made.append(save_pair(out[y0:y1, x0:x1], inp[y0:y1, x0:x1],
                              "OUTPUT hair", "INPUT hair",
                              os.path.join(REFS, "hairclose-%s-gate2a.png" % v), scale=2))
        # 3) shadowclose (left only): rows from QC window, legs x-range
        if v == "left":
            qcp = os.path.join(HERE, "qc-left-orthof.json")
            qc = json.load(open(qcp, encoding="utf-8"))
            sb = (qc.get("deltaE_to_palette") or {}).get("shadow_band") or {}
            rows = sb.get("window_rows")
            if rows:
                seg, idmap, _, _ = maskread.read(
                    os.path.join(HERE, "masks", "canonical", "mask-left-orthof.png"), MK)
                lys, lxs = np.where(seg == idmap["legs"])
                lx0, lx1 = int(lxs.min()), int(lxs.max())
                pad = 30
                box = (max(0, lx0 - pad), int(rows[0]),
                       min(seg.shape[1], lx1 + pad), int(rows[1]))
                made.append(save_pair(
                    out[box[1]:box[3], box[0]:box[2]], inp[box[1]:box[3], box[0]:box[2]],
                    "OUTPUT band", "INPUT band",
                    os.path.join(REFS, "shadowclose-left-gate2a.png")))
    for m in made:
        print("wrote", os.path.basename(m), time_str(m))


def time_str(p):
    import time
    return time.strftime("%H:%M:%S", time.localtime(os.path.getmtime(p)))


if __name__ == "__main__":
    main()
