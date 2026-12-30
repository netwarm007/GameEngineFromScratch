# -*- coding: utf-8 -*-
"""K-47 task-B: skirt-shadow band vs below-skin Lab measurement (§9.2 复核).

Reproduces the 21:16 parent measurement on left view:
  band (压平带) vs below (下方肤色), both restricted to legs class,
  on the OUTPUT color layer (flatpipe-left-orthof.png) and on the
  INPUT n1 flat (orthof-left-flat-*.png) baseline.

Geometry = rework-10 window (hem row anchored), NOT euclid 30px:
  hemrow = last skirt row; N = 0.075 * valid row span;
  window rows [hemrow-12, hemrow+N).

Run:  python shadow_lab_check.py [view]
Prints candidate band/below definitions so the definition matching the
briefed numbers (output band L*92.2/a+2.0/b+4.6/C5.0 vs below
L*90.4/a+2.8/b+9.1/C9.5, dE 4.9 / median 6.6; input L*75.0 vs 87.2)
can be identified before any fix.
"""
import glob
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import color as skcolor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flatpipe  # noqa: E402

REFS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "out", "char", "p01", "refs")
VIEW = sys.argv[1] if len(sys.argv) > 1 else "left"


def lab_stats(px):
    """px (N,3) RGB 0-255 -> dict of mean Lab / C."""
    lab = skcolor.rgb2lab(px / 255.0)
    m = lab.mean(0)
    c = np.hypot(m[1], m[2])
    return {"L": round(float(m[0]), 1), "a": round(float(m[1]), 1),
            "b": round(float(m[2]), 1), "C": round(float(c), 1)}, lab


def de(a, b):
    return round(float(np.linalg.norm(np.asarray(a) - np.asarray(b))), 2)


def main():
    flat = sorted([f for f in glob.glob(os.path.join(REFS, "orthof-%s-flat-*.png" % VIEW))
                   if "record" not in f], key=os.path.getmtime)[-1]
    outp = os.path.join(REFS, "flatpipe-%s-orthof.png" % VIEW)
    _im, _a, a2, valid, _bg, _cb, _er = flatpipe.load_l0(flat, VIEW)
    H, W = valid.shape
    rz = np.load(os.path.join(HERE, "masks", "regions", "regions-orthof-%s.npz" % VIEW))
    legs = rz["legs"] & valid
    skirt = rz["skirt"] & valid
    hands = rz["hands"] & valid if "hands" in rz.files else np.zeros_like(legs)

    syr = np.flatnonzero(skirt.any(1))
    hemrow = int(syr[-1]) if syr.size else 0
    vr = np.flatnonzero(valid.any(1))
    N = int(0.075 * (vr[-1] - vr[0]))
    win = np.zeros((H, W), bool)
    win[max(0, hemrow - 12):hemrow + N] = True
    deep = ndimage.binary_erosion(legs, np.ones((9, 9))) & valid

    band_legs = win & legs & ~skirt
    rows = np.arange(H)[:, None] * np.ones((1, W), int)
    below_win = legs & (rows > hemrow + N)
    below_hem = legs & (rows > hemrow)
    deep_below = deep & (rows > hemrow + N)

    out_img = np.asarray(Image.open(outp).convert("RGB")).astype(float)
    in_img = np.asarray(Image.open(flat).convert("RGB")).astype(float)

    for label, img in (("OUTPUT", out_img), ("INPUT", in_img)):
        print("== %s %s ==" % (label, os.path.basename(outp if label == "OUTPUT" else flat)))
        for bname, bm in (("band=win&legs&~skirt", band_legs),):
            for dname, dm in (("below=legs>win", below_win),
                              ("below=legs>hem", below_hem),
                              ("below=deep>win", deep_below),
                              ("below=deep", deep)):
                if bm.sum() < 50 or dm.sum() < 50:
                    continue
                bs, blab = lab_stats(img[bm])
                ds, dlab = lab_stats(img[dm])
                de_mean = de(blab.mean(0), dlab.mean(0))
                med = float(np.median(np.linalg.norm(blab - dlab.mean(0)[None, :], axis=1)))
                print("  %-22s %-16s band %s | below %s | dE_mean %.2f median %.2f"
                      % (bname, dname, bs, ds, de_mean, med))
        # hands variant of band
        bh = win & (legs | hands) & ~skirt
        if bh.sum() > 50 and below_win.sum() > 50:
            bs, blab = lab_stats(img[bh])
            ds, dlab = lab_stats(img[below_win])
            de_mean = de(blab.mean(0), dlab.mean(0))
            med = float(np.median(np.linalg.norm(blab - dlab.mean(0)[None, :], axis=1)))
            print("  %-22s %-16s band %s | below %s | dE_mean %.2f median %.2f"
                  % ("band=win&(legs|hands)", "below=legs>win", bs, ds, de_mean, med))
        print("  geometry: hemrow=%d N=%d window=[%d,%d) band_px=%d below_px=%d deep_px=%d"
              % (hemrow, N, max(0, hemrow - 12), hemrow + N,
                 int(band_legs.sum()), int(below_win.sum()), int(deep.sum())))


if __name__ == "__main__":
    main()
