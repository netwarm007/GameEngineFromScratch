#!/usr/bin/env python3
"""K-41 quality round 4: scriptable alpha-to-coverage edge metrics.

Quantifies how leaf-cutout silhouettes resolve at pixel level in Viewer
screenshots for the A2C permutation of the PBR pipeline (docs companion to
this PR). Motivation (graphics review rule): quality judgments must be
backed by re-computable numbers, not by eyeballing a screenshot.

Method:
  1. The analysis window is taken automatically: the bounding box of
     strongly green pixels (greenness > 48) restricted to the 3D viewport
     panel, or an explicit --rect for fixed framing.
  2. Inside the window, classes are local: the median greenness of the
     window border anchors the background level B; leaf interior is
     greenness >= B + 40, intermediate (partial coverage) is [B+10, B+40).
  3. Per-pixel step analysis over the 8-neighborhood, restricted to the
     silhouette band (pixels whose neighborhood straddles B):

       hard_step_share      share of band pixels whose 8-neighborhood goes
                            straight from background (< B) to interior
                            (>= B + 40): a one-pixel binary jump, the
                            signature of alpha-test cut edges rendered
                            without coverage blending.
       soft_edge_share      share of band pixels with at least two
                            intermediate neighbors: graded edges (bilinear
                            filtering and A2C dither both contribute; the
                            before/after shift is the coverage gain).
       fringe_density       intermediate pixels per band pixel (total
                            soft-coverage population).
       dither_isolation     fraction of intermediate pixels with <= 1
                            same-class 4-neighbor: A2C coverage dither
                            yields isolated dots; bilinear ramps cluster.
       leaf_coverage        (interior + 0.5*intermediate) / window area:
                            sub-pixel aware leaf area, grows as hard discard
                            turns fringe into partial coverage.

  Noise floor: run the same executable twice into different files; the
  before/after deltas must exceed the same-exe delta (wind phase is
  wall-clock). All values are derived from PNG bytes only.

Usage:
  python k41_a2c_edge_metrics.py img.png [img2.png ...]
      [--rect X0 Y0 X1 Y1] [--canvas X0 Y0 X1 Y1]
      [--mode leaf|viewport] [--json out.json] [--pair out.png]

--canvas defaults to the docked Viewer panel content rect of the 1016x760
windowed capture ("[GraphicsManager] Resize Canvas to 715x485" + imgui.ini
Viewer window at 285,22): (293, 47, 1008, 532).
"""
import argparse
import json
import sys

import numpy as np
from PIL import Image

DEFAULT_CANVAS = (293, 47, 1008, 532)


def load_greenness(path, rect=None):
    a = np.asarray(Image.open(path).convert("RGB")).astype(np.int32)
    if rect:
        x0, y0, x1, y1 = rect
        a = a[y0:y1, x0:x1]
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    return g - np.maximum(r, b)


def auto_window(gn, canvas=DEFAULT_CANVAS, thr=48):
    """Bounding box of strong-green pixels inside the canvas, padded."""
    x0, y0, x1, y1 = canvas
    mask = np.zeros_like(gn, dtype=bool)
    mask[y0:y1, x0:x1] = gn[y0:y1, x0:x1] > thr
    ys, xs = np.nonzero(mask)
    if len(xs) < 64:
        return None
    px = 12
    bx0 = max(0, xs.min() - px)
    by0 = max(0, ys.min() - px)
    bx1 = min(gn.shape[1], xs.max() + px + 1)
    by1 = min(gn.shape[0], ys.max() + px + 1)
    return bx0, by0, bx1, by1


def nb_extremes(v):
    p = np.pad(v, 1, mode="edge")
    mins = np.full(v.shape, 1 << 30)
    maxs = np.full(v.shape, -(1 << 30))
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            w = p[dy:dy + v.shape[0], dx:dx + v.shape[1]]
            mins = np.minimum(mins, w)
            maxs = np.maximum(maxs, w)
    return mins, maxs


def measure(gn):
    border = np.concatenate([gn[0:4, :].ravel(), gn[-4:, :].ravel(),
                             gn[:, 0:4].ravel(), gn[:, -4:].ravel()])
    B = float(np.median(border))
    interior = gn >= B + 40
    intermed = (gn >= B + 10) & (gn < B + 40)
    nmin, nmax = nb_extremes(gn)
    band = (nmin < B + 10) & (nmax >= B + 40)
    hard = band & (nmin < B) & (nmax >= B + 40)

    h, w = intermed.shape
    pad = np.pad(intermed, 1, mode="constant")
    conv = np.zeros((h, w), dtype=np.int32)
    for dy in range(3):
        for dx in range(3):
            conv += pad[dy:dy + h, dx:dx + w]
    soft = band & (conv >= 2)

    same = np.zeros((h, w), dtype=np.int32)
    for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
        same += pad[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    isolated = intermed & (same <= 1)

    npix = gn.size
    n_band = int(band.sum())
    n_inter = int(intermed.sum())
    return {
        "bg_anchor": round(B, 1),
        "leaf_coverage": round(float(interior.sum() + 0.5 * n_inter) / npix, 4),
        "hard_step_share": (round(float(hard.sum()) / n_band, 4)
                            if n_band else None),
        "soft_edge_share": (round(float(soft.sum()) / n_band, 4)
                            if n_band else None),
        "fringe_density": (round(n_inter / n_band, 4) if n_band else None),
        "dither_isolation": (round(float(isolated.sum()) / n_inter, 4)
                             if n_inter else None),
        "band_px": n_band,
        "intermediate_px": n_inter,
    }


def side_by_side(images, out_png):
    canvas = Image.new("RGB",
                       (sum(im.width for im in images) + 4 * (len(images) - 1),
                        max(im.height for im in images)),
                       (16, 16, 16))
    x = 0
    for im in images:
        canvas.paste(im, (x, 0))
        x += im.width + 4
    canvas.save(out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--rect", type=int, nargs=4, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--canvas", type=int, nargs=4, default=None,
                    metavar=("X0", "Y0", "X1", "Y1"))
    ap.add_argument("--mode", choices=["viewport", "leaf"], default="leaf")
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--pair", default=None)
    args = ap.parse_args()

    canvas = tuple(args.canvas) if args.canvas else DEFAULT_CANVAS
    results = {}
    crops = {}
    for path in args.images:
        gn = load_greenness(path)
        if args.rect:
            r = args.rect
        elif args.mode == "leaf":
            r = auto_window(gn, canvas)
            if r is None:
                print(f"{path}: no leaf window found", file=sys.stderr)
                results[path] = None
                continue
        else:
            r = canvas
        x0, y0, x1, y1 = r
        results[path] = measure(gn[y0:y1, x0:x1])
        crops[path] = Image.open(path).convert("RGB").crop(r)
    text = json.dumps(results, indent=2)
    print(text)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    if args.pair:
        if len(crops) != 2:
            print("--pair needs exactly 2 images", file=sys.stderr)
            return 2
        side_by_side(list(crops.values()), args.pair)
        print("pair written:", args.pair)
    return 0


if __name__ == "__main__":
    sys.exit(main())
