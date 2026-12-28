"""K-52 S6b: regional line-width profile of the silhouette band.

COLOR_1 is authored per region (s15 manifest: face/eye = 0, hair = 1, crease = 1, soft
= 0.5), so a pass that actually consumes it must produce a *spatially varying* band.
A constant-width extrusion cannot. This takes the largest ink component (the outer
band), splits it by normalized height and reports the medial-axis width
(2 x distance-to-background) in each third, plus the authored value expected there.

Usage: python s6b-widthprofile.py <tag> <view> [...]
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import label, distance_transform_edt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK_MAX = 90
INK_SPREAD = 40
# View -> crop that isolates the character silhouette (fractions of the frame).
CROPS = {
    "front": (0.30, 0.06, 0.70, 0.79),
    "side": (0.30, 0.06, 0.70, 0.79),
    "back": (0.30, 0.06, 0.70, 0.79),
    "head": (0.25, 0.06, 0.75, 0.79),
    "boot": (0.28, 0.06, 0.72, 0.79),
}


def band(path, crop):
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    h, w = a.shape[:2]
    x0, y0, x1, y1 = crop
    a = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    mask = (a.sum(2) < INK_MAX) & ((a.max(2) - a.min(2)) < INK_SPREAD)
    lab, n = label(mask)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    return lab == (1 + int(np.argmax(sizes)))


def profile(path, crop):
    b = band(path, crop)
    if b is None or not b.any():
        return None
    ys, xs = np.where(b)
    y0, y1 = ys.min(), ys.max()
    dt = distance_transform_edt(b)
    out = {}
    top, height = y0, (y1 - y0 + 1)
    for name, lo, hi in (("upper_third", 0.0, 0.33), ("middle_third", 0.33, 0.66),
                        ("lower_third", 0.66, 1.0)):
        sel = (ys >= top + int(lo * height)) & (ys < top + int(hi * height))
        if not sel.any():
            out[name] = None
            continue
        widths = 2.0 * dt[ys[sel], xs[sel]]
        out[name] = {
            "mean_width_px": round(float(widths.mean()), 3),
            "p90_width_px": round(float(np.percentile(widths, 90)), 3),
            "max_width_px": round(float(widths.max()), 3),
            "pixels": int(sel.sum()),
        }
    out["band_pixels"] = int(b.sum())
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "color1"
    views = sys.argv[2:] or ["front", "side", "back", "head"]
    result = {}
    for view in views:
        path = os.path.join(ROOT, "build", "s6b-out", tag, "npr_%s.png" % view)
        if os.path.isfile(path):
            result[view] = profile(path, CROPS.get(view, CROPS["front"]))
    print(json.dumps({"tag": tag, "profile": result}, indent=2))

