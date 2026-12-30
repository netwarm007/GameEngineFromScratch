"""K-52 S6b A/B: constant-width outline (pre-COLOR_1 build) vs COLOR_1-driven build.

Both image sets are captured with the same camera framing, the same scene asset and the
same Viewer path, so any difference in the line map is the COLOR_1.R modulation.
Metrics, all computed on the ink mask after dropping components that touch the crop
border (the engine's dark clear colour otherwise counts as ink):

  density    = ink pixels / crop pixels
  thickness  = 2 x mean distance-to-background of ink pixels (medial-axis line width in
               image pixels) - the "how thick is the line" number
  largest    = share of the ink carried by the single largest component, i.e. how much
               of the line map is one continuous silhouette band (continuity)
  shards     = components smaller than 12 px (Freestyle-style fragments show up here)

The boot-zone block is the S15 acceptance case: the Blender render there carries the
Freestyle black fragments at the boot cuff, the engine runs an inverted hull.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import label, distance_transform_edt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "build", "s6b-out")
K47_S15 = "D:/GameEngineFromScratch.worktrees/k47-ai-character/build-nprcheck/s15"
BLENDER_BOOT = [
    os.path.join(ROOT, "Asset", "Characters", "p01", "mesh", "s15_npr_boot.png"),
    os.path.join(K47_S15, "s15_npr_boot.png"),
    os.path.join(K47_S15, "s15_boot_npr_front.png"),
]
CROP = (0.22, 0.03, 0.78, 0.86)
BOOT_ZONE = (0.30, 0.62, 0.70, 0.98)
FULL = (0.02, 0.02, 0.98, 0.98)
INK_MAX = 90
INK_SPREAD = 40


def ink(path, crop):
    a = np.asarray(Image.open(path).convert("RGB")).astype(int)
    h, w = a.shape[:2]
    x0, y0, x1, y1 = crop
    a = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    total = a.sum(2)
    spread = a.max(2) - a.min(2)
    mask = (total < INK_MAX) & (spread < INK_SPREAD)
    lab, n = label(mask)
    if n:
        border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
        border.discard(0)
        if border:
            mask = mask & np.isin(lab, list(border), invert=True)
    return mask


def stats(mask):
    if not mask.any():
        return {"density": 0.0, "thickness_px": 0.0, "largest": 0.0, "shards": 0}
    dt = distance_transform_edt(mask)
    lab, n = label(mask)
    sizes = np.bincount(lab.ravel())[1:]
    total = int(sizes.sum())
    return {
        "density": round(float(mask.mean()), 5),
        "thickness_px": round(float(2.0 * dt[mask].mean()), 3),
        "largest": round(float(sizes.max() / total), 4),
        "shards": int((sizes < 12).sum()),
    }


def main():
    tags = sys.argv[1:] or ["baseline", "color1"]
    result = {}
    for view in ["front", "side", "back", "head", "boot"]:
        row = {}
        for tag in tags:
            path = os.path.join(OUT, tag, "npr_%s.png" % view)
            if os.path.isfile(path):
                row[tag] = stats(ink(path, CROP))
        if len(row) == len(tags):
            base = tags[0]
            row["delta"] = {k: round(row[tags[-1]][k] - row[base][k], 5)
                            for k in row[base]}
        result[view] = row
    boot = {}
    for tag in tags:
        path = os.path.join(OUT, tag, "npr_boot.png")
        if os.path.isfile(path):
            boot["engine_" + tag] = stats(ink(path, BOOT_ZONE))
    for candidate in BLENDER_BOOT:
        if os.path.isfile(candidate):
            boot["blender_freestyle"] = stats(ink(candidate, FULL))
            boot["blender_source"] = candidate
            break
    result["_boot_zone"] = boot
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
