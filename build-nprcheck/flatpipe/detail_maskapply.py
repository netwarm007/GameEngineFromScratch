"""Rework-7 supplement part 2: mask validation v2 + region authority application.

Fixes vs maskgen validate():
  - bg = corner-mode color (model paints bg gray, not legend black)
  - hands: face-colored (red) pixels OUTSIDE the head box are hands
  - hands key optional (derived), gold_trim optional (heuristic keeps it)

Application (region authority per dispatch): mask legs/hands -> skin,
mask skirt -> skirt, mask boots -> boots, mask face -> NOT repainted (approved
gradient kept); other regions keep heuristic assignment. Mode flag in QC:
mask=<view> or heuristic-fallback.

Usage: python detail_maskapply.py
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.join(HERE, "..", "..", "out", "char", "p01", "refs")
REFS = os.path.abspath(REFS)
MDIR = os.path.join(HERE, "masks")
CFG = json.load(open(os.path.join(HERE, "flatpipe-palette.json"), encoding="utf-8"))
MK = CFG["mask_keys"]
VIEWS = ("front", "back", "left", "right")

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "flatbake"))
try:
    import identity
except ImportError as _e:
    raise SystemExit("IDENTITY REJECT: identity module unavailable (%s) — "
                     "refusing to run an unguarded applier" % _e)


def hx(v):
    v = v.lstrip("#")
    return np.array([int(v[i:i + 2], 16) for i in (0, 2, 4)], float)


def load_mask(view):
    """SOLE decoder = maskread (K-47 Top5-4): the local simplified decoder
    (corner-bg + conf<80, no 5x5 vote, no effective-legend calibration) is
    gone — this script must read the same seg production reads."""
    import maskread
    seg, idx, _eff, _de = maskread.read(os.path.join(MDIR, "mask-%s.png" % view),
                                         MK, view=view)
    return seg, idx


def head_box(fg):
    rws = np.flatnonzero(fg.any(1))
    y0, y1 = int(rws[0]), int(rws[-1])
    HH = y1 - y0
    return y0, y0 + int(0.24 * HH)


def run():
    report = {}
    for v in VIEWS:
        mp = os.path.join(MDIR, "mask-%s.png" % v)
        if not os.path.exists(mp):
            report[v] = {"mode": "mask-missing"}
            continue
        seg, idx = load_mask(v)
        outp = os.path.join(REFS, "flatpipe-%s.png" % v)
        identity.assert_view(outp, v)     # K-47 9.4: apply target must be this view
        outim = np.asarray(Image.open(outp).convert("RGB")).astype(int)
        H, W = seg.shape
        fr = 16
        bg = np.median(np.concatenate([outim[:fr].reshape(-1, 3), outim[-fr:].reshape(-1, 3),
                                       outim[:, :fr].reshape(-1, 3), outim[:, -fr:].reshape(-1, 3)]), 0)
        fgR = (np.abs(outim - bg).max(2) > 24)
        # hands: red(face-colored) pixels below head box
        hy0, hy1 = head_box(fgR)
        face_i = idx["face"]
        red = seg == face_i
        hands = red.copy()
        hands[:hy1] = False
        if "hands" in idx:
            hands |= (seg == idx["hands"])
        legs = ndimage.binary_opening(seg == idx["legs"], np.ones((3, 3)))
        legs = ndimage.binary_closing(legs, np.ones((5, 5)))
        skirt = ndimage.binary_opening(seg == idx["skirt"], np.ones((3, 3)))
        boots = ndimage.binary_opening(seg == idx["boots"], np.ones((3, 3)))
        boots = ndimage.binary_closing(boots, np.ones((5, 5)))
        # fg silhouette agreement (mask non-bg & non-gray vs flatpipe fg)
        fgM = (seg != idx["bg"])
        fgM = ndimage.binary_closing(ndimage.binary_opening(fgM, np.ones((3, 3))), np.ones((7, 7)))
        iou = int((fgM & fgR).sum()) / max(1, int((fgM | fgR).sum()))
        counts = {"legs": int(legs.sum()), "skirt": int(skirt.sum()),
                  "boots": int(boots.sum()), "hands": int(hands.sum())}
        ok = iou >= 0.80 and counts["legs"] > 800 and counts["skirt"] > 800 and counts["boots"] > 400
        report[v] = {"mode": "mask" if ok else "REJECT", "iou_fg": round(iou, 3),
                     "regions_px": counts,
                     "head_box": [hy0, hy1]}
        if not ok:
            continue
        np.savez_compressed(os.path.join(MDIR, "regions-%s.npz" % v),
                            legs=legs, skirt=skirt, boots=boots, hands=hands,
                            face=(seg == face_i))
    json.dump(report, open(os.path.join(MDIR, "maskapply-report.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(report, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    run()
