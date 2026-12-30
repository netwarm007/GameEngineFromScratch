# -*- coding: utf-8 -*-
"""Consistency gate over the four cached orthof masks (defect order 12:3x).

face/legs/hands classes must coincide with input skin pixels (2px dilation);
boots with dark input pixels. Reports per-view overlap fractions; face<0.5 =>
phantom-face class (invalid). Read-only: does not rewrite regions npz.

K-47 Top5-4 (2026-12-31): decoding is delegated to maskread.read() — this
script previously carried a second, simplified decoder (conf<80, no 5x5 vote,
no effective-legend calibration), so gate and production could disagree about
the same mask bytes. The local decoder is gone; maskread is the sole entry.
Input selection (p3 glob) is unchanged here: selection governance is Top5-1.
"""
import os, json, glob
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "out", "char", "p01", "refs")
MDIR = os.path.join(HERE, "masks")
CFG = json.load(open(os.path.join(HERE, "flatpipe-palette.json"), encoding="utf-8"))
MK = CFG["mask_keys"]

import sys
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "flatbake"))
try:
    import identity
except ImportError as _e:
    raise SystemExit("IDENTITY REJECT: identity module unavailable (%s) — "
                     "refusing to run an unguarded gate" % _e)


def hx(v):
    v = v.lstrip("#")
    return np.array([int(v[i:i + 2], 16) for i in (0, 2, 4)], float)


def _cls(idx, seg, k):
    """class pixels; a class the effective legend never calibrated is absent
    from maskread's idmap and simply has no pixels (maskgate_formal semantics)."""
    return seg == idx[k] if k in idx else np.zeros(seg.shape, bool)


def seg_of(mpath, view):
    import maskread
    seg, idx, _eff, _de = maskread.read(mpath, MK, view=view)
    return seg, idx


def main():
    rep = {}
    for v in ("front", "back", "left", "right"):
        mp = os.path.join(MDIR, "canonical", "mask-%s-orthof.png" % v)
        flat = sorted(glob.glob(os.path.join(REFS, "orthof-%s-flat-p3-*.png" % v)))[-1]
        identity.assert_view(flat, v)      # K-47 9.4: gate input must be this view
        seg, idx = seg_of(mp, v)
        im = np.asarray(Image.open(flat).convert("RGB")).astype(int)
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        skinI = (r >= 140) & (r > g + 4) & (g >= b - 6) & (r - b >= 16) & (r - b <= 140)
        lumI = 0.299 * r + 0.587 * g + 0.114 * b
        skinD = ndimage.binary_dilation(skinI, iterations=2)
        darkI = lumI <= 120
        face = _cls(idx, seg, "face")
        legs = ndimage.binary_closing(ndimage.binary_opening(_cls(idx, seg, "legs"), np.ones((3, 3))), np.ones((5, 5)))
        boots = ndimage.binary_closing(ndimage.binary_opening(_cls(idx, seg, "boots"), np.ones((3, 3))), np.ones((5, 5)))
        skirt = ndimage.binary_opening(_cls(idx, seg, "skirt"), np.ones((3, 3)))

        def fr(c, ref):
            n = int(c.sum())
            return round(float((c & ref).sum()) / n, 3) if n else None
        rep[v] = {"face_px": int(face.sum()), "face_vs_skin": fr(face, skinD),
                  "legs_vs_skin": fr(legs, skinD), "boots_vs_dark": fr(boots, darkI),
                  "skirt_vs_notcoat_notbg": round(float((skirt & (lumI > 90)).sum()) / max(1, int(skirt.sum())), 3),
                  "face_valid": (fr(face, skinD) is None or fr(face, skinD) >= 0.5)}
        print(v, json.dumps(rep[v], ensure_ascii=False), flush=True)

    json.dump(rep, open(os.path.join(MDIR, "maskgate-orthof.json"), "w"), indent=2)
    print("GATECHECK done")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
