# -*- coding: utf-8 -*-
"""Unified mask reader (rework-6 16:11): spatial-majority classification +
effective-legend calibration + render-color gate.

Problem: qwen-image paints legend classes with shifted colors (hair painted
light purple ~ (207,74,220) vs configured #800080). Pure per-pixel nearest-
legend distance scatters fine line/AA pixels across classes -> region_field
applies different transforms to neighbouring pixels of one line -> broken
lines. Reader's fault, not the transform's.

Fix (all deterministic):
  1) first-pass nearest legend (conf<90) as raw votes;
  2) 5x5 spatial majority vote per pixel over raw labels (unclassified px take
     neighbourhood mode if strong) -> coherent class fields, thin lines/AA
     inherit their region's class;
  3) effective legend = per-class robust median ACTUAL rendered color
     (eroded core) -> subsequent distance computations use EFFECTIVE colors;
  4) render-color gate: dE(Lab(effective), Lab(configured legend)) per class,
     reported for acceptance (threshold 25 -> flag).

Identity gate (K-47 playbook 9.4): maskread is the SOLE mask decoder, so the
identity assertion lives HERE — every consumer of a mask is asserted, whoever
calls. view comes from the caller; with view=None it is parsed from the file
name and an unparseable name is a hard reject, never a silent pass.
"""
import os
import re
import sys

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import color as _sk

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "flatbake"))
try:
    import identity
except ImportError as _e:
    raise SystemExit(
        "IDENTITY REJECT: identity module unavailable (%s) — refusing to run "
        "an unguarded mask reader" % _e)


def _hex(v):
    v = v.lstrip("#")
    return np.array([int(v[i:i + 2], 16) for i in (0, 2, 4)], float)


def read(mpath, MK, view=None):
    """returns seg (H,W int, -1 unclassified), idmap {class->label}, eff {class->rgb}, color_dE {}"""
    if view is None:
        m = re.search(r"mask-(front|back|left|right)", os.path.basename(mpath))
        if not m:
            raise SystemExit("IDENTITY REJECT: cannot derive view from mask "
                             "name %s — pass view= explicitly" % mpath)
        view = m.group(1)
    identity.assert_view(mpath, view)
    m = np.asarray(Image.open(mpath).convert("RGB")).astype(float)
    H, W = m.shape[:2]
    corners = np.concatenate([m[:20, :20].reshape(-1, 3), m[:20, -20:].reshape(-1, 3),
                              m[-20:, :20].reshape(-1, 3), m[-20:, -20:].reshape(-1, 3)])
    keys = {k: _hex(v) for k, v in MK.items()}
    keys["bg"] = np.median(corners, 0)
    ids = list(keys)
    cols = np.stack([keys[i] for i in ids])
    d = np.linalg.norm(m.reshape(-1, 3)[:, None, :] - cols[None, :, :], axis=2)
    raw = d.argmin(1)
    conf = d.min(1)
    raw = np.where(conf < 90, raw, ids.index("bg")).reshape(H, W)  # provisional bg

    # --- spatial majority vote (5x5) over raw labels, weighted by label freq
    voted = raw.copy()
    onehot = np.stack([(raw == i).astype(float) for i in range(len(ids))])
    sm = np.stack([ndimage.uniform_filter(onehot[i], size=5) for i in range(len(ids))])
    # unclassified px: take neighbourhood mode
    hole = raw == ids.index("bg")
    vmode = sm.argmax(0)
    vsum = sm.sum(0)
    strong = (np.max(sm, 0) > 0.45)
    voted = np.where(hole & strong, vmode, raw)

    # --- effective legend: robust actual render colors from voted cores
    eff = {}
    de = {}
    for i, k in enumerate(ids):
        M = voted == i
        core = ndimage.binary_erosion(M, np.ones((5, 5)))
        use = core if core.sum() > 300 else M
        if use.sum() < 200:
            continue
        rgb = np.median(m[use], 0)
        eff[k] = rgb
        if k != "bg":
            t = keys[k] / 255.0
            e = np.clip(rgb, 0, 255) / 255.0
            L1 = _sk.rgb2lab(e.reshape(1, 1, 3))[0, 0]
            L2v = _sk.rgb2lab(t.reshape(1, 1, 3))[0, 0]
            de[k] = round(float(np.linalg.norm(L1 - L2v)), 1)
    # --- re-classify against EFFECTIVE colors (conf<80), vote again
    eids = [k for k in ids if k in eff]
    ecols = np.stack([eff[k] for k in eids])
    d2 = np.linalg.norm(m.reshape(-1, 3)[:, None, :] - ecols[None, :, :], axis=2)
    lab2 = d2.argmin(1)
    con2 = d2.min(1)
    seg = np.where(con2 < 80, lab2, -1).reshape(H, W)
    onehot2 = np.stack([(seg == i).astype(float) for i in range(len(eids))])
    sm2 = np.stack([ndimage.uniform_filter(onehot2[i], size=5) for i in range(len(eids))])
    un = seg == -1
    strong2 = np.max(sm2, 0) > 0.45
    seg = np.where(un & strong2, sm2.argmax(0), seg)
    seg = np.where(un & ~strong2, -1, seg)
    idmap = {k: eids.index(k) for k in eids}
    return seg, idmap, eff, de
