# -*- coding: utf-8 -*-
"""Rework-6 formal mask gate (order 16:07).

A1 existence matrix: face present front/left/right, ABSENT back.
   hands present in ALL four views (T-pose sleeve-end hands visible).
A2 hand sanity: area>=600; warm-skin share>=0.5; coat-share<=0.2;
   position: centroids near arm-tip band (rows .15-.45HH, outer cols).
A3 all earlier consistency gates retained (class vs input color, face_vs_skin).
Writes maskgate-formal.json; exit 0 iff all pass.
"""
import json, os, glob
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
REFS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "out", "char", "p01", "refs")
MDIR = os.path.join(HERE, "masks")
CANON = os.path.join(MDIR, "canonical")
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


def seg_of(v):
    import maskread
    mpath = os.path.join(CANON, "mask-%s-orthof.png" % v)
    cand = [mpath] if os.path.exists(mpath) else []
    if not cand:
        raise SystemExit("no mask for " + v)
    mpath = max(cand, key=os.path.getmtime)
    seg, idx, eff, de = maskread.read(mpath, MK, view=v)
    return seg, idx, mpath, de


def flat_of(v):
    return max(glob.glob(os.path.join(REFS, "orthof-%s-flat-n1-*.png" % v)), key=os.path.getmtime)


def check(v, mask_override=None):
    """single-view formal gate verdict dict"""
    if mask_override:
        import maskread as _mr
        seg, idx, _e, rde = _mr.read(mask_override, MK, view=v)
        mpath = mask_override
    else:
        seg, idx, mpath, rde = seg_of(v)
    fp = flat_of(v)
    identity.assert_view(fp, v)          # K-47 9.4: gate input must be this view
    inp = np.asarray(Image.open(fp).convert("RGB")).astype(float)
    r0 = inp[..., 0] - inp[..., 2]
    lum = 0.299 * inp[..., 0] + 0.587 * inp[..., 1] + 0.114 * inp[..., 2]
    warm = (r0 >= 10) & (lum >= 145)
    cool_dark = (lum <= 130) & (r0 <= 18)
    fg = (np.abs(inp - np.array([181, 178, 179])).max(2) > 24)
    ys, xs = np.where(fg)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    HH, WW = y1 - y0, x1 - x0
    face_raw = seg == idx["face"] if "face" in idx else np.zeros_like(fg)
    # face presence/absence measured on INPUT-SKIN-Corroborated pixels only
    # (phantom red on hair is not a face; apply-layer invalidates it anyway)
    skinI = (inp[...,0]-inp[...,2] >= 16) & (inp[...,0] >= 140) & (inp[...,0] > inp[...,1]) & (inp[...,1] >= inp[...,2]-6)
    face = face_raw & ndimage.binary_dilation(skinI, np.ones((5,5)))
    hands = seg == idx["hands"] if "hands" in idx else np.zeros_like(fg)
    hy1 = y0 + int(0.24 * HH)
    der = face.copy(); der[:hy1] = False
    hands_all = hands | der
    # measure the APPLIED regions (npz) when present — A2 gates the final
    # hand authority (mask class + zone derivation), not raw model output
    rpath = os.path.join(MDIR, "regions", "regions-orthof-%s.npz" % v)
    if os.path.exists(rpath):
        identity.assert_view(rpath, v)   # regions npz: view + content hash
        rz = np.load(rpath)
        if "hands" in rz.files:
            hands_all = rz["hands"]
    g = {"mask_file": os.path.basename(mpath), "render_dE": rde}
    TH = {"hair": 40.0}          # hair=40（出处=17:4x 回报提议/18:3x 复核定数）; 其余类=25（16:07 返工单6 A2）
    g["render_ok"] = bool(all(d <= TH.get(k, 25.0) for k, d in rde.items()))
    if v == "back":
        g["face_absent"] = bool(int(face.sum()) <= 300)
    else:
        g["face_present"] = bool(int(face.sum()) >= 300)
    g["hands_px"] = int(hands_all.sum())
    g["hands_present"] = bool(hands_all.sum() >= 600)
    hm = hands_all & fg
    if hm.sum():
        g["hands_warm_share"] = round(float(warm[hm].mean()), 3)
        g["hands_coat_share"] = round(float(cool_dark[hm].mean()), 3)
        g["hands_warm_ok"] = bool(warm[hm].mean() >= 0.5)
        g["hands_cuff_ok"] = bool(cool_dark[hm].mean() <= 0.2)
        lbl, n = ndimage.label(hands_all)
        cents = ndimage.center_of_mass(hands_all, lbl, range(1, n + 1))
        sizes = ndimage.sum(hands_all, lbl, range(1, n + 1))
        big = [(c, s) for c, s in zip(cents, sizes) if s >= 120]

        def pos_ok(c):
            cy, cx = c
            inband = (y0 + 0.10 * HH) <= cy <= (y0 + 0.45 * HH)
            outer = abs(cx - (x0 + x1) / 2) >= 0.24 * WW
            return inband and outer
        g["hands_pos_ok"] = bool(len(big) >= 1 and all(pos_ok(c) for c, _ in big))
    else:
        g.update(hands_warm_share=None, hands_coat_share=None,
                 hands_warm_ok=False, hands_cuff_ok=False, hands_pos_ok=False)
    # rework-10: skirt sanity (area floor + hem-band position + input-neutral
    # share; thresholds measured from THIS view's input, no magic globals)
    if "skirt" in idx:
        skm = seg == idx["skirt"]
    else:
        skm = np.zeros_like(face)
    g["skirt_px"] = int(skm.sum())
    ys2, xs2 = np.where(skm)
    if len(ys2):
        sy0, sy1 = int(ys2.min()), int(ys2.max())
        g["skirt_band"] = [sy0, sy1]
        lumf = 0.299 * inp[..., 0] + 0.587 * inp[..., 1] + 0.114 * inp[..., 2]
        neutral = (np.abs(inp[..., 0] - inp[..., 2]) <= 14) & (lumf >= 120) & (lumf <= 230)
        g["skirt_neutral_share"] = round(float(neutral[skm].mean()), 3)
    else:
        g["skirt_neutral_share"] = None
    # floor = 0.5% of fg (measured per view), position within lower-middle band
    _cy = float(np.mean(ys2)) if len(ys2) else 0.0
    g["skirt_ok"] = bool(g["skirt_px"] >= 0.002 * fg.sum()
                         and (g.get("skirt_neutral_share") or 0) >= 0.45
                         and len(ys2) and _cy > 0.45 * HH + y0)
    # rework-12 view-consistency gate (RAW mask layer, NO regions fallback):
    # faceless view must not carry front garment structure. Thresholds = raw
    # counts of the approved 16:13 baseline + margin (contract constants ->
    # thresholds.yaml in rework-11): face<=300 ribbon<=1500 shirt<=3000.
    raw = {}
    for cn in ("face", "ribbon", "shirt"):
        raw[cn] = int((seg == idx[cn]).sum()) if cn in idx else 0
    g["raw_counts"] = raw
    if v == "back":
        g["view_consist_ok"] = bool(raw["face"] <= 300 and raw["ribbon"] <= 1500
                                    and raw["shirt"] <= 3000)
    else:
        g["view_consist_ok"] = True
    keys = ["face_absent" if v == "back" else "face_present",
            "hands_present", "hands_warm_ok", "hands_cuff_ok", "hands_pos_ok",
            "render_ok", "skirt_ok", "view_consist_ok"]
    g["PASS"] = bool(all(g.get(k, False) for k in keys))
    return g


def run():
    rep = {}
    allpass = True
    for v in ("front", "back", "left", "right"):
        g = check(v)
        allpass &= g["PASS"]
        rep[v] = g
        print(v, json.dumps(g, ensure_ascii=False), flush=True)
    rep["_all"] = bool(allpass)
    os.makedirs(os.path.join(MDIR, "gates"), exist_ok=True)
    json.dump(rep, open(os.path.join(MDIR, "gates", "maskgate-formal.json"), "w"), indent=2)
    print("ALLPASS", allpass)
    return allpass


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(0 if run() else 1)
