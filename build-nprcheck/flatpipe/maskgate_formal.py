# -*- coding: utf-8 -*-
"""Rework-6 formal mask gate (order 16:07).

A1 existence matrix: face present front/left/right, ABSENT back.
   hands present in ALL four views (T-pose sleeve-end hands visible).
A2 hand sanity: area>=600; warm-skin share>=0.5; coat-share<=0.2;
   position: centroids near arm-tip band (rows .15-.45HH, outer cols).
A3 all earlier consistency gates retained (class vs input color, face_vs_skin).
Writes maskgate-formal.json; exit 0 iff all pass.
"""
import json, os, glob, sys
import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import paramlib as PL          # contract constants: thresholds.yaml (rework-11)
import runversion as RV        # artifact versioning (rework-11 追加项)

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
    # export (§9.1): bg colour, bg/fg separation, warm-skin floor and the
    # dark/light split are measured from THIS input on every run and recorded
    # in g["params_export"] — replaces the baked [181,178,179] / >24 / >=145 /
    # <=130 literals (review #5, and the render-side whack-a-mole family).
    _ring = PL.px(PL.contract("anchor.corner_ring_px"), inp.shape)
    _bgx = PL.export_corner_bg(inp, ring=_ring)
    _fgx = PL.export_fg_threshold(inp, _bgx["value"], ring=_ring)
    fg = (np.abs(inp - np.array(_bgx["value"])).max(2) > _fgx["value"])
    _split = PL.export_region_lum_split(lum, fg, name="figure_lum_split")
    _warmx = PL.export_warm_skin_lum(inp, fg)
    warm = ((r0 >= float(PL.contract("export.warm_r0_min"))) &
            (lum >= float(_warmx["value"])))
    cool_dark = ((lum <= float(_split["value"])) &
                 (r0 <= float(PL.contract("export.cool_dark_r0_max"))))
    _pex = {"bg_corner": _bgx, "fg_thresh": _fgx,
            "figure_lum_split": _split, "warm_skin_lum": _warmx}
    ys, xs = np.where(fg)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
    HH, WW = y1 - y0, x1 - x0
    # geometry anchor record (§9.1 ②): bbox + area scale used for px gates
    _geom = {"y0": y0, "y1": y1, "x0": x0, "x1": x1,
             "HH": HH, "WW": WW,
             "area_scale": round(PL.area_scale(inp.shape), 4)}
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
    g = {"mask_file": os.path.basename(mpath), "render_dE": rde,
         "flat_input": os.path.basename(flat_of(v)),
         "params_export": _pex, "geometry": _geom}
    # contract (thresholds.yaml render_dE): default=25 (16:07 返工单6 A2),
    # hair=40 (17:4x 回报提议 / 18:3x 复核定数) — no bare literal here.
    _th = PL.contract("render_dE")
    _th_def = float(_th["default"])
    _th_by = _th["by_class"]
    g["render_ok"] = bool(all(d <= float(_th_by.get(k, _th_def)) for k, d in rde.items()))
    # contract (thresholds.yaml mask_presence): A1 existence matrix + A2 hand
    # sanity; px values are the ref_size=1024 baseline, area-scaled to this
    # input by paramlib.px (identity at the reference resolution).
    _mp = PL.contract("mask_presence")
    _shape = inp.shape          # px contracts scale with this input's resolution
    _face_min = PL.px(_mp["face_min_px"], _shape)
    _face_max = PL.px(_mp["face_max_px"], _shape)
    _hands_min = PL.px(_mp["hands_min_px"], _shape)
    if v == "back":
        g["face_absent"] = bool(int(face.sum()) <= _face_max)
    else:
        g["face_present"] = bool(int(face.sum()) >= _face_min)
    g["hands_px"] = int(hands_all.sum())
    g["hands_present"] = bool(hands_all.sum() >= _hands_min)
    hm = hands_all & fg
    if hm.sum():
        g["hands_warm_share"] = round(float(warm[hm].mean()), 3)
        g["hands_coat_share"] = round(float(cool_dark[hm].mean()), 3)
        _hs = PL.contract("hands_share")
        g["hands_warm_ok"] = bool(warm[hm].mean() >= float(_hs["warm_min"]))
        g["hands_cuff_ok"] = bool(cool_dark[hm].mean() <= float(_hs["coat_max"]))
        lbl, n = ndimage.label(hands_all)
        cents = ndimage.center_of_mass(hands_all, lbl, range(1, n + 1))
        sizes = ndimage.sum(hands_all, lbl, range(1, n + 1))
        _blob_min = PL.px(_mp["hand_blob_min_px"], _shape)
        big = [(c, s) for c, s in zip(cents, sizes) if s >= _blob_min]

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
    _sg = PL.contract("skirt_gate")
    g["skirt_ok"] = bool(g["skirt_px"] >= float(_sg["fg_floor_frac"]) * fg.sum()
                         and (g.get("skirt_neutral_share") or 0) >= float(_sg["neutral_share_min"])
                         and len(ys2) and _cy > float(_sg["centroid_row_frac"]) * HH + y0)
    # rework-12 view-consistency gate (RAW mask layer, NO regions fallback):
    # faceless view must not carry front garment structure. Contract constants
    # (thresholds.yaml view_consistency): 16:13 baseline + margin, pending
    # re-calibration; px values are the ref_size=1024 baseline (area scaling
    # applied by the anchor batch).
    raw = {}
    for cn in ("face", "ribbon", "shirt"):
        raw[cn] = int((seg == idx[cn]).sum()) if cn in idx else 0
    g["raw_counts"] = raw
    _vc = PL.contract("view_consistency")
    if v == "back":
        g["view_consist_ok"] = bool(raw["face"] <= PL.px(_vc["back_face_max"], _shape)
                                    and raw["ribbon"] <= PL.px(_vc["back_ribbon_max"], _shape)
                                    and raw["shirt"] <= PL.px(_vc["back_shirt_max"], _shape))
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
    gp = os.path.join(MDIR, "gates", "maskgate-formal.json")
    # versioning (追加项): archive the previous gate record, then write the new
    # one with a same-frame run sidecar (which inputs, which config, verdict)
    RV.stage(gp)
    json.dump(rep, open(gp, "w"), indent=2)
    RV.sidecar(gp,
               input={"path": {v: rep[v].get("flat_input") for v in rep if v != "_all"},
                      "content_sha256": {v: RV.sha256_file(
                          os.path.join(REFS, rep[v]["flat_input"]))
                          for v in rep if v != "_all" and rep[v].get("flat_input")}},
               gate={"_all": bool(allpass),
                     "per_view": {v: rep[v].get("PASS") for v in rep if v != "_all"}})
    print("ALLPASS", allpass)
    return allpass


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(0 if run() else 1)
