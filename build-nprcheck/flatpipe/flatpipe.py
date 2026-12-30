"""K-47 standard flat-color pipeline PROTOTYPE (design v2, L0->L1->L2->L3->L4).

Zero API / zero cash: pure numpy+scipy+PIL. Deterministic (histogram peaks, no
random). Config-driven by flatpipe-palette.json (bands + protect + region priors).

Run:  python flatpipe.py            # all four approved views
Out:  out/char/p01/refs/flatpipe-<view>.png
      build-nprcheck/flatpipe/qc-<view>.json + report.json + crops
"""
import colorsys
import json
import os
import sys
import time

import numpy as np
from PIL import Image
from scipy import ndimage

import paramlib as PL          # contract constants: thresholds.yaml (rework-11)
import runversion as RV        # artifact versioning (rework-11 追加项)

HERE = os.path.dirname(os.path.abspath(__file__))
# K47_WORKTREE: default unchanged (author worktree); the assert-gate worktree
# sets it so every read/write stays inside its own data copy.
WORKTREE = os.environ.get("K47_WORKTREE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # D65: derive from __file__, no hardcoded local path
REFS = os.path.join(WORKTREE, "out", "char", "p01", "refs")
CFG = json.load(open(os.path.join(HERE, "flatpipe-palette.json"), encoding="utf-8"))

sys.path.insert(0, os.path.join(os.path.dirname(HERE), "flatbake"))
try:
    import identity
except ImportError as _e:
    raise SystemExit("IDENTITY REJECT: identity module unavailable (%s) — "
                     "refusing to run an unguarded pipeline" % _e)

VIEWS = {
    "front": "R2frontstab-front-20261229-1325.png",
    "back": "R2backstab-back-20261229-1334.png",
    "left": "R2sides-left-20261229-1348.png",
    "right": "R2sides-right-20261229-1348.png",
}


def hex2rgb(v):
    v = v.lstrip("#")
    return np.array([int(v[i:i + 2], 16) for i in (0, 2, 4)], float)


def rgb2hls_vec(arr):
    """arr (N,3) float 0-255 -> h(0-360), l(0-100), s(0-100)"""
    a = arr / 255.0
    mx = a.max(1)
    mn = a.min(1)
    l = (mx + mn) / 2.0
    d = mx - mn
    s = np.where(l > 0.5, d / np.maximum(2.0 - mx - mn, 1e-9),
                 np.where(l < 0.5, d / np.maximum(mx + mn, 1e-9), 0.0))
    h = np.zeros_like(l)
    idx = d > 1e-6
    r, g, b = a[:, 0], a[:, 1], a[:, 2]
    hh = np.zeros_like(l)
    m = idx & (mx == r)
    hh[m] = ((g[m] - b[m]) / d[m]) % 6
    m = idx & (mx == g) & ~m
    hh[m] = (b[m] - r[m]) / d[m] + 2
    m = idx & ~m & (mx == b)
    hh[m] = (r[m] - g[m]) / d[m] + 4
    h = hh * 60.0
    return h, l * 100.0, s * 100.0


def in_band(h, l, s, band):
    ok = np.ones_like(l, bool)
    if "h" in band:
        ok &= (h >= band["h"][0]) & (h <= band["h"][1])
    if "h_wrap" in band:  # wraps through 360
        a, b_ = band["h_wrap"]
        ok &= (h >= a) | (h <= b_)
    if "l" in band:
        ok &= (l >= band["l"][0]) & (l <= band["l"][1])
    if "s_min" in band:
        ok &= s >= band["s_min"]
    if "s_max" in band:
        ok &= s <= band["s_max"]
    return ok


def bands_overlap_check():
    """grid sanity: no HLS sample may fall in two bands (design: overlap=config bug)."""
    hg, lg, sg = np.meshgrid(np.arange(0, 360, 4.0), np.arange(0, 100, 1.0),
                             np.arange(0, 100, 4.0), indexing="ij")
    hs, ls, ss = hg.ravel(), lg.ravel(), sg.ravel()
    hits = np.zeros(hs.shape, int)
    for c in CFG["colors"]:
        hits += in_band(hs, ls, ss, c["band"])
    return int((hits > 1).sum())


def load_l0(path, view=None):
    # K-47 9.4: the four-view main-chain inputs die here on identity mismatch
    # (view=None is never a pass: assert_view rejects it against any sidecar).
    identity.assert_view(path, view)
    im = Image.open(path).convert("RGB")
    a = np.asarray(im).astype(float)
    h, w, _ = a.shape
    # anchor: border ring width scales with the resolution (16 px at ref_size)
    fr = max(int(PL.contract("anchor.ring_min_px")),
             PL.px(PL.contract("anchor.border_ring_px"), (h, w)))
    border = np.concatenate([a[:fr].reshape(-1, 3), a[-fr:].reshape(-1, 3),
                             a[:, :fr].reshape(-1, 3), a[:, -fr:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    # export (§9.1): the bg/fg separation is measured from THIS input on every
    # run (method picked by thresholds.yaml export.fg_method) and recorded in
    # the QC json — the bare `> 24` whack-a-mole constant is gone.
    _fgx = PL.export_fg_threshold(a, bg, ring=fr)
    TH_FG = _fgx["value"]
    fg = (np.abs(a - bg).max(axis=2) > TH_FG)
    # L0 card: near-white neutral blob in the bottom-left corner (threshold
    # relaxed to 195 + chroma gate per seq2742 defect #4; corner tightened so
    # bright legs are never inside reg)
    reg = np.zeros((h, w), bool)
    reg[int(0.76 * h):, :int(0.42 * w)] = True
    chroma = a.max(axis=2) - a.min(axis=2)
    nw = (a.min(axis=2) > 195) & (chroma < 30) & reg
    nw = ndimage.binary_fill_holes(ndimage.binary_dilation(nw, iterations=12))
    nw = ndimage.binary_opening(nw, iterations=4)   # drop thin bridges
    lab0, n0 = ndimage.label(nw)
    keep = [i for i in range(1, n0 + 1)
            if (lab0 == i).sum() > PL.px(PL.contract("anchor.card_blob_min_px"), (h, w))]
    card = np.isin(lab0, keep) & reg if keep else np.zeros((h, w), bool)
    card_box = None
    labf, nf = ndimage.label(fg)
    figmain = np.zeros_like(fg)
    if nf:
        fsizes = ndimage.sum(fg, labf, range(1, nf + 1))
        figmain = ndimage.binary_dilation(labf == (int(np.argmax(fsizes)) + 1), iterations=2)
    ov = CFG.get("card_override", {}).get(view) if view else None
    if ov:
        rect = np.zeros((h, w), bool)
        rect[ov[1]:min(ov[3] + 1, h), ov[0]:min(ov[2] + 1, w)] = True
        rect &= ~figmain
        card, card_box = rect, list(ov)
    elif keep:
        ys, xs = np.nonzero(card)
        cx0, cx1, cy0 = int(xs.min()), int(xs.max()), int(ys.min())
        rect = np.zeros((h, w), bool)
        rect[cy0:h, max(0, cx0 - 10):int(0.42 * w)] = True
        rect &= ~figmain
        card = rect
        card_box = [max(0, cx0 - 10), cy0, int(0.42 * w), h - 1]
    wm = np.zeros((h, w), bool)
    wm[int(0.84 * h):, int(0.55 * w):] = True
    wm &= ~figmain          # defect-A fix: watermark zone never eats the figure
    erased = (card | wm)
    a2 = a.copy()
    a2[erased] = bg                      # L0: card+watermark painted out with bg
    valid = (np.abs(a2 - bg).max(axis=2) > TH_FG)
    valid = ndimage.binary_fill_holes(valid)   # skirt gray ~= bg gray: fill
    valid[erased] = False                       # enclosed holes back into fg
    return im, a, a2, valid, bg, card_box, erased, {"fg_thresh": _fgx}


def cluster_l1(a2, valid):
    """deterministic histogram-peak clustering on fg pixels (quantize step 8).
    Returns centers and a full-image cluster label (-1 outside valid)."""
    px = a2[valid]
    key = (px // 8 * 8).astype(np.int32)
    uniq, cnt = np.unique(key, axis=0, return_counts=True)
    order = np.lexsort((uniq[:, 0] + uniq[:, 1] * 256 + uniq[:, 2] * 65536, -cnt))
    centers, tot = [], len(px)
    for i in order:
        c = uniq[i]
        if cnt[i] < tot * 0.0008:
            break
        if all(np.linalg.norm(c - cc) > 24 for cc in centers):
            centers.append(c)
        if len(centers) >= 40:
            break
    centers = np.array(centers, np.int32)
    H, W = a2.shape[:2]
    fullkey = (a2 // 8 * 8).astype(np.int32).reshape(-1, 3)
    bestd = np.full(fullkey.shape[0], np.inf, np.float64)
    bestlab = np.zeros(fullkey.shape[0], np.int16)
    for ci in range(centers.shape[0]):
        dd = ((fullkey - centers[ci]) ** 2).sum(1)
        upd = dd < bestd
        bestd[upd] = dd[upd]
        bestlab[upd] = ci
    lab = bestlab.reshape(H, W)
    lab[~valid] = -1
    return centers, lab


def family_of_cluster(rgbmean, cy, cx, hh, fig, fig_cx, fig_w, fig_h):
    """Assign cluster->family deterministically.
    Primary: nearest palette hex in RGB (capped). Tiebreak/override: L3 vertical
    prior for the light trio (hair/shirt/skirt — HSL saturation is unstable near
    white, so bands alone mis-split them; spatial rows decide) and dark pair
    (coat vs boots by lum). Strict-band result kept as `bandhit` for QC.
    PROTOTYPE FINDING: HLS-band config needs chroma-based rework; nearest-RGB +
    spatial prior is the stable core."""
    rgb = np.asarray(rgbmean, float).reshape(1, 3)[0]
    pal = np.array([hex2rgb(c["hex"]) for c in CFG["colors"]])
    d = np.linalg.norm(pal - rgb[None, :], axis=1)
    nn = int(d.argmin())
    dist = float(d[nn])
    names = [c["name"] for c in CFG["colors"]]
    hv, lv, sv = rgb2hls_vec(rgb[None, :])
    l = float(lv[0])
    chroma = float(rgb.max() - rgb.min())
    y0, chin, waist, hem = fig
    fam = names[nn]
    warm = float(rgb[0] - rgb[2])
    cool = float(rgb[2] - rgb[0])
    # neutral mid-gray = AA outline between dark coat and light bg; design says
    # out-of-band -> keep original + flag suspect (do NOT mis-snap to eye/ribbon).
    # p01 leg exception: below the hem there is no skirt — neutral pixels are
    # shaded SKIN (light) or boot/sock (dark), never outline/skirt (rework-6).
    if chroma < 12 and 22 < l < 62:
        if cy > hem + 0.06 * fig_h:
            return ("skin" if l > 45 else "boots"), "L3-below-hem-neutral", fam, "gray"
        return None, "outline", fam, "gray"
    # L3 spatial/temperature prior for the light trio + skin (p01 char config):
    # rows: head(chin-) | chest(chin..waist) | skirt(waist..hem) | legs(hem+)
    if l > 55 and chroma < 52 and fam in ("hair", "shirt", "skirt", "skin"):
        if cy < chin - 0.02 * fig_h:
            fam, why = "hair", "L3-head"
        elif cy > hem + 0.06 * fig_h:
            fam, why = "skin", "L3-below-hem"
        elif waist - 0.04 * fig_h <= cy <= hem + 0.06 * fig_h:
            fam, why = "skirt", "L3-skirtzone"
        else:  # chest band
            if abs(cx - fig_cx) > 0.30 * fig_w:
                fam, why = "skin", "L3-hands"
            elif cool >= 4:
                fam, why = "hair", "L3-braids"
            elif warm >= 10:
                fam, why = "skin", "L3-neck"
            else:
                fam, why = "shirt", "L3-collar"
    elif fam in ("coat", "boots") and l <= 24:
        if l <= 11 and cy > waist:
            fam, why = "boots", "L3-dark-low"
        elif 11 < l <= 24:
            fam, why = "coat", "L3-navy-band"
        else:
            fam, why = "boots", "L3-dark"
    else:
        why = "nearest"
    if dist > 90 and fam != "skin":
        return None, "far(%.0f)" % dist, fam, why
    return fam, why, fam, why


def CFG_line_guard_hex():
    for c in CFG["colors"]:
        if c["name"] == "gold":
            return c["hex"]
    return "#C4AB82"


def region_field(a2, valid, view, hexmap0, fam_names, HERE, exports=None):
    """Rework-6 (15:37): region-level HLS transform field replacing point snap.

    Per mask region: rep color -> family target (dH + S scale/add + L shift).
    Field applied to ALL fg pixels; boundary/AA pixels = distance-weighted
    blend of adjacent regions' transforms (identity for face = no transform).
    Keeps AA structure, moves gamut to palette -> halo removed. Deterministic.
    Returns out, famimg, deltaE table.
    """
    import glob as _glob
    from scipy import ndimage as _nd
    from skimage import color as _sk
    import maskread as _mr

    exports = exports if exports is not None else {}
    # export (§9.1): warm-skin luminance floor measured from THIS input
    # (replaces the bare `>= 145` in the consistency predicates below); the
    # warm chroma width stays a contract number (thresholds.yaml export.*).
    _wl = float(exports.setdefault(
        "warm_skin_lum", PL.export_warm_skin_lum(a2, valid))["value"])
    _warm_r0 = float(PL.contract("export.warm_r0_min"))
    _warm_white_r0 = float(PL.contract("export.warm_white_r0_min"))

    mpath = os.path.join(HERE, "masks", "canonical", "mask-%s-orthof.png" % view)
    if not os.path.exists(mpath):
        raise SystemExit("region_field: no canonical mask for " + view)
    seg, idx, _eff, _rde = _mr.read(mpath, CFG["mask_keys"])
    H, W = seg.shape
    # rework-8 (18:00 user architecture ruling): pixels the part mask classes
    # as non-bg must enter the region field — never fall back to the per-pixel
    # bg snap. The border-distance valid (load_l0:134, |a2-bg|>24) drops
    # near-gray hair shadows (e.g. (157,159,167), d=24) -> neck-side holes.
    # Rescue = mask-classed non-bg px within 4px of fg (interior/local灶 only;
    # far ring excluded, edge band still original-colored).
    maskfg = np.isin(seg, list(idx.values()))
    if "bg" in idx:
        maskfg &= seg != idx["bg"]
    rescue = maskfg & _nd.binary_dilation(valid, iterations=4) & ~valid
    valid = valid | rescue
    # rework-8 补充裁定 (18:1x): NO per-pixel fallback exists — the field must
    # cover EVERY pixel; maskread is the sole bg authority. bg becomes a field
    # region (identity-ish), so no out-of-domain per-px snap remains. bg region
    # pixels = mask-classed bg AND outside fg; everything else interpolates.

    CL2FAM = {"hair": "hair", "coat": "coat", "skirt": "skirt", "legs": "skin",
              "hands": "skin", "boots": "boots", "ribbon": "ribbon", "shirt": "shirt",
              "gold_trim": "gold", "bg": "bg", "face": None}
    # per-class input-consistency predicates (region_field trust layer):
    # mask class must be corroborated by the input color there (side masks
    # carried magenta head-side stripes -> gold_trim mislabel, point-snap
    # never consumed gold authority so it stayed hidden).
    def cons_ok(cn, px):
        r, g, b = px[:, 0], px[:, 1], px[:, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        r0 = r - b
        ch = px.max(1) - px.min(1)
        return {
            "hair": (r0 <= 12),                    # shaded silver hair spans lum 50-235
            "coat": (lum <= 130) & (r0 <= 18),
            "boots": (lum <= 130),
            "ribbon": (b >= r) & (lum <= 160),
            "shirt": (lum >= 195) & (np.abs(r0) <= 16),
            "skirt": (lum >= 135) & (np.abs(r0) <= 18),
            "legs": (r0 >= _warm_r0) & (lum >= _wl),
            "hands": (r0 >= _warm_r0) & (lum >= _wl),
            "face": (r0 >= _warm_r0) & (lum >= _wl),
            "gold_trim": (r0 >= 25) & (lum >= 110) & (g >= b),
            # rework-10: ribbon must be corroborated by ribbon-FAMILY input
            # color (cool blue, b-r>=28, mid-dark lum) -- back-view phantoms
            # painted over neutral lining/shadow die here.
            "ribbon": (b - r >= 28) & (lum <= 160),
            "bg": (lum >= 150) & (ch <= 18),       # rework-8: input-corroborated bg (mask remains the region authority)
        }[cn]

    regions = {}
    consistency = {}
    bg_const_px = 0
    for cn in CL2FAM:
        if cn not in idx:
            continue
        M = seg == idx[cn]
        if M.sum() <= PL.px(PL.contract("anchor.region_min_px"), valid.shape):
            continue
        core = _nd.binary_erosion(M, np.ones((3, 3)))
        use = core if core.sum() > PL.px(PL.contract("anchor.region_min_px"), valid.shape) else M
        cc = float(cons_ok(cn, a2[use]).mean()) if use.sum() else 0.0
        consistency[cn] = round(cc, 3)
        if cc < float(PL.contract("region_trust.consistency_min")):
            if cn == "gold_trim":
                # model paints hair as LIGHT purple (~207,74,220) which is
                # closer to gold_trim legend than to hair legend; when the
                # gold class is input-inconsistent and its pixels are cool,
                # it is actually hair -> merge into hair region.
                r_, g_, b_ = a2[..., 0], a2[..., 1], a2[..., 2]
                hairish = float(((r_ - b_) <= 12)[M & valid].mean()) if (M & valid).any() else 0.0
                consistency["gold_as_hair_share"] = round(hairish, 3)
                if hairish >= float(PL.contract("region_trust.gold_as_hair_share_min")):
                    regions["hair"] = regions.get("hair", np.zeros_like(M)) | M
            continue          # uncorroborated class -> hole -> neighbor blend
        regions[cn] = M
    rpath = os.path.join(HERE, "masks", "regions", os.environ.get("FP_REGIONS", "regions-%s.npz" % view))
    # rework-6 B2: hands region = warm-skin px only (the class includes the
    # dark coat cuff; pulling cuff toward skin made the pale/green palm patch).
    # Trimmed px become holes -> blend to coat neighbor. Deterministic.
    # rework-8: gold_trim class regions often carry mislabeled coat pixels in
    # the ortho-source masks; trim the FIELD region to input-goldish px so the
    # gold transform never claims coat.
    if "gold_trim" in regions:
        rg, gg, bg_ = a2[..., 0], a2[..., 1], a2[..., 2]
        goldish = (rg - bg_ >= 25) & (rg >= 110) & (gg >= bg_)
        Mg = regions["gold_trim"] & goldish
        if Mg.sum() > PL.px(PL.contract("anchor.region_trim_min_px"), valid.shape):
            regions["gold_trim"] = Mg
        else:
            del regions["gold_trim"]
    if "hands" in regions:
        r_, g_, b_ = a2[..., 0], a2[..., 1], a2[..., 2]
        lum_ = 0.299 * r_ + 0.587 * g_ + 0.114 * b_
        warmm = (r_ - b_ >= _warm_white_r0) & (lum_ >= _wl)  # exported floor
        Mw = regions["hands"] & warmm
        if Mw.sum() > PL.px(PL.contract("anchor.region_trim_min_px"), valid.shape):
            regions["hands"] = Mw
    if os.path.exists(rpath):
        identity.assert_view(rpath, view)   # regions npz: view + content hash
        rz = np.load(rpath)
        if "socks" in rz.files and rz["socks"].sum() > 100 and "boots" in regions:
            regions["boots"] = regions["boots"] | rz["socks"]

    def hls1(rgb):
        return tuple(rgb2hls_vec(np.array([rgb], float))[j][0] for j in range(3))

    params = []   # (name, M, dH, mul, add, dL, target_rgb or None)
    for cn, M in regions.items():
        famn = CL2FAM[cn]
        core = _nd.binary_erosion(M, np.ones((3, 3)))
        use = (core if core.sum() > PL.px(PL.contract("anchor.region_min_px"), valid.shape) else M) & valid
        if use.sum() < PL.px(PL.contract("anchor.region_use_min_px"), valid.shape):
            continue
        rep = np.median(a2[use], 0)
        if famn is None:                       # face: identity transform
            dH, mul, add, dL, trgb = 0.0, 1.0, 0.0, 0.0, None
        else:
            trgb = hex2rgb(hexmap0[famn])
            rh, rl, rs = hls1(rep)
            th, tl, ts = hls1(trgb)
            dH = (th - rh + 180.0) % 360.0 - 180.0
            if rs >= 8:
                mul, add = ts / rs, 0.0
            else:
                mul, add = 1.0, ts - rs
            dL = tl - rl
        params.append((cn, M, dH, mul, add, dL, trgb))
    if not params:
        raise SystemExit("region_field: no usable regions for " + view)

    # weight field: interior -> own (d_in^2); boundary -> blend; unclaimed -> exp(-dist)
    stack_din = np.stack([_nd.distance_transform_edt(M) for (_, M, *_rest) in params]) ** 2.0
    ssum = stack_din.sum(0)
    Wf = stack_din / np.maximum(ssum, 1e-9)
    hole = ssum <= 0
    if hole.any():
        dout = np.stack([_nd.distance_transform_edt(~M) for (_, M, *_rest) in params])
        wexp = np.exp(-dout / 1.5)
        wn = wexp / np.maximum(wexp.sum(0), 1e-9)
        Wf = np.where(hole[None, :, :], wn, Wf)
    names = [p[0] for p in params]
    dHs = np.array([p[2] for p in params])
    muls = np.array([p[3] for p in params])
    adds = np.array([p[4] for p in params])
    dLs = np.array([p[5] for p in params])
    vx = (Wf * np.cos(np.radians(dHs))[:, None, None]).sum(0)
    vy = (Wf * np.sin(np.radians(dHs))[:, None, None]).sum(0)
    dHf = np.degrees(np.arctan2(vy, vx))
    mulf = (Wf * muls[:, None, None]).sum(0)
    addf = (Wf * adds[:, None, None]).sum(0)
    dLf = (Wf * dLs[:, None, None]).sum(0)
    widx = Wf.argmax(0)

    out = a2.copy()
    px = a2.reshape(-1, 3).astype(float)
    h, l, s = rgb2hls_vec(px)
    h2 = (h + dHf.reshape(-1)) % 360.0
    s2 = np.clip(s * mulf.reshape(-1) + addf.reshape(-1), 0.0, 100.0)
    l2 = np.clip(l + dLf.reshape(-1), 0.0, 100.0)
    def hls2rgb_vec(h, l, s):
        """vectorized HLS (0-360,0-100,0-100) -> RGB 0-255, colorsys-consistent."""
        h = (h / 60.0) % 6.0
        l = l / 100.0
        s = np.clip(s / 100.0, 0.0, 1.0)
        c = (1.0 - np.abs(2.0 * l - 1.0)) * s
        x = c * (1.0 - np.abs(h % 2.0 - 1.0))
        z = np.zeros_like(l)
        sec = np.floor(h).astype(int) % 6
        r = np.select([sec == 0, sec == 1, sec == 2, sec == 3, sec == 4, sec == 5],
                      [c, x, z, z, x, c])
        g = np.select([sec == 0, sec == 1, sec == 2, sec == 3, sec == 4, sec == 5],
                      [x, c, c, x, z, z])
        b = np.select([sec == 0, sec == 1, sec == 2, sec == 3, sec == 4, sec == 5],
                      [z, z, x, c, c, x])
        m = l - c / 2.0
        return np.stack([(r + m) * 255.0, (g + m) * 255.0, (b + m) * 255.0], 1)

    rgb = hls2rgb_vec(h2, l2, s2)
    outv = np.clip(rgb, 0, 255).reshape(H, W, 3)
    # problem-2 fix (18:3x): bg-classed pixels (maskread sole authority) get a
    # CONSTANT bg color — region-level uniform write, immune to neighbor-
    # transform bleed that painted warm speckles in the background.
    if "bg" in idx:
        Mbg = (seg == idx["bg"])
        outv[Mbg] = hex2rgb(hexmap0["bg"])
        bg_const_px = int(Mbg.sum())

    # rework-6 C: skirt-shadow flatten pass. Region transform preserves relative
    # L (=line retention), so cast shadow at the top of the skin zone below the
    # skirt hem must be explicitly flattened: WIDE dips (>=9px blobs) within
    # the rework-10 hem-anchored row window & skin-adjacent get aligned to the
    # legs-core median Lab; narrow line structure is excluded by the open
    # filter; the correction never crosses the skirt mask boundary.
    # K-47 task-B (21:16 root cause): the old correction aligned L only
    # ("H/S不动" was an untested implementation assumption, playbook 9.2) and
    # left the band's chroma different from the skin below it (band C*5.0 vs
    # below C*9.5 -> dE 4.9). The target is now the full Lab vector of the
    # legs core (deep median): ONE region-level constant, soft-weighted by
    # wsh — no per-pixel target, detection (dip/open/window) unchanged.
    shadow_px = 0
    shadow_qc = None
    if "skirt" in regions and "legs" in regions:
        Msk = regions["skirt"]
        # rework-10 ?? (20:02): window = row scan band below skirt mass
        # bottom (hem row), NOT 30px euclid to sparse skirt mask. N per-view
        # = shadow length measured from the block itself: use legs depth.
        _syr = np.flatnonzero(Msk.any(1))
        hemrow = int(_syr[-1]) if _syr.size else 0
        _N = int(0.075 * (np.flatnonzero(valid.any(1))[-1] - np.flatnonzero(valid.any(1))[0]))
        Msk_h = np.zeros_like(Msk)
        Msk_h[max(0, hemrow - 12):hemrow + _N] = True
        lumo = 0.299 * outv[..., 0] + 0.587 * outv[..., 1] + 0.114 * outv[..., 2]
        deep = _nd.binary_erosion(regions["legs"], np.ones((9, 9))) & valid
        if deep.sum() > 400:
            Lmed = float(np.median(lumo[deep]))
            near = Msk_h & ~Msk & regions.get("legs", np.zeros_like(Msk))
            if "hands" in regions:
                near = near | (Msk_h & ~Msk & regions["hands"])
            dip = near & ((Lmed - lumo) >= 6)
            wide = _nd.binary_opening(dip, np.ones((9, 9)))
            shadow_px = int(wide.sum())
            if shadow_px > 200:
                wsh = np.clip(_nd.gaussian_filter(wide.astype(float), 1.5) * 1.4, 0.0, 1.0)
                selm = wsh > 0.15
                # Lab full-dim alignment (region-level): pull the band to the
                # legs-core median Lab, weighted by the soft mask wsh so the
                # feathered ring transitions gradually. Detection, window,
                # 9x9 narrow-line exemption and skirt boundary all as above.
                _rr = np.arange(H)[:, None]
                lab0 = _sk.rgb2lab(np.clip(outv, 0, 255) / 255.0)
                _bmask = Msk_h & ~Msk & regions["legs"] & valid
                _qmask = regions["legs"] & valid & (_rr > hemrow + _N)
                if _qmask.sum() <= 50:
                    _qmask = deep
                tgt = np.median(lab0[deep], 0)          # legs-core median (constant)
                lab1 = lab0.copy()
                _aw = wsh[selm][:, None]
                lab1[selm] = lab0[selm] + _aw * (tgt - lab0[selm])
                outv2 = np.clip(_sk.lab2rgb(lab1) * 255.0, 0, 255)
                # QC on the QUANTIZED artifact (save path truncates to uint8)
                outvq = np.clip(outv2, 0, 255).astype(np.uint8).astype(float)
                labq = _sk.rgb2lab(outvq / 255.0)
                if _bmask.sum() > 50 and _qmask.sum() > 50:
                    pb, qb = np.median(lab0[_bmask], 0), np.median(lab0[_qmask], 0)
                    qq, qb2 = np.median(labq[_bmask], 0), np.median(labq[_qmask], 0)
                    de_pre = float(np.linalg.norm(pb - qb))
                    de_post = float(np.linalg.norm(qq - qb2))
                    dl_post = float(qq[0] - qb2[0])
                    med_post = float(np.median(np.linalg.norm(
                        labq[_bmask] - qb2[None, :], axis=1)))
                    shadow_qc = {
                        "window_rows": [max(0, hemrow - 12), hemrow + _N],
                        "band_px": int(_bmask.sum()), "corrected_px": int(selm.sum()),
                        "below_px": int(_qmask.sum()),
                        "target_lab": [round(float(x), 2) for x in tgt],
                        "pre": {"band_lab": [round(float(x), 2) for x in pb],
                                "below_lab": [round(float(x), 2) for x in qb],
                                "de_mean": round(de_pre, 2)},
                        "post": {"band_lab": [round(float(x), 2) for x in qq],
                                 "below_lab": [round(float(x), 2) for x in qb2],
                                 "de_mean": round(de_post, 2),
                                 "de_median_px": round(med_post, 2),
                                 "dL": round(dl_post, 2)},
                        # acceptance (task-B): band vs below dE <= 2, |dL| <= 2
                        "pass": bool(de_post <= 2.0 and abs(dl_post) <= 2.0),
                    }
                outv = outv2

    famimg = np.full((H, W), -1, np.int8)
    for i, cn in enumerate(names):
        famn = CL2FAM[cn]
        fi = fam_names.index("skin" if famn is None else famn)
        famimg[widx == i] = fi

    # deltaE table: region representative OUT (w-owns, eroded core) vs target
    de = {}
    for i, (cn, M, _dH, _mul, _add, _dL, trgb) in enumerate(params):
        famn = CL2FAM[cn]
        if famn is None:
            de[cn] = "identity"
            continue
        own = (widx == i) & valid
        core = _nd.binary_erosion(own, np.ones((3, 3)))
        use = core if core.sum() > PL.px(PL.contract("anchor.region_min_px"), valid.shape) else own
        if use.sum() < PL.px(PL.contract("anchor.region_use_min_px"), valid.shape):
            continue
        rop = np.median(outv[use], 0) / 255.0
        L1 = _sk.rgb2lab(np.array([[rop]])) [0, 0]
        L2v = _sk.rgb2lab(np.array([[trgb / 255.0]]))[0, 0]
        de[cn] = round(float(np.linalg.norm(L1 - L2v)), 2)
    de["uncovered_px"] = int((famimg < 0).sum())
    de["bg_const_px"] = bg_const_px
    de["shadow_flatten_px"] = shadow_px
    if shadow_qc is not None:
        de["shadow_band"] = shadow_qc
    return outv, famimg, de, mpath, consistency, valid


def run_view(view, fn):
    path = os.path.join(REFS, fn)
    if not os.path.exists(path):
        # archived inputs live under the refs archive folder (rework-11: the
        # R2 main-chain inputs are archived; resolve without any glob/mtime)
        _alt = os.path.join(REFS, "_archive", "legacy-chain", fn)
        if os.path.exists(_alt):
            path = _alt
    im, a0, a2, valid, bg, card_box, erased, _ex0 = load_l0(path, view)
    H, W = valid.shape
    # ---- exported parameters for THIS run (recorded in qc["params_export"]) --
    lumA_all = 0.299 * a2[..., 0] + 0.587 * a2[..., 1] + 0.114 * a2[..., 2]
    ex = dict(_ex0)
    ex["figure_lum_split"] = PL.export_region_lum_split(
        lumA_all, valid, name="figure_lum_split")
    ex["warm_skin_lum"] = PL.export_warm_skin_lum(a2, valid)
    ex["bright_neutral_ref"] = PL.export_bright_neutral_rgb(a2, valid)
    rows = np.flatnonzero(valid.any(1))
    cols = np.flatnonzero(valid.any(0))
    y0, y1 = int(rows[0]), int(rows[-1])
    HH = y1 - y0
    chin = y0 + int(0.185 * HH)
    waist = y0 + int(0.40 * HH)
    hem = y0 + int(0.62 * HH)
    fig = (y0, chin, waist, hem, int(cols[0]), int(cols[-1]))

    centers, lab = cluster_l1(a2, valid)
    fam_of_c, why_of_c = {}, {}
    hexmap0 = {c["name"]: c["hex"] for c in CFG["colors"]}
    fig_cx = (int(cols[0]) + int(cols[-1])) / 2.0
    fig_w = int(cols[-1]) - int(cols[0])
    fig_core = (y0, chin, waist, hem)
    for i, c in enumerate(centers):
        ys, xs = np.nonzero(lab == i)
        cy, cx = float(ys.mean()), float(xs.mean())
        nm, why, _a, _b = family_of_cluster(np.array(c, float), cy, cx, None,
                                            fig_core, fig_cx, fig_w, HH)
        if nm == "eye" and cy > chin:
            # defect-3 (13:09): shadowed skirt band below hem matched eye hue
            # band; eyes are face-region only -> reject below chin
            nm, why = None, "eye-below-chin-guard"
        fam_of_c[i] = nm
        why_of_c[i] = why

    # snap (point families)
    out = a2.copy()
    famimg = np.full((H, W), -1, np.int8)
    fam_names = [c["name"] for c in CFG["colors"]]
    for i, c in enumerate(centers):
        nm = fam_of_c[i]
        if nm is None:
            continue
        out[lab == i] = hex2rgb(hexmap0[nm])
        famimg[lab == i] = fam_names.index(nm)
    unmatched_ids = [i for i, v in fam_of_c.items() if v is None]
    unmatched = int((np.isin(lab, unmatched_ids) & valid).sum())
    # ---- pixel-level L3 reclassification for the light trio (rework-6):
    # cluster granularity cannot split skirt-band from thighs when merged.
    li_hair, li_shirt, li_skirt, li_skin = (fam_names.index("hair"),
        fam_names.index("shirt"), fam_names.index("skirt"), fam_names.index("skin"))
    light = np.isin(famimg, [li_hair, li_shirt, li_skirt, li_skin]) & valid
    yy, xx = np.mgrid[0:H, 0:W]
    r0 = a2[..., 0] - a2[..., 2]                      # warm(+)/cool(-)
    lumP = 0.299 * a2[..., 0] + 0.587 * a2[..., 1] + 0.114 * a2[..., 2]
    hemx = hem + int(0.035 * HH)
    waistz = chin + int(0.20 * HH)                    # waist proxy (p01 rows)
    head = yy < chin - int(0.02 * HH)
    # defect-5 upgrade (15:0x): FACE SEMANTICS come from the part mask (region
    # authority face class), not a rectangle. mask face = boundary for
    # head-reassign exclusion AND base_keep write region; rectangle remains
    # only as fallback when no mask face exists. (12:16 "矩形遮罩简单粗暴" fix)
    _fp0 = CFG.get("face_protect", {})
    _rzp = os.path.join(HERE, "masks", "regions", os.environ.get("FP_REGIONS", "regions-%s.npz" % view))
    mface = None
    if os.path.exists(_rzp):
        identity.assert_view(_rzp, view)    # regions npz: view + content hash
        _rz0 = np.load(_rzp)
        if "face" in _rz0.files and _rz0["face"].sum() > 200:
            mface = ndimage.binary_closing(_rz0["face"], np.ones((3, 3)))
            mface_d = ndimage.binary_dilation(mface, iterations=2) & valid
    if _fp0.get("base_keep", True):
        if mface is not None:
            head = head & ~mface
        else:
            _fy0, _fy1 = y0 + int(_fp0.get("head_top", 0.01) * HH), chin + int(0.02 * HH)
            _fx0 = int(fig_cx - _fp0.get("half_width", 0.17) * HH)
            _fx1 = int(fig_cx + _fp0.get("half_width", 0.17) * HH)
            head = head & ~((yy >= _fy0) & (yy < _fy1) & (xx >= _fx0) & (xx < _fx1))
    chest = (~head) & (yy < waistz)
    skirtz = (yy >= waistz) & (yy <= hemx)
    legs = yy > hemx
    offc = np.abs(xx - fig_cx) > 0.30 * (int(cols[-1]) - int(cols[0]))
    # defect-5: face pixel-reassign exclusion = mask face (semantic), the
    # chest rules below must not repaint inside the face region.
    fwin = ~mface_d if mface is not None else (((yy >= _fy0) & (yy < _fy1) &
            (xx >= _fx0) & (xx < _fx1)) if _fp0.get("base_keep", True) else np.zeros_like(head))
    famimg = np.where(light & head, li_hair, famimg)
    chest2 = chest & ~fwin
    famimg = np.where(light & chest2 & (offc | (r0 >= 10)), li_skin, famimg)
    famimg = np.where(light & chest2 & ~offc & (r0 < 10) & (r0 <= -4), li_hair, famimg)
    famimg = np.where(light & chest2 & ~offc & (r0 > -4) & (r0 < 10), li_shirt, famimg)
    famimg = np.where(light & skirtz & (lumP > 92) & (np.abs(r0) <= 4), li_shirt, famimg)
    famimg = np.where(light & skirtz & ~((lumP > 92) & (np.abs(r0) <= 4)), li_skirt, famimg)
    famimg = np.where(light & legs, li_skin, famimg)
    # skirt-shadow band cleanup (rework-7): row-scan below the skirt hem — any
    # skirt-family or warm-white residue belongs to LEGS, not skirt.
    # export (§9.1): the warm-white reference colour is measured from THIS
    # input (bright neutral centroid) instead of the #FDF5EC sample literals
    # 245/235/225; only the tolerance stays a contract number (yaml).
    legrows_band = np.zeros((H, W), bool)
    legrows_band[hemx + 1:, :] = True
    _bnref = np.array(ex["bright_neutral_ref"]["ref"], float)
    _bntol = float(PL.contract("export.warm_white_dist_tol"))
    _wwarm = ((np.abs(a2 - _bnref).max(axis=2) <= _bntol) &
              (a2[..., 0] - a2[..., 2] >= float(PL.contract("export.warm_white_r0_min"))))
    sh_dirty = legrows_band & ((famimg == li_skirt) | (_wwarm & valid))
    famimg = np.where(sh_dirty, li_skin, famimg)
    # ---- region authority: AI part mask overrides row-band heuristics
    # (rework-7 supplement; cached masks consumed read-only) ----
    region_mode = "heuristic"
    rz_path = os.path.join(HERE, "masks", "regions", os.environ.get("FP_REGIONS", "regions-%s.npz" % view))
    if os.path.exists(rz_path):
        identity.assert_view(rz_path, view)  # regions npz: view + content hash
        rz = np.load(rz_path)
        li_boots = fam_names.index("boots")
        lumA2 = 0.299 * a2[..., 0] + 0.587 * a2[..., 1] + 0.114 * a2[..., 2]
        # luminance guard: bright-region keys (skirt/legs/hands) may only claim
        # LIGHT pixels; dark key (boots/socks) only dark — mask cannot repaint
        # the dark coat panels it mislabels as skirt (rework-7 guard).
        # export (§9.1): the dark/light boundary is measured from THIS input
        # every run (qc.params_export.figure_lum_split = Otsu over the figure's
        # luminance). It replaces the calibrated literals 150/125/120/140,
        # which were four hand-tuned calibrations of the SAME boundary and the
        # direct cause of the defect-3 whack-a-mole (150->125).
        _lum_split = float(ex["figure_lum_split"]["value"])
        mleg = rz["legs"] & valid & (lumA2 > _lum_split)
        mhand = rz["hands"] & valid & (lumA2 > _lum_split)
        mskirt = rz["skirt"] & valid & (lumA2 > _lum_split)
        mboots = rz["boots"] & valid & (lumA2 <= _lum_split)
        famimg[mleg | mhand] = li_skin
        famimg[mskirt] = li_skirt
        famimg[mboots] = li_boots
        if "socks" in rz.files:  # defect-2 (12:4x): sock band -> boots family black
            msock = rz["socks"] & valid & (lumA2 <= _lum_split)
            famimg[msock] = li_boots
            qc_socks_px = int(msock.sum())
        region_mode = "mask"
    for i, nm in ((li_hair, "hair"), (li_shirt, "shirt"), (li_skirt, "skirt"),
                  (li_skin, "skin"), (fam_names.index("boots"), "boots")):
        mm = (famimg == i) & valid
        out[mm] = hex2rgb(hexmap0[nm])
    # background snap: entire non-figure field to exact bg hex (design: 背景点族归零)
    bgidx = fam_names.index("bg")
    out[~valid] = hex2rgb(hexmap0["bg"])
    famimg[~valid] = bgidx
    # rework-6 (15:37): region-level HLS transform field replaces point snap
    field_de = None
    validr = valid
    if CFG.get("snap_mode") == "region_field":
        out, famimg, field_de, fmask_used, fcons, validr = region_field(
            a2, valid, view, hexmap0, fam_names, HERE, ex)
        # rework-8 supplementary ruling (18:1x): NO per-pixel bg fallback ?
        # the field covers every pixel (maskread sole bg authority).
    ctabs = []
    for i, c in enumerate(centers):
        ys, xs = np.nonzero(lab == i)
        ctabs.append({"center": [int(x) for x in c], "px": int(ys.size),
                      "cy": int(ys.mean()), "fam": fam_of_c[i], "how": why_of_c[i]})
    qc_dbg_clusters = ctabs

    # L2: region majority + noise merge with protect
    for fi, nm in enumerate(fam_names):
        cm = famimg == fi
        if cm.sum() == 0:
            continue
        lb, n = ndimage.label(cm)
        if n <= 1:
            continue
        sizes = ndimage.sum(cm, lb, range(1, n + 1))
        small_ids = np.flatnonzero(sizes < PL.px(PL.contract("anchor.noise_merge_px"), valid.shape)) + 1
        if not small_ids.size:
            continue
        prot = any(p["color"] == nm for p in CFG["protect"])
        if prot:
            continue
        small = np.isin(lb, small_ids)
        neigh = np.zeros((H, W), np.int8)
        best = None
        for oj in range(len(fam_names)):
            if oj == fi:
                continue
            dm = ndimage.binary_dilation(famimg == oj, iterations=2)
            hit = small & dm
            if hit.any():
                if best is None:
                    best = np.zeros((H, W), bool)
                best |= hit
                neigh[hit] = oj
        merged = small & (neigh >= 0)
        for oj in np.unique(neigh[merged]):
            m = merged & (neigh == oj)
            out[m] = hex2rgb(CFG["colors"][int(oj)]["hex"])
            famimg[m] = int(oj)

    # L2b line restoration (defect-1 fix): local-dark ridges = ink lines;
    # bridge gaps (morphological closing = repair existing strokes, not add),
    # restore ORIGINAL line pixels over the snapped field -> continuity.
    lp = CFG.get("line", {})
    lumA = 0.299 * a0[..., 0] + 0.587 * a0[..., 1] + 0.114 * a0[..., 2]
    chA = a0.max(axis=2) - a0.min(axis=2)
    local = ndimage.uniform_filter(lumA, size=lp.get("window", 7))
    dmin = lp.get("lum_delta_min", 12)
    goldrgb = hex2rgb(CFG_line_guard_hex())
    notgold = np.linalg.norm(a0 - goldrgb[None, None, :], axis=2) > 60
    linemask = ((local - lumA) >= dmin) & (chA <= lp.get("chroma_max", 45)) & notgold & valid
    br = int(lp.get("bridge_px", 1))
    if br:
        linemask = ndimage.binary_closing(linemask, iterations=br)
    linemask &= valid
    out[linemask] = a0[linemask]
    famimg[linemask] = -2

    # L2c face-feature protection v2 (rework-3: defects D/E fix).
    # The box is ONLY a search window. Restoration targets = sparse feature
    # pixels (dark ridges = lip/eye/brow lines, nose dot; or chromatic = lips),
    # same detector family as L2b -> skin base stays snapped (no dirt, defect D).
    # Restored pixels are alpha-BLENDED via gaussian feather (defect E: no hard
    # rectangle edges anywhere).
    fp = CFG.get("face_protect", {})
    facemask = np.zeros((H, W), bool)
    feather_zone = np.zeros((H, W), bool)
    if fp.get("on", True):
        fh = fp.get("head_top", 0.01)
        fw = fp.get("half_width", 0.17)
        fy0, fy1 = y0 + int(fh * HH), chin + int(0.02 * HH)
        fbox = np.zeros((H, W), bool)
        fbox[fy0:fy1, int(fig_cx - fw * HH):int(fig_cx + fw * HH)] = True
        fbox &= valid
        keepset = [hex2rgb(hexmap0[n]) for n in ("skin", "hair", "eye")]
        far = np.ones((H, W), bool)
        for kc in keepset:
            far &= np.linalg.norm(a0 - kc[None, None, :], axis=2) > fp.get("min_dist", 20)
        ridged = (local - lumA) >= fp.get("ridge_min", 10)
        chroma_feat = chA >= fp.get("chroma_min", 30)
        facemask = fbox & far & (ridged | chroma_feat)
        sigma = float(fp.get("feather_sigma", 1.6))
        alpha = ndimage.gaussian_filter(facemask.astype(float), sigma)
        alpha = np.clip(alpha * 1.8, 0.0, 1.0)
        region = ndimage.binary_dilation(facemask, iterations=int(round(sigma * 2))) & valid
        out[region] = (alpha[region, None] * a0[region] +
                       (1.0 - alpha[region, None]) * out[region])
        famimg[facemask] = -3
        feather_zone = region & ~facemask
        # rework-4 (14:32): face BASE must keep input color, not flat skin hex
        # (old chain rule face=不重涂). Skin-family pixels inside fbox restore
        # the (card-removed) input with feathered edges; legs/chest snap intact.
        if fp.get("base_keep", True):
            keep_fams = np.array([fam_names.index("skin"), fam_names.index("shirt")])
            # defect-5 input-color gate: only restore pixels that are warm/neutral
            # in the INPUT (face); cool pixels (hair/gray fringe) stay snapped
            warm_in = (a2[..., 0] - a2[..., 2]) >= -1
            _write_region = mface_d if mface is not None else fbox
            fbase = _write_region & np.isin(famimg, keep_fams) & warm_in & (yy >= y0) & (yy < chin + int(0.02 * HH))
            bsig = float(fp.get("base_feather", 1.2))
            balpha = np.clip(ndimage.gaussian_filter(fbase.astype(float), bsig) * 1.4, 0.0, 1.0)
            breg = ndimage.binary_dilation(fbase, iterations=int(round(bsig * 2))) & valid
            out[breg] = (balpha[breg, None] * a2[breg] +
                         (1.0 - balpha[breg, None]) * out[breg])
            famimg[fbase] = -3

    # edge band: keep original blended colors on figure outline (design: edge_band_px)
    eb = int(CFG.get("edge_band_px", 2))
    edge = ndimage.binary_dilation(valid, iterations=eb) & ~ndimage.binary_erosion(valid, iterations=1)
    out_pre_edge = out.copy()
    out[edge] = a2[edge]

    # ---- L4 QC ----
    qc = {"view": view, "input": fn, "card_bbox": card_box,
          "card_erased_px": int(erased.sum()),
          "clusters": qc_dbg_clusters,
          "unmatched_clusters_px": unmatched,
          # current-geometry anchors (§9.1 ②: HH/WW + area scale for px gates)
          "geometry": PL.geometry(a0, valid),
          # every value exported from THIS input this run (§9.1 audit trail)
          "params_export": ex}
    hexmap = {c["name"]: c["hex"] for c in CFG["colors"]}
    # hex exact rate & family px table (post-snap, excluding edge band)
    tab = {}
    for fi, nm in enumerate(fam_names):
        cm = (famimg == fi) & valid & ~edge & ~feather_zone
        if cm.sum() == 0:
            tab[nm] = {"px": 0}
            continue
        eq = (np.abs(out - hex2rgb(hexmap[nm])).max(axis=2) == 0) & cm
        lb, n = ndimage.label(cm)
        tab[nm] = {"px": int(cm.sum()), "hex_rate": round(float(eq.sum()) / max(1, int(cm.sum())), 4),
                   "components": int(n)}
    qc["families"] = tab
    qc["region_mode"] = region_mode
    if field_de is not None:
        qc["snap_mode"] = "region_field"
        qc["deltaE_to_palette"] = field_de
        qc["mask_class_consistency"] = fcons
        qc["rescued_px"] = int((validr & ~valid).sum())
    covered = int(((np.isin(famimg, [i for i in range(len(fam_names))] + [-2, -3])) & valid & ~edge).sum())
    qc["coverage_pct"] = round(100.0 * covered / max(1, int((valid & ~edge).sum())), 2)
    qc["line_px"] = int((linemask & valid & ~edge).sum())
    qc["face_px"] = int((facemask & valid).sum()) if fp.get("on", True) else 0
    qc["feather_ring_px"] = int(feather_zone.sum())
    # orientation sanity (defect-B guard): figure must be taller than wide
    qc["orientation_ok"] = bool((y1 - y0) > (int(cols[-1]) - int(cols[0])))
    # bleed: original (L0-clean, pre-snap) family labels intrusion depths vs coat/bg pair set
    bleed = {}
    for pair in [("coat", "bg"), ("skirt", "shirt"), ("hair", "skin"), ("coat", "gold")]:
        A, B = [fam_names.index(x) for x in pair]
        mA = (famimg == A) & ~edge
        mB = (famimg == B) & ~edge
        if mA.sum() < PL.px(PL.contract("anchor.bleed_min_px"), valid.shape) or \
                mB.sum() < PL.px(PL.contract("anchor.bleed_min_px"), valid.shape):
            bleed["%s|%s" % pair] = "skip(small)"
            continue
        dt = ndimage.distance_transform_edt(mB)
        boundary = ndimage.binary_dilation(mA, iterations=1) & mB
        depths = dt[boundary]
        bleed["%s|%s" % pair] = {"boundary_px": int(boundary.sum()),
                                 "intrusion_depth_px": [int(np.median(depths)), int(depths.max())] if depths.size else None}
    qc["bleed"] = bleed
    # drift before/after: coat family mean lum; bg measured on ORIGINAL pixels
    lum0 = (0.299 * a2[..., 0] + 0.587 * a2[..., 1] + 0.114 * a2[..., 2])
    lum_orig = (0.299 * a0[..., 0] + 0.587 * a0[..., 1] + 0.114 * a0[..., 2])
    mc = (famimg == fam_names.index("coat")) & valid & ~edge
    mbg_field = (~valid) & (~erased)                      # true background of input
    qc["drift"] = {
        "coat_mean_lum_before": round(float(lum0[mc].mean()), 1) if mc.sum() else None,
        "coat_mean_lum_after": round(float((0.299 * out[mc][:, 0] + 0.587 * out[mc][:, 1] + 0.114 * out[mc][:, 2]).mean()), 1) if mc.sum() else None,
        "coat_target_lum": round(float(0.299 * hex2rgb(hexmap["coat"])[0] + 0.587 * hex2rgb(hexmap["coat"])[1] + 0.114 * hex2rgb(hexmap["coat"])[2]), 1),
        "bg_mean_lum_before": round(float(lum_orig[mbg_field].mean()), 1) if mbg_field.sum() else None,
        "bg_target_lum": round(float(0.299 * hex2rgb(hexmap["bg"])[0] + 0.587 * hex2rgb(hexmap["bg"])[1] + 0.114 * hex2rgb(hexmap["bg"])[2]), 1),
    }
    mg = (famimg == fam_names.index("gold")) & valid
    mg0 = None
    h0, l0_, s0_ = rgb2hls_vec(a2[valid])
    _gq = PL.contract("gold_qc")          # contract band: thresholds.yaml
    gold0 = in_band(h0, l0_, s0_, dict(h=_gq["h"], l=_gq["l"], s_min=_gq["s_min"]))
    qc["gold"] = {"px_before_snap_region": int(gold0.sum()), "px_after": int(mg.sum())}

    sfx = os.environ.get("FP_SFX", "")
    op = os.path.join(REFS, "flatpipe-%s%s.png" % (view, sfx))
    qcp = os.path.join(HERE, "qc-%s%s.json" % (view, sfx))
    crp = os.path.join(HERE, "crop-%s-torso%s.png" % (view, sfx))
    # versioning (追加项, review N7): never overwrite in place — the previous
    # artifact of the same name is archived under _archive/versions/<runid>/
    # first, and every artifact gets a same-frame <artifact>.run.json sidecar.
    _arch = {os.path.basename(p): RV.stage(p) for p in (op, qcp, crp)}
    Image.fromarray(out.astype(np.uint8)).save(op)
    # K-47 9.4: sidecar written in the same frame as the product, so every
    # consumer (enhance/maskverify/align) can assert_view it at load.
    identity.write_meta(op, view=view, size=[out.shape[0], out.shape[1]],
                        produced_by="flatpipe.run_view",
                        ts=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    json.dump(qc, open(qcp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    # evidence crops: torso (coat/gold) 2x on output & input
    Image.fromarray(out.astype(np.uint8)).crop((fig[4], waist - 40, fig[5], hem + 80)).resize(
        ((fig[5] - fig[4]) * 2, (hem + 120 - waist + 40) * 2), Image.LANCZOS).save(crp)
    _meta = {"input": {"path": os.path.relpath(path, REFS).replace("\\", "/"),
                       "content_sha256": RV.sha256_file(path)},
             "gate": {"orientation_ok": qc.get("orientation_ok"),
                      "coverage_pct": qc.get("coverage_pct"),
                      "region_mode": qc.get("region_mode"),
                      "params_export": qc.get("params_export")},
             "archived_previous": {k: v for k, v in _arch.items() if v}}
    for _p in (op, qcp, crp):
        RV.sidecar(_p, **_meta)
    return qc


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    viol = bands_overlap_check()
    print("band overlap grid violations:", viol)
    if viol:
        raise SystemExit("palette config error: overlapping bands (design: startup check)")
    rep = {}
    for v, f in VIEWS.items():
        rep[v] = run_view(v, f)
    rep_path = os.path.join(HERE, "report.json")
    RV.stage(rep_path)
    json.dump(rep, open(rep_path, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    RV.sidecar(rep_path,
               gate={v: {"orientation_ok": r.get("orientation_ok"),
                         "coverage_pct": r.get("coverage_pct")}
                     for v, r in rep.items()})
    print(json.dumps(rep, ensure_ascii=False, indent=1)[:4000])
