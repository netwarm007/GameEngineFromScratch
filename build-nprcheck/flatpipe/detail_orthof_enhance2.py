# -*- coding: utf-8 -*-
"""S3 §7 detail-enhance v2 (rework-4 14:32): SOURCE = orthof flat itself.

Ruling: orthof input HAS ink lines (hair strands / skirt pleats / seams /
gold trim). Enhance restores THOSE onto the flatpipe output via
luminance-difference (1:1 aligned, no color import). 1.4: badge faithfully
kept (color layer carries it on all views) -> earlier upper-body gold
exclusion REMOVED. Blush kept on non-back views; face base is preserved by
flatpipe base_keep (rework-4 1.1).

Emits per-class line-completion rates (source ridge px vs |eff|>=1.5 px).
Outputs refs/flatdetail-{view}-orthof.png + report v2 json.
"""
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage
from skimage import color

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.environ.get("K47_WORKTREE") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # D65: derive from __file__, no hardcoded local path
REFS = os.path.join(WORKTREE, "out", "char", "p01", "refs")
VIEWS = ("front", "left", "back", "right")

import sys
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "flatbake"))
try:
    import identity
except ImportError as _e:
    raise SystemExit("IDENTITY REJECT: identity module unavailable (%s) — "
                     "refusing to run an unguarded enhancer" % _e)
GOLD_HEX = np.array([196, 171, 130])
SKIN_HEX = np.array([242, 227, 212])
CFG = json.load(open(os.path.join(HERE, "flatpipe-palette.json"), encoding="utf-8"))
SCALE = float(CFG.get("line_delta", {}).get("scale", 0.6))
BG = np.array([181, 178, 179], float)
FAM = {
    "hair": np.array([227, 228, 234]), "coat": np.array([31, 35, 49]),
    "skirt": np.array([186, 183, 183]), "boots": np.array([16, 18, 22]),
    "shirt": np.array([252, 253, 252]), "ribbon": np.array([64, 80, 108]),
}


def fgmask(rgb, med):
    return (np.abs(rgb.astype(float) - med).max(2) > 24)


def border_med(rgb):
    fr = 16
    return np.median(np.concatenate([rgb[:fr].reshape(-1, 3), rgb[-fr:].reshape(-1, 3),
                                     rgb[:, :fr].reshape(-1, 3), rgb[:, -fr:].reshape(-1, 3)]), 0)


def best_shift(mA, mB):
    best = None
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            s = np.roll(np.roll(mA, dy, 0), dx, 1)
            v = float((s & mB).sum()) / float((s | mB).sum())
            if best is None or v > best[2]:
                best = (dx, dy, v)
    return best


def load_flat(v):
    cand = [os.path.join(REFS, f) for f in os.listdir(REFS)
            if f.startswith("orthof-%s-flat-n1-" % v) and f.endswith(".png")]
    p = max(cand, key=os.path.getmtime)
    identity.assert_view(p, v)            # K-47 9.4: enhance source = this view
    return np.asarray(Image.open(p).convert("RGB")).astype(float)


def run(v):
    src = load_flat(v)                    # ENHANCE SOURCE = orthof flat (has lines)
    outp = os.path.join(REFS, "flatpipe-%s-orthof.png" % v)
    identity.assert_view(outp, v)         # K-47 9.4: enhance target = this view
    outim = np.asarray(Image.open(outp).convert("RGB")).astype(int)
    H, W = src.shape[:2]
    lum = 0.299 * src[..., 0] + 0.587 * src[..., 1] + 0.114 * src[..., 2]
    ch = src.max(2) - src.min(2)
    lm = ndimage.uniform_filter(lum, size=7)
    depth = lm - lum
    ridge = depth >= 8
    srcc, outc = border_med(src), border_med(outim)
    dx0, dy0, iou = best_shift(fgmask(src, srcc), fgmask(outim, outc))
    sh = lambda m: np.roll(np.roll(m, dy0, 0), dx0, 1)
    fB = fgmask(outim, outc)
    rws = np.flatnonzero(fB.any(1))
    y0, y1 = int(rws[0]), int(rws[-1])
    HH = y1 - y0
    srcfg = sh(fgmask(src, srcc))
    # family from the SOURCE local median color (output line px are not flat hex)
    lm_src = ndimage.uniform_filter(lum, size=9)
    depth = lm - lum
    ridge = depth >= 7

    def fam_of_src():
        out = {}
        dmin = np.full((H, W), 1e9)
        lab = np.full((H, W), "", dtype=object)
        for zn, fh in FAM.items():
            dd = np.abs(src - fh[None, None, :]).max(2)
            m = dd < dmin
            dmin = np.where(m, dd, dmin)
            lab = np.where(m, zn, lab)
        for zn in FAM:
            out[zn] = (lab == zn)
        return out
    fammap = fam_of_src()
    thin = lambda m: m & ~ndimage.binary_opening(m, structure=np.ones((5, 5)))

    # OUT local depth (how dark the line reads in the output) for completion
    lm_out = ndimage.uniform_filter(
        0.299 * outim[..., 0] + 0.587 * outim[..., 1] + 0.114 * outim[..., 2], size=7)
    outdepth = lm_out - (0.299 * outim[..., 0] + 0.587 * outim[..., 1] + 0.114 * outim[..., 2])
    goldband = (np.abs(src - GOLD_HEX).max(2) < 80) & (ch >= 22)

    zones = {}
    for zn in ("hair", "coat", "boots", "skirt", "ribbon", "shirt"):
        # defect-5: hair gets only true structural dark lines (lum<=205), no
        # in-field pale-speckle boosting
        m = thin(ridge & (ch <= 65) & ((lum <= 205) if zn == "hair" else True))
        zones[zn] = m & fammap[zn] & srcfg & fB
    zones["gold"] = thin(goldband) & fB & sh(srcfg)

    # line completion: of source ridge px per class, fraction where OUTPUT
    # already reads as a local dark line (outdepth>=3) -> lines present.
    qc = {"align": {"shift_px": [dx0, dy0], "iou": round(iou, 3)}, "scale": SCALE,
          "families": {}}
    for zn in ("hair", "coat", "boots", "skirt", "ribbon", "shirt", "gold"):
        m = zones[zn]
        if not m.any():
            qc["families"][zn] = {"src_ridge": 0, "present": 0, "completion": None,
                                  "eff_med": None}
            continue
        if zn == "gold":
            # gold trim/badge = LIGHT strokes: present means output still reads
            # gold-band there (color layer kept + band crisp)
            present = int((np.abs(outim - GOLD_HEX).max(2) < 100)[m].sum())
        else:
            present = int((outdepth[m] >= 3).sum())
        qc["families"][zn] = {"src_ridge": int(m.sum()), "present": present,
                              "completion": round(present / int(m.sum()), 3)}

    # STRENGTHEN: where source line is deeper than the output currently reads,
    # push output luminance down by the (clamped) gap, luminance-only.
    hsv = color.rgb2hsv(outim.astype(float) / 255.0)
    gap = np.clip((depth - outdepth), 0, 40) * SCALE
    boost = np.zeros((H, W), bool)
    for zn in ("hair", "coat", "boots", "skirt", "ribbon", "shirt"):
        boost |= zones[zn] & (gap >= 2)
    dL = -gap
    dLm = np.zeros((H, W))
    dLm[boost] = dL[boost]
    apply = np.clip(ndimage.gaussian_filter(boost.astype(float), 0.6) * 1.2, 0, 1)
    dLsm = ndimage.gaussian_filter(dLm, 0.6)
    hsv[..., 2] = np.clip(hsv[..., 2] + (dLsm / 255.0) * apply, 0.0, 1.0)
    res = (color.hsv2rgb(hsv) * 255.0)
    allm = boost
    for zn in ("hair", "coat", "boots", "skirt", "ribbon", "shirt", "gold"):
        if zn in ("gold",):
            continue
        qc["families"][zn]["strengthened"] = int((zones[zn] & (gap >= 2)).sum())

    fig_cx = (int(np.flatnonzero(fB.any(0))[0]) + int(np.flatnonzero(fB.any(0))[-1])) / 2
    chin = y0 + int(0.185 * HH)
    if v != "back":
        fbox = np.zeros((H, W), bool)
        fbox[y0 + int(0.01 * HH):chin + int(0.02 * HH),
             int(fig_cx - 0.17 * HH):int(fig_cx + 0.17 * HH)] = True
        fbox &= fB
        warm = ((src[..., 0] - src[..., 2] >= 10) & (src[..., 0] - src[..., 1] >= 4) & (lum >= 175))
        blush = ndimage.binary_closing(ndimage.binary_opening(warm & fbox, np.ones((3, 3))), np.ones((5, 5)))
        lblb, nb = ndimage.label(blush)
        keepb = [i for i in range(1, nb + 1) if 80 <= int((lblb == i).sum()) <= 4000]
        m_blush = np.isin(lblb, keepb)
        ab = np.clip(ndimage.gaussian_filter(m_blush.astype(float), 2.5) * 1.6, 0, 0.7)
        regb = ndimage.binary_dilation(m_blush, iterations=4) & fB
        res[regb] = ab[regb, None] * src[regb] + (1 - ab[regb, None]) * res[regb]
        qc["T1_blush"] = {"region_px": int(m_blush.sum()), "blobs": int(len(keepb))}
        blushreg = regb
    else:
        qc["T1_blush"] = {"skipped": True}
        blushreg = np.zeros((H, W), bool)

    resu = np.clip(res, 0, 255).astype(np.uint8)
    Image.fromarray(resu).save(os.path.join(REFS, "flatdetail-%s-orthof.png" % v))
    touched = ndimage.binary_dilation(allm, iterations=3) | blushreg

    tot_src = sum(q["src_ridge"] for q in qc["families"].values())
    tot_done = sum(q["present"] for q in qc["families"].values())
    qc["lines"] = {"src_ridge_total": tot_src, "present_total": tot_done,
                   "completion": round(tot_done / max(1, tot_src), 3)}
    famhex = list(FAM.values()) + [SKIN_HEX, np.array([101, 130, 164]), BG]
    famc = keepc = 0
    for fx in famhex:
        mm2 = (np.abs(outim - fx).max(2) == 0) & ~touched
        famc += int(mm2.sum())
        keepc += int((mm2 & (np.abs(resu.astype(int) - fx).max(2) == 0)).sum())
    qc["flat_px_untouched_rate"] = round(keepc / max(1, famc), 4)
    fg2 = fgmask(resu.astype(int), outc)
    r2 = np.flatnonzero(fg2.any(1)); c2 = np.flatnonzero(fg2.any(0))
    qc["orientation_ok"] = bool((r2[-1] - r2[0]) > (c2[-1] - c2[0]))

    fp = np.zeros((H, W), bool)
    fp[y0 + int(0.01 * HH):chin + int(0.02 * HH),
       int(fig_cx - 0.17 * HH):int(fig_cx + 0.17 * HH)] = True

    def fmed(a):
        w = a[fp].reshape(-1, 3)
        sel = w[(w[:, 0] >= 200) & (w[:, 0] - w[:, 2] >= 12) & (w[:, 0] - w[:, 2] <= 70)]
        return tuple(int(x) for x in np.median(sel, 0)) if len(sel) > 50 else None
    qc["face_median"] = {"orthof": fmed(src.astype(int)), "flatpipe": fmed(outim),
                         "flatdetail": fmed(resu.astype(int))}
    return qc, resu


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    allq = {}
    for vv in VIEWS:
        qc, resu = run(vv)
        allq[vv] = qc
        print(vv, json.dumps({"lines": qc["lines"], "face": qc["face_median"],
                             "untouched": qc["flat_px_untouched_rate"],
                             "orient": qc["orientation_ok"]}, ensure_ascii=False), flush=True)
    json.dump(allq, open(os.path.join(HERE, "detail-orthof-report-v2.json"), "w",
              encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ENHANCE v2 done")
