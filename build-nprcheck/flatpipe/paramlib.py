# -*- coding: utf-8 -*-
"""K-47 pipeline parameter extraction (rework-11 任务A, §9.1 三类分治).

Three kinds of parameters (playbook 9.1):
  contract  -> thresholds.yaml (集中常数 + 出处), read via contract()
  export    -> measured from the CURRENT input every run (export_* below);
               every export carries {method, value, stats} for the QC json
  anchor    -> anchored to the CURRENT geometry (geometry(), count_scale())

Deterministic only: histogram Otsu + median/MAD, no randomness, no network.
"""
import os

import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
YAML_PATH = os.path.join(HERE, "thresholds.yaml")

_CACHE = None


def thresholds(force_reload=False):
    """Load thresholds.yaml (cached)."""
    global _CACHE
    if _CACHE is None or force_reload:
        with open(YAML_PATH, encoding="utf-8") as f:
            _CACHE = yaml.safe_load(f) or {}
    return _CACHE


def contract(path, default=None):
    """Dotted lookup into the contract section, e.g. contract('render_dE.default').

    A missing key raises KeyError when no default is given: thresholds.yaml is
    the single source of truth, so a migrated constant must never silently fall
    back to a literal baked into the code (that is the whack-a-mole pattern
    this file exists to remove).
    """
    node = thresholds().get("contract", {})
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            if default is not None:
                return default
            raise KeyError("thresholds.yaml contract.%s not found" % path)
        node = node[key]
    return node


# ---------------------------------------------------------------- export ----
def otsu(x, nbins=256):
    """Deterministic Otsu split of a 1-D sample. Returns the threshold value."""
    x = np.asarray(x, float).ravel()
    if x.size == 0:
        return None
    lo, hi = float(np.min(x)), float(np.max(x))
    if hi <= lo:
        return lo
    hist, edges = np.histogram(x, bins=nbins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) * 0.5
    w0 = np.cumsum(hist).astype(float)
    total = w0[-1]
    w1 = total - w0
    s0 = np.cumsum(hist * centers)
    s1 = s0[-1] - s0
    with np.errstate(divide="ignore", invalid="ignore"):
        m0 = np.where(w0 > 0, s0 / np.maximum(w0, 1.0), 0.0)
        m1 = np.where(w1 > 0, s1 / np.maximum(w1, 1.0), 0.0)
    between = w0 * w1 * (m0 - m1) ** 2
    between[w0 <= 0] = -1.0
    between[w1 <= 0] = -1.0
    return float(centers[int(np.argmax(between))])


def robust(values):
    """median + MAD (scaled to a sigma-ish value) of a sample."""
    v = np.asarray(values, float).ravel()
    if v.size == 0:
        return None, None
    med = float(np.median(v))
    mad = float(np.median(np.abs(v - med)))
    return med, mad


def export_fg_threshold(a, bg, ring=16, name="valid"):
    """Background/figure separation threshold (replaces the bare `> 24`).

    Method is selected by thresholds.yaml export.fg_method:
      otsu        - Otsu split of the max-channel distance histogram
                    (background-noise mode vs figure mode). Cuts light figure
                    material (silver hair) out of the figure on this input
                    family, so it is kept only as a selectable alternative.
      ring_margin - background spread from the border ring:
                    q75 + k * max(q75 - q50, 1), capped by the Otsu split
                    (k = export.fg_noise_spread_k). q75 (not q99.9) is used
                    because a figure that touches the border puts ~1% of
                    figure pixels into the ring: the cross-version drift run
                    measured q99.9 = 54 on the archived p3 inputs, which
                    would push a q99.9-based formula to 372 and empty the
                    figure. The Otsu cap keeps any such contamination below
                    the content split.
    The border ring is always reported (median/MAD/quantiles) so the QC record
    shows how far the background of THIS input is from the value used.
    """
    a = np.asarray(a, float)
    d = np.abs(a - np.asarray(bg, float)).max(axis=2)
    border = np.concatenate([d[:ring].ravel(), d[-ring:].ravel(),
                             d[:, :ring].ravel(), d[:, -ring:].ravel()])
    bmed, bmad = robust(border)
    q50 = float(np.quantile(border, 0.50)) if border.size else 0.0
    q75 = float(np.quantile(border, 0.75)) if border.size else 0.0
    q999 = float(np.quantile(border, 0.999)) if border.size else 0.0
    t_otsu = otsu(d)
    method = str(contract("export.fg_method"))
    if method == "ring_margin":
        k = float(contract("export.fg_noise_spread_k"))
        t = q75 + k * max(q75 - q50, float(contract("export.min_spread")))
        if t_otsu is not None:
            t = min(t, t_otsu)
        desc = "min(bg_ring_q75 + %g*max(q75-q50,1), otsu)" % k
    else:
        t = t_otsu
        desc = "otsu(max|px-bg|, whole image)"
    if t is None:
        raise RuntimeError("export_fg_threshold: empty distance sample")
    return {"name": name, "method": desc,
            "value": round(float(t), 2),
            "bg_ring_median": round(bmed, 3) if bmed is not None else None,
            "bg_ring_mad": round(bmad, 3) if bmad is not None else None,
            "bg_ring_q75": round(q75, 3),
            "bg_ring_q999": round(q999, 3),
            "n_px": int(d.size),
            "replaces": 24.0}


def export_corner_bg(a, ring=20, name="bg_corner"):
    """Background colour measured from the four corners (replaces a baked-in
    RGB literal). Method: per-channel median of the corner patches."""
    a = np.asarray(a, float)
    r = int(ring)
    corners = np.concatenate([a[:r, :r].reshape(-1, 3), a[:r, -r:].reshape(-1, 3),
                              a[-r:, :r].reshape(-1, 3), a[-r:, -r:].reshape(-1, 3)])
    med = np.median(corners, axis=0)
    mad = np.median(np.abs(corners - med), axis=0)
    return {"name": name, "method": "per-channel median of %dx%d corner patches" % (r, r),
            "value": [round(float(x), 2) for x in med],
            "mad": [round(float(x), 3) for x in mad],
            "n_px": int(corners.shape[0])}


def export_bright_neutral_rgb(inp, fg=None, name="bright_neutral_ref", q=None):
    """Measured bright warm-white reference of THIS input (replaces the
    #FDF5EC sample literals 245/235/225). Method: median RGB of the brightest
    neutral figure pixels (top (1-q) luminance among neutral-chroma pixels);
    q and the sampling windows come from thresholds.yaml export.*."""
    inp = np.asarray(inp, float)
    if q is None:
        q = float(contract("export.bright_q"))
    lum = 0.299 * inp[..., 0] + 0.587 * inp[..., 1] + 0.114 * inp[..., 2]
    chroma = inp.max(axis=2) - inp.min(axis=2)
    cand = chroma <= float(contract("export.neutral_chroma_max"))
    if fg is not None:
        cand &= fg
    px = lum[cand]
    if px.size < float(contract("export.min_sample_px")):
        raise RuntimeError("export_bright_neutral_rgb: not enough neutral pixels")
    thr = float(np.quantile(px, q))
    sel = cand & (lum >= thr)
    ref = np.median(inp[sel], axis=0)
    return {"name": name,
            "method": "median RGB of top %.0f%% neutral figure px (lum>=%.1f)" % (
                (1 - q) * 100, thr),
            "ref": [round(float(x), 2) for x in ref],
            "lum_p99": round(thr, 2),
            "n_px": int(sel.sum())}


def export_warm_skin_lum(inp, fg=None, name="warm_skin_lum_min"):
    """Luminance floor for warm-skin predicates (replaces the bare `>= 145`).

    Method: Otsu over the luminance of warm candidates (r-b >= export.warm_r0_min)
    inside the figure — splits bright skin from warm-but-dark material
    (gold/brown/dark).
    """
    inp = np.asarray(inp, float)
    r0 = inp[..., 0] - inp[..., 2]
    lum = 0.299 * inp[..., 0] + 0.587 * inp[..., 1] + 0.114 * inp[..., 2]
    cand = r0 >= float(contract("export.warm_r0_min"))
    if fg is not None:
        cand &= fg
    px = lum[cand]
    t = otsu(px)
    med, mad = robust(px)
    if t is None:
        t = 145.0
    return {"name": name, "method": "otsu(lum | r-b>=10, figure)",
            "value": round(float(t), 2),
            "candidates_median": round(med, 2) if med is not None else None,
            "candidates_mad": round(mad, 2) if mad is not None else None,
            "n_px": int(px.size),
            "replaces": 145.0}


def export_region_lum_split(lum, region, name="region_lum_split"):
    """Luminance split inside one mask region (replaces `lum > 125` etc.).

    Method: Otsu over the region's luminance — separates the light family
    (skirt/hands) from dark material (coat panels / cuff) that the mask also
    claims.
    """
    px = np.asarray(lum, float)[np.asarray(region, bool)]
    t = otsu(px)
    med, mad = robust(px)
    return {"name": name, "method": "otsu(lum | region)",
            "value": round(float(t), 2) if t is not None else None,
            "region_median": round(med, 2) if med is not None else None,
            "region_mad": round(mad, 2) if mad is not None else None,
            "n_px": int(px.size)}


def export_bright_neutral_lum(inp, fg=None, name="bright_neutral_lum"):
    """Measured 'bright neutral' level of the current input (white-ish shirt /
    warm-white residue reference). Method: median +- 2 MAD of bright neutral
    (chroma <= 30, lum >= 190) figure pixels."""
    inp = np.asarray(inp, float)
    lum = 0.299 * inp[..., 0] + 0.587 * inp[..., 1] + 0.114 * inp[..., 2]
    chroma = inp.max(axis=2) - inp.min(axis=2)
    cand = ((chroma <= float(contract("export.bright_chroma_max"))) &
            (lum >= float(contract("export.bright_lum_min"))))
    if fg is not None:
        cand &= fg
    px = lum[cand]
    med, mad = robust(px)
    if med is None:
        return {"name": name, "method": "median-2MAD(lum | chroma<=30, lum>=190)",
                "value": None, "n_px": 0, "replaces": [245, 235, 225]}
    k = float(contract("export.bright_neutral_mad_k", 2.0))  # method coefficient
    return {"name": name, "method": "median-%g*MAD(lum | chroma<=30, lum>=190)" % k,
            "value": round(med - k * mad, 2),
            "median": round(med, 2), "mad": round(mad, 2),
            "n_px": int(px.size),
            "replaces": [245, 235, 225]}


# --------------------------------------------------------------- anchor ----
def geometry(a, valid=None, ref_size=None):
    """Current-geometry anchors: bbox, HH/WW, area scale vs the contract
    reference size (absolute px gates must be scaled by area before use)."""
    a = np.asarray(a)
    H, W = a.shape[:2]
    m = np.asarray(valid, bool) if valid is not None else np.ones((H, W), bool)
    rows = np.flatnonzero(m.any(1))
    cols = np.flatnonzero(m.any(0))
    if rows.size == 0 or cols.size == 0:
        raise RuntimeError("geometry: empty figure mask "
                           "(fg threshold too high for this input?)")
    y0, y1 = int(rows[0]), int(rows[-1])
    x0, x1 = int(cols[0]), int(cols[-1])
    if ref_size is None:
        ref_size = int(contract("anchor.ref_size"))
    return {"H": int(H), "W": int(W), "y0": y0, "y1": y1, "x0": x0, "x1": x1,
            "HH": y1 - y0, "WW": x1 - x0, "fg_px": int(m.sum()),
            "ref_size": int(ref_size),
            "area_scale": round(area_scale((H, W)), 4)}


def area_scale(shape):
    """(H*W) / ref_size^2 for this image: 1.0 at the contract reference
    resolution, 4.0 at double the linear size (1024 <-> 2048 mixing)."""
    H, W = int(shape[0]), int(shape[1])
    ref = int(contract("anchor.ref_size"))
    return (H * W) / float(ref * ref)


def px(value, shape):
    """Scale an absolute-pixel contract value (measured at ref_size) to this
    image's resolution. Identical at the reference size, x4 at 2048."""
    return int(round(float(value) * area_scale(shape)))


def count_scale(geom):
    """Multiplier turning a 1024-baseline absolute px contract into the
    current resolution's absolute px (1024 -> 1.0, 2048 -> 4.0)."""
    return float(geom.get("area_scale", 1.0))


def scaled(value, geom):
    """Scale a baseline (ref_size) absolute-pixel contract value."""
    return float(value) * count_scale(geom)
