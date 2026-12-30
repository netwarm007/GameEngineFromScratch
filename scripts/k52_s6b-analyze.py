"""K-52 S6b NPR line-weight acceptance metrics: engine render vs Blender s15 references.

The S6b contract is that the engine's inverted-hull pass reproduces the authored
line *structure* (COLOR_1-controlled weight, continuous silhouette band, clean face),
not a pixel match: the Blender references are ORTHO with a flat film background while
the engine is perspective with the Viewer's lit environment and docked UI. So:

  * line map = near-black ink pixels (the outline colour is authored at ~0.05,0.05,0.08
    in outline.frag; Freestyle writes black lines too), which isolates the drawn lines
    from shading in both sources;
  * both maps are cropped to their own line bounding box and resampled to a common
    grid, then compared with the symmetric chamfer distance (px) plus line density;
  * edge energy = fraction of pixels that are edges (Sobel, 92nd percentile) which is
    the projection-independent "how much line" number;
  * boot-shard test: connected-component histogram of the ink map in the boot zone.
    Freestyle's black fragments show up as many small components; an inverted hull is
    one continuous band, so the largest component should carry nearly all ink pixels.

Usage: python s6b-analyze.py <engine-tag-dir> [views...]
Prints a JSON object; --compare <other-tag-dir> adds a determinism block.
"""
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import label, distance_transform_edt, sobel

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_DIR = os.path.join(ROOT, "Asset", "Characters", "p01", "mesh")
SIZE = 512
INK_MAX = 90          # sum of RGB below which a pixel counts as drawn line
INK_SPREAD = 40       # and the channel spread stays low (a neutral ink, not hair)

# s15_cameras.json view -> reference file name (committed S15 NPR renders).
REFS = {
    "front": "s15_npr_front.png",
    "side": "s15_npr_side.png",
    "back": "s15_npr_back.png",
    "head": "s15_npr_head.png",
}
# The Viewer draws docked panels: a top menu strip, a bottom stats bar and side panels.
# The main viewport is centred, so the analysis window below keeps only it.
ENGINE_WINDOW = (0.22, 0.03, 0.78, 0.86)  # x0, y0, x1, y1 as fractions of the frame
BOOT_ZONE = (0.30, 0.62, 0.70, 0.98)


def ink_mask(rgb):
    a = rgb.astype(int)
    total = a[..., 0] + a[..., 1] + a[..., 2]
    spread = a.max(2) - a.min(2)
    return (total < INK_MAX) & (spread < INK_SPREAD)


def edge_energy(rgb):
    gray = rgb.astype(float).mean(2)
    mag = np.hypot(sobel(gray, axis=1), sobel(gray, axis=0))
    return float((mag > np.percentile(mag, 92)).mean())


def crop_resize(mask, size=SIZE):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    sub = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    im = Image.fromarray((sub * 255).astype(np.uint8)).resize(
        (size, size), Image.NEAREST)
    return np.asarray(im) > 127


def drop_border(mask):
    """Remove ink regions that touch the crop border.

    The engine frame has a dark clear colour / ground plane, so a plain darkness
    threshold also selects the background. Background is contiguous and reaches the
    crop edge, while authored outline lines are interior bands, so dropping the
    border-touching components leaves the line map (k52-s6b metric)."""
    lab, n = label(mask)
    if n == 0:
        return mask
    border = set(lab[0, :]) | set(lab[-1, :]) | set(lab[:, 0]) | set(lab[:, -1])
    border.discard(0)
    if not border:
        return mask
    keep = np.isin(lab, list(border), invert=True)
    return keep & mask


def chamfer(a, b):
    if a is None or b is None or not a.any() or not b.any():
        return None
    da = distance_transform_edt(~a)
    db = distance_transform_edt(~b)
    return float(0.5 * (db[a].mean() + da[b].mean()))


def components(mask, min_size=12):
    lab, n = label(mask)
    if n == 0:
        return {"components": 0, "largest_fraction": 0.0, "shards": 0,
                "shard_pixels": 0}
    sizes = np.bincount(lab.ravel())[1:]
    order = np.argsort(sizes)[::-1]
    total = int(sizes.sum())
    shards = int((sizes < min_size).sum())
    return {
        "components": int(n),
        "largest_fraction": round(float(sizes[order[0]] / total), 4),
        "top3_fraction": round(float(sizes[order[:3]].sum() / total), 4),
        "shards": shards,
        "shard_pixels": int(sizes[sizes < min_size].sum()),
    }


def load_engine(path):
    a = np.asarray(Image.open(path).convert("RGB"))
    h, w = a.shape[:2]
    x0, y0, x1, y1 = ENGINE_WINDOW
    return a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]


def load_ref(path):
    a = np.asarray(Image.open(path).convert("RGB"))
    return a


def view_metrics(engine_dir, tag, views):
    out = {}
    for view in views:
        ep = os.path.join(engine_dir, f"npr_{view}.png")
        if not os.path.isfile(ep):
            continue
        e = drop_border(ink_mask(load_engine(ep)))
        entry = {
            "engine_ink_density": round(float(e.mean()), 4),
            "engine_edge_energy": round(edge_energy(load_engine(ep)), 4),
        }
        ref = REFS.get(view)
        if ref and os.path.isfile(os.path.join(REF_DIR, ref)):
            b = drop_border(ink_mask(load_ref(os.path.join(REF_DIR, ref))))
            bc = crop_resize(b)
            ec = crop_resize(e)
            entry["blender_ink_density"] = round(float(b.mean()), 4)
            entry["blender_edge_energy"] = round(
                edge_energy(load_ref(os.path.join(REF_DIR, ref))), 4)
            ch = chamfer(bc, ec)
            entry["line_chamfer_px"] = round(ch, 3) if ch is not None else None
            entry["components"] = components(b)
            entry["components_engine"] = components(e)
        out[view] = entry
    return out


def boot_metrics(engine_dir):
    """Inverted-hull continuity at the boot cuff vs the Freestyle reference."""
    out = {}
    ep = os.path.join(engine_dir, "npr_boot.png")
    if os.path.isfile(ep):
        a = load_engine(ep)
        h, w = a.shape[:2]
        x0, y0, x1, y1 = BOOT_ZONE
        zone = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        out["engine_boot"] = components(drop_border(ink_mask(zone)))
        out["engine_boot"]["edge_energy"] = round(edge_energy(zone), 4)
    ref = os.path.join(REF_DIR, "s15_npr_boot.png")
    if not os.path.isfile(ref):
        # The committed full-body NPR render still shows the boot cuff in its lower
        # band, which is where the S15 Freestyle shards were reported.
        ref = os.path.join(REF_DIR, "s15_npr_front.png")
        if os.path.isfile(ref):
            a = load_ref(ref)
            h, w = a.shape[:2]
            x0, y0, x1, y1 = BOOT_ZONE
            zone = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
            out["blender_boot_lower_band"] = components(drop_border(ink_mask(zone)))
            out["blender_boot_source"] = "s15_npr_front.png lower band"
    else:
        a = load_ref(ref)
        h, w = a.shape[:2]
        x0, y0, x1, y1 = BOOT_ZONE
        zone = a[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
        out["blender_boot"] = components(drop_border(ink_mask(zone)))
    return out


def determinism(dir_a, dir_b, views):
    out = {}
    for view in views:
        pa = os.path.join(dir_a, f"npr_{view}.png")
        pb = os.path.join(dir_b, f"npr_{view}.png")
        if not (os.path.isfile(pa) and os.path.isfile(pb)):
            continue
        a = np.asarray(Image.open(pa).convert("RGB")).astype(int)
        b = np.asarray(Image.open(pb).convert("RGB")).astype(int)
        if a.shape != b.shape:
            out[view] = {"identical": False, "reason": "size differs"}
            continue
        diff = np.abs(a - b).sum(2)
        out[view] = {
            "identical": bool((diff == 0).all()),
            "differing_pixels": int((diff > 0).sum()),
            "total_pixels": int(diff.size),
            "max_channel_delta": int(diff.max()),
        }
    return out


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    engine_dir = os.path.join(ROOT, "build", "s6b-out", tag)
    views = sys.argv[2:] or ["front", "side", "back", "head", "boot"]
    result = {
        "tag": tag,
        "views": view_metrics(engine_dir, tag, views),
        "boot": boot_metrics(engine_dir),
    }
    other = os.environ.get("S6B_COMPARE_DIR")
    if other:
        result["determinism"] = determinism(engine_dir, other, views)
    print(json.dumps(result, indent=2))

