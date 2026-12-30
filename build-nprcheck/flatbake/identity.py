# -*- coding: utf-8 -*-
"""Image identity metadata (order 20:0x): sidecar + load-time assertion.

Every pipeline image carries <path>.meta.json:
  {view, camera, size, content_sha256, fingerprint{head_skin,eye_blue,toe_side},
   produced_by, ts}
Consumers call assert_view(path, expected_view) BEFORE use: missing sidecar,
view mismatch, content-hash drift, or size drift => hard reject (the 18:23
back-gets-front class of errors dies at load). Every reject is SystemExit with
an "IDENTITY REJECT" message; no caller may catch it (K-47 playbook 9.4).
Backfill mode derives fingerprints from the verified label-gate measurements
(blender headless renders, 4.5.10).
"""
import hashlib
import json
import os


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def meta_path(path):
    return path + ".meta.json"


def write_meta(path, **fields):
    m = {"content_sha256": sha(path)}
    m.update(fields)
    json.dump(m, open(meta_path(path), "w"), indent=1)
    return m


def assert_view(path, expected, check_hash=True):
    mp = meta_path(path)
    if not os.path.exists(mp):
        raise SystemExit("IDENTITY REJECT: no sidecar for %s" % path)
    m = json.load(open(mp, encoding="utf-8"))
    if m.get("view") != expected:
        raise SystemExit("IDENTITY REJECT: %s sidecar view=%s expected=%s"
                         % (os.path.basename(path), m.get("view"), expected))
    if check_hash and m.get("content_sha256") != sha(path):
        raise SystemExit("IDENTITY REJECT: %s content hash drift" % path)
    # size field (when present) is asserted too — it is not dead data (V11).
    # npz/other non-image sidecars carry no size and are skipped here.
    if "size" in m and os.path.splitext(path)[1].lower() in (
            ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"):
        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        want = sorted(int(x) for x in m["size"])
        if sorted([w, h]) != want:
            raise SystemExit("IDENTITY REJECT: %s size %dx%d != sidecar %s"
                             % (path, w, h, want))
    return m


if __name__ == "__main__":
    import sys
    import numpy as np
    from PIL import Image
    _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # D65: derive from __file__
    BAKE = os.path.join(_root, "build-nprcheck", "flatbake")
    R = os.path.join(_root, "out", "char", "p01", "refs")
    CAM = {"front": [4, 0, 0.85], "back": [-4, 0, 0.85],
           "left": [0, 4, 0.85], "right": [0, -4, 0.85]}
    if len(sys.argv) > 1 and sys.argv[1] == "rejecttest":
        # feed front comp where back expected -> must die
        try:
            assert_view(os.path.join(R, "orthof-front-comp.png"), "back")
            print("REJECT TEST: FAIL (no rejection)")
        except SystemExit as e:
            print("REJECT TEST OK:", str(e)[:90])
        raise SystemExit(0)
    for v in ("front", "back", "left", "right"):
        src = os.path.join(BAKE, "ortho-src-%s.png" % v)
        a = np.asarray(Image.open(src).convert("RGBA")).astype(int)
        al = a[:, :, 3] > 128
        r, g, b = a[..., 0], a[..., 1], a[..., 2]
        skin = (r >= 140) & (r > g + 4) & (g >= b - 6) & (r - b >= 16) & (r - b <= 140) & al
        eye = (b > r + 25) & (b >= 110) & (g > r) & al
        ys = np.flatnonzero(al.any(1))
        y0, HH = int(ys[0]), int(ys[-1]) - int(ys[0])
        head = np.zeros(al.shape, bool)
        head[y0:y0 + int(0.24 * HH)] = True
        xs = np.flatnonzero(al.any(0))
        mid = (int(xs[0]) + int(xs[-1])) / 2
        hpx = np.where((skin & head)[0 + y0:y0 + int(0.24 * HH)])[0]
        write_meta(src, view=v, camera=CAM[v], ortho_scale=1.85, target=[0, 0, 0.85],
                   size=list(a.shape[:2]), produced_by="blender-headless-4.5.10 blender_rest_views.py",
                   fingerprint={"head_skin_px": int((skin & head).sum()),
                                "eye_blue_head_px": int((eye & head).sum()),
                                "fig_cx": round(mid, 1)},
                   ts="2026-12-30T19:5x+08:00 (backfilled from label-gate run)")
        comp = os.path.join(R, "orthof-%s-comp.png" % v)
        if os.path.exists(comp):
            write_meta(comp, view=v, derived_from=os.path.basename(src),
                       size=[1024, 1024], produced_by="deterministic gray composite",
                       ts="2026-12-30T19:5x+08:00")
        print(v, "sidecars written")
    print("identity done")
