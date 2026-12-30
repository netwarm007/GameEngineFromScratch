# -*- coding: utf-8 -*-
"""Backfill identity sidecars for K-47 pipeline inputs/products that predate
the identity chain (playbook 9.4: every consumed image carries
<path>.meta.json with view + content_sha256).

Idempotent: an existing sidecar is kept as-is (it carries real provenance);
pass --force to recompute. Non-zero exit is reserved for hard errors; missing
legacy inputs are reported, not fatal (they live in refs/_archive).

Run:  python backfill_identity.py [--force]
"""
import fnmatch
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "flatbake"))
try:
    import identity
except ImportError as _e:
    raise SystemExit("IDENTITY REJECT: identity module unavailable (%s)" % _e)

REFS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "out", "char", "p01", "refs")
MDIR = os.path.join(HERE, "masks")
CANON = os.path.join(MDIR, "canonical")
VIEWS = ("front", "back", "left", "right")
TS = "2026-12-31 K-47 assert-gate backfill"

# legacy main-chain inputs (flatpipe.py VIEWS): archived since 12-30 reorg
LEGACY = {
    "front": "R2frontstab-front-20261229-1325.png",
    "back": "R2backstab-back-20261229-1334.png",
    "left": "R2sides-left-20261229-1348.png",
    "right": "R2sides-right-20261229-1348.png",
}


def target(path, view, kind, force):
    if not os.path.exists(path):
        return "missing"
    if os.path.exists(identity.meta_path(path)) and not force:
        return "kept"
    from PIL import Image
    fields = {"view": view, "produced_by": "K-47 assert-gate backfill",
              "ts": TS, "kind": kind}
    if kind == "image":
        with Image.open(path) as im:
            w, h = im.size
        fields["size"] = [h, w]
    identity.write_meta(path, **fields)
    return "written"


def main():
    force = "--force" in sys.argv
    stat = {"written": [], "kept": [], "missing": []}
    for v in VIEWS:
        plan = [
            # flatpipe.py:88 load_l0 inputs (legacy chain, archived)
            (os.path.join(REFS, LEGACY[v]), v, "image"),
            # flatpipe_orthof / maskgate_formal / enhance2 inputs & products
            (os.path.join(REFS, "flatpipe-%s-orthof.png" % v), v, "image"),
            (os.path.join(CANON, "mask-%s-orthof.png" % v), v, "image"),
            # flatpipe.py np.load regions (default + orthof variants)
            (os.path.join(MDIR, "regions", "regions-%s.npz" % v), v, "npz"),
            (os.path.join(MDIR, "regions", "regions-orthof-%s.npz" % v), v, "npz"),
        ]
        # newest n1 flat + comp, when present
        for pattern in ("orthof-%s-flat-n1-*.png" % v, "orthof-%s-comp.png" % v):
            hits = sorted((os.path.join(REFS, f) for f in os.listdir(REFS)
                           if fnmatch.fnmatch(f, pattern)), key=os.path.getmtime)
            if hits:
                plan.append((hits[-1], v, "image"))
        for path, view, kind in plan:
            stat[target(path, view, kind, force)].append(
                os.path.relpath(path, HERE).replace("\\", "/"))
    json.dump(stat, open(os.path.join(HERE, "identity-backfill.json"), "w",
                         encoding="utf-8"), indent=1, ensure_ascii=False)
    for k in ("written", "kept", "missing"):
        print(k, len(stat[k]))
        for p in stat[k]:
            print("   ", p)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
