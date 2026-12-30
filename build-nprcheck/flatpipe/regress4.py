# -*- coding: utf-8 -*-
"""K-47 four-view regression harness (rework-11 任务A).

Runs flatpipe.run_view over the four views with an EXPLICIT input list
(sorted by file name, recorded in the manifest — never mtime), then compares
two runs:

  contract / anchor batches  -> output PNG must be bit-identical
  export batches             -> report DeltaE + coverage before/after

Usage:
  python regress4.py run --tag baseline [--set new|old]
  python regress4.py compare --a baseline --b after-b1
"""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flatpipe  # noqa: E402
import runversion as RV  # noqa: E402  (artifact versioning, rework-11 追加项)

REFS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "out", "char", "p01", "refs")
REG = os.path.join(HERE, "masks", "regions")
OUTDIR = os.path.join(HERE, "regress")
VIEWS = ("front", "back", "left", "right")
SETS = {
    "new": (REFS, "orthof-%s-flat-n1-*.png"),
    "old": (os.path.join(REFS, "_archive", "superseded-inputs"),
            "orthof-%s-flat-p3-*.png"),
}


def pick(setname, view):
    folder, pat = SETS[setname]
    c = sorted(glob.glob(os.path.join(folder, pat % view)))   # name sort, no mtime
    if not c:
        raise SystemExit("no input for %s/%s in %s" % (setname, view, folder))
    return c[-1]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(tag, setname="new"):
    os.makedirs(OUTDIR, exist_ok=True)
    man = {"tag": tag, "set": setname, "views": {}}
    for v in VIEWS:
        path = pick(setname, v)
        os.environ["FP_REGIONS"] = "regions-orthof-%s.npz" % v
        os.environ["FP_SFX"] = "-r11-%s" % tag
        qc = flatpipe.run_view(v, os.path.basename(path))
        outp = os.path.join(REFS, "flatpipe-%s-r11-%s.png" % (v, tag))
        keep = {k: qc.get(k) for k in
                ("coverage_pct", "line_px", "face_px", "region_mode",
                 "rescued_px", "unmatched_clusters_px", "orientation_ok",
                 "deltaE_to_palette", "mask_class_consistency", "gold",
                 "shadow_flatten_px", "drift")}
        man["views"][v] = {"input": os.path.relpath(path, REFS).replace("\\", "/"),
                           "output": os.path.basename(outp),
                           "sha256": sha256(outp),
                           "qc": keep,
                           "families": {k: v2.get("px") for k, v2 in
                                        qc.get("families", {}).items()}}
        print("RUN", tag, v, man["views"][v]["sha256"][:16],
              "cov", keep.get("coverage_pct"))
    mpath = os.path.join(OUTDIR, "%s.json" % tag)
    RV.stage(mpath)                       # never overwrite a manifest in place
    json.dump(man, open(mpath, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    RV.sidecar(mpath,
               input={v: man["views"][v]["input"] for v in man["views"]},
               gate={v: {"sha256": man["views"][v]["sha256"],
                         "coverage_pct": man["views"][v]["qc"].get("coverage_pct")}
                     for v in man["views"]})
    print("MANIFEST", mpath)
    return man


def lab(a):
    from skimage import color
    return color.rgb2lab(np.asarray(a, np.float32) / 255.0)


def compare(ta, tb):
    A = json.load(open(os.path.join(OUTDIR, "%s.json" % ta), encoding="utf-8"))
    B = json.load(open(os.path.join(OUTDIR, "%s.json" % tb), encoding="utf-8"))
    rows = []
    identical_all = True
    for v in VIEWS:
        a, b = A["views"][v], B["views"][v]
        same = a["sha256"] == b["sha256"]
        identical_all &= same
        pa = np.asarray(Image.open(os.path.join(REFS, a["output"])).convert("RGB"))
        pb = np.asarray(Image.open(os.path.join(REFS, b["output"])).convert("RGB"))
        de = np.linalg.norm(lab(pa) - lab(pb), axis=2)
        nz = de > 1e-6
        row = {"view": v, "bit_identical": bool(same),
               "changed_px": int(nz.sum()),
               "dE_mean_all": round(float(de.mean()), 4),
               "dE_p95": round(float(np.percentile(de, 95)), 3),
               "dE_max": round(float(de.max()), 3),
               "coverage_a": a["qc"].get("coverage_pct"),
               "coverage_b": b["qc"].get("coverage_pct"),
               "coverage_delta": (round(b["qc"].get("coverage_pct", 0) -
                                        a["qc"].get("coverage_pct", 0), 3)
                                  if a["qc"].get("coverage_pct") is not None else None),
               "line_px_a": a["qc"].get("line_px"),
               "line_px_b": b["qc"].get("line_px"),
               "fam_px_delta": {k: (b["families"].get(k, 0) or 0) -
                                (a["families"].get(k, 0) or 0)
                                for k in sorted(set(a["families"]) | set(b["families"]))
                                if (b["families"].get(k, 0) or 0) !=
                                (a["families"].get(k, 0) or 0)}}
        rows.append(row)
        print("%-6s identical=%-5s changed=%8d dE_mean=%.4f p95=%.2f max=%.2f "
              "cov %s->%s (%s) line %s->%s" % (
                  v, same, row["changed_px"], row["dE_mean_all"], row["dE_p95"],
                  row["dE_max"], row["coverage_a"], row["coverage_b"],
                  row["coverage_delta"], row["line_px_a"], row["line_px_b"]))
        if row["fam_px_delta"]:
            print("        fam_px_delta", row["fam_px_delta"])
    res = {"a": ta, "b": tb, "all_bit_identical": bool(identical_all), "rows": rows}
    out = os.path.join(OUTDIR, "compare-%s-vs-%s.json" % (ta, tb))
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALL_BIT_IDENTICAL", identical_all, "->", out)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--tag", required=True)
    r.add_argument("--set", default="new", choices=sorted(SETS))
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.cmd == "run":
        run(args.tag, args.set)
    else:
        compare(args.a, args.b)


if __name__ == "__main__":
    main()
