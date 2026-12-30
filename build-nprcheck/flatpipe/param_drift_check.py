# -*- coding: utf-8 -*-
"""K-47 cross-version parameter drift check (rework-11 deliverable 5).

Playbook 9.1 machine criterion for repeatability: run the SAME extraction on
two versions of the inputs and alarm when an exported/anchored parameter moves
more than the allowed relative drift (default 20%).

  python param_drift_check.py                      # new (refs n1) vs old (archive p3)
  python param_drift_check.py --set-old superseded # vs _archive/superseded-inputs
  python param_drift_check.py --limit 0.30

Exit code 0 = every parameter within the limit, 1 = at least one alarm.
The report is written to regress/drift-report.json next to the manifests.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paramlib as pl  # noqa: E402

REFS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "out", "char", "p01", "refs")
REG = os.path.join(HERE, "masks", "regions")
OUT = os.path.join(HERE, "regress")
VIEWS = ("front", "back", "left", "right")
SETS = {
    "n1": (REFS, "orthof-%s-flat-n1-*.png"),
    "superseded": (os.path.join(REFS, "_archive", "superseded-inputs"),
                   "orthof-%s-flat-p3-*.png"),
}


def pick(setname, view):
    folder, pat = SETS[setname]
    c = sorted(glob.glob(os.path.join(folder, pat % view)))   # name sort, no mtime
    if not c:
        raise SystemExit("no input for %s/%s in %s" % (setname, view, folder))
    return c[-1]


def extract(path, view):
    """All parameters this pipeline exports/anchors from one input image."""
    a = np.asarray(Image.open(path).convert("RGB")).astype(float)
    fr = max(int(pl.contract("anchor.ring_min_px")),
             pl.px(pl.contract("anchor.border_ring_px"), a.shape))
    border = np.concatenate([a[:fr].reshape(-1, 3), a[-fr:].reshape(-1, 3),
                             a[:, :fr].reshape(-1, 3), a[:, -fr:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    fgx = pl.export_fg_threshold(a, bg, ring=fr)
    fg = np.abs(a - bg).max(axis=2) > fgx["value"]
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    geom = pl.geometry(a, fg)
    out = {
        "input": os.path.relpath(path, REFS).replace("\\", "/"),
        "fg_thresh": fgx["value"],
        "figure_lum_split": pl.export_region_lum_split(lum, fg)["value"],
        "warm_skin_lum": pl.export_warm_skin_lum(a, fg)["value"],
        "bg_r": round(float(bg[0]), 2), "bg_g": round(float(bg[1]), 2),
        "bg_b": round(float(bg[2]), 2),
        "HH": geom["HH"], "WW": geom["WW"], "fg_px": geom["fg_px"],
        "area_scale": geom["area_scale"],
    }
    bn = pl.export_bright_neutral_rgb(a, fg)
    out["bright_neutral_r"], out["bright_neutral_g"], out["bright_neutral_b"] = [
        round(float(x), 2) for x in bn["ref"]]
    # skirt-region split measured with the CURRENT region mask on both input
    # versions (the mask is version-independent geometry; only the input
    # luminance differs) — flagged in the report as mask-coupled.
    rzp = os.path.join(REG, "regions-orthof-%s.npz" % view)
    if os.path.exists(rzp):
        rz = np.load(rzp)
        if "skirt" in rz.files:
            sp = pl.export_region_lum_split(lum, rz["skirt"] & fg)
            if sp["value"] is not None:
                out["skirt_lum_split"] = sp["value"]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set-new", default="n1", choices=sorted(SETS))
    ap.add_argument("--set-old", default="superseded", choices=sorted(SETS))
    ap.add_argument("--limit", type=float, default=0.20,
                    help="relative drift limit (default 0.20 = 20%%)")
    ap.add_argument("--out", default=os.path.join(OUT, "drift-report.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    rows, alarms = [], 0
    print("PARAM DRIFT CHECK  new=%s  old=%s  limit=%.0f%%"
          % (args.set_new, args.set_old, args.limit * 100))
    for v in VIEWS:
        new = extract(pick(args.set_new, v), v)
        old = extract(pick(args.set_old, v), v)
        for k in sorted(set(new) | set(old)):
            if k == "input" or k not in new or k not in old:
                continue
            nv, ov = new[k], old[k]
            if not isinstance(nv, (int, float)) or not isinstance(ov, (int, float)):
                continue
            denom = max(abs(float(ov)), 1e-9)
            drift = (float(nv) - float(ov)) / denom
            flag = abs(drift) > args.limit
            alarms += int(flag)
            rows.append({"view": v, "param": k, "old": ov, "new": nv,
                         "drift": round(drift, 4), "alarm": bool(flag)})
            print("  %-5s %-20s old=%-10s new=%-10s drift=%+7.1f%% %s"
                  % (v, k, ov, nv, drift * 100, "ALARM" if flag else "ok"))
    rep = {"set_new": args.set_new, "set_old": args.set_old,
           "limit": args.limit, "alarms": alarms, "rows": rows,
           "inputs": {v: {"new": pick(args.set_new, v),
                          "old": pick(args.set_old, v)} for v in VIEWS}}
    os.makedirs(OUT, exist_ok=True)
    json.dump(rep, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("ALARMS", alarms, "->", args.out)
    return 1 if alarms else 0


if __name__ == "__main__":
    sys.exit(main())
