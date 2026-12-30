# -*- coding: utf-8 -*-
"""K-47 task-B local runner: re-run the orthof color layer for the four views
with REFS redirected into THIS worktree (flatpipe.py hardcodes the sibling
worktree path; workers must not read/write it).

Usage:  python run_orthof_local.py [view ...]     (default: all four)

Sets FP_SFX/FP_REGIONS per view, calls flatpipe.run_view with the latest
orthof-<view>-flat-n1 input, prints the QC shadow_band acceptance block and
the regression fields (deltaE_to_palette / line_px / coverage_pct).
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import flatpipe  # noqa: E402

MY_WORKTREE = os.path.dirname(os.path.dirname(HERE))          # .../k47-colorfix
REFS = os.path.join(MY_WORKTREE, "out", "char", "p01", "refs")
flatpipe.WORKTREE = MY_WORKTREE
flatpipe.REFS = REFS

VIEWS = sys.argv[1:] or ["front", "back", "left", "right"]


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    for view in VIEWS:
        fl = sorted([f for f in glob.glob(os.path.join(REFS, "orthof-%s-flat-*.png" % view))
                     if "record" not in f], key=os.path.getmtime)
        if not fl:
            print("SKIP %s: no orthof input" % view)
            continue
        fn = os.path.basename(fl[-1])
        os.environ["FP_SFX"] = "-orthof"
        os.environ["FP_REGIONS"] = "regions-orthof-%s.npz" % view
        qc = flatpipe.run_view(view, fn)
        de = qc.get("deltaE_to_palette", {})
        sb = de.get("shadow_band")
        print("VIEW %s input=%s" % (view, fn))
        print("  shadow_band:", json.dumps(sb, ensure_ascii=False))
        print("  line_px=%s coverage_pct=%s shadow_flatten_px=%s"
              % (qc.get("line_px"), qc.get("coverage_pct"),
                 de.get("shadow_flatten_px")))
        print("  deltaE_to_palette:", json.dumps(
            {k: v for k, v in de.items() if k not in ("shadow_band",)},
            ensure_ascii=False))


if __name__ == "__main__":
    main()
