# -*- coding: utf-8 -*-
"""K-47 assert-gate counterexample tests (playbook 9.4, dispatch task 4).

Three deliverable classes:
  1) wrong-view feed  -> every new assertion point must IDENTITY REJECT
  2) decoder parity   -> maskread vs the two REMOVED simplified decoders:
                         quantify the divergence that justified the removal
  3) import break     -> identity unavailable => fail-loud SystemExit, never a
                         silently unguarded pipeline

Plus a positive control: every canonical input must PASS under its own view
(a gate that rejects everything is not a gate).

Run:  python test_identity_gates.py
Exit: 0 only when every check passes.
"""
import glob
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "flatbake"))
os.environ["K47_WORKTREE"] = WORKTREE

import identity            # noqa: E402
import maskread            # noqa: E402
import flatpipe            # noqa: E402
import maskgate_formal     # noqa: E402
import maskgate_check      # noqa: E402
import detail_maskapply    # noqa: E402
import detail_orthof_enhance2 as enhance2  # noqa: E402

REFS = os.path.join(WORKTREE, "out", "char", "p01", "refs")
MDIR = os.path.join(HERE, "masks")
CANON = os.path.join(MDIR, "canonical")
MK = maskgate_formal.MK
VIEWS = ("front", "back", "left", "right")

RESULTS = []


def record(name, ok, detail):
    RESULTS.append({"check": name, "ok": bool(ok), "detail": detail})
    print("[%s] %s — %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def expect_reject(name, fn):
    """fn() must raise SystemExit carrying IDENTITY REJECT."""
    try:
        fn()
    except SystemExit as e:
        msg = str(e)
        record(name, "IDENTITY REJECT" in msg, msg.splitlines()[0][:160])
    except Exception as e:                      # noqa: BLE001
        record(name, False, "wrong exception %s: %s" % (type(e).__name__, e))
    else:
        record(name, False, "NO REJECTION (gate did not fire)")


def newest(pattern):
    hits = sorted(glob.glob(pattern), key=os.path.getmtime)
    if not hits:
        raise SystemExit("test input missing: " + pattern)
    return hits[-1]


FRONT_FLAT = newest(os.path.join(REFS, "orthof-front-flat-n1-*.png"))
BACK_FLAT = newest(os.path.join(REFS, "orthof-back-flat-n1-*.png"))
FRONT_MASK = os.path.join(CANON, "mask-front-orthof.png")
FRONT_NPZ = os.path.join(MDIR, "regions", "regions-orthof-front.npz")
FRONT_OUT = os.path.join(REFS, "flatpipe-front-orthof.png")
FRONT_COMP = os.path.join(REFS, "orthof-front-comp.png")


# --------------------------------------------------------------------------
# 1) wrong-view feed at every new assertion point
# --------------------------------------------------------------------------
def site_tests():
    print("\n=== 1) wrong-view feed: every assertion point must REJECT ===")
    # S1 flatpipe.py load_l0 (four-view main-chain inputs)
    expect_reject("S1 flatpipe.load_l0", lambda: flatpipe.load_l0(FRONT_FLAT, "back"))
    # S5 maskread engine entry — explicit wrong view
    expect_reject("S5 maskread.read(view=)", lambda: maskread.read(FRONT_MASK, MK, view="back"))
    # S5b maskread engine entry — unparseable name must not pass silently
    tmp = tempfile.mkdtemp(prefix="k47-")
    try:
        p = os.path.join(tmp, "part-a.png")
        shutil.copy2(FRONT_MASK, p)
        expect_reject("S5b maskread.read(unparseable name)",
                      lambda: maskread.read(p, MK))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # S6 maskgate_formal gate input (flat_of monkeypatched to the wrong view)
    orig_flat_of = maskgate_formal.flat_of
    maskgate_formal.flat_of = lambda v: FRONT_FLAT
    try:
        expect_reject("S6 maskgate_formal flat input",
                      lambda: maskgate_formal.check("back"))
    finally:
        maskgate_formal.flat_of = orig_flat_of

    # S7 maskgate_formal regions npz (temp MDIR carrying front npz as back)
    tmp = tempfile.mkdtemp(prefix="k47-")
    try:
        os.makedirs(os.path.join(tmp, "regions"))
        for f in (FRONT_NPZ, identity.meta_path(FRONT_NPZ)):
            shutil.copy2(f, os.path.join(tmp, "regions", "regions-orthof-back.npz")
                         if f == FRONT_NPZ else
                         os.path.join(tmp, "regions", "regions-orthof-back.npz.meta.json"))
        orig_mdir = maskgate_formal.MDIR
        maskgate_formal.MDIR = tmp
        try:
            expect_reject("S7 maskgate_formal regions npz",
                          lambda: maskgate_formal.check("back"))
        finally:
            maskgate_formal.MDIR = orig_mdir
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # S3a flatpipe.region_field regions npz (FP_REGIONS points at front npz)
    orig_env = os.environ.get("FP_REGIONS")
    os.environ["FP_REGIONS"] = "regions-orthof-front.npz"
    try:
        _im, _a, a2, valid, _bg, _cb, _er, _ex0 = flatpipe.load_l0(BACK_FLAT, "back")  # r11: 8-tuple (fg export dict)
        hexmap0 = {c["name"]: c["hex"] for c in flatpipe.CFG["colors"]}
        fam_names = [c["name"] for c in flatpipe.CFG["colors"]]
        expect_reject("S3a flatpipe.region_field npz",
                      lambda: flatpipe.region_field(a2, valid, "back",
                                                    hexmap0, fam_names, HERE))
    finally:
        if orig_env is None:
            os.environ.pop("FP_REGIONS", None)
        else:
            os.environ["FP_REGIONS"] = orig_env

    # S3b flatpipe.run_view regions npz (_rzp site, real pipeline path)
    os.environ["FP_REGIONS"] = "regions-orthof-front.npz"
    try:
        expect_reject("S3b flatpipe.run_view npz (_rzp)",
                      lambda: flatpipe.run_view("back", os.path.basename(BACK_FLAT)))
    finally:
        if orig_env is None:
            os.environ.pop("FP_REGIONS", None)
        else:
            os.environ["FP_REGIONS"] = orig_env

    # S3c flatpipe.run_view regions npz (rz_path site — same path/assertSame
    # expression; _rzp fires first in the real pipeline, so this is the
    # expression-level check)
    expect_reject("S3c flatpipe npz assert (expression)",
                  lambda: identity.assert_view(FRONT_NPZ, "back"))

    # S4 flatpipe_orthof.main FLAT input (silent gate removed)
    argv_backup = sys.argv[:]
    sys.argv = ["flatpipe_orthof.py", "back"]
    try:
        fo = importlib.import_module("flatpipe_orthof")
        fo.FLAT = FRONT_FLAT            # wrong file fed to a back-view run
        expect_reject("S4 flatpipe_orthof.main FLAT", fo.main)
    finally:
        sys.argv = argv_backup

    # S8/S9 enhance2 source and target
    tmp = tempfile.mkdtemp(prefix="k47-")
    try:
        # source: back-named file that is actually the front flat
        shutil.copy2(FRONT_FLAT, os.path.join(tmp, "orthof-back-flat-n1-111.png"))
        shutil.copy2(identity.meta_path(FRONT_FLAT),
                     os.path.join(tmp, "orthof-back-flat-n1-111.png.meta.json"))
        # target: back-named flatpipe output that is actually the front output
        shutil.copy2(FRONT_OUT, os.path.join(tmp, "flatpipe-back-orthof.png"))
        shutil.copy2(identity.meta_path(FRONT_OUT),
                     os.path.join(tmp, "flatpipe-back-orthof.png.meta.json"))
        orig_refs = enhance2.REFS
        enhance2.REFS = tmp
        try:
            expect_reject("S8 enhance2.load_flat", lambda: enhance2.load_flat("back"))
            # correct source + wrong target => the target assert must fire
            shutil.copy2(BACK_FLAT, os.path.join(tmp, "orthof-back-flat-n1-111.png"))
            shutil.copy2(identity.meta_path(BACK_FLAT),
                         os.path.join(tmp, "orthof-back-flat-n1-111.png.meta.json"))
            expect_reject("S9 enhance2.run target", lambda: enhance2.run("back"))
        finally:
            enhance2.REFS = orig_refs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # S10 maskgate_check seg_of (converted script, maskread path)
    expect_reject("S10 maskgate_check.seg_of",
                  lambda: maskgate_check.seg_of(FRONT_MASK, "back"))

    # S11 detail_maskapply.load_mask (converted script, maskread path)
    tmp = tempfile.mkdtemp(prefix="k47-")
    try:
        shutil.copy2(FRONT_MASK, os.path.join(tmp, "mask-back.png"))
        shutil.copy2(identity.meta_path(FRONT_MASK),
                     os.path.join(tmp, "mask-back.png.meta.json"))
        orig_mdir = detail_maskapply.MDIR
        detail_maskapply.MDIR = tmp
        try:
            expect_reject("S11 detail_maskapply.load_mask",
                          lambda: detail_maskapply.load_mask("back"))
        finally:
            detail_maskapply.MDIR = orig_mdir
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # S12 detail_maskapply target output
    tmp = tempfile.mkdtemp(prefix="k47-")
    try:
        os.makedirs(os.path.join(tmp, "masks"))
        shutil.copy2(FRONT_MASK, os.path.join(tmp, "masks", "mask-front.png"))
        shutil.copy2(identity.meta_path(FRONT_MASK),
                     os.path.join(tmp, "masks", "mask-front.png.meta.json"))
        refs2 = os.path.join(tmp, "refs")
        os.makedirs(refs2)
        shutil.copy2(FRONT_OUT, os.path.join(refs2, "flatpipe-front.png"))
        identity.write_meta(os.path.join(refs2, "flatpipe-front.png"),
                            view="back", produced_by="counterexample fixture")
        orig = (detail_maskapply.MDIR, detail_maskapply.REFS, detail_maskapply.VIEWS)
        detail_maskapply.MDIR = os.path.join(tmp, "masks")
        detail_maskapply.REFS = refs2
        detail_maskapply.VIEWS = ("front",)
        try:
            expect_reject("S12 detail_maskapply target", detail_maskapply.run)
        finally:
            (detail_maskapply.MDIR, detail_maskapply.REFS,
             detail_maskapply.VIEWS) = orig
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # S17 gen_orthoflat source assert (generator: expression-level, no API call)
    expect_reject("S17 gen_orthoflat src (expression)",
                  lambda: identity.assert_view(FRONT_COMP, "back"))
    # missing sidecar + size drift (identity primitives, fail-loud not silent)
    tmp = tempfile.mkdtemp(prefix="k47-")
    try:
        p = os.path.join(tmp, "orphan.png")
        shutil.copy2(FRONT_COMP, p)
        expect_reject("S18 no sidecar", lambda: identity.assert_view(p, "front"))
        identity.write_meta(p, view="front", size=[512, 512],
                            produced_by="counterexample fixture")
        expect_reject("S19 size drift", lambda: identity.assert_view(p, "front"))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def positive_control():
    print("\n=== 1b) positive control: correct view must PASS ===")
    files = []
    for v in VIEWS:
        files += [
            (newest(os.path.join(REFS, "orthof-%s-flat-n1-*.png" % v)), v),
            (os.path.join(REFS, "orthof-%s-comp.png" % v), v),
            (os.path.join(REFS, "flatpipe-%s-orthof.png" % v), v),
            (os.path.join(CANON, "mask-%s-orthof.png" % v), v),
            (os.path.join(MDIR, "regions", "regions-%s.npz" % v), v),
            (os.path.join(MDIR, "regions", "regions-orthof-%s.npz" % v), v),
        ]
    bad = []
    for path, v in files:
        try:
            identity.assert_view(path, v)
        except SystemExit as e:
            bad.append("%s: %s" % (os.path.basename(path), e))
    record("positive control (%d canonical files)" % len(files), not bad,
           "all PASS under own view" if not bad else "; ".join(bad[:4]))
    # maskread under its own view must still decode
    seg, idx, _eff, _de = maskread.read(FRONT_MASK, MK)
    record("maskread own-view decode", seg.shape == (1024, 1024) and len(idx) > 0,
           "seg=%s classes=%s" % (seg.shape, sorted(idx)))


# --------------------------------------------------------------------------
# 2) maskread vs the two removed simplified decoders
# --------------------------------------------------------------------------
def legacy_simplified(mpath, mk):
    """Verbatim reconstruction of the decoder that USED to live duplicated in
    maskgate_check.seg_of and detail_maskapply.load_mask (conf<80 nearest
    legend, corner bg, no 5x5 vote, no effective-legend calibration)."""
    import numpy as np
    from PIL import Image
    m = np.asarray(Image.open(mpath).convert("RGB")).astype(float)
    corners = np.concatenate([m[:20, :20].reshape(-1, 3), m[:20, -20:].reshape(-1, 3),
                              m[-20:, :20].reshape(-1, 3), m[-20:, -20:].reshape(-1, 3)])
    keys = {k: maskgate_check.hx(v) for k, v in mk.items()}
    keys["bg"] = np.median(corners, axis=0)
    ids = list(keys)
    cols = np.stack([keys[i] for i in ids])
    d = np.linalg.norm(m.reshape(-1, 3)[:, None, :] - cols[None, :, :], axis=2)
    lab, conf = d.argmin(1), d.min(1)
    seg = np.where(conf < 80, lab, -1).reshape(m.shape[:2])
    return seg, {k: ids.index(k) for k in ids}


def decoder_parity():
    print("\n=== 2) maskread vs the two removed simplified decoders ===")
    rows = []
    for v in VIEWS:
        mp = os.path.join(CANON, "mask-%s-orthof.png" % v)
        seg_n, idn, _e, _d = maskread.read(mp, MK)
        seg_l, idl = legacy_simplified(mp, MK)
        name_n = np.full(seg_n.shape, "?", dtype=object)
        for k, i in idn.items():
            name_n[seg_n == i] = k
        name_n[seg_n == -1] = "-"
        name_l = np.full(seg_l.shape, "?", dtype=object)
        for k, i in idl.items():
            name_l[seg_l == i] = k
        name_l[seg_l == -1] = "-"
        both = (name_n != "-") & (name_l != "-")
        diff = int((name_n[both] != name_l[both]).sum())
        only_n = int(((name_n != "-") & (name_l == "-")).sum())
        only_l = int(((name_n == "-") & (name_l != "-")).sum())
        n = int(both.sum()) + only_n + only_l
        rows.append({"view": v, "both_classified": int(both.sum()),
                     "label_disagree_px": diff,
                     "disagree_pct": round(100.0 * diff / max(1, both.sum()), 2),
                     "only_maskread_px": only_n, "only_legacy_px": only_l})
        print("  %-6s disagree=%.2f%% of jointly-classified px "
              "(only_maskread=%d only_legacy=%d) classes_n=%d classes_l=%d"
              % (v, rows[-1]["disagree_pct"], only_n, only_l,
                 len(idn), len(idl)), flush=True)
    # the two legacy decoders were byte-identical algorithms -> divergence is
    # against PRODUCTION (maskread), which is why the duplicates had to go.
    record("decoder divergence quantified", all(r["label_disagree_px"] > 0 for r in rows),
           "every view differs from the old simplified decoder; "
           "both files now call maskread.read (no second decoder remains)")
    # repo check: the simplified decoder text must be gone from the two files
    gone = True
    for f in ("maskgate_check.py", "detail_maskapply.py"):
        txt = open(os.path.join(HERE, f), encoding="utf-8").read()
        if "conf < 80" in txt or "np.where(conf" in txt:
            gone = False
    record("no second decoder in repo", gone,
           "maskgate_check.py / detail_maskapply.py contain no local decoder")


# --------------------------------------------------------------------------
# 3) import break -> fail-loud
# --------------------------------------------------------------------------
def import_break():
    print("\n=== 3) import break simulation: fail-loud, never silent ===")
    mods = ["maskread", "flatpipe", "flatpipe_orthof", "maskgate_formal",
            "detail_orthof_enhance2", "maskgate_check", "detail_maskapply",
            "gen_orthoflat", "backfill_identity"]
    blocker_head = (
        "import sys, importlib.abc\n"
        "sys.path.insert(0, %r)\n"
        "class _B(importlib.abc.MetaPathFinder):\n"
        "    def find_spec(self, name, path=None, target=None):\n"
        "        if name == 'identity':\n"
        "            raise ImportError('simulated identity breakage')\n"
        "        return None\n"
        "sys.meta_path.insert(0, _B())\n"
    ) % os.path.join(os.path.dirname(HERE), "flatbake")
    blocker = blocker_head + "import %s\nprint('CONTINUED')\n"
    env = dict(os.environ)
    env["K47_WORKTREE"] = WORKTREE
    env["PYTHONIOENCODING"] = "utf-8"
    for mod in mods:
        r = subprocess.run([sys.executable, "-c", blocker % mod], cwd=HERE,
                           capture_output=True, text=True, env=env,
                           encoding="utf-8", errors="replace")
        out = (r.stdout or "") + (r.stderr or "")
        ok = (r.returncode != 0 and "CONTINUED" not in (r.stdout or "")
              and "IDENTITY REJECT: identity module unavailable" in out
              and "simulated identity breakage" in out)
        record("import break -> %s" % mod, ok,
               "exit=%s continued=%s" % (r.returncode, "CONTINUED" in (r.stdout or "")))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    site_tests()
    positive_control()
    decoder_parity()
    import_break()
    fails = [r for r in RESULTS if not r["ok"]]
    print("\n=== SUMMARY: %d checks, %d failed ===" % (len(RESULTS), len(fails)))
    for r in fails:
        print("  FAIL", r["check"], "-", r["detail"])
    json.dump(RESULTS, open(os.path.join(HERE, "identity-gate-tests.json"), "w",
                            encoding="utf-8"), indent=1, ensure_ascii=False)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
