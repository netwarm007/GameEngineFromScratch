# -*- coding: utf-8 -*-
"""S3 step-1: mask structure verification on ORTHOF input (gate1-passed order 12:19).

Chain: orthof-front-flat-p3 -> AI part mask (free qwen-image-3.0-pro first,
fallback qwen-image-2.0-pro Y0.5, batch orthomask) -> maskapply validation v2
(corner-bg, hands derived, iou/counts) -> regions-orthof-front.npz ->
flatpipe.run_view with FP_REGIONS/FP_SFX isolation -> QC table.

Outputs: masks/mask-orthof-front.png, flatbake-independent:
refs/flatpipe-orthof-front.png + qc-orthof-front.json (flatpipe dir) +
refs/orthof-maskverify-front-compare.png (LEFT=output, RIGHT=input, user
convention 12:16) + mask-preview strip.
"""
import glob
import json
import os
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys_path_hack=__import__("sys").path
sys_path_hack.insert(0, os.path.join(os.path.dirname(HERE), "flatbake"))
try:
    import identity
except ImportError as _e:
    # K-47 9.4 fail-loud: the old `identity=None` + `if identity:` gate made an
    # import failure silently mean "no gate at all". Refuse to run instead.
    raise SystemExit("IDENTITY REJECT: identity module unavailable (%s) — "
                     "refusing to run an unguarded pipeline" % _e)
sys.path.insert(0, HERE)
import paramlib as PL          # contract constants: thresholds.yaml (rework-11)
import runversion as RV        # artifact versioning (rework-11 追加项)
# rework-11 (#24 portability): repo-relative default; env overrides (both
# names accepted: K47_WORKTREE used by assert-gate tests, FP_WORKTREE by r11).
WORKTREE = (os.environ.get("FP_WORKTREE") or os.environ.get("K47_WORKTREE")
            or os.path.dirname(os.path.dirname(HERE)))
REFS = os.environ.get("FP_REFS") or os.path.join(WORKTREE, "out", "char", "p01", "refs")
MDIR = os.path.join(HERE, "masks")
CANON = os.path.join(MDIR, "canonical")
LEDGER = os.path.join(WORKTREE, "ledger", "usage-3662dbb2.jsonl")
VIEW = (sys.argv[1] if len(sys.argv) > 1 else "front")
FLAT = sorted([f for f in glob.glob(os.path.join(REFS, "orthof-%s-flat-*.png" % VIEW)) if "record" not in f], key=os.path.getmtime)[-1]
BATCH = "orthomask"
URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
# anchor (thresholds.yaml anchor.gen_size): generation resolution is a
# parameter, not a baked string (review #9: 1024/2048 must be switchable).
SIZE = os.environ.get("FP_GEN_SIZE") or str(PL.contract("anchor.gen_size"))

import detail_maskgen as mg  # noqa: E402  (P/NEG/MK/key/b64 reusable; no side effects)

MODELS = [("qwen-image-2.1-turbo", 0.0, True)]


P_VIEW = {
    "back": "本图为背面视图：画面中没有脸，头部后方与后颈只有头发，绝对禁止输出 face 色块；"
            "hair 必须完整覆盖整个头部包括后颈发缘。"
            "角色为 T-pose 平举双臂：左右两端袖口之外必各有一只手掌（正面朝向已不可见但轮廓可见），"
            "请将两只手涂为 hands 肤色，不得遗漏、不得并入 coat。",
    "left": "本图为角色左侧的侧面视图：仅侧脸轮廓（额-鼻-唇-下巴窄条）可标 face，"
            "后脑与颈部后侧必须为 hair。"
            "朝向镜头的手臂末端=正对镜头的圆形手部肤色块，必须标 hands（仅手掌皮肤，"
            "深色袖口归 coat 不得混入 hands）。",
    "right": "本图为角色右侧的侧面视图：仅侧脸轮廓（额-鼻-唇-下巴窄条）可标 face，"
             "后脑与颈部后侧必须为 hair。"
             "朝向镜头的手臂末端=正对镜头的圆形手部肤色块，必须标 hands（仅手掌皮肤，"
             "深色袖口归 coat 不得混入 hands）。",
    "front": "",
}


def mask_prompt():
    p = mg.P.replace("boots=靴子含袜子", "boots=靴子（靴面与靴筒，袜以上部分）")
    p = p.replace("legs=膝盖以下的裸露双腿皮肤（裙摆以下、靴子以上）",
                  "legs=膝盖以下的裸露双腿皮肤（裙摆以下、袜口以上）")
    p += ("袜类定义：sock=小腿皮肤与靴筒之间的一段独立深色短袜带（p01 为黑色短袜，"
          "正面/背面/侧面均可见），它不属于 legs 也不属于 boots，必须单独涂成 sock 色。")
    return p + P_VIEW.get(VIEW, "")


def task_cash():
    tot = 0.0
    if os.path.exists(LEDGER):
        for ln in open(LEDGER, encoding="utf-8-sig"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("batch_id") in ("orthoflat", "orthomask"):
                tot += float(r.get("cost", {}).get("amount", 0))
    return round(tot, 2)


def cash_guard_max():
    """contract (thresholds.yaml budget): cash ceiling for this task."""
    return float(PL.contract("budget.task_cash_max"))


def gen_mask(model, cost, free, rej):
    _cap = cash_guard_max()
    if not free and task_cash() + cost > _cap:
        raise SystemExit("CASH GUARD: task total %.2f + %.2f > %.2f — stop and report"
                         % (task_cash(), cost, _cap))
    body = json.dumps({
        "model": model,
        "input": {"messages": [{"role": "user",
                                "content": [{"image": mg.b64(FLAT)}, {"text": mask_prompt()}]}]},
        "parameters": {"negative_prompt": mg.NEG, "prompt_extend": False,
                       "size": SIZE, "watermark": False},
    }).encode("utf-8")
    req = urllib.request.Request(URL, data=body, method="POST", headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + mg.key()})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.time() - t0
    urls = [it["image"] for ch in data.get("output", {}).get("choices", [])
            for it in ch.get("message", {}).get("content", [])
            if isinstance(it, dict) and it.get("image")]
    if not urls:
        raise RuntimeError("no image: " + json.dumps(data, ensure_ascii=False)[:300])
    os.makedirs(os.path.join(MDIR, "candidates"), exist_ok=True)
    op = os.path.join(MDIR, "candidates", "mask-%s-orthof.png" % VIEW)
    urllib.request.urlretrieve(urls[0], op)
    # K-47 9.4: identity written in the same frame as the generated mask, so
    # apply_regions/maskread can assert it before decoding.
    identity.write_meta(op, view=VIEW, model=model, source_flat=os.path.basename(FLAT),
                        produced_by="qwen-image (bailian batch %s)" % BATCH,
                        ts=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    row = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S+08:00"), "seat": "3662dbb2",
           "child_sess": "e9dcd856", "card": "K-47", "due": "D46",  # D65: 8-char prefix only
           "provider": "qwen(dashscope)", "model": model, "pool": "bailian-payg-script",
           "payment_mode": "free quota" if free else "PAYG现金", "kind": "图像",
           "cost": {"amount": cost, "currency": "CNY"}, "basis": "estimate",
           "free_quota": free,
           "artifact_ref": os.path.relpath(op, WORKTREE).replace("\\", "/"),
           "batch_id": BATCH,
           "note": "S3 mask结构件(orthof系,免费优先序):view=%s,输入=%s,%.1fs,request_id=%s"
                   % (VIEW, os.path.basename(FLAT), dt, data.get("request_id"))}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("MASK", model, "cost", cost, op)
    return op


def apply_regions(mpath):
    """detail_maskapply v2 + rework-6 upgrades: maskread (spatial majority
    vote + effective legend calibration + render-color gate), zone-derived
    hands (model never marks hands in back/side views -> deterministic
    sleeve-tip warm-skin zone per A2), consistency gates retained."""
    import numpy as np
    from PIL import Image
    from scipy import ndimage
    import maskread
    seg, idx, eff, render_dE = maskread.read(mpath, mg.MK, view=VIEW)
    H, W = seg.shape

    outim = np.asarray(Image.open(FLAT).convert("RGB")).astype(int)
    fr = 16
    bg = np.median(np.concatenate([outim[:fr].reshape(-1, 3), outim[-fr:].reshape(-1, 3),
                                   outim[:, :fr].reshape(-1, 3), outim[:, -fr:].reshape(-1, 3)]), 0)
    fgR = (np.abs(outim - bg).max(2) > 24)
    rws = np.flatnonzero(fgR.any(1))
    y0, HH = int(rws[0]), int(rws[-1]) - int(rws[0])
    hy1 = y0 + int(0.24 * HH)
    red = (seg == idx["face"]) if "face" in idx else np.zeros((H, W), bool)
    hands = red.copy()
    hands[:hy1] = False
    if "hands" in idx:
        hands |= (seg == idx["hands"])
    # A2 zone-derived hands: warm skin at sleeve tips (rows .10-.45HH, outer cols)
    r_, g_, b_ = outim[..., 0], outim[..., 1], outim[..., 2]
    lumF = 0.299 * r_ + 0.587 * g_ + 0.114 * b_
    warmF = (r_ - b_ >= 10) & (lumF >= 145)
    cys, cxs = np.where(fgR)
    fx0, fx1 = int(cxs.min()), int(cxs.max())
    midx = (fx0 + fx1) / 2.0
    yy, xx = np.mgrid[0:H, 0:W]
    tipzone = (yy >= y0 + int(0.10 * HH)) & (yy <= y0 + int(0.45 * HH)) & \
              (np.abs(xx - midx) >= 0.24 * (fx1 - fx0)) & fgR & warmF
    hands = hands | ndimage.binary_opening(tipzone, np.ones((3, 3)))
    # trim hand class to input-skin neighborhood (kills cuff-coat contamination)
    hands = hands & (skinI_pre := ((outim[...,0]-outim[...,2] >= 12) & (outim[...,0] >= 150)))
    legs = ndimage.binary_opening(seg == idx["legs"], np.ones((3, 3))) if "legs" in idx else np.zeros(seg.shape, bool)
    legs = ndimage.binary_closing(legs, np.ones((5, 5)))
    skirt = ndimage.binary_opening(seg == idx["skirt"], np.ones((3, 3))) if "skirt" in idx else np.zeros(seg.shape, bool)
    boots = ndimage.binary_opening(seg == idx["boots"], np.ones((3, 3))) if "boots" in idx else np.zeros(seg.shape, bool)
    boots = ndimage.binary_closing(boots, np.ones((5, 5)))
    fgM = ndimage.binary_fill_holes(seg >= 0) & (seg != idx["bg"])
    fgM = ndimage.binary_closing(ndimage.binary_opening(fgM, np.ones((3, 3))), np.ones((7, 7)))
    iou = int((fgM & fgR).sum()) / max(1, int((fgM | fgR).sum()))
    # ---- consistency gate: mask class vs input color ----
    r, g, b = outim[..., 0], outim[..., 1], outim[..., 2]
    skinI = (r >= 140) & (r > g + 4) & (g >= b - 6) & (r - b >= 16) & (r - b <= 140)
    lumI = 0.299 * r + 0.587 * g + 0.114 * b
    darkI = lumI <= 120
    skinD = ndimage.binary_dilation(skinI, iterations=2)
    def frac(cls, ref):
        n = int(cls.sum())
        return round(float((cls & ref).sum()) / n, 3) if n else None
    face_px = (seg == idx["face"]) if "face" in idx else np.zeros(seg.shape, bool)
    socks = ndimage.binary_closing(
        ndimage.binary_opening(seg == idx["sock"], np.ones((3, 3))), np.ones((5, 5))) if "sock" in idx else np.zeros_like(legs)
    gate = {"face_vs_skin": frac(face_px, skinD), "legs_vs_skin": frac(legs, skinD),
            "hands_vs_skin": frac(hands, skinD), "boots_vs_dark": frac(boots, darkI),
            "sock_vs_dark": frac(socks, darkI)}
    if socks.sum():
        near_skin = ndimage.binary_dilation(skinI, iterations=8) & fgR
        near_boots = ndimage.binary_dilation(boots, iterations=8)
        gate["sock_adjacent"] = [round(float((socks & near_skin).sum()) / socks.sum(), 3),
                                 round(float((socks & near_boots).sum()) / socks.sum(), 3)]
    face_valid = gate["face_vs_skin"] is None or gate["face_vs_skin"] >= 0.5
    if not face_valid:
        # phantom face: invalidate class; hands only from explicit hands key ∩ skin
        hands = (seg == idx["hands"]) if "hands" in idx else np.zeros_like(legs)
        hands = hands & skinD
        red = np.zeros_like(legs)
    if not socks.any():
        # defect-2 fallback: model never emits sock class (4/4 px 0) and leaves
        # the ankle band UNCLAIMED (mask black). Deterministic column-wise rule
        # (old chain semantics boots=含袜子): in each column, pixels between the
        # lowest legs row and the topmost boots row that are fg, dark in the
        # input, and not coat -> socks, merged into the boots claim.
        bt = np.full(W, 10 ** 9)
        by, bx = np.where(boots)
        if by.size:
            np.minimum.at(bt, bx, by)
        lt = np.full(W, -1)
        ly, lx = np.where(legs)
        if ly.size:
            np.maximum.at(lt, lx, ly)
        rows = np.arange(H)[:, None]
        thick_ok = ((bt[None, :] - lt[None, :]) <= 45) & (bt[None, :] < 10 ** 9) & (lt[None, :] >= 0)
        band = (rows > lt[None, :]) & (rows < bt[None, :]) & thick_ok
        coatc = seg == idx["coat"] if "coat" in idx else np.zeros_like(legs)
        socks = band & fgR & darkI & ~coatc
        boots = ndimage.binary_closing(boots | socks, np.ones((5, 5)))
        gate["sock_derived"] = int(socks.sum())
    counts = {"legs": int(legs.sum()), "skirt": int(skirt.sum()),
              "boots": int(boots.sum()), "hands": int(hands.sum()),
              "sock": int(socks.sum()), "face": int(red.sum())}
    # contract (thresholds.yaml maskapply): iou_min=0.80; the three px counts
    # are ref_size=1024 baseline counts, area-scaled to this mask's resolution.
    _ma = PL.contract("maskapply")
    ok = (iou >= float(_ma["iou_min"])
          and counts["legs"] > PL.px(_ma["legs_min_px"], (H, W))
          and counts["skirt"] > PL.px(_ma["skirt_min_px"], (H, W))
          and counts["boots"] > PL.px(_ma["boots_min_px"], (H, W)))
    if ok:
        rpz = os.path.join(MDIR, "regions", "regions-orthof-%s.npz" % VIEW)
        np.savez_compressed(rpz,
                            legs=legs, skirt=skirt, boots=boots, hands=hands,
                            face=red, socks=socks)
        identity.write_meta(rpz, view=VIEW, produced_by="flatpipe_orthof.apply_regions",
                            ts=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    return {"iou_fg": round(iou, 3), "regions_px": counts, "ok": bool(ok),
            "gate": gate, "face_valid": bool(face_valid),
            "render_dE": render_dE,
            "head_box": [y0, hy1], "bg_corner_mode": [round(float(x)) for x in eff.get("bg", bg)]}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fg = None                      # formal gate verdict (set in the gen branch)
    identity.assert_view(FLAT, VIEW)  # K47 9.4 fail-loud: unconditional (task C)
    print("FLAT input:", FLAT)
    used = set()
    rp = os.path.join(MDIR, "regions", "regions-orthof-%s.npz" % VIEW)
    if "reapply" in sys.argv:
        import glob as _gg
        mpath = os.path.join(CANON, "mask-%s-orthof.png" % VIEW)
        model, cost = "reapply:" + os.path.basename(mpath), 0.0
        val = apply_regions(mpath)
        print("APPLY", model, json.dumps(val, ensure_ascii=False))
        if not val["ok"]:
            raise SystemExit("reapply validation REJECT")
    else:
        if "regen" in sys.argv and os.path.exists(rp):
            os.remove(rp)
        if os.path.exists(rp):
            print("regions already exist — skip regen")
            return
        for model, cost, free in MODELS:
            try:
                mpath = gen_mask(model, cost, free, rej=used)
            except Exception as e:
                print("GEN FAIL", model, e)
                used.add(model)
                continue
            val = apply_regions(mpath)
            print("APPLY", model, json.dumps(val, ensure_ascii=False))
            try:
                import maskgate_formal
                fg = maskgate_formal.check(VIEW)
            except SystemExit as e:
                if "IDENTITY REJECT" in str(e):
                    raise   # K-47 9.4: identity rejects are never swallowed
                fg = {"PASS": False}
            print("FORMAL", VIEW, json.dumps(fg, ensure_ascii=False))
            if val["ok"] and fg.get("PASS"):
                break
            rej = mpath.replace("-orthof.png", "-orthof-rej.png")
            os.replace(mpath, rej)
            # keep the sidecar attached to the file it describes (view+hash
            # must travel with the bytes, never stay behind as stale metadata)
            if os.path.exists(identity.meta_path(mpath)):
                os.replace(identity.meta_path(mpath), identity.meta_path(rej))
            used.add(model)
        else:
            raise SystemExit("all mask models rejected")
    os.environ["FP_REGIONS"] = "regions-orthof-%s.npz" % VIEW
    os.environ["FP_SFX"] = "-orthof"
    import flatpipe
    qc = flatpipe.run_view(VIEW, os.path.basename(FLAT))
    keep = {k: qc[k] for k in ("region_mode", "coverage_pct", "orientation_ok",
                               "unmatched_clusters_px", "line_px", "face_px", "drift", "bleed")}
    fam = {n: v.get("hex_rate", 0) for n, v in qc["families"].items() if v.get("px", 0) > 0}
    print("QC", json.dumps({"keep": keep, "hex_rates": fam}, ensure_ascii=False, indent=1))
    vp = os.path.join(HERE, "orthomask-verify-%s.json" % VIEW)
    RV.stage(vp)                     # versioning: archive instead of overwrite
    json.dump({"mask_model": model, "mask_cost": cost, "validation": val,
               "qc_keep": keep, "hex_rates": fam,
               "input": os.path.basename(FLAT)},
              open(vp, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    RV.sidecar(vp, input={"path": os.path.basename(FLAT),
                          "content_sha256": RV.sha256_file(FLAT)},
               gate={"mask_ok": bool(val.get("ok")),
                     "formal_gate": bool(fg.get("PASS")) if isinstance(fg, dict) else None,
                     "coverage_pct": keep.get("coverage_pct")})
    make_compare()


def make_compare():
    import numpy as np
    from PIL import Image, ImageDraw
    outp = os.path.join(REFS, "flatpipe-%s-orthof.png" % VIEW)
    mp = os.path.join(CANON, "mask-%s-orthof.png" % VIEW)
    tiles = [Image.open(outp), Image.open(mp), Image.open(FLAT)]
    labs = ["OUTPUT flatpipe-orthof", "MASK (struct input)", "INPUT orthof-flat-p3"]
    s = 512
    tiles = [t.resize((s, s), Image.LANCZOS) for t in tiles]
    canvas = Image.new("RGB", (s * 3 + 24, s + 28), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    for i, (t, lb) in enumerate(zip(tiles, labs)):
        canvas.paste(t, (i * (s + 12) + 6, 24))
        dr.text((i * (s + 12) + 8, 6), lb, fill=(0, 0, 0))
    cp = os.path.join(REFS, "orthof-maskverify-%s-compare.png" % VIEW)
    RV.stage(cp)                     # versioning: archive instead of overwrite
    canvas.save(cp)
    RV.sidecar(cp, input={"path": os.path.basename(FLAT)},
               gate={"note": "visual compare only"})
    print("COMPARE", cp)


if __name__ == "__main__":
    main()
