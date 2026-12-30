# -*- coding: utf-8 -*-
"""K-47 step-7 formal flat start (work order 2026-12-30 11:18, user-confirmed).

Inputs: build-nprcheck/flatbake/ortho-src-{view}.png (RGBA, Tripo factory
model + factory texture, CORRECTED ortho camera front=+X/back=-X/left=+Y/
right=-Y, label-verified) composited onto #B5B2B3 gray ->
out/char/p01/refs/orthof-{view}-comp.png (done separately, deterministic).

Flat conversion uses the ratified recipe (playbook §0bis / v1ab: change-color-
not-shape clause, hex table with ratified skin #F2E3D4, swatch-corner fixed
sentence), dual-ref i2i (view + swatch chart), 1024*1024.

Model policy: qwen-image-3.0 first on front (portability check); if pre-check
fails -> fall back to qwen-image-2.0-pro and report. Budget cap Y2.5 total
(batch orthoflat, weighted ledger accounting).

Usage: python gen_orthoflat.py --view front|back|left|right [--model m] [--label r2]
"""
import argparse
import base64
sys_path=None
try:
    import identity
except ImportError as _e:
    # K-47 9.4 fail-loud: identity=None silently disabled write_meta + assert_view
    raise SystemExit("IDENTITY REJECT: identity module unavailable (%s) — "
                     "refusing to run an unguarded generator" % _e)
import json
import os
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # D65: derive from __file__, no hardcoded local path
REFS = os.path.join(WORKTREE, "out", "char", "p01", "refs")
LEDGER = os.path.join(WORKTREE, "ledger", "usage-3662dbb2.jsonl")
SWATCH = os.path.join(WORKTREE, "Asset", "Characters", "p01", "concept", "p01-colorkey-swatches.png")
ENV = os.path.join(os.path.expanduser("~"), ".copilot", ".env")  # D65: no hardcoded local path
URL = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
SEAT = "3662dbb2"
CHILD_SESS = "e9dcd856"  # D65: 8-char prefix only
BATCH = "orthoflat"
SIZE = "1024*1024"
CAP = 2.5
PRICE = {"qwen-image-3.0": 0.18, "qwen-image-2.0-pro": 0.50,
         "qwen-image-3.0-pro": 0.0, "qwen-image-2.1-pro": 0.0,
         "qwen-image-2.1-turbo": 0.0}
FREE = {"qwen-image-3.0-pro", "qwen-image-2.1-pro", "qwen-image-2.1-turbo"}
P = (
    "第一张图是人物视图，第二张图是该角色的官方色指定色卡。任务：只改变上色方式——"
    "把第一张图重新渲染为纯平涂工程配色版：每个部件用且仅用下列指定色之一平涂"
    "（无光照、无阴影、无高光、无渐变、无反射、无环境光遮蔽）："
    "hair #E3E4EA / eye #6582A4 / coat #1F2331 / gold trim&buttons #C4AB82 / "
    "shirt #FCFDFC / ribbon #40506C / skirt #BAB7B7 / boots #101216 / "
    "skin #F2E3D4 / background #B5B2B3。"
    "硬性保持与第一张图完全同构图：人物外形轮廓、姿态、比例、视角、线条、元素位置、"
    "画布边距全部与第一张图逐像素对齐（位移0-2px级），形状不得有任何改变——改色不改形。"
    "背景铺满纯色 #B5B2B3。正方形输出。"
    "输出画面中不需要画出色卡——第二张色卡仅用于取色，输出只包含第一个人物图的内容与"
    "纯色背景，画面中不得出现色卡、色块、文字或标签。"
)
NEG = (
    "光影，渐变，高光，反射，环境光遮蔽，明暗交界，阴影，发光材质，皮革光泽，"
    "形状改变，姿态改变，构图改变，裁切，移位，缩放，视角改变，多个人物，"
    "背景渐变，背景杂物，细节丢失，线条消失，低分辨率"
)


def load_key():
    var = os.environ.get("FLAT_KEYVAR", "DASHSCOPE_PAYG_API_KEY")
    with open(ENV, encoding="utf-8") as f:
        vals = {}
        for line in f:
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                vals[k.strip()] = v.strip().strip('"').strip("'")
    return vals[var]


def b64(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def spent():
    s = 0.0
    if os.path.exists(LEDGER):
        for ln in open(LEDGER, encoding="utf-8"):
            try:
                r = json.loads(ln)
            except ValueError:
                continue
            if r.get("batch_id") == BATCH:
                s += float(r.get("cost", {}).get("amount", 0))
    return round(s, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--view", required=True, choices=["front", "back", "left", "right"])
    ap.add_argument("--model", default="qwen-image-3.0")
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    cost = PRICE[args.model]
    if spent() + cost > CAP:
        raise SystemExit("budget cap: spent %.2f + %.2f > %.2f" % (spent(), cost, CAP))
    src = os.path.join(REFS, "orthof-%s-comp.png" % args.view)
    if not os.path.exists(src):
        raise SystemExit("missing comp: " + src)
    identity.assert_view(src, args.view)   # K-47 9.4: reject before the bytes are read
    body = json.dumps({
        "model": args.model,
        "input": {"messages": [{"role": "user",
                                "content": [{"image": b64(src)}, {"image": b64(SWATCH)},
                                            {"text": P}]}]},
        "parameters": {"negative_prompt": NEG, "prompt_extend": False,
                       "size": SIZE, "n": 1, "watermark": True},
    }).encode("utf-8")
    req = urllib.request.Request(URL, data=body, method="POST", headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + load_key()})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print("HTTP", e.code, e.read().decode("utf-8", "replace")[:1200])
        raise SystemExit(1)
    dt = time.time() - t0
    urls = [it["image"] for ch in data.get("output", {}).get("choices", [])
            for it in ch.get("message", {}).get("content", [])
            if isinstance(it, dict) and it.get("image")]
    if not urls:
        print("NO IMAGE:", json.dumps(data, ensure_ascii=False)[:1500])
        raise SystemExit(1)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    lab = ("-" + args.label) if args.label else ""
    ip = os.path.join(REFS, "orthof-%s-flat%s-%s.png" % (args.view, lab, stamp))
    urllib.request.urlretrieve(urls[0], ip)
    ts = time.strftime("%Y-%m-%dT%H:%M:%S+08:00")
    row = {"ts": ts, "seat": SEAT, "child_sess": CHILD_SESS, "card": "K-47", "due": "D46",
           "provider": "qwen(dashscope)", "model": args.model,
           "pool": "bailian-payg-script",
           "payment_mode": "free quota" if args.model in FREE else "PAYG现金", "kind": "图像",
           "cost": {"amount": cost, "currency": "CNY"}, "basis": "estimate",
           "free_quota": args.model in FREE,
           "artifact_ref": os.path.relpath(ip, WORKTREE).replace("\\", "/"),
           "batch_id": BATCH,
           "note": "第7步正式平涂起点(相机已修正,标签门已过):输入=ortho-src_%s灰底合成,双参考(v1ab定型配方,skin#F2E3D4),%.1fs,request_id=%s"
                   % (args.view, dt, data.get("request_id"))}
    with open(LEDGER, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    rec = {"ref_internal_only": True,
           "card": "K-47 step7 flat start (camera fixed): %s view via %s" % (args.view, args.model),
           "model": args.model, "channel": "bailian-standard-API-sync",
           "mode": "i2i-multi-ref", "view": args.view,
           "source": os.path.relpath(src, WORKTREE).replace("\\", "/"),
           "raw_source": "build-nprcheck/flatbake/ortho-src-%s.png (RGBA, factory glb, corrected ortho cam)" % args.view,
           "color_ref": os.path.relpath(SWATCH, WORKTREE).replace("\\", "/"),
           "recipe": "v1ab ratified (hex table; skin ratified #F2E3D4)",
           "size": SIZE, "prompt": P, "negative_prompt": NEG, "watermark": True,
           "request_id": data.get("request_id"), "usage": data.get("usage"),
           "elapsed_s": round(dt, 1), "images": [os.path.basename(ip)],
           "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    rp = os.path.join(REFS, "orthof-%s-flat%s-record-%s.json" % (args.view, lab, stamp))
    json.dump(rec, open(rp, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    identity.write_meta(ip, view=args.view, model=args.model,
                        source_comp=os.path.basename(src), produced_by="bailian-script")
    print("SAVED", ip)
    print("REC", rp)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
