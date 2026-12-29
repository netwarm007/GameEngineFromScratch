"""snipe.py — AutoDL 动态库存抢单（D55 交付：库存间歇放号，create 需抢）。

用户定案（2026-12-28）：Pro create 被拒「无当前资源访问权限」实为**库存竞争耗尽**
的误导性错误码（非权限、非白名单）；热门卡（4090）供需竞争需轮询抢号。
策略：每 interval 拉 gpu_stock，目标卡 idle>0 立即 create；一次失败下轮再抢；
保底卡有货先开（别为热门卡死等耗尽窗口）。预算到点未抢到则退出（非零码）。

Usage:
  set AUTODL_TOKEN=...
  python scripts/cloudgpu/snipe.py --gpu "RTX 4090" --fallback-gpu "V100-32GB" \
      --budget-minutes 20 --interval 45 --out instance.json --log snipe-log.jsonl

Success: writes instance.json (含 ssh 密码——仅本机 gitignore 区，勿入仓/日志),
exit 0. Budget exhausted: exit 1. Over-price instance: auto power_off+release.
Read-only stock/balance calls + approved launch writes only; no other writes.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from autodl import AutoDLAdapter

REGIONS = ["westDC3", "westDC2", "beijingDC1", "beijingDC2", "beijingDC3", "beijingDC4",
           "neimengDC1", "neimengDC2", "neimengDC3", "foshanDC1", "chongqingDC1", "yangzhouDC1",
           "shanghaiDC1"]

# Pro create 仅支持两区（GPUScout regions.rs PRO_REGIONS，源自控制台 region/list）：
PRO_REGIONS = ["westDC3", "beijingDC2"]

# gpu_stock 返回名 → Pro create gpu_spec_uuid（**仅 Pro 附录 7 规格**；A800/6000D/V100/
# 普通 4090-24G 不在 Pro 产品线，属普通实例网页卡，API 不可造——D55 实测定案）。
# elastic gpu_stock 库存与 Pro 池独立：idle>0 仅作放号参考，create 被拒=Pro 池无号（竞争）。
SPEC_CANDIDATES = {
    "RTX 4090D": ["4090D"],
    "RTX 5090": ["5090-p"],
    "RTX 5090 D": ["5090-p"],
    "RTX PRO 6000": ["pro6000-p"],
    "H800": ["h800"],
    "RTX 4090-48GB": ["v-48g"],
    "vGPU-48GB": ["v-48g"],
    "RTX 4080 SUPER": ["v-32g-p"],
    "RTX 3090-48GB": ["v-48g-350w"],
}


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_line(path, row):
    row = {"ts": utc(), **row}
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps(row, ensure_ascii=False), flush=True)


def stock_hits(a, regions, cuda_from, cuda_to):
    """{region: {gpu_name: idle}} for idle>0 only."""
    hits = {}
    for r in regions:
        try:
            raw = a._post("/api/v1/dev/machine/region/gpu_stock",
                          {"region_sign": r, "cuda_v_from": cuda_from, "cuda_v_to": cuda_to})
            if raw.get("code") != "Success":
                continue
            g = {}
            for item in raw.get("data") or []:
                for name, st in item.items():
                    if st.get("idle_gpu_num", 0) > 0:
                        g[name] = st["idle_gpu_num"]
            if g:
                hits[r] = g
        except Exception:
            continue
    return hits


def try_create(a, args, region, gpu_name):
    """One snipe attempt burst: spec candidates in order. Returns instance uuid or None."""
    for spec in SPEC_CANDIDATES.get(gpu_name, []):
        body = {"req_gpu_amount": 1, "expand_system_disk_by_gb": args.expand_gb,
                "gpu_spec_uuid": spec, "image_uuid": args.image,
                "cuda_v_from": args.cuda_from, "instance_name": args.name}
        if region:
            body["data_center_list"] = [region]
        try:
            raw = a._post("/api/v1/dev/instance/pro/create", body)
            code, msg = raw.get("code"), raw.get("msg")
        except Exception as e:
            code, msg = "EXC", str(e)[:200]
        log_line(args.log, {"event": "snipe", "region": region or "auto",
                            "gpu": gpu_name, "spec": spec, "code": code, "msg": msg})
        if code == "Success":
            return raw["data"], spec
        time.sleep(0.2)
    return None, None


def finalize(a, args, iid, region, spec, gpu_name):
    """Wait running, snapshot, price guard. Returns info dict or None (released/failed)."""
    status = None
    for _ in range(60):
        time.sleep(10)
        try:
            st = a._get("/api/v1/dev/instance/pro/status", {"instance_uuid": iid})
            a._check(st)
            status = st["data"]
        except Exception as e:
            log_line(args.log, {"event": "status_err", "instance": iid, "error": str(e)[:200]})
            continue
        log_line(args.log, {"event": "status", "instance": iid, "status": status})
        if status == "running":
            break
        if status in ("failed", "released", "error"):
            return None
    if status != "running":
        return None
    snap = a.snapshot(iid)
    d = snap["data"]
    hourly = (d.get("payg_price") or 0) / 1000.0
    if hourly > args.max_hourly_cny:
        log_line(args.log, {"event": "over_price_release", "instance": iid, "hourly_cny": hourly})
        try:
            a._post("/api/v1/dev/instance/pro/power_off", {"instance_uuid": iid})
            time.sleep(5)
            a._post("/api/v1/dev/instance/pro/release", {"instance_uuid": iid})
        except Exception as e:
            log_line(args.log, {"event": "release_err", "error": str(e)[:200]})
        return None
    return {"instance_uuid": iid, "region": region, "spec": spec, "gpu_name": gpu_name,
            "payg_price": d.get("payg_price"), "origin_pay_price": d.get("origin_pay_price"),
            "hourly_cny": hourly, "gpu_alias": d.get("snapshot_gpu_alias_name"),
            "region_sign": d.get("region_sign"), "proxy_host": d.get("proxy_host"),
            "ssh_port": d.get("ssh_port"), "root_password": d.get("root_password"),
            "ssh_command": d.get("ssh_command"),
            "started_at": datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")}


def main(argv=None):
    ap = argparse.ArgumentParser(description="AutoDL 动态库存抢单（库存竞争耗尽=错误码伪装）")
    ap.add_argument("--gpu", default="RTX 4090D", help="主目标（Pro 附录规格名）")
    ap.add_argument("--fallback-gpu", default="RTX 5090", help="保底卡（Pro 附录规格名）")
    ap.add_argument("--regions", default=",".join(REGIONS))
    ap.add_argument("--interval", type=int, default=45, help="轮询间隔秒")
    ap.add_argument("--budget-minutes", type=float, default=20.0)
    ap.add_argument("--image", default="base-image-l2t43iu6uk")
    ap.add_argument("--expand-gb", type=int, default=100)
    ap.add_argument("--cuda-from", type=int, default=118)
    ap.add_argument("--cuda-to", type=int, default=128)
    ap.add_argument("--max-hourly-cny", type=float, default=3.5, help="超价自动关机释放")
    ap.add_argument("--name", default="d55-trip-stablegen")
    ap.add_argument("--out", default="instance.json")
    ap.add_argument("--log", default="snipe-log.jsonl")
    args = ap.parse_args(argv)

    a = AutoDLAdapter()
    regions = [r for r in args.regions.split(",") if r]
    deadline = time.time() + args.budget_minutes * 60
    rnd = 0
    log_line(args.log, {"event": "snipe_start", "gpu": args.gpu, "fallback": args.fallback_gpu,
                        "budget_minutes": args.budget_minutes, "interval": args.interval,
                        "pro_regions": PRO_REGIONS})
    while time.time() < deadline:
        rnd += 1
        hits = stock_hits(a, regions, args.cuda_from, args.cuda_to)
        # elastic 库存仅放号参考；Pro create 只打 PRO_REGIONS（Pro 池独立，无库存 API）
        log_line(args.log, {"event": "round", "round": rnd,
                            "elastic_stock_hint": {r: g for r, g in hits.items()
                                                   if args.gpu in g or args.fallback_gpu in g}})
        for r in PRO_REGIONS:
            iid, spec = try_create(a, args, r, args.gpu)
            if iid:
                info = finalize(a, args, iid, r, spec, args.gpu)
                if info:
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(info, f, ensure_ascii=False, indent=1)
                    log_line(args.log, {"event": "snipe_success", **{k: info[k] for k in
                             ("instance_uuid", "region", "spec", "gpu_name", "hourly_cny", "region_sign")}})
                    return 0
        for r in PRO_REGIONS:
            iid, spec = try_create(a, args, r, args.fallback_gpu)
            if iid:
                info = finalize(a, args, iid, r, spec, args.fallback_gpu)
                if info:
                    with open(args.out, "w", encoding="utf-8") as f:
                        json.dump(info, f, ensure_ascii=False, indent=1)
                    log_line(args.log, {"event": "snipe_success_fallback", **{k: info[k] for k in
                             ("instance_uuid", "region", "spec", "gpu_name", "hourly_cny", "region_sign")}})
                    return 0
        time.sleep(args.interval)
    log_line(args.log, {"event": "budget_exhausted", "rounds": rnd})
    return 1


if __name__ == "__main__":
    sys.exit(main())