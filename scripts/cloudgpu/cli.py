"""Unified CLI for cloud GPU read-only calls + ledger audit.

  python scripts/cloudgpu/cli.py <provider> <action> [options]
  python scripts/cloudgpu/cli.py audit --ledger <path> [...]
  python scripts/cloudgpu/cli.py report --ledger <path> --seat s15 --card K-55 --due D55 --period 2026-12

Providers: autodl | matpool | aliyun | tripo | dashscope
Actions:   balance | status [--id ID] | list | price | billing --cycle YYYY-MM
Credentials via env only (see each adapter docstring); values are never printed.
Write operations are intentionally unimplemented (ApprovalRequired).
Design doc: docs/architecture/cloud-gpu-automation.md
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (MissingCredentials, UnsupportedByProvider, ApprovalRequired,
                    build_usage_report)


def make_adapter(provider, region):
    if provider == "autodl":
        from autodl import AutoDLAdapter
        return AutoDLAdapter()
    if provider == "matpool":
        from matpool import MatpoolAdapter
        return MatpoolAdapter()
    if provider == "aliyun":
        from aliyun import AliyunAdapter
        return AliyunAdapter(region=region)
    if provider == "tripo":
        from tripo import TripoAdapter
        return TripoAdapter()
    if provider == "dashscope":
        from dashscope import DashScopeAdapter
        return DashScopeAdapter(region=region)
    if provider == "compshare":
        from compshare import CompShareAdapter
        return CompShareAdapter()
    raise ValueError(provider)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "audit":
        import audit_check
        return audit_check.main(argv[1:])

    ap = argparse.ArgumentParser(description="云 GPU 只读 CLI（写操作需审批，未实现）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    rp = sub.add_parser("report", help="回合尾汇总 envelope（一封同报司需+司库，禁双发）")
    rp.add_argument("--ledger", required=True)
    rp.add_argument("--seat", required=True)
    rp.add_argument("--card", required=True)
    rp.add_argument("--due", required=True)
    rp.add_argument("--period", required=True)

    for provider in ("autodl", "matpool", "aliyun", "tripo", "dashscope", "compshare"):
        p = sub.add_parser(provider, help=f"{provider} 只读调用")
        p.add_argument("action", choices=["balance", "status", "list", "price", "billing"])
        p.add_argument("--id", help="实例/任务 ID（status/price）")
        p.add_argument("--cycle", help="账期 YYYY-MM（billing）")
        p.add_argument("--product", help="ProductCode 过滤（billing，可选）")
        p.add_argument("--instance-type", help="ECS 规格（aliyun price）")
        p.add_argument("--gpu-name", help="GPU 型号名（autodl price 新规格询价，如 'RTX 4090'）")
        p.add_argument("--region-sign", help="地区标识（autodl price，如 neimengDC3）")
        p.add_argument("--region", default="cn-hangzhou")

    args = ap.parse_args(argv)
    try:
        if args.cmd == "report":
            out = build_usage_report(args.ledger, args.seat, args.card, args.due, args.period)
        else:
            ad = make_adapter(args.cmd, args.region)
            if args.action == "balance":
                out = ad.balance()
            elif args.action == "status":
                out = ad.status(args.id)
            elif args.action == "list":
                if hasattr(ad, "list_instances"):
                    out = ad.list_instances()
                elif hasattr(ad, "list_jobs"):
                    out = ad.list_jobs()
                elif hasattr(ad, "list_images"):
                    out = ad.list_images()
                else:
                    out = ad.status()
            elif args.action == "price":
                spec = {}
                if args.id:
                    spec["instance_uuid"] = args.id
                if args.instance_type:
                    spec["instance_type"] = args.instance_type
                if args.gpu_name:
                    spec["gpu_name"] = args.gpu_name
                if args.region_sign:
                    spec["region_sign"] = args.region_sign
                out = ad.price_estimate(spec)
            elif args.action == "billing":
                if not args.cycle:
                    ap.error("billing 需要 --cycle YYYY-MM")
                out = ad.billing_report(args.cycle, product_code=args.product)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    except (MissingCredentials, UnsupportedByProvider, ApprovalRequired) as e:
        print(str(e), file=sys.stderr)
        return 2
    except (RuntimeError, ValueError) as e:
        print(f"调用失败: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())