"""UBill（优云智算/UCloud）费用只读轮询 — webhook 替代（司需 seq906：不部署公网端点）。

Stdlib only. 轮询 UBill GetBalance + ListUBillDetail（账期明细）+ ListUBillOverview（构成），
与上次状态做增量 diff，输出新增计费行与余额消耗，比对软预警/硬顶阈值。
仅读操作（Get*/List*/Describe*）；任何写操作（Create/Start/Stop/Terminate）不在此脚本，
compshare adapter 的写方法保持 ApprovalRequired。K-56 段B开机期间由值守按 --interval 挂轮询。

用法:
  python ubill_poll.py --once --cycle 2026-12 --state <path> [--log <path>]
  python ubill_poll.py --interval 300 ...          # 常驻循环（每轮一行 JSON）
  python ubill_poll.py --selftest                  # 无网络自测（签名向量+diff 逻辑）

凭据: 仅环境变量 COMPSHARE_PUBLIC_KEY / COMPSHARE_PRIVATE_KEY（加载示例见
  build-nprcheck/s16/cs_readonly.py 模式；键值严禁打印/入日志/入仓）。
预算: --soft（默认 35，预警继续观测）/ --hard（默认 45，停止提示：先停付费动作再上报）。
  基线=首帧 --reset-baseline 或 state 内保存的 available；消耗=基线-当前 available。
退出码: 0=正常 3=软预警 4=硬顶 2=缺凭据 1=调用失败。
台账: 本脚本不写台账；账单确认后由值守按 kind=账单 basis=actual 补行（K-56 项9）。
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import MissingCredentials  # noqa: E402


def utc_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def bill_row_key(row):
    """明细行身份键（多重集去重用）。UBill 字段大小写按实测宽容取。"""
    return json.dumps([
        row.get("ResourceId") or row.get("ResourceName") or "",
        row.get("ResourceType", ""),
        row.get("Region", "") or row.get("Zone", ""),
        row.get("Time") or row.get("BillingTime") or "",
        str(row.get("RealValue", row.get("Value", ""))),
        str(row.get("CashValue", "")),
        row.get("BillType", "") or row.get("ChargeType", ""),
    ], ensure_ascii=False)


def diff_rows(prev_multiset, rows):
    """返回 (新增行, 更新后的多重集)。prev_multiset: {key: count}。"""
    seen = dict(prev_multiset or {})
    new = []
    for r in rows:
        k = bill_row_key(r)
        n = seen.get(k, 0)
        seen[k] = n + 1
        if n == 0:
            new.append(r)
    return new, seen


def sum_real(rows):
    t = 0.0
    for r in rows:
        try:
            t += float(r.get("RealValue", r.get("Value", 0)) or 0)
        except (TypeError, ValueError):
            pass
    return round(t, 4)


def fetch_detail(adapter, cycle, page_limit=100, max_pages=20):
    """ListUBillDetail 翻页拉全（max_pages 防失控）；返回 rows 列表。"""
    rows, offset = [], 0
    for _ in range(max_pages):
        raw = adapter._call("ListUBillDetail",
                            {"BillingCycle": cycle, "Limit": page_limit, "Offset": offset})
        part = raw.get("Items") or raw.get("BillList") or []
        rows.extend(part)
        if len(part) < page_limit:
            break
        offset += page_limit
    return rows


def poll_once(adapter, state, cycle, soft, hard, reset):
    bal = adapter.balance()  # {available,total,frozen,currency,raw}
    detail = fetch_detail(adapter, cycle)
    overview = None
    try:
        overview = adapter.bill_overview(cycle)
    except Exception as e:  # overview 失败不阻断主流程
        overview = {"error": str(e)[:200]}

    new_rows, seen = diff_rows(state.get("seen_rows"), detail)
    baseline = state.get("baseline_available")
    if reset or baseline is None:
        baseline = bal["available"]
    consumed = round(baseline - bal["available"], 4)

    out = {
        "ts": utc_iso(), "cycle": cycle,
        "balance": {k: bal[k] for k in ("available", "total", "frozen", "currency")},
        "balance_raw_keys": sorted((bal.get("raw", {}).get("AccountInfo") or {}).keys()),
        "detail_rows_total": len(detail), "detail_rows_new": len(new_rows),
        "new_rows_sum_cny": sum_real(new_rows),
        "new_rows": new_rows[:20],  # 证据限量，防刷屏
        "consumed_from_baseline_cny": consumed,
        "thresholds": {"soft": soft, "hard": hard},
        "detail_pagenote": "ListUBillDetail 当月有约1天延迟；关机瞬间费用可能未出账",
    }
    out["level"] = "hard" if consumed >= hard else ("soft" if consumed >= soft else "ok")
    if isinstance(overview, dict) and "error" not in overview:
        out["overview"] = {k: overview.get(k) for k in
                           ("TotalPaidAmount", "TotalPaidAmountReal", "TotalUnpaidAmount",
                            "TotalCount") if k in overview}
    new_state = {
        "cycle": cycle, "baseline_available": baseline,
        "seen_rows": seen, "last_poll": out["ts"],
        "last_balance": out["balance"],
    }
    return out, new_state


def load_state(path):
    if path and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_state(path, state):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False, indent=1)


def append_log(path, obj):
    if not path:
        return
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def selftest():
    from compshare import sign_params  # 官方向量
    params = {"Action": "DescribeUHostInstance", "Region": "cn-bj2", "Limit": 10,
              "PublicKey": "ucloudsomeone@example.com1296235120854146120"}
    assert sign_params(params, "46f09bb9fab4f12dfc160dae12273d5332b5debe") == \
        "cba5cf5ec4d4233d206b1b54951e3787350a642f"
    r1 = {"ResourceId": "uhost-x", "ResourceType": "UHost", "Time": "2026-12-28", "RealValue": "0.04"}
    r2 = dict(r1)
    r3 = dict(r1, RealValue="0.08")  # 同身份不同金额 → 视为新行
    new, seen = diff_rows({}, [r1, r2, r3])
    assert len(new) == 2
    assert abs(sum(float(x["RealValue"]) for x in new) - 0.12) < 1e-9
    new2, _ = diff_rows(seen, [r1, r3])
    assert new2 == [], new2  # 复读无新增
    assert sum_real([]) == 0.0
    print("SELFTEST PASS: signature vector + diff multiset + sum")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="UBill 费用只读轮询（无写操作；写走 adapter ApprovalRequired）")
    ap.add_argument("--cycle", default=datetime.now().strftime("%Y-%m"),
                    help="账期 YYYY-MM，默认当月")
    ap.add_argument("--state", default=None, help="状态 JSON 路径（建议放 gitignore 区）")
    ap.add_argument("--log", default=None, help="轮询证据 JSONL 追加路径（可选）")
    ap.add_argument("--soft", type=float, default=35.0)
    ap.add_argument("--hard", type=float, default=45.0)
    ap.add_argument("--reset-baseline", action="store_true", help="重设余额基线并清零已见明细")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=300, help="循环模式秒数")
    ap.add_argument("--max-cycles", type=int, default=0, help="循环模式最多轮数（0=无限）")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()

    from compshare import CompShareAdapter
    try:
        CompShareAdapter()._keys()
    except MissingCredentials:
        print("缺少 COMPSHARE_PUBLIC_KEY/COMPSHARE_PRIVATE_KEY（只报变量名）", file=sys.stderr)
        return 2

    ad = CompShareAdapter()
    level_code = {"ok": 0, "soft": 3, "hard": 4}
    cycles_done = 0
    while True:
        state = load_state(args.state)
        reset = args.reset_baseline or state.get("cycle") != args.cycle
        out, new_state = poll_once(ad, state, args.cycle, args.soft, args.hard, reset)
        save_state(args.state, new_state)
        append_log(args.log, out)
        print(json.dumps(out, ensure_ascii=False), flush=True)
        level = out["level"]
        if level != "ok":
            print(f"[{level.upper()}] 基线已消耗 ¥{out['consumed_from_baseline_cny']} "
                  f"越过阈值 soft¥{args.soft}/hard¥{args.hard} — "
                  + ("立即停止一切付费动作并上报派席" if level == "hard" else "加密轮询、准备停手"),
                  file=sys.stderr)
        cycles_done += 1
        if args.once or (args.max_cycles and cycles_done >= args.max_cycles):
            return level_code[level]
        if level == "hard":
            return 4
        time.sleep(max(30, args.interval))


if __name__ == "__main__":
    sys.exit(main())
