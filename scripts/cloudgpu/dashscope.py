"""DashScope / 百炼 billing adapter — no native billing API; rides on Aliyun BSS.

Docs:
  百炼账单查询与成本管理:
    https://www.alibabacloud.com/help/zh/model-studio/bill-query-and-cost-management
  BSS QueryBill / DescribeInstanceBill: see aliyun.py doc links.

Facts (design doc §3.5):
  * Bills appear under product name "大模型服务平台百炼"; commodity names distinguish
    百炼大模型推理 / 百炼大模型训练 / 百炼模型单元（按量） / 百炼容量预留.
  * Billing instance IDs are ';'-separated: ApiKeyID;workspace(llm-xxx);model;spec;channel;…
  * Exact ProductCode not publicly documented (疑似 'dashscope') — we pull QueryBill
    WITHOUT ProductCode, match ProductName containing '百炼', and read the code back.
  * Console 账单明细 only covers data after 2026-04-01; older history = manual CSV export.
  * Per-call token usage: record inference response `usage` into the local ledger (estimate).

Env: ALIBABA_CLOUD_ACCESS_KEY_ID / ALIBABA_CLOUD_ACCESS_KEY_SECRET (BSS read-only RAM).
"""

from aliyun import AliyunAdapter
from common import build_report, report_item

DOC = "https://www.alibabacloud.com/help/zh/model-studio/bill-query-and-cost-management"
BAILIAN_NAME_MARK = "百炼"


class DashScopeAdapter(AliyunAdapter):
    name = "dashscope"
    doc_url = DOC

    def balance(self):
        """Account-level balance (BSS) — 百炼专属余额/资源包余量无公开 API，仅控制台。"""
        out = super().balance()
        out["provider"] = self.name
        out["note"] = "账户级余额；百炼资源包余量需控制台查看"
        return out

    def billing_report(self, period, **kw):
        """QueryBill without ProductCode, filter rows whose ProductName contains 百炼.
        Reads back ProductCode/PipCode so the real code can be pinned later (§10)."""
        raw = self.query_bill(period, kw.get("product_code"))
        items, codes = [], set()
        for row in raw.get("Data", {}).get("Items", {}).get("Item", []):
            if kw.get("product_code") or BAILIAN_NAME_MARK in (row.get("ProductName", "") or ""):
                codes.add(row.get("ProductCode") or row.get("PipCode") or "?")
                items.append(report_item(row.get("ProductDetail", "百炼"),
                                         1, "task", row.get("PretaxAmount", 0),
                                         ref=row.get("RecordID", "")))
        rep = build_report(self.name, kw.get("account", "dashscope-main"), period, items,
                           raw, basis="actual", source_endpoint="BSS QueryBill (ProductName~百炼)")
        rep["observed_product_codes"] = sorted(codes)
        return rep

    def split_instance_id(self, instance_id):
        """Parse 出账粒度实例ID → {api_key_id?, workspace, model, spec, channel}."""
        parts = (instance_id or "").split(";")
        return {"raw_parts": parts,
                "workspace": next((p for p in parts if p.startswith("llm-")), None),
                "model": parts[2] if len(parts) > 2 else None}