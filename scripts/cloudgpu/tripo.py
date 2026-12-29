"""Tripo3D native API adapter — read-only calls implemented.

Docs:
  Billing (balance/usage, 1 credit = ¥0.07): https://developers.tripo3d.com/zh/docs/billing
  Webhooks (task.completed / task.failed / balance.low, HMAC-SHA256):
    https://developers.tripo3d.com/zh/docs/webhooks
  Task query: https://developers.tripo3d.com/zh/docs/task-query.md

Auth: Authorization: Bearer <api_key>   Env: TRIPO_API_KEY
Webhook receiver is NOT deployed in this skeleton (needs public HTTPS endpoint);
poll balance()/usage() instead. balance.low payload balance/threshold are CREDITS.
"""

from common import (ProviderAdapter, ApprovalRequired, UnsupportedByProvider,
                    http_json, require_env, build_report, report_item,
                    credits_to_cny, TRIPO_CREDIT_CNY)

HOST = "https://openapi.tripo3d.com"
DOC = "https://developers.tripo3d.com/zh/docs/billing"


class TripoAdapter(ProviderAdapter):
    name = "tripo"
    doc_url = DOC
    credential_env = ("TRIPO_API_KEY",)

    def _headers(self):
        (key,) = require_env(*self.credential_env)
        return {"Authorization": "Bearer " + key}

    def _get(self, path):
        return http_json(HOST + path, "GET", self._headers())

    # ---- read-only ----
    def balance(self):
        """GET /v3/account/balance → balance/frozen (credits) + balance_amount/frozen_amount (CNY)."""
        raw = self._get("/v3/account/balance")
        d = raw.get("data", {})
        return {"provider": self.name,
                "available": float(d.get("balance_amount", 0) or 0),
                "credits": d.get("balance"), "frozen_credits": d.get("frozen"),
                "currency": d.get("currency", "CNY"), "raw": raw}

    def usage(self):
        """GET /v3/account/usage → per-task credits_consumed / cost_amount / currency."""
        return self._get("/v3/account/usage")

    def status(self, resource_id=None):
        """GET /v3/tasks/{task_id} — response carries credits_consumed/cost_amount on success."""
        if resource_id is None:
            raise ValueError("tripo.status 需要 task_id")
        return self._get("/v3/tasks/" + str(resource_id))

    def billing_report(self, period, **kw):
        """Normalize usage rows into the treasurer envelope (unit=credit, cost=CNY)."""
        raw = self.usage()
        items = []
        for row in raw.get("data", []) or []:
            cost = row.get("cost_amount")
            cny = float(cost) if cost not in (None, "") else credits_to_cny(row.get("credits_consumed", 0))
            items.append(report_item(row.get("type", "task"),
                                     row.get("credits_consumed", 0), "credit", cny,
                                     ref=row.get("task_id", "")))
        return build_report(self.name, kw.get("account", "tripo-main"), period, items,
                            raw, basis="actual", source_endpoint="GET /v3/account/usage")

    def price_estimate(self, spec):
        """Static credit pricing per task type; see billing doc. Actual cost is
        backfilled by task response / task.completed webhook (credits_consumed)."""
        raise UnsupportedByProvider(
            "tripo: 按任务类型静态积分计价（1积分=¥%.2f），以任务响应实扣为准。见 %s"
            % (TRIPO_CREDIT_CNY, DOC))

    # ---- write ops (need approval) ----
    def launch(self, spec):
        # POST /v3/task/{text_to_model|image_to_model|texture_model|animate_rig|...}
        raise ApprovalRequired("tripo.submit_task (POST /v3/task/*)", DOC)