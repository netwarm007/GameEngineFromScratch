"""AutoDL adapter — read-only calls implemented; write ops need approval.

Docs:
  Pro API (create/power_on/power_off/release/images, 需实名认证):
    https://www.autodl.com/docs/instance_pro_api/
  Common API (wallet balance): https://docs.autodl.com/api/common_api
  Elastic deployment API (gpu_stock, 需企业认证): https://docs.autodl.com/api/esd_api_doc.md
  Billing rules: https://docs.autodl.com/guide/expense/price.md

Auth: header Authorization: <developer token>  (console → 账号 → 设置 → 开发者Token)
Env:  AUTODL_TOKEN
Money units: wallet integers are 元*1000 (divide by 1000). payg_price in instance
snapshot is assumed same convention (待实测确认, design doc §10；D55 趟 2026-12-28
实测被 token AuthorizeFailed 阻断，未能确认).

Failure mode (D55 趟实测 2026-12-28): AutoDL returns HTTP 200 with
{"code": "AuthorizeFailed", "data": null, "msg": "登录超时，请重新登录"} when the
developer token is invalid/revoked server-side. All read calls therefore check
code=="Success" and raise RuntimeError with code/msg/request_id instead of
parsing data=null (the old balance() crashed / yielded None on that path).
"""

from common import (ProviderAdapter, ApprovalRequired, UnsupportedByProvider,
                    http_json, require_env, build_report, report_item)

HOST = "https://api.autodl.com"
DOC = "https://docs.autodl.com/api/instance_pro_api.md"


class AutoDLAdapter(ProviderAdapter):
    name = "autodl"
    doc_url = DOC
    credential_env = ("AUTODL_TOKEN",)

    def _headers(self):
        (token,) = require_env(*self.credential_env)
        return {"Authorization": token}

    def _post(self, path, body=None):
        return http_json(HOST + path, "POST", self._headers(), json_body=body or {})

    def _get(self, path, body=None):
        # AutoDL documents GET with a JSON request body (snapshot/status).
        return http_json(HOST + path, "GET", self._headers(), json_body=body or {})

    @staticmethod
    def _check(raw):
        """Business errors arrive as HTTP 200 + code!=Success (often data=null).
        Surface them as RuntimeError; return the data object on success."""
        code = raw.get("code") if isinstance(raw, dict) else None
        if code != "Success":
            msg = raw.get("msg", "") if isinstance(raw, dict) else str(raw)[:200]
            rid = raw.get("request_id", "") if isinstance(raw, dict) else ""
            raise RuntimeError(f"autodl API code={code}: {msg} (request_id={rid})")
        return raw.get("data")

    # ---- read-only ----
    def balance(self):
        """POST /api/v1/dev/wallet/balance — assets/accumulate/voucher_balance ÷1000 = 元."""
        raw = self._post("/api/v1/dev/wallet/balance")
        d = self._check(raw) or {}
        return {"provider": self.name,
                "available": d.get("assets", 0) / 1000.0,
                "accumulated_spend": d.get("accumulate", 0) / 1000.0,
                "voucher": d.get("voucher_balance", 0) / 1000.0,
                "currency": "CNY", "raw": raw}

    def list_instances(self, page_index=1, page_size=50):
        """POST /api/v1/dev/instance/pro/list"""
        raw = self._post("/api/v1/dev/instance/pro/list",
                         {"page_index": page_index, "page_size": page_size})
        self._check(raw)
        return raw

    def status(self, resource_id=None):
        """GET /api/v1/dev/instance/pro/status (single) or list (all)."""
        if resource_id is None:
            return self.list_instances()
        raw = self._get("/api/v1/dev/instance/pro/status", {"instance_uuid": resource_id})
        self._check(raw)
        return raw

    def snapshot(self, instance_uuid):
        """GET /api/v1/dev/instance/pro/snapshot — details incl. payg_price, ssh info."""
        raw = self._get("/api/v1/dev/instance/pro/snapshot", {"instance_uuid": instance_uuid})
        self._check(raw)
        return raw

    def list_images(self, page_index=1, page_size=50):
        """POST /api/v1/dev/instance/pro/image/private/list — ComfyUI 环境存私有镜像后在此复用."""
        raw = self._post("/api/v1/dev/instance/pro/image/private/list",
                         {"page_index": page_index, "page_size": page_size})
        self._check(raw)
        return raw

    def price_estimate(self, spec):
        """Existing instance: snapshot payg_price (元*1000, 待实测确认).
        New specs: gpu_stock 价格筛选二分（只读；D55 趟实测个人实名账号可查库存，
        无需企业认证；deployment 创建仍需企业认证）。spec:
          {"gpu_name": "RTX 4090", "region_sign": "neimengDC3"}
        返回实测价格带（元*1000 口径，与 wallet 同 convention，两点实证）。"""
        iid = spec.get("instance_uuid")
        if iid:
            raw = self.snapshot(iid)
            d = raw.get("data") or {}
            return {"hourly_cny": d.get("payg_price", 0) / 1000.0, "basis": "actual",
                    "source": "instance/pro/snapshot.payg_price", "raw": raw}
        region = spec.get("region_sign", "neimengDC3")
        gpu = spec.get("gpu_name", "RTX 4090")

        def idle(lo, hi):
            r = self._post("/api/v1/dev/machine/region/gpu_stock",
                           {"region_sign": region, "cuda_v_from": 118, "cuda_v_to": 128,
                            "gpu_name_set": [gpu], "price_from": lo, "price_to": hi})
            self._check(r)
            n = 0
            for item in r.get("data") or []:
                for name, st in item.items():
                    if name == gpu:
                        n += st.get("idle_gpu_num", 0)
            return n

        bands = [(100, 1000), (1000, 1500), (1500, 2000), (2000, 2500),
                 (2500, 3000), (3000, 4000), (4000, 6000), (6000, 9000)]
        hits = [(lo, hi) for lo, hi in bands if idle(lo, hi)]
        if not hits:
            raise UnsupportedByProvider(
                f"autodl: {region} 无 {gpu} 空闲库存（或价格超出 ¥0.1-9/h 扫描范围）。"
                "见 https://docs.autodl.com/api/esd_api_doc.md")
        refined = []
        for lo, hi in hits:
            l, h = lo, hi
            while h - l > 10:
                m = (l + h) // 2
                if idle(l, m):
                    h = m
                else:
                    l = m
            refined.append((l, h))
        l, h = refined[0]
        return {"hourly_cny": (l + h) / 2000.0, "band_raw": refined,
                "basis": "actual", "gpu_name": gpu, "region_sign": region,
                "source": "machine/region/gpu_stock price_from/price_to 二分（元*1000）"}

    def billing_report(self, period, **kw):
        """无逐条账单 API。审计口径：两次 balance() 的 accumulated_spend 差分（estimate）。
        见设计文档 §3.1/§6。"""
        raise UnsupportedByProvider(
            "autodl: 无消费明细 API；用 wallet/balance.accumulate 差分估算。"
            "见 https://docs.autodl.com/api/common_api")

    # ---- write ops (need approval; deliberately unimplemented) ----
    def launch(self, spec):
        # POST /api/v1/dev/instance/pro/create — 仅按量计费；需实名认证。
        raise ApprovalRequired("autodl.launch (POST /api/v1/dev/instance/pro/create)", DOC)

    def start(self, resource_id):
        # POST /api/v1/dev/instance/pro/power_on  payload="gpu"（API 不支持无卡开机）
        raise ApprovalRequired("autodl.start (POST /api/v1/dev/instance/pro/power_on)", DOC)

    def stop(self, resource_id):
        # POST /api/v1/dev/instance/pro/power_off — 关机即停止计费；台账+即时抄司需。
        raise ApprovalRequired("autodl.stop (POST /api/v1/dev/instance/pro/power_off)", DOC)

    def destroy(self, resource_id):
        # POST /api/v1/dev/instance/pro/release — 释放前必须先关机。
        raise ApprovalRequired("autodl.destroy (POST /api/v1/dev/instance/pro/release)", DOC)