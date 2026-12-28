"""Matpool (矩池云) PaaS API adapter — Beta, read-only calls implemented.

Docs: https://apidoc.matpool.com/  (index: https://apidoc.matpool.com/llms.txt)
  POST   /v1/job        create job (api-281356330)      — write, needs approval
  GET    /v1/job?id=    single job (api-281356331)
  GET    /v1/job/stats  status counts (api-281356333)
  GET    /v1/job/jobs   paged details (api-281356334)
  DELETE /v1/job?id=    cancel (api-281356335)          — write, needs approval

Caveats (design doc §3.2):
  * Beta: token issued manually via WeChat support, valid ~1 month.
  * Overview advertises 查询余量 (balance) but NO public endpoint page exists —
    balance()/billing_report() raise UnsupportedByProvider until confirmed.
  * Guide says "http only" while OpenAPI server/curl examples use https —
    confirm with support before sending anything sensitive.
  * Token must go in the Authorization HEADER, never URL query (query leaks to logs).

Env: MATPOOL_TOKEN
"""

from common import (ProviderAdapter, ApprovalRequired, UnsupportedByProvider,
                    http_json, require_env)

HOST = "https://paas.matpool.com"
DOC = "https://apidoc.matpool.com/"


class MatpoolAdapter(ProviderAdapter):
    name = "matpool"
    doc_url = DOC
    credential_env = ("MATPOOL_TOKEN",)

    def _headers(self):
        (token,) = require_env(*self.credential_env)
        return {"Authorization": "Bearer " + token}

    def _get(self, path, query=""):
        return http_json(HOST + path + query, "GET", self._headers())

    # ---- read-only ----
    def status(self, resource_id=None):
        if resource_id is None:
            return self._get("/v1/job/stats")
        return self._get("/v1/job", "?id=" + str(resource_id))

    def list_jobs(self, page=1, per_page=20, order="false"):
        return self._get("/v1/job/jobs",
                         f"?page={page}&per_page={per_page}&order={order}")

    def balance(self):
        raise UnsupportedByProvider(
            "matpool: 总览宣称'查询余量'但端点文档未公开（apidoc.matpool.com llms.txt 无余额页）。"
            "需微信客服确认端点后方可实现；当前仅手动网页对账。")

    def billing_report(self, period, **kw):
        raise UnsupportedByProvider(
            "matpool: 无账单明细 API，仅手动网页对账后按统一 schema 人工录入。见 " + DOC)

    def price_estimate(self, spec):
        raise UnsupportedByProvider("matpool: 无价格查询 API，价格见网页。见 " + DOC)

    # ---- write ops (need approval) ----
    def launch(self, spec):
        # POST /v1/job (multipart form: spec.gpuName / from_image_id / cmd / ports ...)
        raise ApprovalRequired("matpool.launch (POST /v1/job)", DOC)

    def destroy(self, resource_id):
        # DELETE /v1/job?id= — 取消任务；数据请先存网盘。
        raise ApprovalRequired("matpool.cancel (DELETE /v1/job)", DOC)