"""Aliyun adapter — ECS OpenAPI + BSS OpenAPI, read-only calls implemented.

Docs:
  ECS RunInstances:   https://help.aliyun.com/zh/ecs/developer-reference/api-ecs-2014-05-26-runinstances
  ECS DescribePrice:  https://help.aliyun.com/zh/ecs/developer-reference/api-ecs-2014-05-26-describeprice
  ECS DeleteInstance: https://help.aliyun.com/zh/ecs/developer-reference/api-ecs-2014-05-26-deleteinstance
  BSS QueryAccountBalance:
    https://help.aliyun.com/zh/user-center/developer-reference/api-bssopenapi-2017-12-14-queryaccountbalance
  BSS QueryBill:
    https://help.aliyun.com/zh/user-center/developer-reference/api-bssopenapi-2017-12-14-querybill
  BSS DescribeInstanceBill:
    https://help.aliyun.com/zh/user-center/developer-reference/api-bssopenapi-2017-12-14-describeinstancebill

Auth: AccessKey + ACS3-HMAC-SHA256 request signing (implemented below, stdlib only).
Env:  ALIBABA_CLOUD_ACCESS_KEY_ID / ALIBABA_CLOUD_ACCESS_KEY_SECRET
RAM least privilege (design doc §3.3): audit account = AliyunBSSReadOnlyAccess +
ecs:Describe* only. Write actions granted separately after approval.
"""

import hashlib
import hmac
import json
import os
import uuid
from datetime import datetime, timezone
from urllib.parse import quote

from common import (ProviderAdapter, ApprovalRequired, http_json, require_env,
                    build_report, report_item)

ECS_VERSION = "2014-05-26"
BSS_VERSION = "2017-12-14"
BSS_HOST = "business.aliyuncs.com"  # China site; intl: business.ap-southeast-1.aliyuncs.com
DOC = "https://help.aliyun.com/zh/user-center/developer-reference/api-reference/"


def _pct(s):
    return quote(str(s), safe="-_.~")


def acs3_call(host, action, version, query=None, method="GET", ak=None, sk=None, sts_token=None):
    """RPC-style OpenAPI call with ACS3-HMAC-SHA256 signing (GET, params in query)."""
    if ak is None or sk is None:
        ak, sk = require_env("ALIBABA_CLOUD_ACCESS_KEY_ID", "ALIBABA_CLOUD_ACCESS_KEY_SECRET")
    if sts_token is None:
        sts_token = os.environ.get("ALIBABA_CLOUD_SECURITY_TOKEN") or None
    query = {k: v for k, v in (query or {}).items() if v is not None}
    canonical_query = "&".join(f"{_pct(k)}={_pct(query[k])}" for k in sorted(query))
    hashed_payload = hashlib.sha256(b"").hexdigest()
    headers = {
        "host": host,
        "x-acs-action": action,
        "x-acs-version": version,
        "x-acs-date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "x-acs-signature-nonce": uuid.uuid4().hex,
        "x-acs-content-sha256": hashed_payload,
    }
    if sts_token:
        # STS temporary credentials: the token must be carried and signed (ACS3 V3 header).
        headers["x-acs-security-token"] = sts_token
    signed_headers = ";".join(sorted(headers))
    canonical_headers = "".join(f"{k}:{headers[k].strip()}\n" for k in sorted(headers))
    canonical_request = "\n".join(
        [method, "/", canonical_query, canonical_headers, signed_headers, hashed_payload])
    string_to_sign = "ACS3-HMAC-SHA256\n" + hashlib.sha256(canonical_request.encode()).hexdigest()
    signature = hmac.new(sk.encode(), string_to_sign.encode(), hashlib.sha256).hexdigest()
    headers["Authorization"] = (
        f"ACS3-HMAC-SHA256 Credential={ak},SignedHeaders={signed_headers},Signature={signature}")
    url = f"https://{host}/" + ("?" + canonical_query if canonical_query else "")
    return http_json(url, method, headers)


class AliyunAdapter(ProviderAdapter):
    name = "aliyun"
    doc_url = DOC
    credential_env = ("ALIBABA_CLOUD_ACCESS_KEY_ID", "ALIBABA_CLOUD_ACCESS_KEY_SECRET")

    def __init__(self, region="cn-hangzhou"):
        self.region = region

    def bss(self, action, query=None):
        return acs3_call(BSS_HOST, action, BSS_VERSION, query)

    def ecs(self, action, query=None):
        q = {"RegionId": self.region}
        q.update(query or {})
        return acs3_call(f"ecs.{self.region}.aliyuncs.com", action, ECS_VERSION, q)

    # ---- read-only ----
    def balance(self):
        raw = self.bss("QueryAccountBalance")
        d = raw.get("Data", {})
        return {"provider": self.name,
                "available": float(d.get("AvailableAmount", 0) or 0),
                "cash": float(d.get("AvailableCashAmount", 0) or 0),
                "credit": float(d.get("CreditAmount", 0) or 0),
                "currency": d.get("Currency", "CNY"), "raw": raw}

    def status(self, resource_id=None):
        q = {"PageSize": 100}
        if resource_id:
            q["InstanceIds"] = json.dumps([resource_id])
        return self.ecs("DescribeInstances", q)

    def running_instances(self):
        """For audit_check class 3. Returns [{id, name, status}]."""
        raw = self.ecs("DescribeInstances", {"Status": "Running", "PageSize": 100})
        out = []
        for inst in raw.get("Instances", {}).get("Instance", []):
            out.append({"id": inst.get("InstanceId"), "name": inst.get("InstanceName"),
                        "status": inst.get("Status")})
        return out

    def price_estimate(self, spec):
        """ECS DescribePrice — PostPaid hourly by default (PriceUnit=Hour)."""
        q = {"ResourceType": "instance",
             "InstanceType": spec["instance_type"],
             "PriceUnit": spec.get("price_unit", "Hour"),
             "SystemDisk.Category": spec.get("system_disk_category", "cloud_essd"),
             "SystemDisk.Size": spec.get("system_disk_size", 40)}
        if spec.get("image_id"):
            q["ImageId"] = spec["image_id"]
        raw = self.ecs("DescribePrice", q)
        info = raw.get("PriceInfo", {}).get("Price", {})
        return {"hourly_cny": info.get("TradePrice"), "currency": info.get("Currency", "CNY"),
                "basis": "actual", "source": "ECS DescribePrice", "raw": raw}

    def query_bill(self, cycle, product_code=None, page=1, page_size=300):
        q = {"BillingCycle": cycle, "PageNum": page, "PageSize": page_size}
        if product_code:
            q["ProductCode"] = product_code
        return self.bss("QueryBill", q)

    def describe_instance_bill(self, cycle, product_code=None, is_billing_item=True,
                               next_token=None, max_results=300):
        q = {"BillingCycle": cycle, "IsBillingItem": str(is_billing_item).lower(),
             "MaxResults": max_results}
        if product_code:
            q["ProductCode"] = product_code
        if next_token:
            q["NextToken"] = next_token
        return self.bss("DescribeInstanceBill", q)

    def billing_report(self, period, **kw):
        """period = 'YYYY-MM'. QueryBill settlement rows → treasurer envelope."""
        raw = self.query_bill(period, kw.get("product_code"))
        items = []
        for row in raw.get("Data", {}).get("Items", {}).get("Item", []):
            items.append(report_item(row.get("ProductDetail", row.get("ProductName", "bill")),
                                     1, "task", row.get("PretaxAmount", 0),
                                     ref=row.get("RecordID", "")))
        return build_report(self.name, kw.get("account", "aliyun-main"), period, items,
                            raw, basis="actual", source_endpoint="BSS QueryBill")

    # ---- write ops (need approval; must attach AutoReleaseTime / StopCharging) ----
    def launch(self, spec):
        # ECS RunInstances — 必须带 AutoReleaseTime（自动释放）+ 预算校验。
        raise ApprovalRequired("aliyun.launch (ECS RunInstances)",
                               "https://help.aliyun.com/zh/ecs/developer-reference/api-ecs-2014-05-26-runinstances")

    def start(self, resource_id):
        raise ApprovalRequired("aliyun.start (ECS StartInstance)", self.doc_url)

    def stop(self, resource_id):
        # ECS StopInstance StoppedMode=StopCharging（节省停机）；台账+即时抄司需。
        raise ApprovalRequired("aliyun.stop (ECS StopInstance, StopCharging)", self.doc_url)

    def destroy(self, resource_id):
        raise ApprovalRequired("aliyun.destroy (ECS DeleteInstance)",
                               "https://help.aliyun.com/zh/ecs/developer-reference/api-ecs-2014-05-26-deleteinstance")