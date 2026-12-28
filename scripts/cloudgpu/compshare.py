"""CompShare (优云智算, UCloud) adapter — read-only calls; write ops need approval.

Docs:
  CompShare API: https://compshare.cn/docs/gpus/instance/createcompshareinstance
  UCloud UCompShare API index: https://docs.ucloud.cn/api/ucompshare-api/index
  UCloud UBill (balance/bills): https://docs.ucloud.cn/api/ubill-api/get_balance
  Signature: https://docs.ucloud.cn/api/summary/signature (SHA1, 参数升序拼接+PrivateKey)
  Billing overview: https://www.compshare.cn/docs/charge/bill

Auth: public_key/private_key (console.compshare.cn/uaccount/api_manage), UCloud 签名.
Env:  COMPSHARE_PUBLIC_KEY / COMPSHARE_PRIVATE_KEY
Hosts: https://api.compshare.cn (UCompShare + UBill actions). K-56 实测 2026-12-28:
  UBill GetBalance/ListUBillDetail/ListUBillOverview 在 api.compshare.cn 域受理；
  api.ucloud.cn 域同日拒 CompShare 控制台键（171，见 balance() 注）。
Money: 元（float/string），非 AutoDL 的元×1000 口径。
Key facts (D55 调研 2026-12-28): 4090-24G ¥2.15/h 按量(Postpay 关机停收,保留数据);
  无卡模式 ¥0.15/h; 秒级计费; 系统盘 100GB 免费; 自制镜像存储 ¥0.008/GB/日(无免费额度,
  当日最大容量计费——闲置沉没项); 30TB 预下载公共模型库(DescribeModelRepositoryModels);
  库存 API: CheckCompShareResourceCapacity / DescribeCompShareGpuInventory（AutoDL Pro 无）;
  个人实名=大陆身份证+人脸识别 AI 审核~30s; 配额 Level0(未充值)=1 实例, Level1(已充值)=5。
"""

import hashlib
import urllib.parse

from common import (ProviderAdapter, ApprovalRequired, UnsupportedByProvider,
                    http_json, require_env, build_report, report_item)

HOST = "https://api.compshare.cn"
BILL_HOST = "https://api.ucloud.cn"
DOC = "https://compshare.cn/docs/gpus/instance/createcompshareinstance"


def _fmt(v):
    """UCloud 签名串值编码：bool→true/false；整值浮点→整数；禁科学计数法."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        if v == int(v):
            return str(int(v))
        return repr(v)
    return str(v)


def sign_params(params, private_key):
    """UCloud 签名：参数名升序 → key+value 拼接（无转义）→ 尾拼 PrivateKey → SHA1 hex."""
    s = "".join(k + _fmt(params[k]) for k in sorted(params))
    return hashlib.sha1((s + private_key).encode("utf-8")).hexdigest()


class CompShareAdapter(ProviderAdapter):
    name = "compshare"
    doc_url = DOC
    credential_env = ("COMPSHARE_PUBLIC_KEY", "COMPSHARE_PRIVATE_KEY")

    def _keys(self):
        return require_env(*self.credential_env)

    def _call(self, action, params=None, host=HOST):
        pub, priv = self._keys()
        p = {"Action": action, "PublicKey": pub}
        for k, v in (params or {}).items():
            if isinstance(v, (list, tuple)):
                for i, item in enumerate(v):
                    if isinstance(item, dict):
                        for kk, vv in item.items():
                            p[f"{k}.{i}.{kk}"] = vv
                    else:
                        p[f"{k}.{i}"] = item
            else:
                p[k] = v
        p["Signature"] = sign_params(p, priv)
        url = host + "/?" + urllib.parse.urlencode(p)
        raw = http_json(url, "GET")
        if raw.get("RetCode") != 0:
            raise RuntimeError(f"compshare {action} RetCode={raw.get('RetCode')}: "
                               f"{raw.get('Message', '')}")
        return raw

    # ---- read-only ----
    def balance(self):
        """UBill GetBalance。实测 2026-12-28（K-56 段A）：UBill 动作在 api.compshare.cn
        域受理本控制台键；api.ucloud.cn 域同日已拒（171，与假键同错，D55 当天 14:33/17:12
        曾通过，不可依赖）。AccountInfo.Amount=现金, AmountFree=赠金,
        AmountAvailable=可用=现金+赠金-冻结（total<available 即赠金构成，K-56 项6 答案）。
        Amount/AmountAvailable 单位元."""
        raw = self._call("GetBalance", {}, host=HOST)
        info = raw.get("AccountInfo") or raw
        return {"provider": self.name,
                "available": float(info.get("AmountAvailable", info.get("Amount", 0)) or 0),
                "total": float(info.get("Amount", 0) or 0),
                "frozen": float(info.get("AmountFreeze", 0) or 0),
                "currency": "CNY", "raw": raw}

    def list_instances(self, region=None, limit=100, offset=0):
        """DescribeCompShareInstance — State/InstancePrice(元/h)/SshLoginCommand/Password(base64)."""
        p = {"Limit": limit, "Offset": offset}
        if region:
            p["Region"] = region
        return self._call("DescribeCompShareInstance", p)

    def status(self, resource_id=None):
        if resource_id is None:
            return self.list_instances()
        return self._call("DescribeCompShareInstance", {"UHostIds": [resource_id]})

    def inventory(self, region="cn-wlcb", zone="cn-wlcb-01", gpu_type=None):
        """DescribeCompShareGpuInventory — GPU 卡余量库存（AutoDL Pro 无此能力）."""
        p = {"Region": region, "Zone": zone}
        if gpu_type:
            p["GpuType"] = gpu_type
        return self._call("DescribeCompShareGpuInventory", p)

    def check_capacity(self, spec):
        """CheckCompShareResourceCapacity — 创建前模拟调度库存（勿用 Describe 代替）."""
        return self._call("CheckCompShareResourceCapacity", spec)

    def list_images(self, region="cn-wlcb", zone="cn-wlcb-01", custom=False):
        action = "DescribeCompShareCustomImages" if custom else "DescribeCompShareImages"
        return self._call(action, {"Region": region, "Zone": zone, "Limit": 100})

    def model_repository(self, region="cn-wlcb"):
        """DescribeModelRepositoryModels — 30TB 预下载公共模型库（权重免下载关键）."""
        return self._call("DescribeModelRepositoryModels", {"Region": region})

    def price_estimate(self, spec):
        """GetCompShareInstancePrice — spec 需 Region/Zone/GpuType/GPU/CPU/Memory/
        CompShareImageId/ChargeType(Postpay/Day/Month/Spot)/Disks 等."""
        raw = self._call("GetCompShareInstancePrice", spec)
        price = raw.get("Price")
        return {"hourly_cny": float(price) if price is not None else None,
                "basis": "actual", "source": "GetCompShareInstancePrice", "raw": raw}

    def billing_report(self, period, **kw):
        """UBill ListUBillDetail（账期 YYYY-MM，当月明细约 1 天延迟）+ ListUBillOverview."""
        raw = self._call("ListUBillDetail", {"BillingCycle": period, "Limit": 100, "Offset": 0},
                         host=HOST)
        items = []
        for row in raw.get("Items", []) or []:
            items.append(report_item(row.get("ResourceType", "resource"),
                                     1, "item",
                                     float(row.get("RealValue", row.get("Value", 0)) or 0),
                                     ref=row.get("ResourceId", "")))
        return build_report(self.name, kw.get("account", "compshare-main"), period, items,
                            raw, basis="actual", source_endpoint="UBill ListUBillDetail")

    def bill_overview(self, period):
        """UBill ListUBillOverview（账期 YYYY-MM）：总额/现金/赠金/信用/代金券构成，只读。
        供 ubill_poll 轮询与 total<available 口径核对（K-56 D56 项6）。"""
        return self._call("ListUBillOverview", {"BillingCycle": period}, host=HOST)

    # ---- write ops (need approval; deliberately unimplemented) ----
    def launch(self, spec):
        # CreateCompShareInstance（ChargeType=Postpay 关机停收；先 CheckCompShareResourceCapacity）
        raise ApprovalRequired("compshare.launch (CreateCompShareInstance)", DOC)

    def start(self, resource_id):
        raise ApprovalRequired("compshare.start (StartCompShareInstance)", DOC)

    def stop(self, resource_id):
        # StopCompShareInstance — Postpay 关机停收（保留数据）；预算保全操作，审批应预授权
        raise ApprovalRequired("compshare.stop (StopCompShareInstance)", DOC)

    def destroy(self, resource_id):
        # TerminateCompShareInstance — 须先 Stopped；GetCompShareRefundPrice 可查删除扣费
        raise ApprovalRequired("compshare.destroy (TerminateCompShareInstance)", DOC)

    def create_image(self, spec):
        # CreateCompShareCustomImage — 权重持久化（K-56 冷启动经济性关键）；
        # 存储 ¥0.008/GB/日持续计费（闲置沉没项），GetCompShareImageCreateProgress 查进度
        raise ApprovalRequired("compshare.create_image (CreateCompShareCustomImage)", DOC)


def _selftest():
    """UCloud 官方签名测试向量（docs.ucloud.cn/api/summary/signature）."""
    params = {"Action": "DescribeUHostInstance", "Region": "cn-bj2", "Limit": 10,
              "PublicKey": "ucloudsomeone@example.com1296235120854146120"}
    priv = "46f09bb9fab4f12dfc160dae12273d5332b5debe"
    got = sign_params(params, priv)
    expect = "cba5cf5ec4d4233d206b1b54951e3787350a642f"
    assert got == expect, (got, expect)
    assert _fmt(True) == "true" and _fmt(42.0) == "42"
    print("SELFTEST PASS: UCloud signature vector + value encoding OK")


if __name__ == "__main__":
    _selftest()