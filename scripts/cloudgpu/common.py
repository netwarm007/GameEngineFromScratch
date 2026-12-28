"""Cloud GPU provider adapters: common interface, ledger schema, budget constants.

Design doc: docs/architecture/cloud-gpu-automation.md (K-55 / D55).
Stdlib only. Read-only calls are implemented per provider; ALL write operations
(launch/start/stop/destroy, paid task submission) raise ApprovalRequired and
must not be implemented without explicit user approval + budget checks.

Credentials come from environment variables only; never print their values.
"""

import hashlib
import json
import os
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from datetime import datetime, timezone

# ---------------------------------------------------------------------------
# Ledger schema — FINAL per 司需 seq884 (K-55). Single source of truth.
# One JSON line per paid call / instance lifecycle op.
# ---------------------------------------------------------------------------
LEDGER_REQUIRED_FIELDS = (
    "ts",               # ISO8601 UTC
    "seat",             # e.g. "s15"
    "child_sess",       # child session UUID
    "card",             # "K-xx" — missing => audit finding class 4
    "due",              # "D-xx"
    "provider",         # autodl|matpool|aliyun|tripo|dashscope
    "endpoint",         # "POST /v3/task/animate_rig"
    "model",            # model or version or instance spec
    "kind",             # LEDGER_KINDS below
    "cost",             # {"amount": CNY, "currency": "CNY"} and/or {"credits": n}
    "credits_account",  # key/pool alias, never the secret itself
    "artifact_ref",     # commit/PR/file SHA (40/64 hex) or repo-relative path; "none" if no artifact
    "batch_id",         # groups one experiment
    "basis",            # "actual" | "estimate"
)
# "实例" = lifecycle lines; "账单" = platform billing/webhook lines (D55 趟派工令
# 2026-12-28: webhook cost_amount/currency 落 kind=账单). Wording确认 still pending 司需 (§10.4).
LEDGER_KINDS = ("生成", "贴图", "rig", "推理", "实例", "账单")
LEDGER_BASES = ("actual", "estimate")
PROVIDERS = ("autodl", "matpool", "aliyun", "tripo", "dashscope", "compshare")

# Budget hard caps — seq884. Touching a cap => stop new paid calls + report.
SINGLE_CAP_CNY = 30.0          # per call / per instance power-on session
DAILY_CAP_CNY = 50.0           # per seat per day
FIRST_MONTH_CAP_CNY = 100.0    # first month cumulative
INSTANT_ALERT_CNY = 20.0       # per seat per day => immediate interrupt report
INSTANT_ALERT_CREDITS = 2000.0
TRIPO_CREDIT_CNY = 0.07        # https://developers.tripo3d.com/zh/docs/billing

# Lifecycle ledger endpoints recognized as "shutdown" by audit_check class 3.
SHUTDOWN_ENDPOINT_MARKERS = ("power_off", "release", "stopinstance", "deleteinstance",
                             "stop", "delete", "cancel", "关机", "释放")
POWER_ON_ENDPOINT_MARKERS = ("power_on", "startinstance", "runinstances", "create", "开机")


class ApprovalRequired(NotImplementedError):
    """Write operation intentionally unimplemented: needs user approval first."""

    def __init__(self, op, doc_url):
        super().__init__(
            f"{op}: 写操作未实现——需用户审批 + 预算校验（单次<=¥{SINGLE_CAP_CNY:.0f}/"
            f"单日<=¥{DAILY_CAP_CNY:.0f}/首月<=¥{FIRST_MONTH_CAP_CNY:.0f}）后方可实现。见 {doc_url}"
        )


class UnsupportedByProvider(NotImplementedError):
    """Read capability the platform does not expose; message carries the official doc URL."""


class MissingCredentials(RuntimeError):
    def __init__(self, env_names):
        super().__init__("缺少凭据环境变量: " + ", ".join(env_names) + "（只报变量名，不报值）")


def require_env(*names):
    vals = [os.environ.get(n) for n in names]
    if any(not v for v in vals):
        raise MissingCredentials(names)
    return vals


def utc_now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def http_json(url, method="GET", headers=None, json_body=None, data=None, timeout=30):
    """Minimal JSON HTTP helper. Never logs request headers (they carry secrets)."""
    body = data
    hdrs = dict(headers or {})
    if json_body is not None:
        body = json.dumps(json_body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=body, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Response body may carry error detail but never our credentials.
        detail = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {e.code} {method} {url}: {detail}") from None


def canonical_hash(obj):
    """sha256 of canonical JSON — snapshot_hash for treasurer reproducibility."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def credits_to_cny(credits, rate=TRIPO_CREDIT_CNY):
    return round(float(credits) * rate, 4)


def cost_cny(cost):
    """Normalize a ledger cost object to CNY float (credits converted at platform rate)."""
    if "amount" in cost:
        return float(cost["amount"])
    if "credits" in cost:
        return credits_to_cny(cost["credits"])
    raise ValueError("cost 需含 amount 或 credits")


# ---------------------------------------------------------------------------
# Treasurer billing report envelope (design doc §6)
# ---------------------------------------------------------------------------
def build_report(provider, account, period, items, raw, basis="actual", source_endpoint=""):
    return {
        "provider": provider,
        "account": account,
        "period": period,
        "items": items,            # [{usage_kind, quantity, unit, cost, currency, ref}]
        "snapshot_hash": canonical_hash(raw),
        "generated_at": utc_now_iso(),
        "basis": basis,
        "source_endpoint": source_endpoint,
    }


def report_item(usage_kind, quantity, unit, cost, ref=""):
    return {"usage_kind": usage_kind, "quantity": float(quantity), "unit": unit,
            "cost": float(cost), "currency": "CNY", "ref": ref}


# ---------------------------------------------------------------------------
# Ledger helpers (append-only; corrections are new lines, never rewrites)
# ---------------------------------------------------------------------------
def ledger_line(**kw):
    line = {
        "ts": utc_now_iso(), "artifact_ref": "none", "basis": "estimate",
    }
    line.update(kw)
    missing = [f for f in LEDGER_REQUIRED_FIELDS if f not in line or line[f] in (None, "")]
    if missing:
        raise ValueError("台账行缺必填字段: " + ", ".join(missing))
    if line["kind"] not in LEDGER_KINDS:
        raise ValueError(f"kind 必须是 {LEDGER_KINDS}")
    if line["basis"] not in LEDGER_BASES:
        raise ValueError(f"basis 必须是 {LEDGER_BASES}")
    return line


def append_ledger(path, line):
    """Append one validated JSON line. Caller picks a local path (not committed)."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(line, ensure_ascii=False) + "\n")


def build_usage_report(ledger_path, seat, card, due, period):
    """Round-end summary envelope for 司需+司库 (one message, CC both — never double-send)."""
    totals_cny = 0.0
    totals_credits = 0.0
    by_provider, by_kind = {}, {}
    n = 0
    with open(ledger_path, "r", encoding="utf-8") as f:
        content = f.read()
    for raw_line in content.splitlines():
        if not raw_line.strip():
            continue
        row = json.loads(raw_line)
        n += 1
        c = row.get("cost", {})
        cny = cost_cny(c) if c else 0.0
        totals_cny += cny
        totals_credits += float(c.get("credits", 0) or 0)
        p = row.get("provider", "?")
        k = row.get("kind", "?")
        by_provider[p] = round(by_provider.get(p, 0.0) + cny, 4)
        by_kind[k] = round(by_kind.get(k, 0.0) + cny, 4)
    alerts = []
    if totals_cny > INSTANT_ALERT_CNY:
        alerts.append(f"单日>¥{INSTANT_ALERT_CNY:.0f} 插报线")
    if totals_credits > INSTANT_ALERT_CREDITS:
        alerts.append(f"单日>{INSTANT_ALERT_CREDITS:.0f}积分 插报线")
    if totals_cny > DAILY_CAP_CNY:
        alerts.append(f"触单日硬顶¥{DAILY_CAP_CNY:.0f}：停发新付费调用并上报")
    return {
        "envelope": "cloudgpu-usage-report/v1",
        "card": card, "due": due, "seat": seat, "period": period,
        "totals": {"cny": round(totals_cny, 4), "credits": totals_credits,
                   "by_provider": by_provider, "by_kind": by_kind},
        "lines": n,
        "ledger_sha256": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "alerts": alerts,
        "violations": [],
    }


# ---------------------------------------------------------------------------
# Provider interface
# ---------------------------------------------------------------------------
class ProviderAdapter(ABC):
    name = ""
    doc_url = ""
    credential_env = ()

    # ---- read-only ----
    @abstractmethod
    def balance(self):
        """Normalized: {provider, available, currency, credits?, raw}."""

    @abstractmethod
    def status(self, resource_id=None):
        """Instance/task status (read-only)."""

    def billing_report(self, period, **kw):
        raise UnsupportedByProvider(f"{self.name}: 无逐条账单 API。见 {self.doc_url}")

    def price_estimate(self, spec):
        raise UnsupportedByProvider(f"{self.name}: 无价格查询 API。见 {self.doc_url}")

    # ---- write ops: intentionally NOT implemented; need approval ----
    def launch(self, spec):
        raise ApprovalRequired(f"{self.name}.launch", self.doc_url)

    def start(self, resource_id):
        raise ApprovalRequired(f"{self.name}.start", self.doc_url)

    def stop(self, resource_id):
        raise ApprovalRequired(f"{self.name}.stop", self.doc_url)

    def destroy(self, resource_id):
        raise ApprovalRequired(f"{self.name}.destroy", self.doc_url)