"""Tripo webhook receiver — D55 遗留③ (K-55). Stdlib only.

Docs: https://developers.tripo3d.com/zh/docs/webhooks
Endpoint is configured in the Tripo console (设置 → Webhooks → 添加端点); there is
no registration API. The signing secret (whsec_…) is shown once at creation.
Delivery requires a PUBLIC HTTPS URL — a NAT-ed dev box cannot receive it; run
this on a public-IP host (e.g. the cloud GPU instance) behind TLS, or tunnel.

Verify: HMAC-SHA256 over "{t}.{raw_body}", header Tripo-Webhook-Signature
"t=<unix>,v1=<hex>", ±300s window, constant-time compare; dedup by
Tripo-Webhook-Delivery. On task.completed success, append one ledger line
kind=账单 with cost_amount/currency/credits_consumed (basis=actual).

Run:
  set TRIPO_WEBHOOK_SECRET=whsec_...   (never print/commit it)
  python tripo_webhook.py --port 8787 --ledger ledger/usage-<seat>.jsonl \
      --seat s16 --card K-55 --due D55 --child-sess <uuid> --batch-id d55-trip
Selftest (no credentials, synthetic signed payload, temp ledger in cwd):
  python tripo_webhook.py --selftest
"""

import argparse
import hashlib
import hmac
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import ledger_line, append_ledger, utc_now_iso

MAX_BODY = 1 << 20
TIME_WINDOW_S = 300


def verify_signature(payload, signature_header, secret, now=None):
    """Tripo docs 验证算法: t 时间窗 + HMAC-SHA256 + 常量时间比较."""
    try:
        parts = dict(p.split("=", 1) for p in signature_header.split(","))
        t, v1 = parts["t"], parts["v1"]
        if abs((time.time() if now is None else now) - int(t)) > TIME_WINDOW_S:
            return False
        computed = hmac.new(secret.encode("utf-8"),
                            t.encode("utf-8") + b"." + payload,
                            hashlib.sha256).hexdigest()
        return hmac.compare_digest(computed, v1)
    except (KeyError, ValueError, AttributeError):
        return False


def billing_line(event, args):
    """task.completed(success) → canonical ledger line, kind=账单, basis=actual."""
    d = event.get("data", {})
    cost = {"currency": d.get("currency", "CNY")}
    if d.get("cost_amount") not in (None, ""):
        cost["amount"] = float(d["cost_amount"])
    if d.get("credits_consumed") not in (None, ""):
        cost["credits"] = float(d["credits_consumed"])
    if "amount" not in cost and "credits" not in cost:
        return None
    out = d.get("output") or {}
    return ledger_line(
        seat=args.seat, child_sess=args.child_sess, card=args.card, due=args.due,
        provider="tripo", endpoint="webhook task.completed",
        model=d.get("type", "task"), kind="账单", cost=cost,
        credits_account=args.credits_account,
        artifact_ref=out.get("model_url") or "none",
        batch_id=args.batch_id, basis="actual",
        tripo_task_id=d.get("task_id", ""), event_id=event.get("id", ""))


class Receiver:
    def __init__(self, secret, args):
        self.secret = secret
        self.args = args
        self.seen = set()          # Tripo-Webhook-Delivery dedup (process lifetime)
        self.lock = threading.Lock()
        self.logged = 0

    def handle(self, headers, body):
        """Return (http_status, response_dict)."""
        sig = headers.get("Tripo-Webhook-Signature", "")
        if not verify_signature(body, sig, self.secret):
            return 401, {"error": "invalid signature"}
        delivery = headers.get("Tripo-Webhook-Delivery", "")
        try:
            event = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, {"error": "bad json"}
        with self.lock:
            if delivery and delivery in self.seen:
                return 200, {"dedup": True}
            if delivery:
                self.seen.add(delivery)
            if (event.get("type") == "task.completed"
                    and event.get("data", {}).get("status") == "success"):
                line = billing_line(event, self.args)
                if line is not None:
                    append_ledger(self.args.ledger, line)
                    self.logged += 1
        return 200, {"ok": True}


def make_server(receiver, host, port):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            if length <= 0 or length > MAX_BODY:
                self.send_response(400)
                self.end_headers()
                return
            body = self.rfile.read(length)
            status, resp = receiver.handle(self.headers, body)
            payload = json.dumps(resp).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, fmt, *a):  # access logs must not carry signatures
            sys.stderr.write("%s %s\n" % (utc_now_iso(), fmt % a))

    return ThreadingHTTPServer((host, port), Handler)


def selftest():
    """Synthetic signed task.completed → 200 + one 账单 line; bad sig → 401; replay dedup."""
    import urllib.request
    import urllib.error

    secret = "whsec_selftest_only"
    ledger_path = os.path.join(os.getcwd(), "webhook-selftest-ledger.jsonl")
    if os.path.exists(ledger_path):
        os.remove(ledger_path)
    args = argparse.Namespace(ledger=ledger_path, seat="s16", child_sess="selftest",
                              card="K-55", due="D55", batch_id="webhook-selftest",
                              credits_account="tripo-selftest")
    recv = Receiver(secret, args)
    srv = make_server(recv, "127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    event = {"id": "evt_selftest_task_completed", "type": "task.completed",
             "created_at": utc_now_iso(),
             "data": {"task_id": "selftest-task", "type": "text_to_model",
                      "status": "success", "credits_consumed": 30.0,
                      "cost_amount": "2.10", "currency": "CNY",
                      "output": {"model_url": "https://cdn.tripo3d.com/output/selftest.glb"}}}
    body = json.dumps(event).encode("utf-8")
    t = str(int(time.time()))
    sig = hmac.new(secret.encode(), t.encode() + b"." + body, hashlib.sha256).hexdigest()
    url = f"http://127.0.0.1:{port}/tripo-webhook"

    def post(headers):
        req = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode())

    good = {"Tripo-Webhook-Signature": f"t={t},v1={sig}",
            "Tripo-Webhook-Delivery": "delivery-selftest-1",
            "Tripo-Webhook-Event": "task.completed"}
    try:
        s1, r1 = post(good)
        assert s1 == 200 and r1.get("ok"), (s1, r1)
        s2, r2 = post(good)                      # replay → dedup, no second line
        assert s2 == 200 and r2.get("dedup"), (s2, r2)
        bad = dict(good, **{"Tripo-Webhook-Signature": f"t={t},v1={'0'*64}",
                            "Tripo-Webhook-Delivery": "delivery-selftest-2"})
        s3, _ = post(bad)
        assert s3 == 401, s3
        old = str(int(time.time()) - TIME_WINDOW_S - 60)
        old_sig = hmac.new(secret.encode(), old.encode() + b"." + body, hashlib.sha256).hexdigest()
        s4, _ = post(dict(good, **{"Tripo-Webhook-Signature": f"t={old},v1={old_sig}",
                                   "Tripo-Webhook-Delivery": "delivery-selftest-3"}))
        assert s4 == 401, s4                     # replay window
        with open(ledger_path, encoding="utf-8") as f:
            lines = [json.loads(x) for x in f if x.strip()]
        assert len(lines) == 1, lines
        row = lines[0]
        assert row["kind"] == "账单" and row["basis"] == "actual"
        assert row["cost"] == {"currency": "CNY", "amount": 2.1, "credits": 30.0}, row["cost"]
        print("SELFTEST PASS: verify+dedup+time-window+ledger(账单 cost_amount/currency) OK")
        print(json.dumps(row, ensure_ascii=False))
        return 0
    finally:
        srv.shutdown()
        srv.server_close()
        if os.path.exists(ledger_path):
            os.remove(ledger_path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Tripo webhook 接收端（验签+去重+台账 kind=账单）")
    ap.add_argument("--selftest", action="store_true", help="本机自测（合成签名载荷，无需凭据）")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--ledger", help="台账 jsonl 路径")
    ap.add_argument("--seat", default="s16")
    ap.add_argument("--card", default="K-55")
    ap.add_argument("--due", default="D55")
    ap.add_argument("--child-sess", default=os.environ.get("AGENT_SESSION_ID", "unknown"))
    ap.add_argument("--batch-id", default="tripo-webhook")
    ap.add_argument("--credits-account", default="tripo-main")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    secret = os.environ.get("TRIPO_WEBHOOK_SECRET", "")
    if not secret:
        print("缺少 TRIPO_WEBHOOK_SECRET（whsec_…，控制台添加端点时仅显示一次）", file=sys.stderr)
        return 2
    if not args.ledger:
        print("--ledger 必填", file=sys.stderr)
        return 2
    recv = Receiver(secret, args)
    srv = make_server(recv, args.host, args.port)
    print(f"listening {args.host}:{args.port} → ledger {args.ledger}", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())