"""audit_check.py — read-only ledger audit (K-55 / D55, 司需 seq884).

Detects four classes:
  1. orphan artifacts : model/texture artifacts under --artifacts-root with NO ledger line
                        referencing them (by repo-relative path or sha256)
  2. orphan calls     : ledger lines whose artifact_ref resolves to nothing in the repo
                        (path missing / sha not found); "none" is valid
  3. running instances: platform-side running instances with no shutdown ledger line
                        (needs read-only creds env; skipped with a note when absent)
  4. missing card     : ledger lines without a non-empty `card` field

Usage:
  python scripts/cloudgpu/audit_check.py --ledger build-nprcheck/s15/ledger.jsonl \
      [--artifacts-root build-nprcheck] [--repo-root .] [--json]

Exit codes: 0 = clean, 1 = findings, 2 = usage/IO error.
STRICTLY read-only: no file writes, no platform write calls.
Design doc: docs/architecture/cloud-gpu-automation.md §7/§8/§11.
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (LEDGER_REQUIRED_FIELDS, SHUTDOWN_ENDPOINT_MARKERS)

# Candidate paid-artifact formats (3D outputs + baked textures). Scripts/npz excluded.
ARTIFACT_EXTS = {".glb", ".gltf", ".fbx", ".vrm", ".obj", ".usd", ".usdz", ".usda",
                 ".png", ".webp", ".jpg", ".jpeg"}
HEX40 = re.compile(r"^[0-9a-fA-F]{40}$")
HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
PR_REF = re.compile(r"^(PR\s*#?|pr/|#)\d+$", re.IGNORECASE)


def load_ledger(path):
    rows, parse_errors = [], []
    with open(path, "r", encoding="utf-8") as f:
        for i, raw in enumerate(f, 1):
            if not raw.strip():
                continue
            try:
                rows.append((i, json.loads(raw)))
            except json.JSONDecodeError as e:
                parse_errors.append({"line": i, "error": str(e)})
    return rows, parse_errors


def norm_path(p):
    return os.path.normcase(os.path.normpath(p)).replace("\\", "/")


def scan_artifacts(root):
    out = []
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if os.path.splitext(name)[1].lower() in ARTIFACT_EXTS:
                out.append(os.path.join(dirpath, name))
    return out


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_object_exists(repo_root, sha):
    try:
        r = subprocess.run(["git", "-C", repo_root, "cat-file", "-e", sha + "^{object}"],
                           capture_output=True, timeout=15)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def check_orphan_calls(rows, repo_root, artifact_files, sha_cache):
    findings, warnings = [], []
    sha_refs = {r.get("artifact_ref", "").lower() for _, r in rows
                if HEX64.match(str(r.get("artifact_ref", "")))}
    if sha_refs:
        for p in artifact_files:
            sha_cache.setdefault(file_sha256(p), p)
    for ln, row in rows:
        ref = str(row.get("artifact_ref", "")).strip()
        if ref == "none":
            continue
        if not ref:
            findings.append({"line": ln, "ref": ref, "reason": "artifact_ref 为空（无产物应写 none）"})
            continue
        if HEX64.match(ref):
            if ref.lower() not in sha_cache:
                findings.append({"line": ln, "ref": ref, "reason": "sha256 在产物树中无匹配文件"})
            continue
        if HEX40.match(ref):
            if not git_object_exists(repo_root, ref):
                findings.append({"line": ln, "ref": ref, "reason": "git 对象库中无此 SHA"})
            continue
        if PR_REF.match(ref):
            warnings.append({"line": ln, "ref": ref, "reason": "PR 引用本地不可验证（需 GitHub 侧核对）"})
            continue
        cand = ref if os.path.isabs(ref) else os.path.join(repo_root, ref)
        if not os.path.exists(cand):
            findings.append({"line": ln, "ref": ref, "reason": "仓内路径不存在"})
    return findings, warnings


def check_orphan_artifacts(rows, repo_root, artifact_files, sha_cache):
    refs = {norm_path(str(r.get("artifact_ref", ""))) for _, r in rows}
    sha_refs = {str(r.get("artifact_ref", "")).lower() for _, r in rows}
    findings = []
    for p in artifact_files:
        rel = norm_path(os.path.relpath(p, repo_root))
        absn = norm_path(os.path.abspath(p))
        if rel in refs or absn in refs or any(rel.endswith(r) for r in refs if r and r != "none"):
            continue
        sha = file_sha256(p)
        sha_cache.setdefault(sha, p)
        if sha.lower() in sha_refs:
            continue
        findings.append({"artifact": os.path.relpath(p, repo_root),
                         "reason": "产物无台账行覆盖（无台账视为违规）"})
    return findings


def check_missing_card(rows):
    findings, schema_warnings = [], []
    for ln, row in rows:
        card = str(row.get("card", "") or "").strip()
        if not card:
            findings.append({"line": ln, "reason": "缺 card 字段（K-xx）"})
        elif not re.match(r"^K-\d+$", card):
            schema_warnings.append({"line": ln, "reason": f"card 格式非 K-xx: {card}"})
        missing = [f for f in LEDGER_REQUIRED_FIELDS
                   if f != "card" and (f not in row or row[f] in (None, ""))]
        if missing:
            schema_warnings.append({"line": ln, "reason": "缺必填字段: " + ",".join(missing)})
    return findings, schema_warnings


def line_mentions(row, resource_id):
    return str(resource_id) in json.dumps(row, ensure_ascii=False)


def is_shutdown_line(row):
    ep = str(row.get("endpoint", "")).lower()
    return any(m in ep for m in SHUTDOWN_ENDPOINT_MARKERS)


def check_running_instances(rows):
    """Class 3. Uses read-only platform APIs when creds exist; otherwise skipped."""
    findings, notes = [], []
    checked_any = False

    if os.environ.get("AUTODL_TOKEN"):
        checked_any = True
        try:
            from autodl import AutoDLAdapter
            data = AutoDLAdapter().list_instances(page_size=100).get("data", {})
            for inst in data.get("list", []):
                if inst.get("status") == "running":
                    iid = inst.get("uuid")
                    if not any(is_shutdown_line(r) and line_mentions(r, iid) for _, r in rows):
                        findings.append({"platform": "autodl", "id": iid,
                                         "reason": "平台侧 running 而台账无对机关机行"})
        except Exception as e:
            notes.append(f"autodl 查询失败（跳过该平台）: {e}")

    if os.environ.get("MATPOOL_TOKEN"):
        checked_any = True
        try:
            from matpool import MatpoolAdapter
            stats = MatpoolAdapter().status().get("stats", {})
            running = stats.get("details", {}).get("Running", {}).get("jobIDs", []) or []
            for jid in running:
                if not any(is_shutdown_line(r) and line_mentions(r, jid) for _, r in rows):
                    findings.append({"platform": "matpool", "id": jid,
                                     "reason": "平台侧 running 而台账无对机关机/取消行"})
        except Exception as e:
            notes.append(f"matpool 查询失败（跳过该平台）: {e}")

    if os.environ.get("ALIBABA_CLOUD_ACCESS_KEY_ID") and os.environ.get("ALIBABA_CLOUD_ACCESS_KEY_SECRET"):
        checked_any = True
        try:
            from aliyun import AliyunAdapter
            for inst in AliyunAdapter().running_instances():
                if not any(is_shutdown_line(r) and line_mentions(r, inst["id"]) for _, r in rows):
                    findings.append({"platform": "aliyun", "id": inst["id"],
                                     "reason": "平台侧 Running 而台账无对机关机行"})
        except Exception as e:
            notes.append(f"aliyun 查询失败（跳过该平台）: {e}")

    if not checked_any:
        notes.append("跳过③未关机实例检查：无平台只读凭据 env"
                     "（AUTODL_TOKEN / MATPOOL_TOKEN / ALIBABA_CLOUD_ACCESS_KEY_ID+SECRET）")
    return findings, notes


def main(argv=None):
    ap = argparse.ArgumentParser(description="云 GPU 台账只读四类校验（K-55）")
    ap.add_argument("--ledger", required=True, help="台账 jsonl 路径")
    ap.add_argument("--artifacts-root", default="build-nprcheck",
                    help="产物扫描根目录（默认 build-nprcheck）")
    ap.add_argument("--repo-root", default=".", help="仓库根（路径/git 对象解析基准）")
    ap.add_argument("--json", action="store_true", help="机器可读输出")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.ledger):
        print(f"台账不存在: {args.ledger}", file=sys.stderr)
        return 2
    repo_root = os.path.abspath(args.repo_root)
    rows, parse_errors = load_ledger(args.ledger)

    artifact_files = []
    if os.path.isdir(args.artifacts_root):
        artifact_files = scan_artifacts(args.artifacts_root)
    sha_cache = {}

    orphan_calls, ref_warnings = check_orphan_calls(rows, repo_root, artifact_files, sha_cache)
    orphan_artifacts = check_orphan_artifacts(rows, repo_root, artifact_files, sha_cache)
    missing_card, schema_warnings = check_missing_card(rows)
    running, notes = check_running_instances(rows)

    result = {
        "ledger": args.ledger, "lines": len(rows),
        "findings": {
            "1_orphan_artifacts": orphan_artifacts,
            "2_orphan_calls": orphan_calls,
            "3_running_without_shutdown": running,
            "4_missing_card": missing_card,
        },
        "parse_errors": parse_errors,
        "warnings": ref_warnings + schema_warnings,
        "notes": notes + ([] if os.path.isdir(args.artifacts_root)
                          else [f"产物根目录不存在，①类未扫描: {args.artifacts_root}"]),
    }
    n_findings = sum(len(v) for v in result["findings"].values()) + len(parse_errors)

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"台账 {args.ledger}: {len(rows)} 行")
        titles = {"1_orphan_artifacts": "① 孤儿产物（有产物无台账行）",
                  "2_orphan_calls": "② 孤儿调用（台账无仓内可指对象）",
                  "3_running_without_shutdown": "③ 未关机实例（平台 running 无关机行）",
                  "4_missing_card": "④ 缺 card 字段"}
        for key, title in titles.items():
            items = result["findings"][key]
            print(f"{title}: {len(items)}")
            for it in items:
                print("   -", json.dumps(it, ensure_ascii=False))
        for pe in parse_errors:
            print(f"   ! 行 {pe['line']} JSON 解析失败: {pe['error']}")
        for w in result["warnings"]:
            print(f"   ~ 警告 行 {w['line']}: {w['reason']}")
        for n in result["notes"]:
            print("   ·", n)
        print("结论:", "有检出（违规/待处置）" if n_findings else "干净")
    return 1 if n_findings else 0


if __name__ == "__main__":
    sys.exit(main())