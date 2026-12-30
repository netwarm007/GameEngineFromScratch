# -*- coding: utf-8 -*-
"""K-47 artifact versioning (返工11 追加项; 用户 22:15 裁定, review N7 同案).

Problem: the pipeline wrote every artifact (flatpipe-<view>.png,
qc-<view>.json, report.json, maskgate-formal.json ...) in place, so after a
few rounds nobody could tell which version a file was, what input produced it,
or whether it passed its gate.

Design choice — **archive before overwrite** (not runid-suffixed file names +
a "current" pointer):

1. Downstream scripts read the canonical names (flatpipe_orthof.make_compare,
   detail_orthof_enhance2, the QC consumers). Renaming outputs would force every
   consumer to resolve a pointer in the same change; archiving keeps the
   contract stable and is a strictly smaller diff.
2. Symlinked "current" pointers are unreliable on Windows without developer
   mode / elevated privileges; a manifest pointer has the same rewiring cost as
   renaming.
3. refs/ already keeps history under _archive/ (superseded-inputs,
   legacy-chain, old-outputs), so _archive/versions/<runid>/ is the same
   convention the repo already uses.

Every artifact additionally gets a same-frame sidecar `<artifact>.run.json`
answering "which version is this, what input produced it, did it pass":

    {runid, ts_utc, artifact, thresholds_sha256,
     input:{path, content_sha256}, gate:{...}, archived_previous:{...}}

runid = UTC timestamp + 6 hex of sha256(thresholds.yaml) — the config
fingerprint, so two runs cannot be confused when the contract file changed.
"""
import hashlib
import json
import os
import shutil
import time

HERE = os.path.dirname(os.path.abspath(__file__))
_YAML = os.path.join(HERE, "thresholds.yaml")
_RUNID = None


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def thresholds_sha256():
    return sha256_file(_YAML) if os.path.exists(_YAML) else "missing"


def run_id():
    """UTC timestamp + config fingerprint (cached for the process lifetime)."""
    global _RUNID
    if _RUNID is None:
        ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        _RUNID = "%s-%s" % (ts, thresholds_sha256()[:6])
    return _RUNID


def stage(path, runid=None):
    """Move an existing artifact of this name into
    <dir>/_archive/versions/<runid>/ before it is overwritten.
    Returns the archived path (relative to the artifact dir), or None."""
    if not os.path.exists(path):
        return None
    runid = runid or run_id()
    root = os.path.join(os.path.dirname(path), "_archive", "versions", runid)
    os.makedirs(root, exist_ok=True)
    dst = os.path.join(root, os.path.basename(path))
    n = 1
    while os.path.exists(dst):                     # same-second collisions
        dst = os.path.join(root, "%d-%s" % (n, os.path.basename(path)))
        n += 1
    shutil.move(path, dst)
    return os.path.relpath(dst, os.path.dirname(path)).replace("\\", "/")


def sidecar(path, **meta):
    """Write <path>.run.json in the same frame as the artifact write."""
    doc = {"runid": run_id(),
           "ts_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "artifact": os.path.basename(path),
           "thresholds_sha256": thresholds_sha256()}
    doc.update(meta)
    out = path + ".run.json"
    json.dump(doc, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return out


def publish(path, meta, runid=None):
    """stage() + sidecar() helper for a single artifact."""
    archived = stage(path, runid)
    meta = dict(meta or {})
    if archived:
        meta["archived_previous"] = archived
    return archived, meta
