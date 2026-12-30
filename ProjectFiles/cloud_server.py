"""Blind HTTPS storage node. Bind to localhost for this development simulation."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse


BASE_DIR = Path(__file__).resolve().parent
CLOUD_STORAGE = BASE_DIR / "cloud_storage"
AUDIT_FILE = CLOUD_STORAGE / "cloud_audit.jsonl"
CLOUD_STORAGE.mkdir(parents=True, exist_ok=True)
MAX_PACKAGE_BYTES = 20 * 1024 * 1024
FRESHNESS_WINDOW_SECONDS = 30
FOG_CLOUD_TOKEN = os.environ.get("FOG_CLOUD_TOKEN", "")
TOKEN = FOG_CLOUD_TOKEN
if len(FOG_CLOUD_TOKEN) < 32:
    raise RuntimeError("Set FOG_CLOUD_TOKEN to a random value of at least 32 characters.")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("cloud")
app = FastAPI(title="Fog-Cloud Blind Storage", docs_url=None, redoc_url=None)


def compute_header_hmac(header: dict, token: str) -> str:
    canonical_bytes = json.dumps(header, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hmac.new(token.encode('utf-8'), canonical_bytes, hashlib.sha256).hexdigest()


def _append_audit(action: str, anon_record_id: str, timestamp_utc: int | None) -> None:
    entry = {
        "action": action,
        "anon_record_id": anon_record_id,
        "timestamp_utc": timestamp_utc,
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with AUDIT_FILE.open("a", encoding="utf-8") as audit:
        audit.write(json.dumps(entry, sort_keys=True) + "\n")


def _validate_package(package: dict[str, Any]) -> tuple[str, int]:
    if set(package) != {"header", "ciphertext_b64"}:
        raise HTTPException(status_code=400, detail="Invalid encrypted package structure.")
    header = package.get("header")
    if not isinstance(header, dict):
        raise HTTPException(status_code=400, detail="Encrypted package header must be an object.")
    anon_id = header.get("anon_record_id")
    if not isinstance(anon_id, str) or re.fullmatch(r"[0-9a-f]{64}", anon_id) is None:
        raise HTTPException(status_code=400, detail="Invalid anonymous record identifier.")
    timestamp = header.get("timestamp_utc")
    if not isinstance(timestamp, int) or isinstance(timestamp, bool):
        raise HTTPException(status_code=400, detail="timestamp_utc must be an integer.")
    if abs(int(time.time()) - timestamp) > FRESHNESS_WINDOW_SECONDS:
        _append_audit("rejected_stale", anon_id, timestamp)
        raise HTTPException(status_code=409, detail="Package is outside the 30-second freshness window.")
    if header.get("policy_code") not in {"STD-01", "HYB-02"}:
        raise HTTPException(status_code=400, detail="Unsupported policy code.")
    if not isinstance(header.get("key_version"), str):
        raise HTTPException(status_code=400, detail="Missing key version.")
    try:
        nonce = bytes.fromhex(header["iv_nonce"])
        tag = bytes.fromhex(header["auth_tag"])
        base64.b64decode(package["ciphertext_b64"], validate=True)
    except (KeyError, TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail="Malformed encrypted package encoding.") from error
    if len(nonce) != 12 or len(tag) != 16:
        raise HTTPException(status_code=400, detail="Invalid AES-GCM nonce or authentication tag.")
    return anon_id, timestamp


def _authorize(authorization: str | None) -> None:
    expected = f"Bearer {TOKEN}"
    if authorization is None or not hmac.compare_digest(
        authorization.encode("utf-8"), expected.encode("utf-8")
    ):
        raise HTTPException(status_code=401, detail="Fog node authentication required.")


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            too_large = int(content_length) > MAX_PACKAGE_BYTES
        except ValueError:
            return HTMLResponse("Invalid Content-Length.", status_code=400)
        if too_large:
            return HTMLResponse("Request too large.", status_code=413)
    return await call_next(request)


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    return """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Cloud Storage</title><style>
body{font:15px system-ui;background:#f3f6fb;color:#17233b;margin:0;padding:32px}
main{max-width:1050px;margin:auto}h1{margin-bottom:4px}.muted{color:#62708a}
section{background:white;border:1px solid #dfe6f0;border-radius:12px;padding:20px;margin-top:18px}
table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #e8edf4}
code{word-break:break-all}#logs{white-space:pre-wrap;font:12px ui-monospace,monospace}
</style></head><body><main><h1>Cloud blind storage</h1>
<div class="muted">Encrypted packages only · refreshes every 2 seconds</div>
<section><h2>Stored packages</h2><table><thead><tr><th>Anonymous ID</th><th>Size</th><th>Updated (UTC)</th></tr></thead>
<tbody id="files"><tr><td colspan="3">Loading…</td></tr></tbody></table></section>
<section><h2>Recent audit events</h2><div id="logs">Loading…</div></section></main>
<script>
async function refresh(){try{const r=await fetch('/api/status');const d=await r.json();
const body=document.getElementById('files');body.replaceChildren();
for(const f of d.files){const tr=document.createElement('tr');for(const v of [f.anon_record_id,f.size_bytes+' bytes',f.updated_utc]){
const td=document.createElement('td');td.textContent=v;tr.appendChild(td)}body.appendChild(tr)}
if(!d.files.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=3;td.textContent='No packages yet';tr.appendChild(td);body.appendChild(tr)}
document.getElementById('logs').textContent=d.logs.map(x=>JSON.stringify(x)).join('\\n')||'No audit events';
}catch(e){document.getElementById('logs').textContent='Dashboard refresh failed: '+e}}
refresh();setInterval(refresh,2000);
</script></body></html>"""


@app.get("/api/status")
async def status() -> dict[str, Any]:
    files = []
    for path in sorted(CLOUD_STORAGE.glob("*.enc")):
        stat = path.stat()
        files.append(
            {
                "anon_record_id": path.stem,
                "size_bytes": stat.st_size,
                "updated_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
            }
        )
    logs: list[dict[str, Any]] = []
    if AUDIT_FILE.exists():
        lines = AUDIT_FILE.read_text(encoding="utf-8").splitlines()[-50:]
        logs = [json.loads(line) for line in lines]
    return {"files": files, "logs": logs}


@app.post("/api/records", status_code=201)
async def store_record(
    package: dict[str, Any],
    authorization: str | None = Header(default=None),
    x_header_signature: str | None = Header(default=None, alias="X-Header-Signature"),
) -> dict[str, Any]:
    _authorize(authorization)
    size = len(json.dumps(package, separators=(",", ":")).encode("utf-8"))
    if size > MAX_PACKAGE_BYTES:
        raise HTTPException(status_code=413, detail="Encrypted package is too large.")

    if set(package) != {"header", "ciphertext_b64"}:
        raise HTTPException(status_code=400, detail="Invalid encrypted package structure.")
    incoming_header = package.get("header")
    if not isinstance(incoming_header, dict):
        raise HTTPException(status_code=400, detail="Encrypted package header must be an object.")

    anon_id = incoming_header.get("anon_record_id")
    timestamp = incoming_header.get("timestamp_utc")
    audit_anon_id = anon_id if isinstance(anon_id, str) else ""
    audit_timestamp = timestamp if isinstance(timestamp, int) and not isinstance(timestamp, bool) else None
    expected_sig = compute_header_hmac(incoming_header, FOG_CLOUD_TOKEN)
    if x_header_signature is None or not hmac.compare_digest(expected_sig, x_header_signature):
        _append_audit("rejected_header_signature", audit_anon_id, audit_timestamp)
        raise HTTPException(
            status_code=403,
            detail="Header Integrity Violation: Invalid X-Header-Signature",
        )

    anon_id, timestamp = _validate_package(package)
    destination = CLOUD_STORAGE / f"{anon_id}.enc"
    if destination.is_file():
        existing = json.loads(destination.read_text(encoding="utf-8"))
        existing_timestamp = existing.get("header", {}).get("timestamp_utc")
        if isinstance(existing_timestamp, int) and timestamp <= existing_timestamp:
            _append_audit("rejected_replay", anon_id, timestamp)
            raise HTTPException(
                status_code=409,
                detail="A package with this timestamp was already stored or is newer.",
            )
    temporary = CLOUD_STORAGE / f".{anon_id}.{secrets.token_hex(8)}.tmp"
    try:
        with temporary.open("x", encoding="utf-8") as encrypted_file:
            json.dump(package, encrypted_file, sort_keys=True)
            encrypted_file.flush()
            os.fsync(encrypted_file.fileno())
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    _append_audit("stored", anon_id, timestamp)
    logger.info("Stored encrypted package %s", anon_id)
    return {"stored": True, "anon_record_id": anon_id, "timestamp_utc": timestamp}


@app.get("/api/records/{anon_record_id}")
async def fetch_record(
    anon_record_id: str,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    _authorize(authorization)
    if re.fullmatch(r"[0-9a-f]{64}", anon_record_id) is None:
        raise HTTPException(status_code=400, detail="Invalid anonymous record identifier.")
    source = CLOUD_STORAGE / f"{anon_record_id}.enc"
    if not source.is_file():
        raise HTTPException(status_code=404, detail="Encrypted record not found.")
    package = json.loads(source.read_text(encoding="utf-8"))
    _append_audit("retrieved", anon_record_id, package["header"].get("timestamp_utc"))
    return package
