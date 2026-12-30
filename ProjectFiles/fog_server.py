"""Fog node: classify, encrypt, index, and retrieve medical records."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import hmac
import io
import json
import logging
import os
import re
import ssl
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pandas as pd
from cryptography.exceptions import InvalidTag
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from adaptive_crypto import AdaptiveCrypto


BASE_DIR = Path(__file__).resolve().parent
CERT_FILE = BASE_DIR / "certs" / "cert.pem"
INDEX_FILE = BASE_DIR / "fog_storage" / "fog_index.json"
AUDIT_FILE = BASE_DIR / "fog_storage" / "fog_audit.jsonl"
MODEL_FILE = BASE_DIR / "trained_random_forest_model.joblib"
ENCODERS_FILE = BASE_DIR / "fitted_encoders.joblib"
CLOUD_URL = "https://localhost:8002"
FOG_CLOUD_TOKEN = os.environ.get("FOG_CLOUD_TOKEN", "")
TOKEN = FOG_CLOUD_TOKEN
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_RECORDS_PER_UPLOAD = 250
INDEX_FILE.parent.mkdir(parents=True, exist_ok=True)
if len(FOG_CLOUD_TOKEN) < 32:
    raise RuntimeError("Set FOG_CLOUD_TOKEN to the same random value used by cloud_server.")
if not CERT_FILE.is_file():
    raise RuntimeError(f"TLS certificate not found: {CERT_FILE}")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fog")
app = FastAPI(title="Fog Node", docs_url=None, redoc_url=None)
crypto = AdaptiveCrypto()
index_lock = asyncio.Lock()
tls_context = ssl.create_default_context(cafile=str(CERT_FILE))


class UploadRequest(BaseModel):
    filename: str
    format: str
    content: str


def compute_header_hmac(header: dict, token: str) -> str:
    canonical_bytes = json.dumps(header, sort_keys=True, separators=(',', ':')).encode('utf-8')
    return hmac.new(token.encode('utf-8'), canonical_bytes, hashlib.sha256).hexdigest()


def _load_classifier() -> tuple[Any | None, dict[str, Any] | None]:
    if not MODEL_FILE.is_file() or not ENCODERS_FILE.is_file():
        logger.warning("Model artifacts not found; conservative sensitivity fallback is enabled.")
        return None, None
    # Joblib artifacts must be trusted: loading a modified artifact can execute code.
    model = joblib.load(MODEL_FILE)
    encoders = joblib.load(ENCODERS_FILE)
    required = {
        "numeric_imputer",
        "categorical_imputer",
        "target_encoder",
        "numeric_columns",
        "categorical_columns",
        "feature_names",
    }
    if not isinstance(encoders, dict) or not required.issubset(encoders):
        raise ValueError(f"Encoder artifact is missing required fields: {ENCODERS_FILE}")
    return model, encoders


classifier, fitted_encoders = _load_classifier()


def _append_audit(entry: dict[str, Any]) -> None:
    event = {**entry, "logged_at_utc": datetime.now(timezone.utc).isoformat()}
    with AUDIT_FILE.open("a", encoding="utf-8") as audit:
        audit.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + "\n")


def _read_index() -> dict[str, dict[str, Any]]:
    if not INDEX_FILE.exists():
        return {}
    data = json.loads(INDEX_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Fog index must contain a JSON object: {INDEX_FILE}")
    return data


def _write_index(index: dict[str, dict[str, Any]]) -> None:
    temporary = INDEX_FILE.with_name(f".{INDEX_FILE.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as output:
            json.dump(index, output, sort_keys=True, indent=2, ensure_ascii=False)
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(INDEX_FILE)
    finally:
        temporary.unlink(missing_ok=True)


def _parse_upload(payload: UploadRequest) -> list[dict[str, Any]]:
    file_format = payload.format.lower().lstrip(".")
    if file_format == "csv":
        reader = csv.DictReader(io.StringIO(payload.content))
        if not reader.fieldnames or "patient_id" not in reader.fieldnames:
            raise HTTPException(status_code=400, detail="CSV must include a patient_id column.")
        records = list(reader)
    elif file_format == "json":
        try:
            parsed = json.loads(payload.content)
        except json.JSONDecodeError as error:
            raise HTTPException(status_code=400, detail="Uploaded JSON is invalid.") from error
        records = parsed if isinstance(parsed, list) else [parsed]
    else:
        raise HTTPException(status_code=400, detail="Only CSV and JSON uploads are supported.")

    if not records or len(records) > MAX_RECORDS_PER_UPLOAD:
        raise HTTPException(
            status_code=400,
            detail=f"Upload must contain between 1 and {MAX_RECORDS_PER_UPLOAD} records.",
        )
    if any(not isinstance(record, dict) for record in records):
        raise HTTPException(status_code=400, detail="Each uploaded record must be a JSON object.")
    patient_ids = []
    for record in records:
        value = record.get("patient_id")
        if value is None or not str(value).strip():
            raise HTTPException(status_code=400, detail="Every record must have a patient_id.")
        patient_ids.append(str(value).strip())
    if len(set(patient_ids)) != len(patient_ids):
        raise HTTPException(status_code=400, detail="An upload cannot contain duplicate patient_id values.")
    return records


def _model_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    if value is None:
        return "Unknown"
    return str(value)


def _classify(record: dict[str, Any]) -> tuple[int, str]:
    if classifier is None or fitted_encoders is None:
        return 1, "conservative-fallback"

    numeric_columns = fitted_encoders["numeric_columns"]
    categorical_columns = fitted_encoders["categorical_columns"]
    parts = []
    if numeric_columns:
        numeric = pd.DataFrame([{name: record.get(name) for name in numeric_columns}])
        for name in numeric_columns:
            numeric[name] = pd.to_numeric(numeric[name], errors="coerce")
        numeric_imputer = fitted_encoders["numeric_imputer"]
        if numeric_imputer is None:
            raise ValueError("Numeric training features exist but the numeric imputer is missing.")
        parts.append(numeric_imputer.transform(numeric))
    if categorical_columns:
        categorical = pd.DataFrame(
            [{name: _model_value(record.get(name)) for name in categorical_columns}]
        )
        categorical_imputer = fitted_encoders["categorical_imputer"]
        target_encoder = fitted_encoders["target_encoder"]
        if categorical_imputer is None or target_encoder is None:
            raise ValueError("Categorical training features are missing fitted encoders.")
        imputed = categorical_imputer.transform(categorical)
        parts.append(target_encoder.transform(imputed))
    if not parts:
        raise ValueError("The fitted model has no usable feature columns.")
    prediction = classifier.predict(np.hstack(parts))
    sensitivity_class = int(prediction[0])
    if sensitivity_class not in (0, 1):
        raise ValueError(f"Classifier returned unsupported class: {sensitivity_class}")
    return sensitivity_class, "random-forest"


async def _cloud_request(method: str, url: str, **kwargs: Any) -> httpx.Response:
    headers = kwargs.pop("headers", {})
    headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        async with httpx.AsyncClient(
            verify=tls_context,
            timeout=httpx.Timeout(20.0),
        ) as client:
            response = await client.request(method, url, headers=headers, **kwargs)
            response.raise_for_status()
            return response
    except httpx.HTTPStatusError as error:
        logger.error("Cloud returned HTTP %s for %s", error.response.status_code, url)
        raise HTTPException(
            status_code=502,
            detail=f"Cloud rejected the request with HTTP {error.response.status_code}.",
        ) from error
    except httpx.HTTPError as error:
        logger.exception("Unable to reach the cloud storage node.")
        raise HTTPException(
            status_code=502,
            detail="Cloud storage is unavailable; no Fog index update was made.",
        ) from error


@app.middleware("http")
async def limit_upload_size(request: Request, call_next):
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            too_large = int(content_length) > MAX_UPLOAD_BYTES
        except ValueError:
            return HTMLResponse("Invalid Content-Length.", status_code=400)
        if too_large:
            return HTMLResponse("Upload too large.", status_code=413)
    return await call_next(request)


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> str:
    return """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fog Node Dashboard</title><style>
body{font:15px system-ui;background:#f3f6fb;color:#17233b;margin:0;padding:32px}main{max-width:1180px;margin:auto}
h1{margin:0 0 4px}.muted{color:#62708a}.summary{display:grid;grid-template-columns:repeat(4,minmax(130px,1fr));gap:12px;margin:18px 0}
.metric{background:white;border:1px solid #dfe6f0;border-radius:12px;padding:14px}.metric strong{display:block;font-size:24px;margin-top:4px}
section{background:white;border:1px solid #dfe6f0;border-radius:12px;padding:20px;margin-top:18px}
.table-wrap{overflow-x:auto}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:11px 10px;border-bottom:1px solid #e8edf4}
th{color:#62708a;font-size:12px;text-transform:uppercase;letter-spacing:.04em}td{word-break:break-word}
.badge{display:inline-block;border-radius:999px;padding:5px 9px;font-size:12px;font-weight:700;white-space:nowrap}
.badge-normal{background:#dbeafe;color:#1d4ed8;border:1px solid #93c5fd}.badge-sensitive{background:#fee2e2;color:#9a3412;border:1px solid #fca5a5}
.badge-verified{background:#d1fae5;color:#047857;border:1px solid #6ee7b7}.badge-blocked{background:#991b1b;color:white;border:1px solid #7f1d1d}
.badge-ingest{background:#e0f2fe;color:#0369a1;border:1px solid #7dd3fc}.badge-other{background:#f1f5f9;color:#475569;border:1px solid #cbd5e1}
.anon{font-family:ui-monospace,monospace;font-size:12px}.time{text-align:right;font-variant-numeric:tabular-nums}
#logs{white-space:pre-wrap;font:12px ui-monospace,monospace}tbody tr:hover{background:#f8fafc}
@media(max-width:760px){body{padding:18px}.summary{grid-template-columns:repeat(2,minmax(130px,1fr))}section{padding:14px}}
</style></head><body><main><h1>Fog node</h1><div class="muted">Classification, policy, and cryptographic telemetry · refreshes every 2 seconds</div>
<div class="summary"><div class="metric">Ingestion<strong id="ingestCount">0</strong></div><div class="metric">Retrievals<strong id="retrieveCount">0</strong></div><div class="metric">Sensitive<strong id="sensitiveCount">0</strong></div><div class="metric">Blocked<strong id="blockedCount">0</strong></div></div>
<section><h2>Recent decisions</h2><div class="table-wrap"><table><thead><tr><th>Operation</th><th>Anonymous ID</th><th>Status / Class</th><th>Policy</th><th>Timestamp (UTC)</th><th>Latency</th></tr></thead>
<tbody id="events"><tr><td colspan="6">Loading…</td></tr></tbody></table></div></section>
<section><h2>Audit events</h2><div id="logs">Loading…</div></section></main>
<script>
function safeNumber(value,fallback=0){if(value===undefined||value===null||value==='')return fallback;const n=Number(value);return Number.isFinite(n)?n:fallback}
function safeText(value,fallback='-'){return value===undefined||value===null||String(value).trim()===''?fallback:String(value)}
function timestampText(e){if(e.timestamp_display) return e.timestamp_display;const n=safeNumber(e.timestamp_utc,null);if(n!==null){const d=new Date(n*1000);if(!Number.isNaN(d.getTime()))return d.toISOString().replace('.000Z','Z')}return safeText(e.logged_at_utc,'-')}
async function refresh(){try{const r=await fetch('/api/status');const d=await r.json();const events=Array.isArray(d.events)?d.events:[];
const b=document.getElementById('events');b.replaceChildren();
for(const e of events){const tr=document.createElement('tr');
const action=safeText(e.action,'UNKNOWN').toUpperCase();
const operation=safeText(e.operation,action.includes('ROLLBACK')||action.includes('BLOCKED')?'BLOCKED':action.includes('DECRYPT')||action.includes('RETRIEVE')?'RETRIEVE / DECRYPT':action.includes('ENCRYPT')||action.includes('CLASSIFIED')?'INGEST / ENCRYPT':'ACTIVITY');
const policy=safeText(e.policy_code,'-');
let status=safeText(e.status,safeText(e.classification,'-'));
if(status==='-'||status==='None'||status===null||status===undefined)status=policy==='HYB-02'?'Sensitive':policy==='STD-01'?'Normal':'Activity';
const blocked=action.includes('BLOCKED')||action.includes('ROLLBACK')||action.includes('INVALIDTAG')||status.toUpperCase().includes('BLOCKED');
const verified=action.includes('RETRIEVE')||action.includes('DECRYPT')||status.toUpperCase().includes('VERIFIED');
const latency=safeNumber(e.latency_ms,e.action==='record_decrypted'?safeNumber(e.decryption_ms,0):safeNumber(e.decrypt_ms,0));
const badgeClass=blocked?'badge-blocked':verified?'badge-verified':policy==='HYB-02'?'badge-sensitive':policy==='STD-01'?'badge-normal':operation.includes('INGEST')?'badge-ingest':'badge-other';
const badgeStatus=blocked?'BLOCKED':verified?(status==='-'?'Decrypted · Verified':status):policy==='HYB-02'?'Sensitive · HYB-02':policy==='STD-01'?'Normal · STD-01':safeText(status,'Activity');
const values=[operation,safeText(e.anon_record_id,'-'),badgeStatus,policy,timestampText(e),latency.toFixed(2)+' ms'];
for(let i=0;i<values.length;i++){const td=document.createElement('td');if(i===2){const span=document.createElement('span');span.className='badge '+badgeClass;span.textContent=badgeStatus;td.appendChild(span)}else if(i===1){td.className='anon';td.textContent=values[i]}else td.textContent=values[i];if(i===5)td.className='time';tr.appendChild(td)}b.appendChild(tr)}
if(!events.length){const tr=document.createElement('tr'),td=document.createElement('td');td.colSpan=6;td.textContent='No decisions yet';tr.appendChild(td);b.appendChild(tr)}
document.getElementById('ingestCount').textContent=events.filter(e=>{const a=safeText(e.action,'').toLowerCase();return a.includes('classified')||a.includes('encrypt')||safeText(e.operation,'').toUpperCase().includes('INGEST')}).length;
document.getElementById('retrieveCount').textContent=events.filter(e=>{const a=safeText(e.action,'').toLowerCase();return a.includes('retrieve')||a.includes('decrypt')||safeText(e.operation,'').toUpperCase().includes('RETRIEVE')}).length;
document.getElementById('sensitiveCount').textContent=events.filter(e=>e.policy_code==='HYB-02').length;
document.getElementById('blockedCount').textContent=events.filter(e=>{const a=safeText(e.action,'').toLowerCase();const s=safeText(e.status,'').toLowerCase();return a.includes('block')||a.includes('rollback')||a.includes('invalidtag')||s.includes('block')}).length;
document.getElementById('logs').textContent=events.map(e=>JSON.stringify(e)).join('\\n')||'No audit events';
}catch(e){document.getElementById('logs').textContent='Dashboard refresh failed: '+String(e)}}refresh();setInterval(refresh,2000);
</script></body></html>"""


@app.get("/api/status")
async def status() -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    if AUDIT_FILE.exists():
        events = [
            json.loads(line)
            for line in AUDIT_FILE.read_text(encoding="utf-8").splitlines()[-100:]
        ]
    return {"events": events}


@app.post("/api/upload")
async def upload(payload: UploadRequest) -> dict[str, Any]:
    if len(payload.content.encode("utf-8")) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload is too large.")
    records = _parse_upload(payload)
    results = []

    async with index_lock:
        index = _read_index()
        for record in records:
            patient_id = str(record["patient_id"]).strip()
            sensitivity_class, classifier_source = _classify(record)
            anon_id = crypto.anonymize_patient_id(patient_id)
            previous = index.get(patient_id, {})
            timestamp = max(int(time.time()), int(previous.get("last_timestamp_utc", 0)) + 1)
            if timestamp - int(time.time()) > 30:
                raise HTTPException(
                    status_code=409,
                    detail="A new monotonic timestamp would exceed the cloud freshness window.",
                )
            envelope, crypto_metrics = crypto.encrypt_record(
                patient_id,
                record,
                sensitivity_class,
                timestamp_utc=timestamp,
            )
            try:
                header_dict = envelope["header"]
                sig = compute_header_hmac(header_dict, FOG_CLOUD_TOKEN)
                cloud_result = await _cloud_request(
                    "POST",
                    f"{CLOUD_URL}/api/records",
                    json=envelope,
                    headers={"X-Header-Signature": sig},
                )
            except HTTPException as error:
                _append_audit(
                    {
                        "action": "cloud_store_failed",
                        "operation": "BLOCKED",
                        "status": "BLOCKED",
                        "anon_record_id": anon_id,
                        "policy_code": envelope["header"]["policy_code"],
                        "timestamp_utc": timestamp,
                        "timestamp_display": datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
                        "latency_ms": 0.0,
                        "detail": error.detail,
                    }
                )
                raise

            index[patient_id] = {
                "anon_record_id": anon_id,
                "last_timestamp_utc": timestamp,
            }
            _write_index(index)
            result = {
                "patient_id": patient_id,
                "anon_record_id": anon_id,
                "sensitivity_class": sensitivity_class,
                "classifier_source": classifier_source,
                "policy_code": envelope["header"]["policy_code"],
                "timestamp_utc": timestamp,
                "encryption_ms": crypto_metrics["encryption_ms"],
                "cloud_stored": cloud_result.json().get("stored", False),
            }
            _append_audit(
                {
                    "action": "classified_and_encrypted",
                    "operation": "INGEST / ENCRYPT",
                    "status": "Sensitive · HYB-02" if envelope["header"]["policy_code"] == "HYB-02" else "Normal · STD-01",
                    "policy_code": envelope["header"]["policy_code"],
                    "latency_ms": round(float(crypto_metrics["encryption_ms"]), 2),
                    "timestamp_display": datetime.fromtimestamp(timestamp, timezone.utc).isoformat(),
                    **{key: value for key, value in result.items() if key != "patient_id"},
                }
            )
            results.append(result)
    return {"records": results}


@app.get("/api/records")
async def retrieve_record(patient_id: str) -> dict[str, Any]:
    patient_id = patient_id.strip()
    if not patient_id:
        raise HTTPException(status_code=400, detail="patient_id is required.")
    async with index_lock:
        index = _read_index()
        entry = index.get(patient_id)
    if entry is None:
        _append_audit(
            {
                "action": "retrieval_not_found_blocked",
                "operation": "BLOCKED",
                "status": "BLOCKED · Record Not Found",
                "anon_record_id": "",
                "policy_code": "",
                "timestamp_utc": None,
                "timestamp_display": datetime.now(timezone.utc).isoformat(),
                "latency_ms": 0.0,
            }
        )
        raise HTTPException(status_code=404, detail="Patient record not found in the Fog index.")
    if (
        not isinstance(entry, dict)
        or not isinstance(entry.get("anon_record_id"), str)
        or re.fullmatch(r"[0-9a-f]{64}", entry["anon_record_id"]) is None
        or not isinstance(entry.get("last_timestamp_utc"), int)
        or isinstance(entry.get("last_timestamp_utc"), bool)
    ):
        raise ValueError(f"Invalid Fog index entry for patient_id {patient_id!r}")

    response = await _cloud_request(
        "GET",
        f"{CLOUD_URL}/api/records/{entry['anon_record_id']}",
    )
    envelope = response.json()
    header = envelope.get("header", {})
    if header.get("anon_record_id") != entry["anon_record_id"]:
        _append_audit(
            {
                "action": "identifier_mismatch_blocked",
                "operation": "BLOCKED",
                "status": "BLOCKED · Identifier Mismatch",
                "anon_record_id": entry["anon_record_id"],
                "policy_code": header.get("policy_code"),
                "timestamp_utc": header.get("timestamp_utc"),
                "timestamp_display": datetime.now(timezone.utc).isoformat(),
                "latency_ms": 0.0,
            }
        )
        raise HTTPException(status_code=409, detail="Cloud record identifier does not match Fog index.")
    if header.get("timestamp_utc") != entry["last_timestamp_utc"]:
        _append_audit(
            {
                "action": "anti_rollback_rejected",
                "operation": "BLOCKED",
                "status": "BLOCKED · Anti-Rollback",
                "anon_record_id": entry["anon_record_id"],
                "policy_code": header.get("policy_code"),
                "timestamp_utc": header.get("timestamp_utc"),
                "timestamp_display": datetime.now(timezone.utc).isoformat(),
                "latency_ms": 0.0,
                "expected_timestamp_utc": entry["last_timestamp_utc"],
                "received_timestamp_utc": header.get("timestamp_utc"),
            }
        )
        raise HTTPException(status_code=409, detail="Anti-rollback check failed.")

    start_time = time.perf_counter()
    try:
        record, decrypt_metrics = crypto.decrypt_record(envelope, expected_patient_id=patient_id)
    except InvalidTag:
        decrypt_ms = round((time.perf_counter() - start_time) * 1000, 2)
        _append_audit(
            {
                "action": "invalid_tag_blocked",
                "operation": "BLOCKED",
                "status": "BLOCKED · InvalidTag",
                "anon_record_id": entry["anon_record_id"],
                "policy_code": header.get("policy_code"),
                "timestamp_utc": entry["last_timestamp_utc"],
                "timestamp_display": datetime.fromtimestamp(entry["last_timestamp_utc"], timezone.utc).isoformat(),
                "latency_ms": decrypt_ms,
                "decrypt_ms": decrypt_ms,
                "detail": "AES-256-GCM authentication failed.",
            }
        )
        raise
    decrypt_ms = round((time.perf_counter() - start_time) * 1000, 2)
    policy_code = str(header.get("policy_code") or "")
    if policy_code == "HYB-02":
        verified_status = "Decrypted · HYB-02 (Sensitive)"
    elif policy_code == "STD-01":
        verified_status = "Decrypted · STD-01 (Normal)"
    else:
        verified_status = "Decrypted · Verified"
    _append_audit(
        {
            "action": "record_decrypted",
            "operation": "RETRIEVE / DECRYPT",
            "status": verified_status,
            "anon_record_id": entry["anon_record_id"],
            "policy_code": policy_code,
            "timestamp_utc": entry["last_timestamp_utc"],
            "timestamp_display": datetime.fromtimestamp(entry["last_timestamp_utc"], timezone.utc).isoformat(),
            "latency_ms": decrypt_ms,
            "decrypt_ms": decrypt_ms,
            **decrypt_metrics,
        }
    )
    return {
        "patient_id": patient_id,
        "record": record,
        "anon_record_id": entry["anon_record_id"],
        "timestamp_utc": entry["last_timestamp_utc"],
        "policy_code": header["policy_code"],
        **decrypt_metrics,
    }
