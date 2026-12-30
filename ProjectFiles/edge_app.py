"""HTTPS Edge UI and same-origin API proxy for the Fog node."""

from __future__ import annotations

import logging
import ssl
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel


BASE_DIR = Path(__file__).resolve().parent
CERT_FILE = BASE_DIR / "certs" / "cert.pem"
FOG_URL = "https://localhost:8001"
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
if not CERT_FILE.is_file():
    raise RuntimeError(f"TLS certificate not found: {CERT_FILE}")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("edge")
app = FastAPI(title="Edge Medical Records", docs_url=None, redoc_url=None)
tls_context = ssl.create_default_context(cafile=str(CERT_FILE))


class UploadRequest(BaseModel):
    filename: str
    format: str
    content: str


async def _fog_request(method: str, url: str, **kwargs: Any) -> httpx.Response:
    try:
        async with httpx.AsyncClient(
            verify=tls_context,
            timeout=httpx.Timeout(30.0),
        ) as client:
            response = await client.request(method, url, **kwargs)
            response.raise_for_status()
            return response
    except httpx.HTTPStatusError as error:
        try:
            detail = error.response.json().get("detail", "Fog request rejected.")
        except ValueError:
            detail = "Fog request rejected."
        raise HTTPException(status_code=error.response.status_code, detail=detail) from error
    except httpx.HTTPError as error:
        logger.exception("Unable to reach the Fog node.")
        raise HTTPException(
            status_code=502,
            detail="Fog node is unavailable; verify that its HTTPS server is running.",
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
async def home() -> str:
    return """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Medical Records Edge</title>
<style>
*{box-sizing:border-box}body{font:15px system-ui;background:#f3f6fb;color:#17233b;margin:0;padding:32px}
main{max-width:900px;margin:auto}h1{margin-bottom:4px}.muted{color:#62708a}
section{background:white;border:1px solid #dfe6f0;border-radius:12px;padding:22px;margin-top:18px}
label{display:block;font-weight:600;margin:12px 0 6px}input,button{font:inherit;padding:10px 12px;border:1px solid #cbd5e1;border-radius:7px}
input{width:100%;max-width:520px}button{background:#2454a6;color:white;border:0;cursor:pointer;margin-top:14px}
button:disabled{opacity:.55;cursor:wait}.row{display:flex;gap:12px;align-items:end;flex-wrap:wrap}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8fc;padding:14px;border-radius:8px;min-height:44px}
.status{color:#a12727;min-height:22px}
</style></head><body><main><h1>Medical Records Edge</h1>
<div class="muted">Secure upload and retrieval through the Fog node</div>
<section><h2>Upload CSV or JSON</h2><p class="muted">The file must include a patient_id in each record.</p>
<label for="file">Record file</label><input id="file" type="file" accept=".csv,.json,text/csv,application/json">
<button id="upload">Upload and encrypt</button><div id="uploadStatus" class="status"></div>
<h3>Classification and encryption telemetry</h3><pre id="telemetry">No upload yet.</pre></section>
<section><h2>Retrieve a record</h2><div class="row"><div style="flex:1;min-width:240px">
<label for="patient">Patient ID</label><input id="patient" autocomplete="off" placeholder="Enter patient_id"></div>
<button id="retrieve">Fetch and decrypt</button></div><div id="retrieveStatus" class="status"></div>
<h3>Decrypted record</h3><pre id="record">No record requested.</pre></section></main>
<script>
const uploadButton=document.getElementById('upload'),retrieveButton=document.getElementById('retrieve');
uploadButton.onclick=async()=>{const file=document.getElementById('file').files[0],status=document.getElementById('uploadStatus');
if(!file){status.textContent='Select a CSV or JSON file first.';return}uploadButton.disabled=true;status.textContent='Uploading…';
try{const ext=file.name.split('.').pop().toLowerCase();if(!['csv','json'].includes(ext))throw new Error('Choose a .csv or .json file.');
const response=await fetch('/api/upload',{method:'POST',headers:{'Content-Type':'application/json'},
body:JSON.stringify({filename:file.name,format:ext,content:await file.text()})});const data=await response.json();
if(!response.ok)throw new Error(data.detail||'Upload failed');document.getElementById('telemetry').textContent=JSON.stringify(data.records,null,2);status.textContent='Upload completed.'}
catch(e){status.textContent=String(e);document.getElementById('telemetry').textContent='No telemetry available.'}
finally{uploadButton.disabled=false}};
retrieveButton.onclick=async()=>{const patient=document.getElementById('patient').value.trim(),status=document.getElementById('retrieveStatus');
if(!patient){status.textContent='Enter a patient_id.';return}retrieveButton.disabled=true;status.textContent='Retrieving…';
try{const response=await fetch('/api/records?patient_id='+encodeURIComponent(patient));const data=await response.json();
if(!response.ok)throw new Error(data.detail||'Retrieval failed');document.getElementById('record').textContent=JSON.stringify(data.record,null,2);
status.textContent='Decrypted and verified. Policy '+data.policy_code+' · decryption '+Number(data.decryption_ms).toFixed(3)+' ms'}
catch(e){status.textContent=String(e);document.getElementById('record').textContent='No record returned.'}
finally{retrieveButton.disabled=false}};
</script></body></html>"""


@app.post("/api/upload")
async def upload(payload: UploadRequest) -> dict[str, Any]:
    if len(payload.content.encode("utf-8")) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Upload is too large.")
    response = await _fog_request(
        "POST",
        f"{FOG_URL}/api/upload",
        json=payload.model_dump(),
    )
    return response.json()


@app.get("/api/records")
async def retrieve(patient_id: str) -> dict[str, Any]:
    if not patient_id.strip():
        raise HTTPException(status_code=400, detail="patient_id is required.")
    response = await _fog_request(
        "GET",
        f"{FOG_URL}/api/records",
        params={"patient_id": patient_id},
    )
    return response.json()
