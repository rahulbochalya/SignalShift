"""Optional local API for the same model used in lab.html."""
import os
import hmac
from collections import deque
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from fastapi import Security
from drift import Monitor
import json
import math
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

data = json.loads(Path(__file__).with_name('transfer.json').read_text())
database = os.environ.get("SIGNALSHIFT_POSTGRES_URL")
if database:
    from psycopg.conninfo import conninfo_to_dict
    if (not database.startswith(("postgresql://", "postgres://")) or
            conninfo_to_dict(database).get("sslmode") != "verify-full"):
        raise RuntimeError("Use a PostgreSQL URL with sslmode=verify-full")
monitor = Monitor(data, database or os.environ.get("DRIFT_DB", ":memory:"))
app = FastAPI(title='SignalShift research API', version='1.0')


app.add_middleware(CORSMiddleware, allow_origins=["https://rahulbochalya.github.io"],
                   allow_methods=["POST"], allow_headers=["Content-Type"])
key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_limits = {"demo": deque(), "private": deque()}


def authorize(key=Security(key_header)):
    expected = os.getenv("SIGNALSHIFT_KEY", "")
    if len(expected) < 32 or not key or not hmac.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Private endpoint requires a configured API key.")


def throttle(bucket):
    with _lock:
        now = monotonic()
        queue = _limits[bucket]
        while queue and queue[0] <= now - 60:
            queue.popleft()
        if len(queue) >= (180 if bucket == "demo" else 3000):
            raise HTTPException(429, "Request budget reached", headers={"Retry-After":"60"})
        queue.append(now)


class Impression(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recency_bin: int = Field(ge=0, le=3, strict=True)
    context_code: int = Field(strict=True)
    method: Literal['Weighted','Observed only','All labels'] = 'Weighted'


@app.get('/health')
def health():
    return {'status':'ok', 'contexts':data['codes'], 'bins':data['bins'], 'methods':list(data['models'])}


@app.get('/monitor-status')
def monitor_status():
    """Share only an operational flag. Never expose counts or model statistics."""
    report = monitor.snapshot()
    if report["write_errors"] or any(v["status"] == "alert" for v in report["methods"].values()):
        raise HTTPException(503, "Monitoring needs attention")
    return {"storage": "postgres" if monitor.remote else "sqlite",
            "private_scoring": len(os.getenv("SIGNALSHIFT_KEY", "")) >= 32,
            "status": "no_active_alert"}


def score(item: Impression, monitor_request: bool):
    if item.context_code not in data['codes']:
        raise HTTPException(422, 'Unknown context. See /health for supported codes.')
    j = data['codes'].index(item.context_code)
    w = data['models'][item.method]
    z = w[0] + w[1+item.recency_bin] + w[6+j]
    if monitor_request:
        monitor.record(item.method, item.recency_bin, j)
    return {'probability':1/(1+math.exp(-z)), 'horizon_hours':12,
            'training_support':data['support'][item.recency_bin][j]}


@app.post('/demo')
def demo(item: Impression):
    """Score a sample without writing to the production monitor."""
    throttle("demo")
    return score(item, False)


@app.post('/predict', dependencies=[Security(authorize)])
def predict(item: Impression):
    throttle("private")
    return score(item, True)


# Process-local operational counters. Do not store raw requests or client identifiers.
from collections import Counter
from threading import Lock
from time import monotonic
from fastapi import Request
from fastapi.responses import PlainTextResponse

_lock = Lock()
_counts = Counter()


@app.middleware('http')
async def record_predictions(request: Request, call_next):
    if request.url.path != '/predict' or request.method != 'POST':
        return await call_next(request)
    started = monotonic()
    status = '5xx'
    try:
        response = await call_next(request)
        status = f'{response.status_code // 100}xx'
        return response
    finally:
        with _lock:
            _counts[status] += 1
            _counts['seconds'] += monotonic() - started


@app.get('/drift', dependencies=[Security(authorize)])
def drift():
    return monitor.snapshot()


@app.get('/metrics', dependencies=[Security(authorize)], response_class=PlainTextResponse)
def metrics():
    with _lock:
        snapshot = _counts.copy()
    rows = ['# TYPE signalshift_predictions_total counter']
    for status in ('2xx', '3xx', '4xx', '5xx'):
        rows.append(f'signalshift_predictions_total{{status="{status}"}} {snapshot[status]}')
    rows.extend(['# TYPE signalshift_prediction_seconds_total counter',
                 f'signalshift_prediction_seconds_total {snapshot["seconds"]:.8f}'])
    report = monitor.snapshot()
    rows.append(f'signalshift_drift_write_errors_total {report["write_errors"]}')
    for method, values in report["methods"].items():
        tag = '{method="' + method + '"}'
        rows.append(f'signalshift_drift_samples{tag} {values["samples"]}')
        ready = values["status"] != "insufficient_data"
        rows.append(f'signalshift_drift_ready{tag} {int(ready)}')
        if ready:
            rows.append(f'signalshift_drift_tv{tag} {values["total_variation"]}')
            rows.append(f'signalshift_drift_alert{tag} {int(values["status"] == "alert")}')
    return '\n'.join(rows) + '\n'
