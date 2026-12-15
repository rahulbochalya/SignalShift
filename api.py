"""Optional local API for the same model used in lab.html."""
import os
from drift import Monitor
import json
import math
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

data = json.loads(Path(__file__).with_name('transfer.json').read_text())
monitor = Monitor(data, os.environ.get("DRIFT_DB", ":memory:"))
app = FastAPI(title='SignalShift research API', version='1.0')


class Impression(BaseModel):
    model_config = ConfigDict(extra="forbid")
    recency_bin: int = Field(ge=0, le=3, strict=True)
    context_code: int = Field(strict=True)
    method: Literal['Weighted','Observed only','All labels'] = 'Weighted'


@app.get('/health')
def health():
    return {'status':'ok', 'contexts':data['codes'], 'bins':data['bins'], 'methods':list(data['models'])}


@app.post('/predict')
def predict(item: Impression):
    if item.context_code not in data['codes']:
        raise HTTPException(422, 'Unknown context. See /health for supported codes.')
    j = data['codes'].index(item.context_code)
    w = data['models'][item.method]
    z = w[0] + w[1+item.recency_bin] + w[6+j]
    monitor.record(item.method, item.recency_bin, j)
    return {'probability':1/(1+math.exp(-z)), 'horizon_hours':12,
            'training_support':data['support'][item.recency_bin][j]}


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


@app.get('/drift')
def drift():
    return monitor.snapshot()


@app.get('/metrics', response_class=PlainTextResponse)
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
