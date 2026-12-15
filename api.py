"""Optional local API for the same model used in lab.html."""
import json
import math
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

data = json.loads(Path(__file__).with_name('transfer.json').read_text())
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
    return {'probability':1/(1+math.exp(-z)), 'horizon_hours':12,
            'training_support':data['support'][item.recency_bin][j]}
