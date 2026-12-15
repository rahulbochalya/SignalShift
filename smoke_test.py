"""Check a fresh local container over HTTP, including validation and metrics."""
import json
import math
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from pathlib import Path

HOST = 'http://127.0.0.1:8001'
data = json.loads(Path(__file__).with_name('transfer.json').read_text())


def post(body):
    req = Request(HOST+'/predict', data=json.dumps(body).encode(),
                  headers={'Content-Type':'application/json'})
    with urlopen(req,timeout=5) as response:
        return json.load(response)


assert json.load(urlopen(HOST+'/health',timeout=5))['status']=='ok'
for method, weights in data['models'].items():
    for i in range(4):
        for j, code in enumerate(data['codes']):
            result = post(dict(recency_bin=i,context_code=code,method=method))
            expected = 1/(1+math.exp(-(weights[0]+weights[1+i]+weights[6+j])))
            assert math.isclose(result['probability'],expected,abs_tol=1e-10)
            assert result['training_support']==data['support'][i][j]
for invalid in [{'recency_bin':4}, {'context_code':-2}, {'typo':'bad'}]:
    try:
        post({'recency_bin':1,'context_code':data['codes'][0]} | invalid)
    except HTTPError as exc:
        assert exc.code==422
    else:
        raise AssertionError('Invalid input accepted')
text = urlopen(HOST+'/metrics',timeout=5).read().decode()
for key,count in [('2xx',132),('4xx',3),('5xx',0)]:
    assert f'signalshift_predictions_total{{status="{key}"}} {count}' in text.splitlines()
print('Passed 132 predictions, 3 invalid requests, health and counter checks.')
