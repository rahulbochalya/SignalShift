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


def test_advertiser_summary():
    """Validate the published aggregates without downloading user-level data."""
    path = Path(__file__).with_name("advertiser_results.json")
    report = json.loads(path.read_text(encoding="utf8"))
    assert report["shared_users"] == report["shared_advertisers"] == 0
    assert report["horizon_hours"] == 12
    assert report["test_advertisers"] == 87 and report["train_advertisers"] == 401
    assert report["test_users"] == 318780
    rate = report["positives"] / report["test_users"]
    assert math.isclose(rate, report["actual"])
    base = report["source_rate"]
    assert math.isclose(rate, base["average_precision"])
    q = base["mean"]
    loss = -rate * math.log(q) - (1 - rate) * math.log1p(-q)
    assert math.isclose(loss, base["log_loss"])
    delta = report["transferred"]["log_loss"] - loss
    assert math.isclose(delta, report["loss_difference"])
    low, high = report["interval95"]
    assert low <= delta <= high < 0


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions.")
    from test_drift import DriftChecks
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DriftChecks)
    assert unittest.TextTestRunner().run(suite).wasSuccessful()
    test_advertiser_summary()
    assert json.load(urlopen(HOST+'/health',timeout=5))['status']=='ok'
    checked = 0
    for method, weights in data['models'].items():
        for i in range(4):
            for j, code in enumerate(data['codes']):
                result = post(dict(recency_bin=i,context_code=code,method=method))
                checked += 1
                assert result["horizon_hours"] == 12
                expected = 1/(1+math.exp(-(weights[0]+weights[1+i]+weights[6+j])))
                assert math.isclose(result['probability'],expected,abs_tol=1e-10)
                assert result['training_support']==data['support'][i][j]
    assert checked == 132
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
    report = json.load(urlopen(HOST+'/drift', timeout=5))
    assert report['write_errors'] == 0
    for method in data['models']:
        stats = report['methods'][method]
        assert stats['samples'] == 44 and stats['status'] == 'insufficient_data'
        assert f'signalshift_drift_ready{{method="{method}"}} 0' in text.splitlines()
    print('Passed 132 predictions, 3 invalid requests, health and counter checks.')


if __name__ == "__main__":
    main()
