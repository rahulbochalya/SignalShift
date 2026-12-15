"""Check a fresh local container over HTTP, including validation and metrics."""
import json
import math
from urllib.request import urlopen, Request
from urllib.error import HTTPError
from pathlib import Path

HOST = 'http://127.0.0.1:8001'
data = json.loads(Path(__file__).with_name('transfer.json').read_text())


def post(body):
    req = Request(HOST+'/demo', data=json.dumps(body).encode(),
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


def test_report_tables():
    """Recalculate the displayed six-decimal results from full-precision data."""
    from statistics import mean
    root = Path(__file__).parent
    lines = (root / "README.md").read_text(encoding="utf8").splitlines()
    rows = json.loads((root / "benchmark.json").read_text())
    names = ["Constant", "Logistic", "Pretext", "MLP", "Grouped"]
    for size in (1000, 5000, 10000):
        group = [r for r in rows if r["labels"] == size]
        assert sorted(r["fold"] for r in group) == list(range(5))
        values = [mean(r["metrics"][name]["loss"] for r in group) for name in names]
        expected = f"| {size:,} | " + " | ".join(f"{x:.6f}" for x in values) + " |"
        assert expected in lines, expected
    shots = json.loads((root / "few_shot.json").read_text())
    for k in ("0", "5", "20"):
        expected = f"| {k} | {shots['log_loss'][k]:.6f} |"
        assert expected in lines, expected


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions.")
    from test_drift import DriftChecks
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DriftChecks)
    assert unittest.TextTestRunner().run(suite).wasSuccessful()
    test_advertiser_summary()
    test_report_tables()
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
    for route in ['/metrics', '/drift', '/predict']:
        try:
            body = b'{}' if route == '/predict' else None
            urlopen(HOST+route, data=body, timeout=5)
        except HTTPError as exc:
            assert exc.code == 401
        else:
            raise AssertionError('Private endpoint exposed')
    print('Passed 132 demo scores, validation and private access checks.')


if __name__ == "__main__":
    main()
