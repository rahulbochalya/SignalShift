"""Offline integrity and optional API checks. Run python test_release.py."""
import json
import os
import secrets
from unittest.mock import patch
import math
from pathlib import Path
import unittest
from html.parser import HTMLParser
from importlib.util import find_spec

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT/'transfer.json').read_text(encoding='utf8'))


class TimingStudy(unittest.TestCase):
    def test_paired_replay(self):
        import csv
        from itertools import product
        from statistics import mean

        sizes, waits, seeds = (1000, 5000), (1, 3, 6), range(5)
        models = ('History', 'Naive update', 'Delay-aware update')
        rows = {}
        with (ROOT / 'ad_results.csv').open(newline='') as f:
            for row in csv.DictReader(f):
                key = (int(row['n']), int(row['wait']), int(row['seed']), row['model'])
                self.assertNotIn(key, rows)
                rows[key] = row
                for field in ('actual', 'predicted', 'visibility', 'AP'):
                    self.assertTrue(0 <= float(row[field]) <= 1, (key, field))
                self.assertTrue(0 < float(row['logloss']) < math.inf, key)
        self.assertEqual(set(rows), set(product(sizes, waits, seeds, models)))
        # Intercept shifts preserve ranking on the shared holdout.
        ap = [float(r['AP']) for r in rows.values()]
        self.assertLess(max(ap) - min(ap), 1e-8)
        self.assertEqual(len({float(r['actual']) for r in rows.values()}), 1)
        for n, seed in product(sizes, seeds):
            counts = []
            for wait in waits:
                seen = {int(rows[n, wait, seed, m]['seen']) for m in models}
                self.assertEqual(len(seen), 1)
                counts.append(seen.pop())
            self.assertTrue(0 <= counts[0] <= counts[1] <= counts[2] <= n)
        for n, wait in product(sizes, waits):
            losses = [[float(rows[n, wait, s, m]['logloss']) for s in seeds] for m in models]
            wins = sum(d < h for h, d in zip(losses[0], losses[2]))
            print(f'{n} examples, {wait}h | History, naive, delay-aware:',
                  *(f'{mean(v):.8f}' for v in losses), f'| delay-aware beats history {wins}/5')


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = set()

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            self.urls.add(dict(attrs)['href'])


class ReleaseChecks(unittest.TestCase):
    def test_model_matches_offline_page(self):
        html = (ROOT/'lab.html').read_text(encoding='utf8')
        embedded = html.split('<script type="application/json" id="weights">')[1].split('</script>')[0]
        self.assertEqual(json.loads(embedded), DATA)
        self.assertIn("signalshift-672r.onrender.com/demo",html)

    def test_local_navigation(self):
        pages = {'index.html','SignalShift.html','lab.html'}
        for page in pages:
            parser = Links()
            parser.feed((ROOT/page).read_text(encoding='utf8'))
            self.assertTrue((pages-{page}) <= parser.urls)
            for url in parser.urls:
                if '://' not in url:
                    self.assertTrue((ROOT/url).is_file(),url)

    @unittest.skipUnless(find_spec('fastapi') and find_spec('httpx'), 'Optional FastAPI and httpx required')
    def test_prediction_contract(self):
        from collections import Counter, deque
        # Import the app without opening a configured deployment database.
        self.enterContext(patch.dict(os.environ, DRIFT_DB=":memory:", SIGNALSHIFT_POSTGRES_URL=""))
        from api import app
        from fastapi.testclient import TestClient
        import api
        from drift import Monitor
        self.enterContext(patch.object(api, "_counts", Counter()))
        self.enterContext(patch.object(api, "_limits", {"demo": deque(), "private": deque()}))
        key = secrets.token_hex(32)
        with patch.dict(os.environ, SIGNALSHIFT_KEY=key), patch.object(api,"monitor",Monitor(DATA)), TestClient(app) as client:
            status = client.get('/monitor-status').json()
            self.assertEqual(status,dict(status="no_active_alert",storage="sqlite",private_scoring=True))
            with patch.object(api.monitor,"errors",1):
                self.assertEqual(client.get('/monitor-status').status_code,503)
            with patch.object(api.monitor,"snapshot",return_value={"write_errors":0,"methods":{"a":{"status":"alert"}}}):
                self.assertEqual(client.get('/monitor-status').status_code,503)
            self.assertEqual(client.get('/drift').status_code,401)
            self.assertEqual(client.get('/metrics',headers={'X-API-Key':'wrong'}).status_code,401)
            sample = dict(recency_bin=0,context_code=DATA["codes"][0])
            self.assertEqual(client.post('/predict',json=sample).status_code,401)
            self.assertEqual(client.post('/demo',json=sample).status_code,200)
            client.headers.update({"X-API-Key":key})
            self.assertEqual(client.get('/drift').json()['methods']['Weighted']['samples'],0)
            with patch.dict(api._limits, demo=__import__('collections').deque([api.monotonic()]*180)):
                self.assertEqual(client.post('/demo',json=sample).status_code,429)
            self.assertEqual(client.get('/health').status_code,200)
            base = {'recency_bin':0, 'context_code':DATA['codes'][0]}
            for invalid in [{'recency_bin':-1},{'recency_bin':4},{'context_code':0},
                            {'method':'missing'},{'methood':'Observed only'},{'recency_bin':True}]:
                self.assertEqual(client.post('/predict',json=base|invalid).status_code,422)
            for name,w in DATA['models'].items():
                for i in range(len(DATA['bins'])):
                    for j,code in enumerate(DATA['codes']):
                        z = w[0]+w[i+1]+w[1+len(DATA['bins'])+1+j]
                        result = client.post('/predict',json={'recency_bin':i,'context_code':code,'method':name})
                        self.assertAlmostEqual(result.json()['probability'],1/(1+math.exp(-z)))

            self.assertEqual(client.get('/drift').json()['methods']['Weighted']['samples'],44)
            self.assertIn('signalshift_predictions_total{status="2xx"} 132',client.get('/metrics').text)


if __name__=='__main__':
    unittest.main()
