"""Offline integrity and optional API checks. Run python test_release.py."""
import json
import math
from pathlib import Path
import unittest
from html.parser import HTMLParser
from importlib.util import find_spec

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT/'transfer.json').read_text(encoding='utf8'))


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
        self.assertNotIn("fetch(",html)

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
        from api import app
        from fastapi.testclient import TestClient
        with TestClient(app) as client:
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


if __name__=='__main__':
    unittest.main()
