"""Run python test_transfer.py after training or against the published artifact."""
from pathlib import Path
import json
import numpy as np
from train_transfer import aggregate, fit
from scipy.special import expit

d = json.loads(Path(__file__).with_name('transfer.json').read_text())
assert np.array(d['support']).sum()==d['training']
assert min(np.ravel(d['support']))>=100 and len(d['codes'])==11
windows=list(d['windows'].values())
for key in ['n','positives']:
    assert sum(t[key] for t in windows[:3]) == windows[-1][key]
for t in windows:
    assert len(t['metrics'])==5
    for m in t['metrics']:
        assert 0 < m['rate'] < 1 and m['loss']>0 and 0<=m['ap']<=1
        assert m['interval'][0]<=m['interval'][1]
for weights in d['models'].values():
    assert len(weights)==17
    for i in range(4):
        for j in range(11):
            assert 0 < expit(weights[0]+weights[i+1]+weights[j+6]) < 1
# Grouping is invariant to row ordering and preserves weighted totals.
x=np.array([[1,0],[1,1],[1,0],[1,1]])
y=np.array([0,1,1,0])
w=np.array([1.,1.,2.,3.])
a=aggregate(x,y,w)
assert a.total.sum()==7 and a.positive.sum()==3
assert np.allclose(fit(a),fit(aggregate(x[::-1],y[::-1],w[::-1])))
print('Transfer checks passed')
