"""Rebuild the campaign holdout benchmark from the original Criteo gzip."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent
BINS = ['No recorded click', 'Under 24 hours', '1 to 7 days', '7 days or more']


def aggregate(x, y, weights):
    frame = pd.DataFrame(x)
    return frame.assign(total=weights, positive=y*weights).groupby(list(frame.columns)).sum()


def fit(cells):
    """Only cell features and counts enter this binomial optimizer."""
    x = cells.index.to_frame(index=False).to_numpy()
    n, y = cells[['total', 'positive']].to_numpy().T
    assert np.all((y >= 0) & (y <= n))
    def objective(w):
        z = x @ w
        reg = 2*w
        reg[0] = 0
        return n@np.logaddexp(0,z)-y@z + .5*reg@w, x.T@(n*expit(z)-y)+reg
    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', options={'ftol':1e-12})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def evaluate(frame, predictions):
    y = frame.y.to_numpy()
    ids = pd.factorize(frame.campaign)[0]
    sizes = np.bincount(ids)
    draws = np.random.default_rng(731).integers(len(sizes),size=(1000,len(sizes)))
    def losses(p):
        return -np.where(y,np.log(p),np.log1p(-p))
    reference = losses(predictions['All labels'])
    metrics = []
    for label,p in predictions.items():
        ll = losses(p)
        differences = np.bincount(ids, weights=ll-reference)
        boot = differences[draws].sum(axis=1)/sizes[draws].sum(axis=1)
        metrics.append(dict(model=label, loss=ll.mean(), rate=p.mean(), ap=average_precision_score(y,p),
                            delta=(ll-reference).mean(), interval=np.quantile(boot,[.025,.975]).tolist()))
    return dict(n=len(y), positives=int(y.sum()), campaigns=len(sizes), metrics=metrics)


def train(path):
    cols = 'timestamp uid campaign conversion_timestamp time_since_last_click cat8 cat3 click'.split()
    raw = pd.read_csv(path, sep='\t', compression='gzip', nrows=2500000, usecols=cols, dtype='int64')
    assert len(raw)==2500000 and raw.timestamp.is_monotonic_increasing
    d = raw.drop_duplicates('uid').copy()
    del raw
    d['hour'] = d.timestamp/3600
    d['rec'] = np.searchsorted([0,86400,604800],d.time_since_last_click,side='right')
    d['y'] = (d.conversion_timestamp-d.timestamp).between(0,43200).astype(int)
    held = d.campaign%5==0
    src = d[(d.hour<24)&~held]
    test = d[held & (d.hour>=36) & (d.hour<96)]
    assert d.hour.max()>=96 and src.timestamp.max()+43200<test.timestamp.min()
    assert not src.uid.isin(test.uid).any() and not src.campaign.isin(test.campaign).any()
    keys = sorted(src.cat8.unique().tolist())
    def context(frame):
        return pd.Categorical(frame.cat8,categories=keys).codes.astype(int)+1
    def design(frame):
        return np.column_stack([np.ones(len(frame)),np.eye(4)[frame.rec],np.eye(len(keys)+1)[context(frame)]])
    x,xt = design(src), design(test)
    y = src.y.to_numpy()
    q = np.where(src.click==1,.90,.08)
    keep = np.random.default_rng(44).random(len(y)) < q
    cells = aggregate(x,y,np.ones(len(y)))
    assert len(cells)==4*len(keys) and cells.total.min()>=100
    models = {'All labels':fit(cells),
              'Observed only':fit(aggregate(x[keep],y[keep],np.ones(keep.sum()))),
              'Weighted':fit(aggregate(x[keep],y[keep],1/q[keep]))}
    pred = {k:expit(xt@w) for k,w in models.items()}
    pred['Base rate'] = np.full(len(test),y.mean())
    # Self-supervised auxiliary task: reconstruct cat8 from cat3 without labels.
    counts = pd.crosstab(src.cat3,context(src)).reindex(columns=range(len(keys)+1),fill_value=0)
    prior = counts.sum()/len(src)
    probs = (counts+20*prior).div(counts.sum(axis=1)+20,axis=0)
    def enrich(frame,matrix):
        return np.column_stack([matrix,probs.reindex(frame.cat3).fillna(prior).to_numpy()])
    extra = fit(aggregate(enrich(src,x),y,np.ones(len(y))))
    pred['Masked context'] = expit(enrich(test,xt)@extra)
    windows = {}
    for a,b in [(36,48),(48,72),(72,96),(36,96)]:
        mask = ((test.hour>=a)&(test.hour<b)).to_numpy()
        windows[f'{a}-{b} h'] = evaluate(test[mask],{k:v[mask] for k,v in pred.items()})
    out = dict(bins=BINS,codes=keys,models={k:v.tolist() for k,v in models.items()},windows=windows,
               training=len(src),retained=int(keep.sum()),source_campaigns=int(src.campaign.nunique()),
               support=pd.crosstab(src.rec,context(src)).values.tolist())
    (ROOT/'transfer.json').write_text(json.dumps(out,indent=2),encoding='utf8')
    print(windows['36-96 h'])


if __name__=='__main__':
    train(sys.argv[1])
