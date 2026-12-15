"""Reproduce the Criteo benchmark. Only aggregate scores leave this script."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize_scalar
from sklearn.metrics import log_loss, average_precision_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent
HOUR = 3600
HORIZON = 12 * HOUR
FEATURES = ['campaign', 'cat1', 'cat2', 'cat3', 'cat7', 'cat8', 'cat9']


def load(path):
    cols = FEATURES + ['timestamp', 'uid', 'conversion_timestamp']
    raw = pd.read_csv(path, sep='\t', compression='gzip', usecols=cols,
                      nrows=2_000_000, dtype='int64')
    assert len(raw) == 2_000_000 and raw.timestamp.is_monotonic_increasing
    d = raw.drop_duplicates('uid').copy()
    d['lag'] = d.conversion_timestamp - d.timestamp
    d['y'] = d.lag.between(0, HORIZON).astype(int)
    h = d.timestamp / HOUR
    past = d[h < 12]
    recent = d[(h >= 24) & (h < 30)]
    test = d[(h >= 36) & (h < 48)]
    assert h.max() >= 48 and len(recent) >= 5000
    assert past.timestamp.max() + HORIZON < recent.timestamp.min()
    assert recent.timestamp.max() + 6 * HOUR < test.timestamp.min()
    return past, recent, test


def run(path):
    past, recent, test = load(path)
    print('History, recent pool, test, test positives:', len(past), len(recent), len(test), test.y.sum())
    enc = OneHotEncoder(handle_unknown='ignore', min_frequency=50)
    x = enc.fit_transform(past[FEATURES])
    model = LogisticRegression(solver='liblinear', random_state=0, max_iter=300).fit(x, past.y)
    baseline = model.decision_function(enc.transform(test[FEATURES]))
    lags = np.sort(past.loc[past.y == 1, 'lag'].to_numpy())
    rows = []
    for seed in range(5):
        sample = recent.sample(n=5000, random_state=seed)
        scores = model.decision_function(enc.transform(sample[FEATURES]))
        for n in [1000, 5000]:
            cohort = sample.iloc[:n]
            for wait in [1, 3, 6]:
                # Snapshot at hour 30 + wait. Each impression has a different age.
                age = (30 + wait) * HOUR - cohort.timestamp.to_numpy()
                seen = cohort.lag.between(0, age).to_numpy(dtype=float)
                q = np.searchsorted(lags, age, side='right') / len(lags)
                for name, visibility in [('History', None), ('Naive update', 1.), ('Delay-aware update', q)]:
                    def loss(b):
                        p = np.clip(expit(scores[:n] + b) * visibility, 1e-12, 1-1e-12)
                        return -(seen @ np.log(p) + (1-seen) @ np.log1p(-p)) + 2.5*b*b
                    shift = 0.
                    if visibility is not None:
                        sol = minimize_scalar(loss, bounds=(-4, 4), method='bounded')
                        assert sol.success
                        shift = sol.x
                    p = expit(baseline + shift)
                    rows.append([seed, n, wait, name, int(seen.sum()), q.mean(), shift,
                                 p.mean(), test.y.mean(), log_loss(test.y, p),
                                 average_precision_score(test.y, p)])
    out = pd.DataFrame(rows, columns='seed n wait model seen visibility shift predicted actual logloss AP'.split())
    assert len(out) == 90 and np.isfinite(out.select_dtypes('number')).all().all()
    assert out.AP.max() - out.AP.min() < 1e-8
    assert out.groupby(['seed', 'n', 'model']).seen.apply(lambda x: x.is_monotonic_increasing).all()
    out.to_csv(ROOT / 'ad_results.csv', index=False)
    print(out.groupby(['n','wait','model']).mean().round(6).to_string())


if __name__ == '__main__':
    run(sys.argv[1])
