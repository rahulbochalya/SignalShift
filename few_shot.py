"""Time-separated, low-label advertiser adaptation on Tencent."""
from pathlib import Path
import json
import sys
import numpy as np
from sklearn.metrics import log_loss
from advertiser_study import cohort, seconds


def run(path):
    source, target = cohort(path, all_advertisers=True)
    # Only early clicks have complete 12 h outcomes at the 18:00 cutoff.
    early = target[target.hour<6]
    later = target[target.hour>=18]
    assert seconds(early.clickTime.max())+43200 < seconds(later.clickTime.min())
    assert not early.userID.isin(later.userID).any()
    eligible = early.groupby('advertiserID').size()
    later = later[later.advertiserID.isin(eligible[eligible>=20].index)]
    ids = later.advertiserID
    source_rate = source.groupby(source.advertiserID%5).y.agg(['sum','size'])
    prior = (source.y.sum()-source_rate['sum'])/(len(source)-source_rate['size'])
    base = (ids%5).map(prior).to_numpy()
    scores = {}
    for k in [0,5,20]:
        positives = early.groupby('advertiserID',sort=False).head(k).groupby('advertiserID').y.sum()
        hits = ids.map(positives).fillna(0).to_numpy()
        p = (50*base + hits)/(50+k)
        scores[k] = float(log_loss(later.y,p))
    return dict(advertisers=int(ids.nunique()),users=len(ids),positives=int(later.y.sum()),
                prior_strength=50,log_loss=scores)


if __name__=='__main__':
    result = run(Path(sys.argv[1]))
    print(result)
    Path(__file__).with_name('few_shot.json').write_text(json.dumps(result,indent=2)+'\n')
