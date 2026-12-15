"""External post-click validation using Tencent 2017 data, not Criteo weights."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).resolve().parent
HASHES = {'ad.csv':'94dabb34bfe3e5f1f19103881f107f77daca261e340602383d8c08f92c3af447',
          'train.csv':'4019abde9de423855fdfc2602b3854313a18d8d9979936852955ca3d5b515e97'}
FEATURES = ['hour','appPlatform','connectionType','telecomsOperator','positionID']


def seconds(t):
    return (t//1000000)*86400 + (t//10000%100)*3600 + (t//100%100)*60 + t%100


def cohort(path, all_advertisers=False):
    for name, digest in HASHES.items():
        with (path/name).open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise ValueError('Source file mismatch: '+name)
    lookup = pd.read_csv(path/'ad.csv',usecols=['creativeID','advertiserID','appPlatform'])
    chunks = []
    with pd.read_csv(path/'train.csv',chunksize=250000) as reader:
        for chunk in reader:
            day = chunk.clickTime//1000000
            chunks.append(chunk[day.isin([17,19])].copy())
            if day.max()>19:
                break
    raw = pd.concat(chunks,ignore_index=True)
    assert raw.clickTime.is_monotonic_increasing
    # Keep only the earliest click per user across both selected days.
    d = raw.drop_duplicates('userID').merge(lookup,on='creativeID',how='left',validate='many_to_one')
    assert not d[['advertiserID','appPlatform']].isna().any().any()
    delay = seconds(d.conversionTime.fillna(0).astype('int64')) - seconds(d.clickTime)
    d['y'] = ((d.label==1) & delay.between(0,43200)).astype('int8')
    d['hour'] = d.clickTime//10000%100
    if all_advertisers:
        return d[d.clickTime//1000000==17], d[d.clickTime//1000000==19]
    held = d.advertiserID%5==0
    source = d[(d.clickTime//1000000==17)&~held]
    target = d[(d.clickTime//1000000==19)&held]
    assert not source.advertiserID.isin(target.advertiserID).any()
    assert not source.userID.isin(target.userID).any()
    assert seconds(source.clickTime.max())+43200 < seconds(target.clickTime.min())
    return source, target


def run(path):
    train,test = cohort(path)
    enc = OneHotEncoder(handle_unknown='ignore',min_frequency=100)
    x = enc.fit_transform(train[FEATURES])
    model = LogisticRegression(solver='liblinear',max_iter=300,random_state=17).fit(x, train.y)
    assert model.n_iter_.max()<300
    p = model.predict_proba(enc.transform(test[FEATURES]))[:,1]
    y = test.y.to_numpy()
    baseline = np.full(len(y),train.y.mean())
    def scores(pred):
        return dict(mean=pred.mean(),log_loss=log_loss(y,pred),average_precision=average_precision_score(y,pred))
    def loss(pred):
        return -np.where(y,np.log(pred),np.log1p(-pred))
    ids = pd.factorize(test.advertiserID)[0]
    size = np.bincount(ids)
    sums = np.bincount(ids,weights=loss(p)-loss(baseline))
    draws = np.random.default_rng(73).integers(len(size),size=(2000,len(size)))
    bootstrap = sums[draws].sum(axis=1)/size[draws].sum(axis=1)
    result = dict(dataset='Tencent 2017 post-click',horizon_hours=12,train_users=len(train),
                  test_users=len(test),train_advertisers=int(train.advertiserID.nunique()),
                  test_advertisers=len(size),shared_advertisers=0,shared_users=0,
                  positives=int(y.sum()),actual=y.mean(),source_rate=scores(baseline),
                  transferred=scores(p),loss_difference=sums.sum()/len(y),
                  interval95=np.quantile(bootstrap,[.025,.975]).tolist(),
                  largest_advertiser_share=float(size.max()/size.sum()))
    text=json.dumps(result,indent=2,allow_nan=False)
    (HERE/'advertiser_results.json').write_text(text+'\n',encoding='utf8')
    print(text)


if __name__=='__main__':
    run(Path(sys.argv[1]))
