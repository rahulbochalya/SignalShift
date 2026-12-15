"""Five held-out advertiser folds. Outputs aggregate scores only."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, average_precision_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder
import advertiser_study as study


def benchmark(path):
    # Reuse verified source files and first-user selection across both days.
    source, target = study.cohort(path, all_advertisers=True)
    out = []
    for fold in range(5):
        train = source[source.advertiserID % 5 != fold].sample(
            n=40000, random_state=100+fold).reset_index(drop=True)
        test = target[target.advertiserID % 5 == fold].copy()
        assert not train.userID.isin(test.userID).any()
        assert not train.advertiserID.isin(test.advertiserID).any()
        assert study.seconds(train.clickTime.max())+43200 < study.seconds(test.clickTime.min())
        # Learn P(platform | position) without conversion outcomes.
        pool = train.iloc[10000:]
        table = pd.crosstab(pool.positionID, pool.appPlatform)
        prior = table.sum()/len(pool)
        lookup = (table+10*prior).div(table.sum(axis=1)+10,axis=0)
        def auxiliary(d):
            probs = lookup.reindex(d.positionID).fillna(prior).to_numpy()
            return (probs[:,0] * (d.appPlatform.to_numpy()==table.columns[0])
                    + probs[:,-1] * (d.appPlatform.to_numpy()==table.columns[-1]))[:,None]
        assert len(prior)==2
        t = test[study.FEATURES]
        unique = t.drop_duplicates()
        index = pd.MultiIndex.from_frame(unique).get_indexer(pd.MultiIndex.from_frame(t))
        assert min(index)>=0
        for n in [1000,5000,10000]:
            d = train.iloc[:n]
            enc = OneHotEncoder(handle_unknown='ignore',max_categories=48,sparse_output=False)
            x = enc.fit_transform(d[study.FEATURES])
            xt = enc.transform(unique)
            y = d.y.to_numpy()
            def lr():
                return LogisticRegression(max_iter=500,solver='lbfgs',tol=1e-9)
            base = lr().fit(x,y)
            preds = {'Constant':np.full(len(unique),y.mean()),
                     'Logistic':base.predict_proba(xt)[:,1]}
            aug = lr().fit(np.c_[x,auxiliary(d)],y)
            preds['Pretext'] = aug.predict_proba(np.c_[xt,auxiliary(unique)])[:,1]
            net = MLPClassifier(hidden_layer_sizes=(32,16),max_iter=35,random_state=fold,
                                early_stopping=False, n_iter_no_change=5, tol=.0005)
            net.fit(x,y)
            preds['MLP'] = net.predict_proba(xt)[:,1]
            # Exact sufficient counts for each feature cell and class.
            rows, counts = np.unique(np.c_[x,y],axis=0,return_counts=True)
            grouped = lr().fit(rows[:,:-1],rows[:,-1],sample_weight=counts)
            preds['Grouped'] = grouped.predict_proba(xt)[:,1]
            assert np.max(abs(preds['Grouped']-preds['Logistic'])) < 1e-4
            record = dict(fold=fold,labels=n,train_positives=int(y.sum()),
                          test_users=len(test),advertisers=int(test.advertiserID.nunique()),
                          positives=int(test.y.sum()),metrics={})
            for name,p in preds.items():
                pred = p[index]
                record['metrics'][name] = dict(loss=log_loss(test.y,pred),
                    ap=float(average_precision_score(test.y,pred)))
            out.append(record)
            print(fold,n,flush=True)
    return out


if __name__ == '__main__':
    results = benchmark(Path(sys.argv[1]))
    Path(__file__).with_name('benchmark.json').write_text(
        json.dumps(results,indent=2,allow_nan=False)+'\n',encoding='utf8')
