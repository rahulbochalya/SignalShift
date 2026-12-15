"""Replay delayed reports on a fixed calendar holdout."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import average_precision_score, log_loss
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

ROOT=Path(__file__).resolve().parent
d=pd.read_csv(ROOT/'online_shoppers_intention.csv')
s=d.Month.isin(['Feb','Mar','May']).to_numpy()
t=d.Month.isin(['Nov','Dec']).to_numpy()
pool=np.flatnonzero(~(s|t))
num=np.log1p(d.iloc[:,:6])
cat=d[['VisitorType','Weekend','TrafficType']]
X=np.column_stack([np.ones(len(d)),StandardScaler().fit(num[s]).transform(num),
                   OneHotEncoder(handle_unknown='ignore',sparse_output=False).fit(cat[s]).transform(cat)])
Y=d.Revenue.to_numpy(int)
assert len(d)==12330 and not (s&t).any() and len(pool)>=2000

def fit(x,z,q=1.,prior=None):
    # P(report by cutoff) = P(purchase) * P(report by cutoff | purchase)
    center=np.zeros(x.shape[1]) if prior is None else prior
    penalty=np.full(len(center),2. if prior is None else 30.)
    penalty[0]=0.1 if prior is None else 5.
    def objective(w):
        p=expit(x@w)
        r=np.clip(q*p,1e-12,1-1e-12)
        delta=w-center
        loss=-(z@np.log(r)+(1-z)@np.log1p(-r))+.5*delta@(penalty*delta)
        grad=x.T@((r-z)*(1-p)/(1-r))+penalty*delta
        return loss,grad
    result=minimize(objective,center,jac=True,method='L-BFGS-B')
    if not result.success: raise RuntimeError(result.message)
    return result.x

def run():
    prior=fit(X[s],Y[s])
    y=Y[t]
    rows=[]
    for seed in range(5):
        rng=np.random.default_rng(seed)
        order=rng.permutation(pool)
        u=rng.random(len(order))
        for n in (250,1000,2000):
            idx=order[:n]
            x=X[idx]
            for day in (1,3,7):
                # Two simulated reporting speeds. All purchases visible by day seven.
                slow=(d.VisitorType.iloc[idx]=='Returning_Visitor').to_numpy()
                q=np.where(slow,{1:.25,3:.60,7:1.}[day],{1:.55,3:.85,7:1.}[day])
                z=Y[idx]*(u[:n]<q)
                def score(name,p):
                    top=np.argsort(-p)[:500]
                    rows.append([seed,n,day,z.sum(),name,average_precision_score(y,p),
                                 log_loss(y,p),p.mean(),y[top].sum()])
                def linear(name,visibility=1.,base=None):
                    score(name,expit(X[t]@fit(x,z,visibility,base)))
                linear('Naive')
                linear('Delay only',q)
                linear('Transfer only',1.,prior)
                linear('SignalShift',q,prior)
                linear('Wrong delay',np.minimum(1,q*1.5),prior)
                score('History only',expit(X[t]@prior))
                # Preserve ranking and adapt only the base rate.
                from scipy.optimize import minimize_scalar
                def intercept_loss(b):
                    r=np.clip(q*expit(x@prior+b),1e-10,1-1e-10)
                    return -(z@np.log(r)+(1-z)@np.log1p(-r))+2.5*b*b
                shift=minimize_scalar(intercept_loss,bounds=(-4,4),method='bounded').x
                score('Frozen rank',expit(X[t]@prior+shift))
                for name,model in [('XGBoost',XGBClassifier(n_estimators=45,max_depth=3,n_jobs=1,random_state=seed)),
                                   ('Neural net',MLPClassifier((16,),random_state=seed,max_iter=500,tol=.002))]:
                    score(name,model.fit(x,z).predict_proba(X[t])[:,1])
    out=pd.DataFrame(rows,columns='seed sessions day reports model AP logloss rate hits'.split())
    out.to_csv(ROOT/'runs.csv',index=False)
    avg=out.groupby(['sessions','day','model']).mean().reset_index()
    print(len(y),y.sum(),s.sum(),avg[avg.sessions==1000].round(4).to_string(index=False))
    html=(ROOT/'template.html').read_text(encoding='utf8').replace('DATA_JSON',avg.to_json(orient='records')).replace('TRUE_RATE',str(y.mean()))
    (ROOT/'SignalShift.html').write_text(html,encoding='utf8')
if __name__=='__main__': run()
