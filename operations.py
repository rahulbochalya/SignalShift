"""Private operator job. Build review-only candidates from mature group counts."""
import json
import os
from pathlib import Path
import smtplib
import ssl
import sys
from email.message import EmailMessage
from urllib.request import Request, urlopen
from urllib.parse import urlsplit


def candidate(path):
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    from train_transfer import fit, aggregate
    model = json.loads(Path(__file__).with_name("transfer.json").read_text())
    df = pd.read_csv(path)
    required = ['split','recency_bin','context_code','total','positive']
    if sorted(df.columns) != sorted(required) or set(df.split) != {'train','validation'}:
        raise ValueError("Expected training and validation aggregates")
    if any(df[k].dtype.kind not in 'iu' for k in required[1:]) or not (
        df.recency_bin.between(0,3) & df.context_code.isin(model['codes']) &
        (df.total>=20) & df.positive.between(0,df.total)).all():
        raise ValueError("Invalid or undersized cells")
    if df.duplicated(required[:3]).any():
        raise ValueError("Duplicate cells")
    train = df.split.to_numpy()=='train'
    codes = pd.Categorical(df.context_code,categories=model['codes']).codes.astype(int)+1
    x = np.c_[np.ones(len(df)),np.eye(4)[df.recency_bin],np.eye(len(model['codes'])+1)[codes]]
    if min(train.sum(),(~train).sum()) != 4*len(model['codes']):
        raise ValueError("Both cohorts must cover all supported groups")
    n,y = df.total.to_numpy(),df.positive.to_numpy()
    if not 0<y[train].sum()<n[train].sum():
        raise ValueError("Training requires both classes")
    w = fit(aggregate(x[train],y[train]/n[train],n[train]))
    def loss(weights):
        z = x[~train]@weights
        return float((n[~train]@np.logaddexp(0,z)-y[~train]@z)/n[~train].sum())
    return dict(method='All labels', codes=model['codes'],bins=model['bins'],
                coefficients=w.tolist(),candidate_loss=loss(w),
                incumbent_loss=loss(model['models']['All labels']),promotion='manual review')


def notify(report):
    alerts = sorted(k for k,v in report["methods"].items() if v["status"]=="alert")
    if not alerts and not report["write_errors"]:
        return False
    msg = EmailMessage()
    msg["Subject"] = "SignalShift monitoring alert"
    msg["From"] = os.environ["SMTP_FROM"]
    msg["To"] = os.environ["ALERT_TO"]
    msg.set_content("Methods above threshold: "+", ".join(alerts)+
                    "\nWrite errors: "+str(report["write_errors"]))
    with smtplib.SMTP_SSL(os.environ["SMTP_HOST"],465,context=ssl.create_default_context(),timeout=15) as smtp:
        smtp.login(os.environ["SMTP_USER"],os.environ["SMTP_PASSWORD"])
        smtp.send_message(msg)
    return True


def check():
    origin = os.environ["MONITOR_ORIGIN"].rstrip("/")
    url = urlsplit(origin)
    if url.scheme!='https' or not url.hostname or url.path or url.query or url.fragment or url.username:
        raise ValueError("Supply a trusted HTTPS origin")
    # Do not forward a private key through redirects.
    req = Request(origin+'/drift')
    req.add_unredirected_header('X-API-Key',os.environ['SIGNALSHIFT_KEY'])
    with urlopen(req,timeout=90) as response:
        report = json.load(response)
    return notify(report)


if __name__ == '__main__':
    if sys.argv[1:]==['alert']:
        print('Alert sent' if check() else 'No alert')
    elif len(sys.argv)==3 and sys.argv[1]=='train':
        print(json.dumps(candidate(sys.argv[2]),allow_nan=False))
    else:
        raise SystemExit('Use alert or train counts.csv')
