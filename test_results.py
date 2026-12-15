from pathlib import Path
import pandas as pd
r=pd.read_csv(Path(__file__).with_name('runs.csv'))
assert len(r)==405 and not r.isna().any().any()
assert r.groupby(['sessions','seed','day']).model.nunique().eq(9).all()
p=r.pivot(index=['sessions','seed','day'],columns='model',values='AP')
assert (p['Frozen rank']-p['History only']).abs().max()<1e-9
q=r.query('day==7').pivot(index=['sessions','seed'],columns='model',values='logloss')
assert (q['SignalShift']-q['Transfer only']).abs().max()<1e-8
assert (r.groupby(['sessions','seed','model']).reports.apply(lambda x:x.is_monotonic_increasing)).all()
print('Replay checks passed')
