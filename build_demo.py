"""Build a standalone results page from the 90 aggregate evaluations."""
from pathlib import Path
import pandas as pd
import json
root=Path(__file__).resolve().parent
df=pd.read_csv(root/'ad_results.csv')
assert len(df)==90 and df.groupby(['n','wait','model']).seed.nunique().eq(5).all()
html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>SignalShift | Ad conversion lab</title>
<style>
*{box-sizing:border-box}body{background:#f4f5ef;color:#103832;margin:auto;max-width:1100px;padding:24px 4%;font:16px/1.55 system-ui}header,nav,section,.line{display:flex;align-items:center;justify-content:space-between;gap:16px;flex-wrap:wrap}header{border-bottom:1px solid #c0d2c8;padding-bottom:18px}a{color:#006759;font-weight:600}header b{font-size:23px;letter-spacing:-1px}h1{font-size:clamp(36px,6vw,64px);line-height:1.05;letter-spacing:-.05em;max-width:830px;margin:18px 0}p{max-width:740px}small,label{font:bold 12px monospace;text-transform:uppercase;letter-spacing:1px}label{display:block}select{font:16px system-ui;padding:10px;border-radius:8px;border:1px solid #94b5ac;color:inherit;background:white;margin:6px 0;width:100%}nav label{flex:1;min-width:140px}section{background:#103832;color:white;border-radius:16px;padding:24px;margin:16px 0}strong{display:block;font-size:34px;letter-spacing:-1px;color:#cefa91}article{background:white;padding:24px;border-radius:16px}h2{margin:0;font-size:22px}.track{height:12px;border-radius:8px;background:#ebf1ed;margin:6px 0 18px;position:relative}.track i{display:block;background:#279481;border-radius:8px;height:100%}.track em{position:absolute;height:22px;width:3px;background:#a64314;top:-5px}aside{background:#e6f5ce;padding:16px;border-radius:10px}summary{cursor:pointer;font-weight:bold;margin-top:18px}footer{margin:22px 0;font-size:14px}.line b{font-variant-numeric:tabular-nums}.line span{font-size:14px} @media(max-width:600px){section,article{padding:16px}strong{font-size:27px}small{font-size:10px}section div{width:46%}.line{gap:4px}nav{gap:8px}label{font-size:11px}}
</style>
<header><b>◒ SignalShift</b><a href="lab.html">Live prediction ↗</a><a href="SignalShift.html">Shopping simulation ↗</a></header>
<p><small>Criteo · Real ad impressions · 12-hour outcome</small></p>
<h1>When is it worth updating a conversion model?</h1>
<p>Some buyers convert hours after an ad appears. Change the amount of recent data and the wait after collection ends. See how three approaches perform on the same 230,651 later impressions.</p>
<nav><label>New impressions<select id="n"><option value="1000">1,000</option><option value="5000" selected>5,000</option></select></label><label>Wait after collection<select id="wait"><option value="1">1 hour</option><option value="3">3 hours</option><option value="6">6 hours</option></select></label></nav>
<section id="cards" aria-live="polite"></section><article><h2>Predicted conversion rates</h2><p>The brown marker shows the observed test rate. Bars use the same scale across all scenarios. Lower log loss means better individual probability estimates.</p><div id="plot"></div><aside aria-live="polite" id="note"></aside>
<details><summary>How the comparison works</summary>
<p>History keeps the model trained on 174,383 earlier impressions. Naive update counts every pending outcome as negative. Delay-aware update estimates how many conversions should be visible at each age using earlier conversion times. Both updates change one intercept, preserving the ranking.</p>
<p>Each figure averages five training samples. The observed rate is 2,719 conversions among 230,651 first impressions in the test window. The forecast uses a 12-hour horizon. The sample is anonymized and subsampled. These are conversion times, not reporting delays or proof that ads caused purchases.</p></details></article>
<article style="margin-top:18px"><small>Few-shot learning · Tencent 2017</small><h2>What changed after 20 labels?</h2><p>Across 276 advertisers and 576,444 later clicks, log loss fell from 0.11555 with no advertiser labels to 0.11449 with five and 0.11194 with twenty. This historical study uses a separate advertiser-rate model.</p><a href="https://github.com/rahulbochalya/SignalShift#how-many-labels-help">Explore the experiment and limitations ↗</a></article>
<article style="margin-top:18px"><small>External validation · Tencent 2017</small><h2>Does the model transfer to new advertisers?</h2><p>A separate model trained on 401 advertisers was tested on 87 unseen advertisers. Across 318,780 post-click examples, log loss fell from 0.10932 for the constant baseline to 0.10114 for the context model.</p><a href="https://github.com/rahulbochalya/SignalShift#external-validation-on-unseen-advertisers">Read the method and uncertainty ↗</a></article>
<footer>Rahul Bochalya · IIIT Lucknow · <a href="https://github.com/rahulbochalya/SignalShift">Code and methods</a> · <a href="ad_results.csv">Scores CSV</a><p>Derived from <a href="https://huggingface.co/datasets/criteo/criteo-attribution-dataset">Criteo Attribution Modeling for Bidding</a>, Diemert et al. (2017). Aggregate benchmark results under <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</p></footer>
<script>
const all=RESULTS,$=id=>document.getElementById(id),pct=v=>(100*v).toFixed(3)+'%'
function render(){
let rows=all.filter(r=>r.n==+$('n').value&&r.wait==+$('wait').value),r=rows[0]
$('cards').innerHTML=[['Conversions seen',r.seen.toFixed(1)],['Est. visibility',(100*r.visibility).toFixed(1)+'%'],['Test rate',pct(r.actual)],['Avg. precision',r.AP.toFixed(4)]].map(([a,b])=>'<div><small>'+a+'</small><strong>'+b+'</strong></div>').join('')
let scale=100/(1.12*Math.max(...all.map(x=>Math.max(x.actual,x.predicted))))
$('plot').innerHTML=rows.map(x=>'<div class="line"><b>'+x.model+' · '+pct(x.predicted)+'</b><span>Log loss '+x.logloss.toFixed(6)+'</span></div><div class="track"><i style="width:'+x.predicted*scale+'%"></i><em style="left:'+r.actual*scale+'%"></em></div>').join('')
rows.sort((x,y)=>x.logloss-y.logloss)
$('note').textContent=rows[0].model+' has the lowest mean log loss, ahead of '+rows[1].model+' by '+(rows[1].logloss-rows[0].logloss).toFixed(6)+'. This small difference is exploratory. All three methods rank impressions in the same order.'
}document.onchange=render;render()
</script></html>'''
expected = pd.MultiIndex.from_product([[1000,5000], [1,3,6], ['History','Naive update','Delay-aware update'], range(5)])
if not df.set_index(['n','wait','model','seed']).index.sort_values().equals(expected.sort_values()):
    raise ValueError('Expected one score per sample size, cutoff, model and seed')
if df.isna().any().any() or not df.predicted.between(0,1).all():
    raise ValueError('Invalid scores')
data=df.groupby(['n','wait','model'],as_index=False).mean()
(root/'index.html').write_text(html.replace('RESULTS',data.to_json(orient='records')),encoding='utf8')

# Package the coefficients with the page so that local file URLs work offline.
lab = root / 'lab.html'
marker = '<script type="application/json" id="weights">'
before, rest = lab.read_text(encoding='utf8').split(marker)
_, after = rest.split('</script>', 1)
model = json.loads((root/'transfer.json').read_text(encoding='utf8'))
encoded = json.dumps(model, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
lab.write_text(before + marker + encoded + '</script>' + after, encoding='utf8')
