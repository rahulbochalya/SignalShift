# SignalShift | Sample-Efficient Conversion Prediction with Delayed Feedback

Rahul Bochalya • M.Sc. AI & ML • IIIT Lucknow

## [Live prediction lab](https://rahulbochalya.github.io/SignalShift/lab.html) · [Timing study](https://rahulbochalya.github.io/SignalShift/) · [Shopping simulation](https://rahulbochalya.github.io/SignalShift/SignalShift.html)

For offline use, extract the ZIP and double-click **lab.html**. All three demos work without a server. Choose an anonymous context and click recency. The browser calculates a new 12-hour conversion score locally. The interface shows the log-odds terms, sample support, and uncertainty of the holdout comparison. The scores describe a subsampled dataset and should not be used as production purchase probabilities.

## External validation on unseen advertisers

This separate [Tencent 2017 study](advertiser_results.json) predicts a recorded conversion within 12 hours **after a click**. A new logistic model was trained on Tencent data. Its scores and labels are distinct from the Criteo impression demos.

| Cohort | Advertisers | Unique users |
|---|---:|---:|
| Day 17 training | 401 | 1,580,905 |
| Day 19 evaluation | 87 | 318,780 |
| Shared across cohorts | 0 | 0 |

| Method | Mean prediction | Log loss ↓ | Average precision ↑ |
|---|---:|---:|---:|
| Constant training rate | 2.704% | 0.10932 | 0.02286 |
| Context model | 2.308% | 0.10114 | 0.05365 |

There were 7,287 observed positives (2.286%). The log-loss difference was −0.00817. Its paired 95% percentile interval was [−0.01386, −0.00340] across 2,000 advertiser bootstrap samples. The largest advertiser contributed 17.85% of test rows. This is a single time split with a fixed training set. It does not demonstrate causal lift or reliability on every advertiser.

**Reproduction.** Download [Tencent 2017 ad conversion data](https://www.kaggle.com/datasets/linshuyue0627/2017tencentadconversionrate) separately. Extract ad.csv and train.csv together and run `python advertiser_study.py path/to/data` with Python 3.12 and the project dependencies. Source hashes are checked. Only summary statistics are included here.

Keep the earliest click per user across days 17 and 19. Join each creative to its actual advertiserID. Reserve IDs divisible by five for evaluation. Require a full 12-hour gap after training. Use only click hour, platform, connection type, telecom operator and position. Exclude user, creative, campaign and advertiser identities from the design matrix. The source contains clicked traffic only, so this cannot validate impression-level bias correction.

## Deployment checks

[View monitoring runs](https://github.com/rahulbochalya/SignalShift/actions/workflows/verify.yml). On push or manual dispatch, the container check builds the Dockerfile and exercises the non-root API on loopback. It verifies health, 132 predictions, 3 rejected requests and the resulting counters. For a local repeat, start a fresh container on port 8001 and run `python smoke_test.py`.

The public demo check runs in Chrome every six hours and on manual dispatch or push. It follows links across all three dashboards, checks rendered results, switches prediction methods and flags JavaScript errors. Failures appear in GitHub Actions. Notifications depend on GitHub account preferences. The schedule is periodic and can be delayed. This is synthetic availability monitoring, without visitor tracking.

The optional API provides Prometheus-format counters at /metrics. Request totals by response class and cumulative handling time reset on restart and are per process. GitHub Pages hosts only the static app. The scoring API monitors input drift automatically whenever it receives valid predictions. The public static demo has no connection to that API. No production feed or outcome labels are attached here.

### Monitor a private scoring service

Build the image with the command below in the API section. For a single instance with restart persistence, run:

```sh
docker run --name signalshift -p 127.0.0.1:8001:8000 -v signalshift-state:/state signalshift
```

Route authorized scoring requests to POST /predict through a private network or authenticated gateway. Keep /drift and /metrics private. Keep tests on a separate instance and volume. The monitor counts accepted calls including retries. It cannot distinguish synthetic callers. The Python process defaults to memory unless DRIFT_DB points to a writable SQLite file.

GET /drift compares the last 23 complete UTC hours plus the current hour against the 44 training groups before masking. Each method has a separate count, average forecast, reference forecast and total variation distance (half the sum of absolute differences in group proportions). The SQLite table stores hourly counts by model hash, method and group. Old buckets expire from reports and are pruned on the next write. A model change starts a new series.

The initial rule requires 1,000 calls per method and flags a distance of at least 0.15. Tune both on representative stable traffic before using them for paging. Input drift alone cannot establish a loss of accuracy. Evaluating calibration or concept drift requires mature conversion outcomes.

Scrape /metrics with Prometheus. Use `signalshift_drift_alert == 1` for drift, `signalshift_drift_ready == 0` for insufficient samples and `increase(signalshift_drift_write_errors_total[5m]) > 0` for storage failures. Monitor scrape availability separately. No external notification destination is configured. Run `python test_drift.py` for isolated reference, shifted, expiry and restart checks.


### Unseen campaigns and selective feedback

From the first 2.5 million time-ordered Criteo records, keep one first impression per user. Use 391,077 users from 537 campaigns in hours [0,24) for training. Reserve campaign IDs divisible by five for evaluation in hours [36,48), [48,72) and [72,96). The combined set contains 127,813 users, 128 disjoint-from-training campaigns and 1,390 positives (1.088%). The 12-hour gap lets all training outcomes mature. Campaigns can repeat across test windows. Criteo lacks verified advertiser IDs. See the separate Tencent study above for advertiser validation.

| Method | Mean score | Log loss | Average precision |
|---|---:|---:|---:|
| All labels | 1.203% | 0.059917 | 0.01222 |
| Observed only | 3.193% | 0.069500 | 0.01203 |
| Weighted | 1.214% | 0.059934 | 0.01231 |
| Constant base rate | 1.334% | 0.060232 | 0.01088 |
| Masked context | 1.175% | 0.059834 | 0.01255 |

- **Selection bias experiment.** Simulate a mask with known inclusion probabilities of 0.90 for clicked impressions and 0.08 otherwise. It retains 138,236 training rows. The weighted fit uses reciprocal probabilities. Click status is used only for sampling, never for prediction. Completely unobserved groups cannot be recovered with this method.
- **Grouped feedback.** For the three interactive methods, a trusted preprocessing step sums exposures and conversions in 44 recency-by-context cells. The binomial optimizer sees only totals (weighted where applicable). Real row-level data is used to construct these aggregates. No differential privacy guarantee is claimed.
- **Auxiliary learning.** Predict the distribution of masked cat8 from cat3 using source-only co-occurrences smoothed with 20 prior observations. Append these probabilities to the complete-label baseline. This lightweight self-supervised experiment uses no conversion labels to form its representation.
- **Uncertainty.** Report paired 95% percentile intervals for log-loss differences versus all labels from 1,000 resamples of held-out campaigns. The masked-context difference spans zero. These intervals condition on one training sample and one simulated mask. Ranking remains weak. The windows cover a few days and overlap earlier research on this same dataset.
- **Monitoring.** Compare mean forecasts with observed rates across the three windows. This is retrospective analysis. The static site does not collect traffic or monitor production drift.

### Reproduce and serve

From the extracted project directory install requirements.txt with Python 3.12. The trained transfer.json is included. For local browsing run `python -m http.server 8000 --bind 127.0.0.1` and open http://127.0.0.1:8000/lab.html. To rebuild, use the same Criteo gzip linked below.

```sh
python train_transfer.py criteo_attribution_dataset.tsv.gz
python build_demo.py
python test_transfer.py
python -m pip install fastapi==0.141.1 uvicorn==0.52.1 httpx
python test_release.py
python -m uvicorn api:app --host 127.0.0.1 --port 8001
```

After changing transfer.json, rerun build_demo.py to refresh the embedded model and restart the API. Unknown request fields return HTTP 422.

Visit http://127.0.0.1:8001/docs for the optional local API. GET /health lists accepted values. POST /predict accepts a JSON object such as `{"recency_bin":0,"context_code":29196072,"method":"Weighted"}`. The browser and API use identical coefficients. GitHub Pages serves static files only. The optional container can be built with `docker build -t signalshift .` and run with `docker run --rm -p 127.0.0.1:8001:8000 signalshift`. Criteo-derived artifacts are for noncommercial research under CC BY-NC-SA 4.0.

## Real ad impressions · Criteo

**Should a team update its model from a handful of early conversions?** In this replay, the historical model had the lowest mean log loss at 1,000 recent impressions. At 5,000, a delay-aware intercept update narrowly won at each cutoff. The differences are small. These are exploratory results on one time window.

| New impressions | Wait after collection | Historical log loss | Naive update | Delay-aware update |
|---:|---:|---:|---:|---:|
| 1,000 | 1 h | 0.051402 | 0.051722 | 0.051692 |
| 5,000 | 1 h | 0.051402 | 0.051569 | 0.051367 |

The six scenarios use five seeded draws and three models for 90 evaluations in [ad_results.csv](ad_results.csv). All methods keep the ranking fixed (average precision 0.1062). Only the probability estimates change.

### Reproduce the ad study

Use Python 3.12. Install the dependencies with `python -m pip install -r requirements.txt`. Download [Criteo's compressed TSV](https://huggingface.co/datasets/criteo/criteo-attribution-dataset/resolve/main/criteo_attribution_dataset.tsv.gz) into the project folder. Run the following from that environment. The interactive page also works offline without downloading the dataset.

```sh
python ad_replay.py criteo_attribution_dataset.tsv.gz
python build_demo.py
```

- Read the first two million time-ordered impressions. Keep only the first per user to separate cohorts. Train logistic regression on 174,383 users in hours [0,12) using campaign and six contextual categories. No click, conversion, attribution or user identifiers enter the feature matrix.
- Estimate the distribution of time to conversion from historical positives within 12 hours. Sample 1,000 or 5,000 users from 22,113 in hours [24,30). At hours 31, 33 and 36, count only conversions that have occurred. Compare an unchanged historical model with two regularized intercept updates. The naive likelihood uses p. The corrected likelihood uses p times the historical fraction visible at that impression's age.
- Evaluate on hours [36,48) with 2,719 positives out of 230,651 users. This is a subsampled study of time to conversion, not a measurement of ad lift or ingestion latency. A single historical delay curve may miss campaign differences. No production or statistical significance claim is made.

Source: Diemert, Meynet, Lefortier and Galland (2017), [Attribution Modeling Increases Efficiency of Bidding in Display Advertising](https://arxiv.org/abs/1707.06409), AdKDD & TargetAd. [Criteo data card](https://huggingface.co/datasets/criteo/criteo-attribution-dataset). Aggregated derivatives are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). No raw ad logs are redistributed.

## Shopping simulation · UCI

Frozen rank had the lowest mean log loss across all nine simulated scenarios. The original full-update model retains its SignalShift label for reproducibility. The experiment below uses simulated reporting delays, distinct from the real conversion times above.

Open SignalShift.html offline for the shopping simulation. For a reproducible run, extract the entire ZIP, open its folder in VS Code and use PowerShell with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py
.\.venv\Scripts\python.exe test_results.py
Start-Process .\SignalShift.html
```

The run used XGBoost CPU 3.4.1 on Linux. The dependency file uses the standard matching distribution for Windows. See runs.csv for all 405 evaluations. The dashboard embeds their means.

## Study design

Sakar, C. & Kastro, Y. (2018). [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). CSV values are unchanged. Line endings are normalized. All reporting times are simulated. Revenue is a binary purchase indicator.

- Fit preprocessing and a logistic prior on 5,455 February–May sessions. Log-transform six page counts and durations. Encode traffic type, visitor type and weekend. Exclude PageValues to reduce leakage risk.
- Draw nested samples from 2,150 June–October sessions without replacement. Use the same random uniform per session across cutoffs so an observed purchase never disappears.
- Evaluate on 4,725 November–December sessions with 976 buyers. Month order approximates chronology. No exact timestamps exist here.
- Estimate p = sigmoid(Xw). If a purchase has probability q of being visible, the observed binary report has probability q × p. Minimize binary log loss on reports with a quadratic penalty around historical weights. At prediction time use p alone. See experiment.py for all penalty strengths.
- Frozen rank fits one intercept offset with the same likelihood. Adding a constant preserves ranking. Wrong delay tests sensitivity to overestimating visibility. XGBoost and the one-hidden-layer network use only current reports, so compare Delay only against Naive and Frozen rank against History only to isolate effects.

## Research note

With 1,000 current sessions and day-one reports, five runs averaged 57 visible purchases. Naive predicted 6.22% against 20.66% observed on held-out sessions. SignalShift predicted 18.48%. Inflating reporting probabilities lowered this to 12.92%. Frozen rank predicted 19.66%, reducing log loss from 0.4801 for history alone to 0.4652 with unchanged AP of 0.3565. Full updating yielded 0.3087 AP. More flexible adaptation may fit noise.

Frozen rank was added after inspecting initial test results. This comparison is exploratory. Five overlapping draws measure training variability on one holdout. Validate on untouched traffic before making deployment claims. The shopping simulation does not establish causal ad lift, impression-level prediction, click selection correction or formal privacy guarantees. Full session features cannot be used at ad serving time. Next experiment should estimate q on mature timestamped cohorts and evaluate on a new advertiser with only features available at scoring time.
