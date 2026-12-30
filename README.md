# SignalShift | Sample-Efficient Conversion Prediction with Delayed Feedback

Rahul Bochalya • M.Sc. AI & ML • IIIT Lucknow

## When should an ad model update?

A recent impression may still convert. Treating every pending outcome as a negative can push purchase estimates too low. SignalShift estimates how many conversions would already be visible at each impression's age, then adjusts the logistic model's intercept. This changes probabilities while preserving the ranking.

**[Try the timing study](https://rahulbochalya.github.io/SignalShift/)** · [Demo guide](Interview.md) · [Model code](ad_replay.py) · [Automated checks](https://github.com/rahulbochalya/SignalShift/actions/workflows/verify.yml)

### One hour after the sampling window closes

Each row averages five training draws on a shared Criteo test window. Lower log loss is better. A win means the delay-aware update beat history on the same draw.

| Recent impressions | History | Naive update | Delay-aware update | Wins |
|---:|---:|---:|---:|---:|
| 1,000 | **0.05140184** | 0.05172233 | 0.05169206 | 0/5 |
| 5,000 | 0.05140184 | 0.05156895 | **0.05136731** | 3/5 |

**Decision.** Keep the historical model for the smaller sample. At 5,000 impressions the mean gain is small and two draws still favor history. Before automating updates, repeat the comparison across independent dates and campaigns and check whether the delay distribution changes. These results measure prediction quality. Incremental sales would require a controlled experiment.

**Reproduce the comparison** with Python 3.12 from the repository root. No downloads or API credentials are needed once you have the repository.

```bash
python test_release.py TimingStudy
```

This checks all 90 rows in [ad_results.csv](ad_results.csv) and prints paired results for 1, 3 and 6 hours. It uses saved scores. Training from raw data is described below.

## [Live prediction lab](https://rahulbochalya.github.io/SignalShift/lab.html) · [Timing study](https://rahulbochalya.github.io/SignalShift/) · [Shopping simulation](https://rahulbochalya.github.io/SignalShift/SignalShift.html)

For offline use, extract the ZIP and double-click **lab.html**. All three demos work without a server. Choose an anonymous context and click recency. The browser calculates a new 12-hour conversion score locally. The interface shows the log-odds terms, sample support, and uncertainty of the holdout comparison. The scores describe a subsampled dataset and should not be used as production purchase probabilities.

## Architecture and live checks

[API docs](https://signalshift-672r.onrender.com/docs) · [Service health](https://signalshift-672r.onrender.com/health) · [Five-fold results](benchmark.json) · [Few-shot results](few_shot.json)

```mermaid
flowchart LR
  A[Prediction lab] --> B[Offline logistic score]
  A -->|Optional check| C[Public demo API]
  C --> D[Shared Criteo weights]
  E[Authorized scoring client] -.-> F[Private prediction API]
  F --> D
  F --> G[Hourly SQLite aggregates]
  G --> H[Private drift and metrics]
  H -.-> I[Optional alert job]
  J[Mature group counts] -.-> K[Candidate training and review]
```

The lab sends only the selected context, recency group and method when you choose **Verify with live API**. The public API can take time to wake up. Scores remain available offline. The explanation computes exact interventional SHAP contributions on the additive log-odds scale. Each term is centered on its training-frequency average. Adding both terms to the training mean logit recovers the original logit.

### How many labels help?

The [few-shot experiment](few_shot.py) tests 576,444 evening clicks from 276 advertisers on day 19. We reserve the advertiser's fold from day 17, estimate a conversion-rate prior on the other four folds, then update it with the first 5 or 20 clicks before 06:00. Their 12-hour outcomes mature before testing at 18:00. Each advertiser must have at least 20 early clicks. Each user appears once across the selected days. With prior weight 50, the estimate is (50 × source rate + observed positives) / (50 + labels).

| Early labels per advertiser | Log loss ↓ |
|---:|---:|
| 0 | 0.115546 |
| 5 | 0.114485 |
| 20 | 0.111936 |

This measures advertiser-rate adaptation on one historical day. Small advertisers without enough early clicks are excluded. Run `python few_shot.py path/to/data` using the Tencent files below.

### Five advertiser folds

Run `python benchmark.py path/to/data`. Reserve one advertiser ID remainder modulo five at a time. Across folds, 469 advertisers and 1,845,851 day-19 users contribute test cases. Use nested random day-17 training samples. Values are unweighted mean fold log losses. Compare models only within a row.

| Labels | Constant | Logistic | Pretext + logistic | MLP | Grouped logistic |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.127616 | 0.130817 | 0.130950 | 0.131316 | 0.130817 |
| 5,000 | 0.127626 | 0.126492 | 0.126565 | 0.134581 | 0.126492 |
| 10,000 | 0.127749 | 0.124876 | 0.125029 | 0.130700 | 0.124876 |

At 1,000 labels the constant wins. At larger budgets logistic and its grouped equivalent lead. The pretext feature estimates platform probabilities by position on 30,000 additional source clicks without conversion labels. The 32/16-unit neural network uses a 35-epoch cap. Some runs hit that cap. We replaced accuracy-based stopping after inspecting a pilot, so the comparison is exploratory. Grouped fitting uses feature-cell class counts after local encoding. Small cells may reveal information. There is no differential privacy guarantee. These studies reuse overlapping Tencent cohorts and are separate from the live Criteo model.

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

[View monitoring runs](https://github.com/rahulbochalya/SignalShift/actions/workflows/verify.yml). On push or manual dispatch, the container check builds the Dockerfile and exercises the non-root API on loopback. It verifies health, 132 public demo predictions, 3 invalid samples and unauthenticated access rejection. For a local repeat, start a fresh container on port 8001 and run `python smoke_test.py`.

The public demo check runs in Chrome every six hours and on manual dispatch or push. It follows links across all three dashboards, checks rendered results, switches prediction methods and flags JavaScript errors. Failures appear in GitHub Actions. Notifications depend on GitHub account preferences. The schedule is periodic and can be delayed. This is synthetic availability monitoring, without visitor tracking.

The optional API provides Prometheus-format counters at /metrics. Request totals by response class and cumulative handling time reset on restart and are per process. GitHub Pages hosts only the static app. The scoring API monitors input drift automatically for authenticated POST /predict calls. Public POST /demo calls are excluded. No production feed or outcome labels are attached here.

### Storage and scheduled checks

[Monitor status](https://signalshift-672r.onrender.com/monitor-status) lists the configured backend and whether private scoring has a key. A 200 response means no active alert. An empty sample is inconclusive. HTTP 503 signals drift or recorded write failures. Database read errors also fail the check. Scheduled and manually dispatched GitHub checks query this endpoint without private credentials. Enable GitHub Actions email notifications for failures to receive a workflow alert. No live traffic is required for availability checks.

For storage across Render restarts, configure SIGNALSHIFT_POSTGRES_URL as a private environment secret with a PostgreSQL connection URI using sslmode=verify-full and a trusted root certificate (for example sslrootcert=system on compatible libpq builds). Use a dedicated database role with table creation and read/write rights in a dedicated schema. The application creates signalshift_counts. Verify storage reports postgres after deployment. Existing SQLite history is not imported. Only the rolling time window is retained. If unset, SQLite remains the default. Install `psycopg[binary]==3.2.9` and `pgserver==0.1.4` on Linux for the optional isolated `python postgres_check.py` check.

Only connect authorized traffic whose features use the same taxonomy and meanings as the training data. Unrelated ad IDs cannot be substituted for Criteo context codes. Confirm data and model licensing before any commercial use. Never submit personal identifiers, credentials or raw click logs in the prediction body.

### Monitor a private scoring service

Public routes are /demo and /health plus documentation. Private /predict, /metrics and /drift require X-API-Key. Set SIGNALSHIFT_KEY through a trusted server secret manager to a random value of at least 32 characters. Without it, private routes return 401. Never embed the key in the website. Shared per-process rolling limits allow 180 demo and 3,000 private scoring calls per minute after validation. Use an upstream gateway for per-client quotas. Render Free provides ephemeral storage. The volume example below is for an operator-controlled Docker host.

Run `python load_check.py` with the API dependencies. One isolated loopback run with in-memory SQLite and eight workers completed 1,000 authenticated requests with zero errors, 815 requests/s and 13.3 ms p95. The deliberately shifted fixture triggered an alert. Remote latency and capacity remain unmeasured.

**Optional operator jobs.** On a private scheduler invoke `python operations.py alert` with MONITOR_ORIGIN, SIGNALSHIFT_KEY, SMTP_HOST, SMTP_USER, SMTP_PASSWORD, SMTP_FROM and ALERT_TO set through secrets. Each invocation sends one SMTP-over-TLS message if drift or write errors are present. Repeated invocations can repeat alerts. Tests use a mock SMTP server. No scheduler or mailbox is connected by default.

For each new mature batch run `python operations.py train counts.csv > candidate.json`. Supply disjoint chronological train and validation groups using columns split, recency_bin, context_code, total, positive. Each split needs all 44 cells, at least 20 examples per cell and fully observed 12-hour labels. The data owner must verify those time and identity boundaries before aggregation. This fits a new All labels candidate and compares validation loss against the incumbent. Review manually before promotion. Never retrain on demo predictions.

Build the image with the command below in the API section. For a single instance with restart persistence, run:

```sh
docker run -e SIGNALSHIFT_KEY --name signalshift -p 127.0.0.1:8001:8000 -v signalshift-state:/state signalshift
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

After changing transfer.json, rerun build_demo.py to refresh the embedded model and restart the API. Unknown prediction fields return HTTP 422 after any required authentication.

Visit http://127.0.0.1:8001/docs for the optional local API. GET /health lists accepted values. POST /demo accepts a JSON object such as `{"recency_bin":0,"context_code":29196072,"method":"Weighted"}`. The browser and API use identical coefficients. GitHub Pages serves static files only. The optional container can be built with `docker build -t signalshift .` and run with `docker run --rm -p 127.0.0.1:8001:8000 signalshift`. Criteo-derived artifacts are for noncommercial research under CC BY-NC-SA 4.0.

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
