# SignalShift | Sample-Efficient Conversion Prediction with Delayed Feedback

Rahul Bochalya • M.Sc. AI & ML • IIIT Lucknow

[Open the interactive ad benchmark](https://rahulbochalya.github.io/SignalShift/) · [Shopping simulation](https://rahulbochalya.github.io/SignalShift/SignalShift.html)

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
