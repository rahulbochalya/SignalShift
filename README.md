# SignalShift | Sample-Efficient Conversion Prediction with Delayed Feedback

Rahul Bochalya • M.Sc. AI & ML • IIIT Lucknow

Open SignalShift.html offline. For a reproducible run, extract the entire ZIP, open its folder in VS Code and use PowerShell with Python 3.12.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe experiment.py
.\.venv\Scripts\python.exe test_results.py
Start-Process .\SignalShift.html
```

The run used XGBoost CPU 3.4.1 on Linux. The dependency file uses the standard matching distribution for Windows. See runs.csv for all 405 evaluations. The dashboard embeds their means.

## Study design

Sakar, C. & Kastro, Y. (2018). [Online Shoppers Purchasing Intention Dataset](https://doi.org/10.24432/C5F88Q), UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original CSV included unchanged. All reporting times are simulated. Revenue is a binary purchase indicator.

- Fit preprocessing and a logistic prior on 5,455 February–May sessions. Log-transform six page counts and durations. Encode traffic type, visitor type and weekend. Exclude PageValues to reduce leakage risk.
- Draw nested samples from 2,150 June–October sessions without replacement. Use the same random uniform per session across cutoffs so an observed purchase never disappears.
- Evaluate on 4,725 November–December sessions with 976 buyers. Month order approximates chronology. No exact timestamps exist here.
- Estimate p = sigmoid(Xw). If a purchase has probability q of being visible, the observed binary report has probability q × p. Minimize binary log loss on reports with a quadratic penalty around historical weights. At prediction time use p alone. See experiment.py for all penalty strengths.
- Frozen rank fits one intercept offset with the same likelihood. Adding a constant preserves ranking. Wrong delay tests sensitivity to overestimating visibility. XGBoost and the one-hidden-layer network use only current reports, so compare Delay only against Naive and Frozen rank against History only to isolate effects.

## Research note

With 1,000 current sessions and day-one reports, five runs averaged 57 visible purchases. Naive predicted 6.22% against 20.66% observed on held-out sessions. SignalShift predicted 18.48%. Inflating reporting probabilities lowered this to 12.92%. Frozen rank predicted 19.66%, reducing log loss from 0.4801 for history alone to 0.4652 with unchanged AP of 0.3565. Full updating yielded 0.3087 AP. More flexible adaptation may fit noise.

Frozen rank was added after inspecting initial test results. This comparison is exploratory. Five overlapping draws measure training variability on one holdout. Validate on untouched traffic before making deployment claims. No causal ad lift, impression-level prediction, click selection correction or formal privacy guarantee is established. Full session features cannot be used at ad serving time. Next experiment should estimate q on mature timestamped cohorts and evaluate on a new advertiser with only features available at scoring time.
