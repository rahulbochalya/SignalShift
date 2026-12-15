# SignalShift demo guide | Rahul Bochalya

## New campaign demo

Open the [prediction lab](https://rahulbochalya.github.io/SignalShift/lab.html). Keep context fixed and compare Observed only with Weighted. The visibility mask is simulated. Overrepresenting clicks inflated the average score from a test rate of 1.09% to 3.19%. Weighting brought the estimate to 1.21%. Access to a nonzero fraction of unclicked examples matters. A zero inclusion probability makes the inverse undefined.

Select the individual time windows. Explain that a confidence interval spanning zero leaves the direction of improvement uncertain. These are unseen campaigns, not verified unseen advertisers. The model is a research tool with weak ranking performance.

## Live ad demo

Open [SignalShift](https://rahulbochalya.github.io/SignalShift/). Select 1,000 impressions and a one-hour wait. The historical model has the lowest mean log loss. Switch to 5,000 impressions. The delay-aware update now has a small advantage. This comparison uses one test window and five training draws. It does not establish a universal threshold.

**What is the outcome?** A conversion within 12 hours of a user’s first sampled impression. The Criteo timestamps measure time to conversion. A purchase after an ad does not prove the ad caused it.

**Why does average precision stay fixed?** Both updates add a single constant to the log odds. The probability estimates change but the ordering stays the same.

**What would you test next?** Repeat across dates and advertisers, evaluate calibration by campaign, and estimate uncertainty using independent time windows.

## 30-second pitch

I tested when an ad model should update from incomplete outcomes. I used the first two million Criteo impressions, separated users and time windows, and evaluated on 230,651 later impressions. With 1,000 recent examples, keeping the historical model worked best. With 5,000, adjusting the intercept for conversion timing slightly improved log loss. I would test whether the effect persists across campaigns before deployment.

## Shopping simulation

Choose **Shopping simulation** from the live demo. This separate study uses real purchase labels and simulated reporting delays.

**1. Select 1,000 sessions and Day 1.** Across five runs, an average of 57 purchases had been reported by day one. A missing report could still represent a purchase. Switch to Day 7 and the same training samples show an average of 170 purchases. The actual test rate stays fixed because it comes from a separate set of 4,725 sessions.

**2. Compare log loss.** Lower values are better. Log loss penalizes confident mistakes heavily. Compare History only with Frozen rank. Frozen rank adds the same offset to every session’s log odds. This changes the predicted probabilities while preserving the order of sessions.

**3. Select Buyers in top 500.** Frozen rank identified 199 actual buyers among the 500 highest-scoring sessions. This measures how well the model ranks buyers. It does not establish how many additional sales an ad would generate.

**4. Test the delay assumption.** Return to Day 1 and select Predicted purchase rate. Compare SignalShift with Wrong delay. When the model assumes that more reports have already arrived than actually have, it can underestimate the final purchase rate.

## Shopping study pitch

I tested how much of a purchase model to retrain when only 57 positive reports were visible on average. I simulated reporting delays over real shopping outcomes. Updating just one intercept kept the historical ranking intact and improved log loss. Updating every weight hurt ranking in the same scenario. I'd next test this with real reporting timestamps on unseen campaigns.

## Questions to practise

- Why multiply by q? If 20 of 100 sessions buy and half report today, expect 10 reports. The likelihood fits those 10 while estimating the underlying 20.
- Why avoid accuracy? Predicting no purchases gets roughly 79% accuracy here and identifies zero buyers.
- What is the biggest limitation? We know the simulated delay probabilities. Real reporting speeds can drift. Also the model uses historical labels beyond the 1,000 new sessions.
- How would you handle privacy? This experiment needs individual outcomes. A separate experiment could fit cohort counts and evaluate the loss in utility. Aggregation alone does not establish differential privacy.
