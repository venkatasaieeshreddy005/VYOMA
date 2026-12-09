# Model card: delivery_failure (AI-04)

* **Served model:** `rule_score` (baseline served: **True**)
* **Data origin:** **SYNTHETIC**  | evidence class: SYNTHETIC_CONTROLLED_EXPERIMENT
* **Features:** attempt_no, first_time, cod, gated, window_code, pref_match, cust_failures
* **Split:** chronological, whole days, train<valid<calib<test | leakage audit passed: True

## Performance gate
* candidate PR-AUC must exceed best baseline by >= 3% (relative) on valid
* relative improvement on validation: -1.63% -> **NOT PASSED**

## Held-out test results (reported once)

```
served_model: rule_score
served_is_baseline: True
calibration_method: platt
pr_auc: 0.1889
pr_auc_best_baseline: 0.1889
prevalence_test: 0.0904
brier_raw: 0.0961
brier_calibrated: 0.0787
brier_prevalence_baseline: 0.0823
ece_raw: 0.1266
ece_calibrated: 0.0088
ood_rate_on_test: 0.0017
```

**paired_bootstrap_sq_error_vs_prevalence**: mean_diff=-0.0036, ci95_low=-0.0058, ci95_high=-0.0016, significant=True, n=1758
**recall_at_precision**: precision_floor=0.1742, recall=0.4277

## Limitations
* labels are SYNTHETIC with a known logistic ground truth

_Synthetic-data metrics demonstrate pipeline correctness and recovery of a known signal; they are NOT evidence of real-world accuracy._