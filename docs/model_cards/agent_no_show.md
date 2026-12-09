# Model card: agent_no_show (AI-05)

* **Served model:** `logreg` (baseline served: **False**)
* **Data origin:** **SYNTHETIC**  | evidence class: SYNTHETIC_CONTROLLED_EXPERIMENT
* **Features:** weekday, monsoon, festival, prev_absences_30d, tenure_months, shift_hours
* **Split:** chronological, whole days, train<valid<calib<test | leakage audit passed: True

## Performance gate
* candidate PR-AUC must exceed best baseline by >= 3% (relative) on valid
* relative improvement on validation: +34.59% -> **PASSED**

## Held-out test results (reported once)

```
served_model: logreg
served_is_baseline: False
calibration_method: platt
pr_auc: 0.1203
pr_auc_best_baseline: 0.0969
prevalence_test: 0.0614
brier_raw: 0.0567
brier_calibrated: 0.0567
brier_prevalence_baseline: 0.0579
ece_raw: 0.0161
ece_calibrated: 0.0131
ood_rate_on_test: 1.0000
```

**paired_bootstrap_sq_error_vs_prevalence**: mean_diff=-0.0013, ci95_low=-0.0030, ci95_high=0.0005, significant=False, n=1367
**recall_at_precision**: precision_floor=0.0907, recall=0.7143

## Limitations
* uses operational history only; never infer or use sensitive personal traits
* labels are SYNTHETIC

_Synthetic-data metrics demonstrate pipeline correctness and recovery of a known signal; they are NOT evidence of real-world accuracy._