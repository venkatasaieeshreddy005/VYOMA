# Model card: demand (AI-01)

* **Served model:** `hgb` (baseline served: **False**)
* **Data origin:** **SYNTHETIC**  | evidence class: SYNTHETIC_CONTROLLED_EXPERIMENT
* **Features:** lag1, lag7, lag14, roll7, roll28, weekday, dom, month, festival, post_festival, monsoon, zone_code
* **Split:** chronological, whole days, train<valid<calib<test | leakage audit passed: True

## Performance gate
* candidate must beat best baseline by >= 3% on valid
* relative improvement on validation: +12.34% -> **PASSED**

## Held-out test results (reported once)

```
served_model: hgb
served_is_baseline: False
ood_rate_on_test: 0.1073
```

**headline**: wape=0.3148, mae=5.7595, rmse=7.8129, medae=4.4238
**best_baseline**: name=zone_weekday_mean, wape=0.3203, mae=5.8597
**intervals**: nominal=0.9000, empirical_coverage=0.8960, mean_width=22.9909, conformal_q=2.7245
**paired_bootstrap_abs_error_vs_best_baseline**: mean_diff=-0.1002, ci95_low=-0.3115, ci95_high=0.1041, significant=False, n=885

## Limitations
* 1-day-ahead horizon only
* festival calendar is an assumed demo table, not sourced holiday data

_Synthetic-data metrics demonstrate pipeline correctness and recovery of a known signal; they are NOT evidence of real-world accuracy._