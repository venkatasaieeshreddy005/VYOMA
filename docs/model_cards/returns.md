# Model card: returns (AI-06)

* **Served model:** `zone_weekday_mean` (baseline served: **True**)
* **Data origin:** **SYNTHETIC**  | evidence class: SYNTHETIC_CONTROLLED_EXPERIMENT
* **Features:** lag1, lag7, lag14, roll7, roll28, weekday, dom, month, festival, post_festival, monsoon, zone_code
* **Split:** chronological, whole days, train<valid<calib<test | leakage audit passed: True

## Performance gate
* candidate must beat best baseline by >= 3% on valid
* relative improvement on validation: -5.09% -> **NOT PASSED**

## Held-out test results (reported once)

```
served_model: zone_weekday_mean
served_is_baseline: True
ood_rate_on_test: 0.1028
```

**headline**: wape=0.6361, mae=1.0709, rmse=1.4308, medae=0.9032
**best_baseline**: name=zone_weekday_mean, wape=0.6361, mae=1.0709
**intervals**: nominal=0.9000, empirical_coverage=0.8927, mean_width=3.5425, conformal_q=2.0968
**paired_bootstrap_abs_error_vs_best_baseline**: mean_diff=0.0000, ci95_low=0.0000, ci95_high=0.0000, significant=False, n=885

## Limitations
* SYNTHETIC returns derived from lagged demand by thinning

_Synthetic-data metrics demonstrate pipeline correctness and recovery of a known signal; they are NOT evidence of real-world accuracy._