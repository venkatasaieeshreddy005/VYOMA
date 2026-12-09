# Model card: travel_time (AI-03)

* **Served model:** `hgb` (baseline served: **False**)
* **Data origin:** **SYNTHETIC**  | evidence class: SYNTHETIC_CONTROLLED_EXPERIMENT
* **Features:** base_min, km, hour, weekday, monsoon, origin_zone, dest_zone
* **Split:** chronological, whole days, train<valid<calib<test | leakage audit passed: True

## Performance gate
* candidate must beat best baseline by >= 3% on valid
* relative improvement on validation: +5.39% -> **PASSED**

## Held-out test results (reported once)

```
served_model: hgb
served_is_baseline: False
ood_rate_on_test: 1.0000
```

**headline**: mae=14.4771, rmse=23.9745, medae=7.7306, wape=0.2515
**best_baseline**: name=routing_x_median_congestion, mae=15.9184
**intervals**: nominal=0.9000, empirical_coverage=0.8923, mean_width=51.7691, conformal_q=1.8245
**paired_bootstrap_abs_error_vs_best_baseline**: mean_diff=-1.4413, ci95_low=-1.8699, ci95_high=-0.9636, significant=True, n=1254

## Limitations
* trained on SYNTHETIC congestion; no live traffic

_Synthetic-data metrics demonstrate pipeline correctness and recovery of a known signal; they are NOT evidence of real-world accuracy._