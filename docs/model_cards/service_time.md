# Model card: service_time (AI-02)

* **Served model:** `hgb` (baseline served: **False**)
* **Data origin:** **SYNTHETIC**  | evidence class: SYNTHETIC_CONTROLLED_EXPERIMENT
* **Features:** units, cod, gated, fragile, floor, agent_code
* **Split:** chronological, whole days, train<valid<calib<test | leakage audit passed: True

## Performance gate
* candidate must beat best baseline by >= 3% on valid
* relative improvement on validation: +30.25% -> **PASSED**

## Held-out test results (reported once)

```
served_model: hgb
served_is_baseline: False
ood_rate_on_test: 0.0000
```

**headline**: mae=1.8110, rmse=2.4656, medae=1.3731, wape=0.2029
**best_baseline**: name=global_median, mae=2.4814
**intervals**: nominal=0.9000, empirical_coverage=0.8898, mean_width=7.4314, conformal_q=0.2076
**paired_bootstrap_abs_error_vs_best_baseline**: mean_diff=-0.6704, ci95_low=-0.8027, ci95_high=-0.5501, significant=True, n=880

## Limitations
* agent_code is an identifier, not a personal trait; unseen agents are flagged OOD only by range

_Synthetic-data metrics demonstrate pipeline correctness and recovery of a known signal; they are NOT evidence of real-world accuracy._