# Model card: anomaly (AI-18)

* **Served model:** `isolation_forest` (baseline served: **False**)
* **Data origin:** **SYNTHETIC**  | evidence class: SYNTHETIC_CONTROLLED_EXPERIMENT
* **Features:** success_rate, min_per_stop, gps_far_m, manual_entries, cod_variance
* **Split:** n/a | leakage audit passed: True

## Results
```
robust_z_baseline: {'pr_auc': 0.27590158800792125, 'precision_at_k': 0.24, 'k': 25, 'valid_pr_auc': 0.45752581290780586}
isolation_forest: {'pr_auc': 0.9580676632572778, 'precision_at_k': 0.88, 'k': 25, 'valid_pr_auc': 0.9821499883684863}
```

## Limitations
* anomalies are INJECTED with known shapes; real-world precision is unknown
* an anomaly score is a review prompt, never evidence of misconduct

_Synthetic-data metrics demonstrate pipeline correctness and recovery of a known signal; they are NOT evidence of real-world accuracy._