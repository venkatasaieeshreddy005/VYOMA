# Training on Google Colab Free (CPU is enough)

Colab Free resources are **not guaranteed**: sessions can disconnect, RAM/GPU vary, and nothing outside `/content` or Drive survives. VYOMA's models are CPU GBDT/linear models, so **no GPU is needed**.
Design: Colab = experiments and heavier training; your laptop = tests, inference, API, optimisation, demos. Do not host the API on Colab.

## One-time preparation (laptop)
1. Zip the project folder (without `.env`, `.vyoma`, `artifacts`, datasets) as `VYOMA.zip` and upload it to Drive: `MyDrive/vyoma/VYOMA.zip`. Never put keys or private data in the notebook or the zip.
2. If you use a real dataset: download it yourself, upload to Drive, record its license/checksum (notebook 01).

## Synthetic pipeline check (notebook `04_train_synthetic_resumable.ipynb`)
Mounts Drive, unzips the project, installs pinned requirements, runs `python -m vyoma.cli job-train --out <Drive>/jobs/run1 --tasks all`.
Each task is an independent unit: outputs are written to a temp folder, atomically renamed, and `DONE.json` (with the artifact SHA-256) is written **last**. **If the runtime dies, re-run the last cell**: valid units are skipped, corrupt/incomplete ones retrained
(`tests/test_jobs.py` simulates a corrupt artifact and a missing marker).

## Real dataset (notebook `05_train_real_dataset.ipynb`)
Copy `configs/datasets/custom_task_template.yaml`, replace every `SOURCE_*` with the true column names, set `dataset_id` (must be in the catalogue; unknown licenses are refused). The job verifies the catalogue checksum, confines the path, maps columns, then runs the same leakage-safe pipeline
(chronological split, baselines, candidates, conformal, calibration, ablation). Review `report.json` and `model_card.md` before importing. Claims are limited to that dataset's geography/period/population.
LightGBM/XGBoost/CatBoost are used automatically if `pip install -r requirements-optional.txt` was run in the notebook (then they join the candidate list; not executed in my build).

## Bring results home (laptop)
```powershell
.\.venv\Scripts\python.exe -m vyoma.cli job-import "D:\path\to\jobs\run1"      # verifies checksums, registers CANDIDATES (no promotion)
.\.venv\Scripts\python.exe -m vyoma.cli promote service_time 1.1.0             # dry run: shows the champion/challenger result
.\.venv\Scripts\python.exe -m vyoma.cli promote service_time 1.1.0 --i-approve # a human decision
.\.venv\Scripts\python.exe -m vyoma.cli verify
```
Note: `promote` compares against the **synthetic** test partition; for a model trained on real data you must also compare on that dataset's held-out partition (use the report's paired bootstrap) before approving.
Mapping to the specification's notebook list: 00, 01, 04, 05 and 13 are provided; the other stages (feature pipeline, baselines, geospatial, routing benchmark, Pareto, simulation, drift) are exposed as CLI commands (`benchmark`, `demo`, `report`) and library functions instead of separate notebooks.
**None of the notebooks was executed in Colab by me** (no network); their code paths are the tested CLI/library calls.
