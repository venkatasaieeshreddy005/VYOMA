$ErrorActionPreference = "Stop"
Write-Host "=== Launching VYOMA Logistics Intelligence Platform ===" -ForegroundColor Cyan

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    python -m venv .venv
}

.\.venv\Scripts\pip.exe install -q fastapi uvicorn pydantic pandas numpy scikit-learn lightgbm xgboost shap joblib pyyaml httpx

$env:PYTHONPATH = "src"
$env:VYOMA_JOBS_DIR = "models\jobs"

Write-Host "Swagger UI will be available at: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)" -ForegroundColor Green
.\.venv\Scripts\uvicorn.exe vyoma.api.app:create_app --factory --host 127.0.0.1 --port 8000
