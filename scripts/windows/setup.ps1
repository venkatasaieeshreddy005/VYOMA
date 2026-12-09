# Native Windows setup: creates a project-local virtual environment. No admin rights, no system changes,
# no execution-policy change (we call .venv\Scripts\python.exe directly instead of Activate.ps1).
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")
if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw "Python 3.11+ not found. Install from python.org (user install, no admin needed)." }
python -c "import sys; assert sys.version_info >= (3,11), 'Python 3.11+ required'"
if (-not (Test-Path ".venv")) { python -m venv .venv }
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if (-not (Test-Path ".env")) { Copy-Item .env.example .env; Write-Host "Created .env - run '.\.venv\Scripts\python.exe -m vyoma.cli keys' and paste the output into it." }
Write-Host "Setup complete. Next: scripts\windows\run_tests.ps1"
