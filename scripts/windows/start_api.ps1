# Starts the API on 127.0.0.1:8000 in the foreground. Stop with Ctrl+C.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")
$env:PYTHONPATH = "src"
& .\.venv\Scripts\python.exe -m vyoma.cli serve
