# Train synthetic candidates, approve them locally (explicit --i-approve), run the end-to-end demo.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..\..")
$env:PYTHONPATH = "src"
$py = ".\.venv\Scripts\python.exe"
& $py -m vyoma.cli train
foreach ($t in "demand","service_time","travel_time","delivery_failure","agent_no_show","returns") { & $py -m vyoma.cli promote $t 1.1.0 --i-approve }
& $py -m vyoma.cli demo
