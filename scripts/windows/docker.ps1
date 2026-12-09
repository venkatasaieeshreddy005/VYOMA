# Optional Docker helpers (Docker Desktop NOT required for VYOMA).  Usage: .\scripts\windows\docker.ps1 build|up|down|logs|status|clean
param([Parameter(Mandatory=$true)][ValidateSet("build","up","down","logs","status","clean")][string]$Action)
Set-Location (Join-Path $PSScriptRoot "..\..")
switch ($Action) {
  "build"  { docker compose build }
  "up"     { docker compose up -d; docker compose ps }
  "down"   { docker compose down }
  "logs"   { docker compose logs --tail 100 -f }
  "status" { docker compose ps; docker inspect --format "{{.State.Health.Status}}" (docker compose ps -q vyoma) }
  "clean"  { docker compose down -v --rmi local; Write-Host "Removed containers, the vyoma-data volume (audit DB, models!) and the local image." }
}
