$ErrorActionPreference = 'Stop'
& (Join-Path $PSScriptRoot 'Start_Lab_Publisher.ps1')
$publisherConfig = Get-Content -LiteralPath (Join-Path (Split-Path $PSScriptRoot) '.local/lab-publisher/config.json') -Raw | ConvertFrom-Json
$fleetCampaign = $publisherConfig.activeFleet
if (-not $fleetCampaign -or $fleetCampaign -notmatch '^[A-Za-z0-9_-]+$') { throw 'A valid activeFleet campaign must be configured before automatic startup.' }
$fleetPackage = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../Pristine_Skies_Fleet'))
$fleetRun = Join-Path $fleetPackage ('runs/'+$fleetCampaign)
$fleetPython = [IO.Path]::GetFullPath((Join-Path $fleetPackage '../../work/ps_pipeline_env/Scripts/python.exe'))
if (Test-Path -LiteralPath (Join-Path $fleetRun 'STOP')) { Write-Output 'Explicit fleet stop marker retained. Use Start_Fleet.ps1 to resume.'; exit 0 }
$fleetState = (& $fleetPython (Join-Path $fleetPackage 'fleet.py') status --run $fleetRun | ConvertFrom-Json)
if ($LASTEXITCODE -ne 0) { throw 'Fleet checkpoint could not be read.' }
if ($fleetState.status -eq 'benchmark_met') { Write-Output 'Fleet already reached its verified benchmark.'; exit 0 }
if ($fleetState.pid) {
    $fleetProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$($fleetState.pid)" -ErrorAction SilentlyContinue
    if ($fleetProcess -and $fleetProcess.CommandLine -like '*fleet.py*run*' -and $fleetProcess.CommandLine.Contains($fleetRun)) { Write-Output 'Concurrent fleet is already running.'; exit 0 }
}
if ($fleetState.status -eq 'blocked') { Write-Output 'Fleet checkpoint requires investigation. See the retained blocker.'; exit 0 }
& (Join-Path $fleetPackage 'Start_Fleet.ps1') -Campaign $fleetCampaign
