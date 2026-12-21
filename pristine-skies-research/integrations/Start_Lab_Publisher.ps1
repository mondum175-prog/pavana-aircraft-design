$ErrorActionPreference = 'Stop'
$researchRoot = Split-Path $PSScriptRoot
$publisherLocal = Join-Path $researchRoot '.local/lab-publisher'
$researchPython = [System.IO.Path]::GetFullPath((Join-Path $researchRoot '../../work/ps_pipeline_env/Scripts/python.exe'))
$publisherScript = Join-Path $PSScriptRoot 'lab_publish.py'
if (-not (Test-Path -LiteralPath (Join-Path $publisherLocal 'publish.key'))) { throw 'Publisher setup is missing.' }
if (Test-Path -LiteralPath (Join-Path $publisherLocal 'status.json')) {
    $publisherStatus = Get-Content -LiteralPath (Join-Path $publisherLocal 'status.json') -Raw | ConvertFrom-Json
    $publisherProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$($publisherStatus.pid)" -ErrorAction SilentlyContinue
    if ($publisherProcess -and $publisherProcess.CommandLine -like '*lab_publish.py*') { Write-Output 'Lab publisher is already running.'; exit 0 }
}
$stopFile=Join-Path $publisherLocal 'STOP'
if (Test-Path -LiteralPath $stopFile) { Remove-Item -LiteralPath $stopFile }
Start-Process -FilePath $researchPython -ArgumentList @('-u',('"'+$publisherScript+'"')) -WorkingDirectory $researchRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $publisherLocal 'publisher.log') -RedirectStandardError (Join-Path $publisherLocal 'publisher-error.log') | Out-Null
Write-Output 'Started the lab publisher in the background.'
