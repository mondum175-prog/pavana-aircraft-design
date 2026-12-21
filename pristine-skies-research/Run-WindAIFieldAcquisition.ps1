param([ValidateSet('Register','Worker','Status')][string]$Action = 'Status')

$ErrorActionPreference = 'Stop'
$appRoot = $PSScriptRoot
$workspace = (Resolve-Path -LiteralPath (Join-Path $appRoot '..\..')).Path
$taskName = 'PAVANA Aerospace - Wind AI Field Acquisition'
$python = Join-Path $workspace 'work/airfoil_tandem/env/Scripts/python.exe'
$dependencyPath = Join-Path $workspace 'work/airfoil_tandem/windai_deps'
$status = 'D:/PAVANA-Archive/Research/WindAI-field-pilot/author-five-acquisition.json'
$fieldReport = Join-Path $appRoot 'artifacts/airfoil_tandem/windai-paper-method/field-cohort-report.json'
$powershell = (Get-Command powershell.exe).Source
$arguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Worker' -f $PSCommandPath

if ($Action -eq 'Worker') {
    $env:PYTHONPATH = $dependencyPath
    $env:OMP_NUM_THREADS = '1'
    $env:OPENBLAS_NUM_THREADS = '1'
    Push-Location -LiteralPath $appRoot
    try {
        & $python -B -u -m integrations.windai_field_acquire
        if ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $status) -and -not (Test-Path -LiteralPath $fieldReport)) {
            $acquisition = Get-Content -LiteralPath $status -Raw | ConvertFrom-Json
            if ($acquisition.phase -eq 'ready_for_field_training') {
                $env:PYTHONPATH = "$dependencyPath;D:/PAVANA-Archive/Research/WindAI-field-pilot/deps"
                & $python -B -u -m integrations.windai_field_benchmark
            }
        }
        exit $LASTEXITCODE
    } finally {
        Pop-Location
    }
}

if ($Action -eq 'Register') {
    if (-not (Test-Path -LiteralPath $python) -or -not (Test-Path -LiteralPath (Join-Path $dependencyPath 'h5py'))) {
        throw 'PAVANA Python or h5py is unavailable.'
    }
    $existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($existing) {
        if ($existing.Actions.Count -ne 1 -or $existing.Actions[0].Arguments -ne $arguments `
            -or $existing.Actions[0].WorkingDirectory -ne $appRoot -or $existing.Actions[0].Execute -ne $powershell) {
            throw "Existing task $taskName has a different worker action."
        }
    } else {
        $who = [Security.Principal.WindowsIdentity]::GetCurrent().Name
        $worker = New-ScheduledTaskAction -Execute $powershell -Argument $arguments -WorkingDirectory $appRoot
        $signIn = New-ScheduledTaskTrigger -AtLogOn -User $who
        $retry = New-ScheduledTaskTrigger -Once -At ((Get-Date).AddMinutes(15)) -RepetitionInterval (New-TimeSpan -Minutes 15)
        $retry.Repetition.StopAtDurationEnd = $false
        $principal = New-ScheduledTaskPrincipal -UserId $who -LogonType Interactive -RunLevel Limited
        $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
            -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
        Register-ScheduledTask -TaskName $taskName -Action $worker -Trigger @($signIn, $retry) -Principal $principal `
            -Settings $settings -Description 'Acquire bounded public Wind AI fields to the verified Seagate without dispatching solvers.' | Out-Null
    }
    Start-ScheduledTask -TaskName $taskName
}

Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue | Format-Table TaskName,State
if (Test-Path -LiteralPath $status) {
    $file = [IO.File]::Open($status, 'Open', 'Read', 'ReadWrite, Delete')
    try {
        $reader = [IO.StreamReader]::new($file)
        $reader.ReadToEnd() | ConvertFrom-Json | Format-List phase,required_shape_count,retained_shape_count,charged_http_bytes,current_shape,updated_utc
    } finally {
        $file.Dispose()
    }
}
