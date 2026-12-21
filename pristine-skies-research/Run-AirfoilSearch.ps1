param(
    [ValidateSet('Start', 'Status', 'Pause', 'Resume', 'Worker')]
    [string]$Action = 'Status'
)

$ErrorActionPreference = 'Stop'
$appRoot = $PSScriptRoot
$stateDirectory = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/airfoil_tandem/continuous'))
$python = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/airfoil_tandem/env/Scripts/python.exe'))
$ollamaLauncher = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/ollama_setup_2026-12-01/Start-LocalOllama.ps1'))
$statusPath = Join-Path $stateDirectory 'status.json'
$resourcePath = Join-Path $stateDirectory 'worker-resources.json'
$stopPath = Join-Path $stateDirectory 'STOP'
$taskName = 'PAVANA Aerospace - Continuous Airfoil Search'
$taskPath = '\'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$taskOwner = $identity.Name
$actionShell = (Get-Command powershell.exe).Source
$scriptPath = Join-Path $appRoot 'Run-AirfoilSearch.ps1'
$taskArguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Worker' -f $scriptPath

function Get-AirfoilTask {
    Get-ScheduledTask -TaskName $taskName -TaskPath $taskPath -ErrorAction SilentlyContinue
}

function Confirm-AirfoilTask($Task) {
    if (@($Task.Actions).Count -ne 1 -or
        $Task.Actions[0].Execute -ne $actionShell -or
        $Task.Actions[0].Arguments -ne $taskArguments -or
        $Task.Actions[0].WorkingDirectory -ne $appRoot -or
        $Task.Settings.MultipleInstances -ne 'IgnoreNew' -or
        $Task.Settings.ExecutionTimeLimit -ne 'PT0S' -or
        $Task.Principal.LogonType -ne 'Interactive' -or
        $Task.Principal.RunLevel -ne 'Limited') {
        throw "The existing task named $taskName has a different action or execution policy."
    }

    $principal = $Task.Principal.UserId
    if ($principal -notin @($taskOwner, $env:USERNAME, $identity.User.Value)) {
        throw "The existing task named $taskName has a different user."
    }
}

function Read-AirfoilStatus {
    if (Test-Path -LiteralPath $statusPath) {
        # Permit the Python worker's atomic replace while PowerShell reads its status.
        $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        try {
            $stream = [IO.File]::Open($statusPath, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
            try {
                $reader = [IO.StreamReader]::new($stream)
                try {
                    $reader.ReadToEnd() | ConvertFrom-Json
                } finally {
                    $reader.Dispose()
                }
            } finally {
                $stream.Dispose()
            }
        } catch [IO.FileNotFoundException] {
            return
        }
    }
}

function Get-AirfoilStatus {
    $task = Get-AirfoilTask
    $taskState = 'NotRegistered'
    $lastTaskResult = $null
    if ($task) {
        $taskState = [string]$task.State
        $lastTaskResult = (Get-ScheduledTaskInfo -TaskName $taskName -TaskPath $taskPath).LastTaskResult
    }
    $snapshot = Read-AirfoilStatus
    $workerStatus = $null
    if ($snapshot) {
        $workerStatus = [ordered]@{
            phase = $snapshot.phase
            pid = $snapshot.pid
            updated_utc = $snapshot.updated_utc
            new_trials = $snapshot.new_trials
            active_slots = @($snapshot.active | Where-Object { $_ }).Count
            worker_count = $snapshot.worker_count
            solver_threads = $snapshot.solver_threads
            native_output_root = $snapshot.native_output_root
            best_drag_trial = $snapshot.best_drag.id
            best_drag_change_percent = $snapshot.best_drag.mean_drag_improvement_percent
            matched_training_baseline = $snapshot.matched_training_baseline.candidate_id
            best_vs_training_baseline_percent = $snapshot.best_vs_training_baseline.mean_improvement_percent
            best_lower_moment_trial = $snapshot.best_moment_tradeoff.id
            paper_success_verified = $snapshot.phase -eq 'success'
        }
    }
    $logFolder = Join-Path $stateDirectory 'logs'
    $lastLog = Get-ChildItem -LiteralPath $logFolder -Filter 'worker-*.out.log' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    [pscustomobject]@{
        task = $taskName
        task_state = $taskState
        last_task_result = $lastTaskResult
        stop_requested = (Test-Path -LiteralPath $stopPath)
        resume_trigger = 'This Windows user signs in'
        status_path = $statusPath
        worker_status = $workerStatus
        latest_log = $lastLog.FullName
    } | ConvertTo-Json -Depth 12
}

function Test-AirfoilSuccess {
    $status = Read-AirfoilStatus
    return ($status -and $status.phase -eq 'success')
}

function Start-LocalAdvisor($Log) {
    try {
        $version = Invoke-RestMethod 'http://127.0.0.1:11434/api/version' -TimeoutSec 3
        if ($version.version) { return }
    } catch {
        # Reuse the existing loopback-only launcher if Ollama is unavailable.
    }
    $previousErrorPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $actionShell -NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File $ollamaLauncher 2>&1 |
            ForEach-Object { $_.ToString() } | Out-File -LiteralPath $Log -Encoding utf8 -Append
    } finally {
        $ErrorActionPreference = $previousErrorPreference
    }
}

function Disable-AirfoilTask {
    $task = Get-AirfoilTask
    if ($task) {
        Confirm-AirfoilTask $task
        Disable-ScheduledTask -InputObject $task | Out-Null
    }
}

function Invoke-AirfoilWorker {
    if (Test-Path -LiteralPath $stopPath) { return 0 }
    if (Test-AirfoilSuccess) {
        Disable-AirfoilTask
        return 0
    }

    $logFolder = Join-Path $stateDirectory 'logs'
    [IO.Directory]::CreateDirectory($logFolder) | Out-Null
    $stamp = [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    $logPrefix = Join-Path $logFolder ("worker-{0}-{1}" -f $stamp, $PID)
    $advisorLog = Join-Path $logFolder 'ollama-launch.log'
    $policy = Join-Path $appRoot 'configs/a71_auxiliary_drag.json'
    $dragOnly = (Test-Path -LiteralPath $policy) -and
        ((Get-Content -LiteralPath $policy -Raw | ConvertFrom-Json).stage -eq 'drag_only')
    if (-not $dragOnly) { Start-LocalAdvisor $advisorLog }
    if (Test-Path -LiteralPath $stopPath) { return 0 }
    $workerArguments = @('-u', '-B', '-m', 'integrations.airfoil_continuous',
        '--state-dir', ('"{0}"' -f $stateDirectory))
    if (Test-Path -LiteralPath $resourcePath -PathType Leaf) {
        $resources = Get-Content -LiteralPath $resourcePath -Raw | ConvertFrom-Json
        $workerCount = [int]$resources.workers
        $solverThreads = [int]$resources.solver_threads
        if ($workerCount -lt 1 -or $solverThreads -notin @(1, 2) -or ($workerCount * $solverThreads) -gt 48) {
            throw 'The configured airfoil worker and solver thread counts exceed the supported range.'
        }
        $workerArguments += @('--workers', [string]$workerCount, '--solver-threads', [string]$solverThreads,
            '--resource-file', ('"{0}"' -f $resourcePath))
        if ($resources.workload_priority -eq 'normal') { $workerArguments += '--normal-priority' }
        if ($resources.processor_class -eq 'performance') { $workerArguments += '--performance-cores' }
    } else {
        $workerArguments += @('--workers', '8')
    }
    $start = @{
        FilePath = $python
        ArgumentList = $workerArguments
        WorkingDirectory = $appRoot
        WindowStyle = 'Hidden'
        PassThru = $true
        RedirectStandardOutput = "$logPrefix.out.log"
        RedirectStandardError = "$logPrefix.err.log"
    }
    $worker = Start-Process @start
    try {
        while (-not $worker.WaitForExit(30000)) {
            if (-not $dragOnly -and -not (Test-Path -LiteralPath $stopPath)) { Start-LocalAdvisor $advisorLog }
        }
        $worker.WaitForExit()
        $result = $worker.ExitCode
    } finally {
        $worker.Dispose()
    }
    if ($result -eq 0 -and (Test-AirfoilSuccess)) { Disable-AirfoilTask }
    return $result
}

if ($Action -eq 'Status') {
    Get-AirfoilStatus
    return
}
if ($Action -eq 'Worker') {
    exit (Invoke-AirfoilWorker)
}

[IO.Directory]::CreateDirectory($stateDirectory) | Out-Null
$task = Get-AirfoilTask
if ($task) { Confirm-AirfoilTask $task }
if ($Action -eq 'Pause') {
    [IO.File]::WriteAllText($stopPath, [datetime]::UtcNow.ToString('o'))
    Disable-AirfoilTask
    Get-AirfoilStatus
    return
}

if (Test-AirfoilSuccess) {
    Get-AirfoilStatus
    return
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $appRoot 'integrations/airfoil_continuous.py') -PathType Leaf)) {
    throw 'The continuous airfoil worker or its isolated Python runtime is missing.'
}
if (-not $task) {
    $taskAction = New-ScheduledTaskAction -Execute $actionShell -Argument $taskArguments -WorkingDirectory $appRoot
    $signIn = New-ScheduledTaskTrigger -AtLogOn -User $taskOwner
    $recovery = New-ScheduledTaskTrigger -Once -At ([datetime]::Now.AddMinutes(1)) -RepetitionInterval ([TimeSpan]::FromMinutes(1))
    $recovery.Repetition.StopAtDurationEnd = $false
    $principal = New-ScheduledTaskPrincipal -UserId $taskOwner -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $taskRegistration = @{
        TaskName = $taskName
        TaskPath = $taskPath
        Action = $taskAction
        Trigger = @($signIn, $recovery)
        Principal = $principal
        Settings = $settings
        Description = 'Resume the local PAVANA airfoil search and its saved checkpoints under the current Windows user.'
    }
    $task = Register-ScheduledTask @taskRegistration
    Confirm-AirfoilTask $task
}
if (Test-Path -LiteralPath $stopPath) { Remove-Item -LiteralPath $stopPath }
if (-not $task.Settings.Enabled) { Enable-ScheduledTask -InputObject $task | Out-Null }
Start-ScheduledTask -TaskName $taskName -TaskPath $taskPath
Get-AirfoilStatus
