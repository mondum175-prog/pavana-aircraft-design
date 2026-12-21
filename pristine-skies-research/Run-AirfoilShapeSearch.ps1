<#
.SYNOPSIS
Controls the expanded airfoil search on this Windows workstation.
.DESCRIPTION
The shape_search folder owns this worker's checkpoint, STOP marker and logs.
The controller reads the legacy continuous folder to enforce the shared slot
limit. Pause lets admitted work finish. Resume reopens only the expanded lane.
#>
param(
    [ValidateSet('Status', 'Start', 'Pause', 'Resume', 'Worker')]
    [string]$Action = 'Status'
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$tandem = [IO.Path]::GetFullPath((Join-Path $root '../../work/airfoil_tandem'))
$state = Join-Path $tandem 'shape_search'
$legacyState = Join-Path $tandem 'continuous'
$python = Join-Path $tandem 'env/Scripts/python.exe'
$statusFile = Join-Path $state 'status.json'
$stopFile = Join-Path $state 'STOP'
$logs = Join-Path $state 'logs'
$taskName = 'PAVANA Aerospace - Expanded Airfoil Search'
$owner = [Security.Principal.WindowsIdentity]::GetCurrent()
$shell = (Get-Command powershell.exe).Source
$taskArgs = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Worker' -f $PSCommandPath

function Get-ShapeTask {
    Get-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction SilentlyContinue
}

function Confirm-ShapeTask($task) {
    if (@($task.Actions).Count -ne 1 -or
        $task.Actions[0].Execute -ne $shell -or
        $task.Actions[0].Arguments -ne $taskArgs -or
        $task.Actions[0].WorkingDirectory -ne $root -or
        $task.Principal.UserId -notin @($owner.Name, $owner.User.Value, $env:USERNAME) -or
        $task.Principal.LogonType -ne 'Interactive' -or
        $task.Principal.RunLevel -ne 'Limited' -or
        $task.Settings.MultipleInstances -ne 'IgnoreNew' -or
        $task.Settings.ExecutionTimeLimit -ne 'PT0S') {
        throw "The task named $taskName belongs to a different setup."
    }
}

function Read-ShapeStatus {
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    try {
        $stream = [IO.File]::Open($statusFile, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
        try {
            $reader = [IO.StreamReader]::new($stream)
            try { $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
        } finally { $stream.Dispose() }
    } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] {
        return
    }
}

function Show-ShapeStatus {
    $task = Get-ShapeTask
    $info = if ($task) { Get-ScheduledTaskInfo -InputObject $task }
    $latest = Get-ChildItem -LiteralPath $logs -Filter '*.out.log' -File -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
    [pscustomobject]@{
        task = $taskName
        task_state = $(if ($task) { [string]$task.State } else { 'NotRegistered' })
        last_task_result = $info.LastTaskResult
        next_trigger = $info.NextRunTime
        stop_requested = (Test-Path -LiteralPath $stopFile)
        configured_shape_slots = 8
        status_path = $statusFile
        legacy_state_path = $legacyState
        latest_log = $latest.FullName
        latest_error_log = $(if ($latest) { $latest.FullName -replace '\.out\.log$', '.err.log' })
        worker = (Read-ShapeStatus)
    } | ConvertTo-Json -Depth 24
}

if ($Action -eq 'Status') {
    Show-ShapeStatus
    return
}
if ($Action -eq 'Pause') {
    $task = Get-ShapeTask
    if ($task) { Confirm-ShapeTask $task }
    [IO.Directory]::CreateDirectory($state) | Out-Null
    [IO.File]::WriteAllText($stopFile, [datetime]::UtcNow.ToString('o'))
    if ($task -and $task.Settings.Enabled) { Disable-ScheduledTask -InputObject $task | Out-Null }
    Show-ShapeStatus
    return
}
if ($Action -eq 'Worker' -and (Test-Path -LiteralPath $stopFile)) { exit 0 }
if (-not (Test-Path -LiteralPath $python -PathType Leaf) -or
    -not (Test-Path -LiteralPath (Join-Path $root 'integrations/airfoil_shape_search.py') -PathType Leaf)) {
    throw "The expanded airfoil search or its Python environment is missing."
}
if ($Action -eq 'Worker') {
    [IO.Directory]::CreateDirectory($logs) | Out-Null
    $prefix = Join-Path $logs ('{0}-{1}' -f [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'), $PID)
    $launch = @{
        FilePath = $python
        ArgumentList = @('-u', '-B', '-m', 'integrations.airfoil_shape_search',
            '--state-dir', ('"{0}"' -f $state), '--legacy-state-dir', ('"{0}"' -f $legacyState),
            '--workers', '8', '--normal-priority', '--performance-cores')
        WorkingDirectory = $root
        RedirectStandardOutput = "$prefix.out.log"
        RedirectStandardError = "$prefix.err.log"
        WindowStyle = 'Hidden'
        Wait = $true
        PassThru = $true
    }
    $process = Start-Process @launch
    try {
        if ($null -eq $process.ExitCode) { throw "Windows did not report the expanded worker exit code." }
        exit $process.ExitCode
    } finally { $process.Dispose() }
}

$task = Get-ShapeTask
if ($task) {
    Confirm-ShapeTask $task
} else {
    $taskAction = New-ScheduledTaskAction -Execute $shell -Argument $taskArgs -WorkingDirectory $root
    $signIn = New-ScheduledTaskTrigger -AtLogOn -User $owner.Name
    $recover = New-ScheduledTaskTrigger -Once -At ([datetime]::Now.AddMinutes(1)) -RepetitionInterval ([timespan]::FromMinutes(1))
    $recover.Repetition.StopAtDurationEnd = $false
    $principal = New-ScheduledTaskPrincipal -UserId $owner.Name -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([timespan]::Zero) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    # Default scheduled background I/O has delayed native worker startup under fleet load.
    $settings.Priority = 4
    $task = Register-ScheduledTask -TaskName $taskName -TaskPath '\' -Action $taskAction -Trigger @($signIn, $recover) -Principal $principal -Settings $settings -Description 'Checkpointed expanded airfoil search using shared Pristine Skies solver slots.'
    Confirm-ShapeTask $task
}
if (Test-Path -LiteralPath $stopFile -PathType Leaf) { Remove-Item -LiteralPath $stopFile }
if (-not $task.Settings.Enabled) { Enable-ScheduledTask -InputObject $task | Out-Null }
if ($task.State -ne 'Running') { Start-ScheduledTask -InputObject $task }
Show-ShapeStatus
