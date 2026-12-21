param(
    [ValidateSet('Status', 'Start', 'Pause', 'Resume', 'Worker')]
    [string]$Action = 'Status'
)

$ErrorActionPreference = 'Stop'
$appRoot = $PSScriptRoot
$state = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/airfoil_tandem/wing_3d/continuous'))
$python = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/airfoil_tandem/env/Scripts/python.exe'))
$statusPath = Join-Path $state 'status.json'
$stopPath = Join-Path $state 'STOP'
$name = 'PAVANA Aerospace - Continuous 3D Wing Search'
$owner = [Security.Principal.WindowsIdentity]::GetCurrent()
$shell = (Get-Command powershell.exe).Source
$command = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Worker' -f $PSCommandPath

function Find-WingSearchTask {
    Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction SilentlyContinue
}

function Assert-WingSearchTask($task) {
    if (@($task.Actions).Count -ne 1 -or
        $task.Actions[0].Execute -ne $shell -or
        $task.Actions[0].Arguments -ne $command -or
        $task.Actions[0].WorkingDirectory -ne $appRoot -or
        $task.Principal.UserId -notin @($owner.Name, $owner.User.Value, $env:USERNAME) -or
        $task.Principal.LogonType -ne 'Interactive' -or
        $task.Principal.RunLevel -ne 'Limited' -or
        $task.Settings.MultipleInstances -ne 'IgnoreNew' -or
        $task.Settings.ExecutionTimeLimit -ne 'PT0S') {
        throw "The existing scheduled task $name has different execution settings."
    }
}

function Show-WingSearchStatus {
    $task = Find-WingSearchTask
    $worker = $null
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    try {
        $stream = [IO.File]::Open($statusPath, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
        try {
            $reader = [IO.StreamReader]::new($stream)
            try { $worker = $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
        } finally { $stream.Dispose() }
    } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] {
    }
    $lastResult = if ($task) { (Get-ScheduledTaskInfo -TaskName $name -TaskPath '\').LastTaskResult }
    $latestLog = Get-ChildItem -LiteralPath (Join-Path $state 'logs') -Filter '*.out.log' -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    [pscustomobject]@{
        Task = $name
        TaskState = if ($task) { [string]$task.State } else { 'NotRegistered' }
        LastTaskResult = $lastResult
        StopRequested = (Test-Path -LiteralPath $stopPath)
        StatusPath = $statusPath
        LatestLog = $latestLog.FullName
        Worker = $worker
    } | ConvertTo-Json -Depth 24
}

if ($Action -eq 'Status') {
    Show-WingSearchStatus
    return
}
if ($Action -eq 'Worker') {
    if (Test-Path -LiteralPath $stopPath) { exit 0 }
    $logs = Join-Path $state 'logs'
    [IO.Directory]::CreateDirectory($logs) | Out-Null
    $stamp = [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    $launch = @{
        FilePath = $python
        ArgumentList = @('-u', '-B', '-m', 'integrations.wing_search_continuous_pinned',
            '--state-dir', ('"{0}"' -f $state), '--normal-priority', '--ultra-advisor')
        WorkingDirectory = $appRoot
        RedirectStandardOutput = (Join-Path $logs "$stamp-$PID.out.log")
        RedirectStandardError = (Join-Path $logs "$stamp-$PID.err.log")
        WindowStyle = 'Hidden'
        PassThru = $true
    }
    $process = Start-Process @launch
    try {
        $process.WaitForExit()
        $result = $process.ExitCode
    } finally { $process.Dispose() }
    exit $result
}

[IO.Directory]::CreateDirectory($state) | Out-Null
$task = Find-WingSearchTask
if ($task) { Assert-WingSearchTask $task }
if ($Action -eq 'Pause') {
    [IO.File]::WriteAllText($stopPath, [datetime]::UtcNow.ToString('o'))
    if ($task.Settings.Enabled) { Disable-ScheduledTask -InputObject $task | Out-Null }
    Show-WingSearchStatus
    return
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "The PAVANA Python runtime is missing at $python."
}
if (-not $task) {
    $worker = New-ScheduledTaskAction -Execute $shell -Argument $command -WorkingDirectory $appRoot
    $signIn = New-ScheduledTaskTrigger -AtLogOn -User $owner.Name
    $recover = New-ScheduledTaskTrigger -Once -At ([datetime]::Now.AddMinutes(1)) -RepetitionInterval ([timespan]::FromMinutes(1))
    $recover.Repetition.StopAtDurationEnd = $false
    $principal = New-ScheduledTaskPrincipal -UserId $owner.Name -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([timespan]::Zero) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $task = Register-ScheduledTask -TaskName $name -TaskPath '\' -Action $worker -Trigger @($signIn, $recover) -Principal $principal -Settings $settings -Description 'Local PAVANA 3D native wing search, checkpoint recovery, and plateau diagnostics.'
    Assert-WingSearchTask $task
}
if (Test-Path -LiteralPath $stopPath -PathType Leaf) { Remove-Item -LiteralPath $stopPath }
if (-not $task.Settings.Enabled) { Enable-ScheduledTask -InputObject $task | Out-Null }
if ($task.State -ne 'Running') { Start-ScheduledTask -TaskName $name -TaskPath '\' }
Show-WingSearchStatus

