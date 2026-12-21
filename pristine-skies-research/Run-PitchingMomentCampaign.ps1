<#
.SYNOPSIS
Manage the checkpointed 10/30 pitching-moment campaign.
.DESCRIPTION
The legacy airfoil launchers remain paused. This task drains admitted cases
on Pause and reconstructs its logical queues from SQLite when it resumes.
#>
param(
    [ValidateSet('Status', 'Check', 'Start', 'Pause', 'Resume', 'Worker')]
    [string]$Action = 'Status'
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$state = Join-Path $root 'artifacts/pitching_moment'
$statusFile = Join-Path $state 'status.json'
$stopFile = Join-Path $state 'STOP'
$logDirectory = Join-Path $state 'logs'
$python = Join-Path $root '../../work/airfoil_tandem/env/Scripts/python.exe'
$taskName = 'PAVANA Aerospace - Pitching Moment Campaign'
$taskPath = '\'
$shell = (Get-Command powershell.exe).Source
$owner = [Security.Principal.WindowsIdentity]::GetCurrent()
$workerArguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Worker' -f $PSCommandPath

function Get-CampaignTask {
    Get-ScheduledTask -TaskName $taskName -TaskPath $taskPath -ErrorAction SilentlyContinue
}

function Confirm-CampaignTask($task) {
    if (@($task.Actions).Count -ne 1 -or
        $task.Actions[0].Execute -ne $shell -or
        $task.Actions[0].Arguments -ne $workerArguments -or
        $task.Actions[0].WorkingDirectory -ne $root -or
        $task.Principal.UserId -notin @($owner.Name, $owner.User.Value, $env:USERNAME) -or
        $task.Principal.LogonType -ne 'Interactive' -or
        $task.Settings.MultipleInstances -ne 'IgnoreNew' -or
        $task.Settings.ExecutionTimeLimit -ne 'PT0S') {
        throw "The existing $taskName task has a different configuration."
    }
}

function Read-CampaignStatus {
    $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
    try {
        $stream = [IO.File]::Open($statusFile, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] {
        return
    }
    try {
        $reader = [IO.StreamReader]::new($stream)
        try { $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
    } finally { $stream.Dispose() }
}

function Show-CampaignStatus {
    $task = Get-CampaignTask
    [pscustomobject]@{
        task = $taskName
        task_state = if ($task) {[string]$task.State} else {'NotRegistered'}
        stop_requested = Test-Path -LiteralPath $stopFile
        status_path = $statusFile
        campaign = Read-CampaignStatus
    } | ConvertTo-Json -Depth 15
}

if ($Action -eq 'Status') {
    Show-CampaignStatus
    return
}

$current = Get-CampaignTask
if ($current) { Confirm-CampaignTask $current }
[IO.Directory]::CreateDirectory($state) | Out-Null

if ($Action -eq 'Pause') {
    [IO.File]::WriteAllText($stopFile, [datetime]::UtcNow.ToString('o'))
    if ($current -and $current.Settings.Enabled) { Disable-ScheduledTask -InputObject $current | Out-Null }
    Show-CampaignStatus
    return
}
if ($Action -eq 'Worker' -and (Test-Path -LiteralPath $stopFile)) { return }
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw 'The existing native airfoil Python environment is unavailable.'
}
if ($Action -eq 'Worker') {
    [IO.Directory]::CreateDirectory($logDirectory) | Out-Null
    $prefix = Join-Path $logDirectory ('{0}-{1}' -f [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ'), $PID)
    $runner = @{
        FilePath = $python
        ArgumentList = @('-B','-u','-m','integrations.pitching_moment_campaign')
        WorkingDirectory = $root
        RedirectStandardOutput = "$prefix.out.log"
        RedirectStandardError = "$prefix.err.log"
        WindowStyle = 'Hidden'
        PassThru = $true
        Wait = $true
    }
    $proc = Start-Process @runner
    try { exit $proc.ExitCode } finally { $proc.Dispose() }
}

Push-Location -LiteralPath $root
try {
    & $python -B -m integrations.pitching_moment_campaign --check
    if ($LASTEXITCODE -ne 0) { throw 'The pitching-moment campaign preflight failed.' }
} finally { Pop-Location }
if ($Action -eq 'Check') { return }

if (-not $current) {
    $taskAction = New-ScheduledTaskAction -Execute $shell -Argument $workerArguments -WorkingDirectory $root
    $logon = New-ScheduledTaskTrigger -AtLogOn -User $owner.Name
    $recover = New-ScheduledTaskTrigger -Once -At ([datetime]::Now.AddMinutes(2)) -RepetitionInterval ([timespan]::FromMinutes(2))
    $recover.Repetition.StopAtDurationEnd = $false
    $principal = New-ScheduledTaskPrincipal -UserId $owner.Name -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([timespan]::Zero) -StartWhenAvailable
    $settings.Priority = 4
    $newTask = @{
        TaskName = $taskName
        TaskPath = $taskPath
        Action = $taskAction
        Trigger = @($logon,$recover)
        Principal = $principal
        Settings = $settings
        Description = 'Runs the checkpointed 10 research / 30 production PAVANA pitching-moment campaign.'
    }
    $current = Register-ScheduledTask @newTask
    Confirm-CampaignTask $current
}
if (Test-Path -LiteralPath $stopFile -PathType Leaf) { Remove-Item -LiteralPath $stopFile }
if (-not $current.Settings.Enabled) { Enable-ScheduledTask -InputObject $current | Out-Null }
if ($current.State -ne 'Running') { Start-ScheduledTask -InputObject $current }
Show-CampaignStatus

