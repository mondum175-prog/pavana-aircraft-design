param(
    [ValidateSet('Status', 'Preview', 'Start', 'Resume', 'Pause', 'Worker')]
    [string]$Action = 'Status'
)

$ErrorActionPreference = 'Stop'
$appRoot = $PSScriptRoot
$state = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/airfoil_tandem/pitch_guidance'))
$python = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/airfoil_tandem/env/Scripts/python.exe'))
$stop = Join-Path $state 'STOP'
$statusFile = Join-Path $state 'status.json'
$taskName = 'PAVANA Aerospace - A71 Pitch Guidance'
$owner = [Security.Principal.WindowsIdentity]::GetCurrent()
$shell = (Get-Command powershell.exe).Source
$taskArguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Worker' -f $PSCommandPath

function Read-PitchStatus {
    try {
        $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        $stream = [IO.File]::Open($statusFile, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
        try {
            $reader = [IO.StreamReader]::new($stream)
            try { $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
        } finally { $stream.Dispose() }
    } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException], [IO.IOException] {
        return $null
    }
}

function Find-PitchTask {
    Get-ScheduledTask -TaskName $taskName -TaskPath '\' -ErrorAction SilentlyContinue
}

function Show-PitchStatus {
    $task = Find-PitchTask
    [pscustomobject]@{
        Task = $taskName
        TaskState = if ($task) { [string]$task.State } else { 'NotRegistered' }
        StopRequested = (Test-Path -LiteralPath $stop)
        Guidance = Read-PitchStatus
    } | ConvertTo-Json -Depth 14
}

if ($Action -eq 'Status') {
    Show-PitchStatus
    return
}
if ($Action -eq 'Preview') {
    Push-Location -LiteralPath $appRoot
    try { & $python -u -B -m integrations.a71_pitch_search --dry-run; exit $LASTEXITCODE }
    finally { Pop-Location }
}
if ($Action -eq 'Worker') {
    if ((Test-Path -LiteralPath $stop) -or (Read-PitchStatus).phase -eq 'verified_goal_met') { exit 0 }
    $log = Join-Path $state 'logs'
    [IO.Directory]::CreateDirectory($log) | Out-Null
    $stamp = [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    Push-Location -LiteralPath $appRoot
    try {
        $ErrorActionPreference = 'Continue'
        & $python -u -B -m integrations.a71_pitch_search --watch >> (Join-Path $log "$stamp-$PID.out.log") `
            2>> (Join-Path $log "$stamp-$PID.err.log")
        exit $LASTEXITCODE
    } finally { Pop-Location }
}

[IO.Directory]::CreateDirectory($state) | Out-Null
$task = Find-PitchTask
if ($task -and (@($task.Actions).Count -ne 1 -or $task.Actions[0].Execute -ne $shell -or
        $task.Actions[0].Arguments -ne $taskArguments -or $task.Actions[0].WorkingDirectory -ne $appRoot -or
        $task.Principal.UserId -notin @($owner.Name, $owner.User.Value, $env:USERNAME) -or
        $task.Principal.LogonType -ne 'Interactive' -or $task.Principal.RunLevel -ne 'Limited' -or
        $task.Settings.MultipleInstances -ne 'IgnoreNew' -or $task.Settings.ExecutionTimeLimit -ne 'PT0S')) {
    throw "The existing scheduled task $taskName has different execution settings."
}
if ($Action -eq 'Pause') {
    [IO.File]::WriteAllText($stop, [datetime]::UtcNow.ToString('o'))
    if ($task -and $task.Settings.Enabled) { Disable-ScheduledTask -InputObject $task | Out-Null }
    Show-PitchStatus
    return
}

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'The existing PAVANA Python runtime is unavailable.' }
if (-not $task) {
    $worker = New-ScheduledTaskAction -Execute $shell -Argument $taskArguments -WorkingDirectory $appRoot
    $signIn = New-ScheduledTaskTrigger -AtLogOn -User $owner.Name
    $recover = New-ScheduledTaskTrigger -Once -At ([datetime]::Now.AddMinutes(1)) -RepetitionInterval ([timespan]::FromMinutes(1))
    $recover.Repetition.StopAtDurationEnd = $false
    $principal = New-ScheduledTaskPrincipal -UserId $owner.Name -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([timespan]::Zero) `
        -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $task = Register-ScheduledTask -TaskName $taskName -TaskPath '\' -Action $worker -Trigger @($signIn,$recover) `
        -Principal $principal -Settings $settings -Description 'A-71 pitch-constrained proposals for the existing native workers.'
}
if (Test-Path -LiteralPath $stop -PathType Leaf) { Remove-Item -LiteralPath $stop }
if (-not $task.Settings.Enabled) { Enable-ScheduledTask -InputObject $task | Out-Null }
if ($task.State -ne 'Running') { Start-ScheduledTask -TaskName $taskName -TaskPath '\' }
Show-PitchStatus
