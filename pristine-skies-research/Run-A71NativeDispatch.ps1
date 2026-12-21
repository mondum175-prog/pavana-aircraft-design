param(
    [ValidateSet('Status', 'Start', 'Pause', 'Resume', 'Worker')]
    [string]$Action = 'Status'
)

$ErrorActionPreference = 'Stop'
$appRoot = $PSScriptRoot
$state = [IO.Path]::GetFullPath((Join-Path $appRoot '../../outputs/Pristine_Skies_Research/artifacts/a71_native_dispatch'))
$python = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/ps_pipeline_env/Scripts/python.exe'))
$name = 'PAVANA Aerospace - A71 Native Aircraft Dispatch'
$nativeState = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/a71n'))
$stop = Join-Path $nativeState 'STOP'
if ($Action -eq 'Worker') {
    if (Test-Path -LiteralPath $stop -PathType Leaf) { exit 0 }
    $logs = Join-Path $state 'logs'
    [IO.Directory]::CreateDirectory($logs) | Out-Null
    $stamp = [datetime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    Push-Location -LiteralPath $appRoot
    try {
        & $python -u -B -X utf8 -m integrations.a71_dispatch run 1>> (Join-Path $logs "$stamp.out.log") 2>> (Join-Path $logs "$stamp.err.log")
        $exitCode = $LASTEXITCODE
    } finally { Pop-Location }
    exit $exitCode
}
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$shell = (Get-Command powershell.exe).Source
$command = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Worker' -f $PSCommandPath

function Find-NativeTask {
    Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction SilentlyContinue
}

function Assert-NativeTask($task) {
    if (@($task.Actions).Count -ne 1 -or $task.Actions[0].Execute -ne $shell -or
        $task.Actions[0].Arguments -ne $command -or $task.Actions[0].WorkingDirectory -ne $appRoot -or
        $task.Principal.UserId -notin @($identity.Name, $identity.User.Value, $env:USERNAME) -or
        $task.Principal.LogonType -ne 'Interactive' -or $task.Principal.RunLevel -ne 'Limited' -or
        $task.Settings.MultipleInstances -ne 'IgnoreNew' -or $task.Settings.ExecutionTimeLimit -ne 'PT0S') {
        throw "The existing task $name has a different action or run policy."
    }
}

function Show-NativeStatus {
    $task = Find-NativeTask
    Push-Location -LiteralPath $appRoot
    try {
        $raw = & $python -B -X utf8 -m integrations.a71_dispatch status
        if ($LASTEXITCODE -ne 0) { throw 'Could not read the native dispatch status.' }
        [pscustomobject]@{
            task = $name
            task_state = if ($task) { [string]$task.State } else { 'NotRegistered' }
            stop_requested = Test-Path -LiteralPath $stop -PathType Leaf
            worker = ($raw -join "`n") | ConvertFrom-Json
        } | ConvertTo-Json -Depth 15
    } finally { Pop-Location }
}

if ($Action -eq 'Status') { Show-NativeStatus; return }
[IO.Directory]::CreateDirectory($state) | Out-Null
[IO.Directory]::CreateDirectory($nativeState) | Out-Null


$task = Find-NativeTask
if ($task) { Assert-NativeTask $task }
if ($Action -eq 'Pause') {
    [IO.File]::WriteAllText($stop, [datetime]::UtcNow.ToString('o'))
    if ($task -and $task.Settings.Enabled) { Disable-ScheduledTask -InputObject $task | Out-Null }
    Show-NativeStatus
    return
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'PAVANA Python runtime could not be found.' }
if (-not $task) {
    $worker = New-ScheduledTaskAction -Execute $shell -Argument $command -WorkingDirectory $appRoot
    $signIn = New-ScheduledTaskTrigger -AtLogOn -User $identity.Name
    $retry = New-ScheduledTaskTrigger -Once -At ([datetime]::Now.AddMinutes(1)) -RepetitionInterval ([timespan]::FromMinutes(1))
    $retry.Repetition.StopAtDurationEnd = $false
    $principal = New-ScheduledTaskPrincipal -UserId $identity.Name -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([timespan]::Zero) -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $task = Register-ScheduledTask -TaskName $name -TaskPath '\' -Action $worker -Trigger @($signIn, $retry) `
        -Principal $principal -Settings $settings -Description 'Run the isolated A-71 full-CAD verification queue and monitor the unchanged benchmark.'
    Assert-NativeTask $task
}
if (Test-Path -LiteralPath $stop -PathType Leaf) { Remove-Item -LiteralPath $stop }
if (-not $task.Settings.Enabled) { Enable-ScheduledTask -InputObject $task | Out-Null }
if ($task.State -ne 'Running') { Start-ScheduledTask -TaskName $name -TaskPath '\' }
Show-NativeStatus
