# Register the current user's hidden research worker at sign-in and recover it after exits.
$ErrorActionPreference = 'Stop'
$appRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$campaignPython = (Resolve-Path -LiteralPath (Join-Path $appRoot '../../work/ps_pipeline_env/Scripts/python.exe')).Path
$taskName = 'PAVANA Aerospace - Master Research'
$taskOwner = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$actionShell = (Get-Command powershell.exe -ErrorAction Stop).Source
$payload = '& ''{0}'' -X utf8 -B -m integrations.research_campaign worker; exit $LASTEXITCODE' -f $campaignPython.Replace("'", "''")
$actionArgs = "-NoProfile -NonInteractive -WindowStyle Hidden -Command `"$payload`""
$action = New-ScheduledTaskAction -Execute $actionShell -Argument $actionArgs -WorkingDirectory $appRoot
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $taskOwner
$retry = New-ScheduledTaskTrigger -Once -At ((Get-Date).AddMinutes(1)) -RepetitionInterval (New-TimeSpan -Minutes 1)
$retry.Repetition.StopAtDurationEnd = $false
$principal = New-ScheduledTaskPrincipal -UserId $taskOwner -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
    -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing) {
    if ($existing.Actions.Count -ne 1 -or $existing.Actions[0].Arguments -ne $actionArgs `
        -or $existing.Actions[0].WorkingDirectory -ne $appRoot -or $existing.Actions[0].Execute -ne $actionShell) {
        throw "The existing task named $taskName has a different action."
    }
    if (-not ($existing.Triggers | Where-Object { $_.Enabled -and $_.Repetition.Interval -eq 'PT1M' -and -not $_.Repetition.Duration })) {
        Set-ScheduledTask -TaskName $taskName -Trigger @($existing.Triggers + $retry) | Out-Null
    }
} else {
    Register-ScheduledTask -TaskName $taskName -Action $action -Trigger @($trigger, $retry) -Principal $principal -Settings $settings `
        -Description 'Resume the PAVANA advisory queue and monitor independent A-71 verification.' | Out-Null
}
$verified = Get-ScheduledTask -TaskName $taskName
if (!$verified.Settings.Enabled -or $verified.Settings.MultipleInstances -ne 'IgnoreNew' `
    -or -not ($verified.Triggers | Where-Object { $_.Enabled -and $_.Repetition.Interval -eq 'PT1M' -and -not $_.Repetition.Duration })) {
    throw 'Task registration did not have the expected enabled/single-instance settings.'
}
$artifactDir = Join-Path $appRoot 'artifacts/master_campaign'
[IO.Directory]::CreateDirectory($artifactDir) | Out-Null
$receipt = [ordered]@{
    task_name = $taskName
    principal = $verified.Principal.UserId
    run_level = [string]$verified.Principal.RunLevel
    working_directory = $appRoot
    action = $verified.Actions[0].Arguments
    trigger = 'Current-user sign-in and recurring one-minute recovery'
    restart_attempts = $verified.Settings.RestartCount
    configured_at = (Get-Date).ToString('o')
}
$receipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $artifactDir 'windows_resume_task.json') -Encoding UTF8
$receipt | ConvertTo-Json
