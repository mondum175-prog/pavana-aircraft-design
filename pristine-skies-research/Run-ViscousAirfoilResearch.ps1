param(
    [ValidateSet('Status', 'Start', 'Resume', 'Pause', 'Worker')]
    [string]$Action = 'Status'
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$state = 'D:\PAVANA-Archive\Research\PAVANA-Separation-20261207'
$python = [IO.Path]::GetFullPath((Join-Path $root '../../work/airfoil_tandem/env/Scripts/python.exe'))
$name = 'PAVANA Aerospace - Viscous Airfoil Research'
$shell = (Get-Command powershell.exe).Source
$owner = [Security.Principal.WindowsIdentity]::GetCurrent()
$argsWorker = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Worker' -f $PSCommandPath
$stop = Join-Path $state 'STOP'

function CurrentTask {
    Get-ScheduledTask -TaskName $name -TaskPath '\' -ErrorAction SilentlyContinue
}
function ShowStatus {
    $task = CurrentTask
    $receipt = $null
    try {
        $status = [IO.File]::Open((Join-Path $state 'status.json'), [IO.FileMode]::Open, [IO.FileAccess]::Read,
                                ([IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete))
        try {
            $reader = [IO.StreamReader]::new($status)
            try { $receipt = $reader.ReadToEnd() | ConvertFrom-Json } finally { $reader.Dispose() }
        } finally { $status.Dispose() }
    } catch [IO.IOException] {}
    [ordered]@{task=$name; state=if ($task) {[string]$task.State} else {'NotRegistered'}; receipt=$receipt} |
        ConvertTo-Json -Depth 10
}
if ($Action -eq 'Status') { ShowStatus; return }

if (-not (Test-Path -LiteralPath $python -PathType Leaf) -or -not (Test-Path -LiteralPath $state -PathType Container)) {
    throw 'The PAVANA Python runtime or Seagate research folder is unavailable.'
}
if ($Action -eq 'Worker') {
    [Diagnostics.Process]::GetCurrentProcess().PriorityClass = [Diagnostics.ProcessPriorityClass]::Normal
    Push-Location -LiteralPath $root
    try {
        & $python -u -B -m integrations.airfoil_viscous_research
        exit $LASTEXITCODE
    } finally { Pop-Location }
}
$task = CurrentTask
if ($task -and (@($task.Actions).Count -ne 1 -or $task.Actions[0].Execute -ne $shell -or
        $task.Actions[0].Arguments -ne $argsWorker -or $task.Actions[0].WorkingDirectory -ne $root -or
        $task.Principal.UserId -notin @($owner.Name, $owner.User.Value, $env:USERNAME) -or
        $task.Principal.LogonType -ne 'Interactive' -or $task.Principal.RunLevel -ne 'Limited' -or
        $task.Settings.MultipleInstances -ne 'IgnoreNew' -or $task.Settings.ExecutionTimeLimit -ne 'PT0S')) {
    throw "A different execution contract is registered under $name."
}
if ($Action -eq 'Pause') {
    [IO.File]::WriteAllText($stop, [datetime]::UtcNow.ToString('o'))
    if ($task -and $task.Settings.Enabled) { Disable-ScheduledTask -InputObject $task | Out-Null }
    ShowStatus
    return
}
if (-not $task) {
    $worker = New-ScheduledTaskAction -Execute $shell -Argument $argsWorker -WorkingDirectory $root
    $signIn = New-ScheduledTaskTrigger -AtLogOn -User $owner.Name
    $retry = New-ScheduledTaskTrigger -Once -At ([datetime]::Now.AddMinutes(2)) -RepetitionInterval ([timespan]::FromMinutes(2))
    $retry.Repetition.StopAtDurationEnd = $false
    $principal = New-ScheduledTaskPrincipal -UserId $owner.Name -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([timespan]::Zero) `
        -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $task = Register-ScheduledTask -TaskName $name -TaskPath '\' -Action $worker -Trigger @($signIn,$retry) `
        -Principal $principal -Settings $settings -Description 'Paired A-71 viscous section CFD with the published directional separation diagnostic.'
}
if (Test-Path -LiteralPath $stop -PathType Leaf) { Remove-Item -LiteralPath $stop }
if (-not $task.Settings.Enabled) { Enable-ScheduledTask -InputObject $task | Out-Null }
if ($task.State -ne 'Running') { Start-ScheduledTask -TaskName $name -TaskPath '\' }
ShowStatus
