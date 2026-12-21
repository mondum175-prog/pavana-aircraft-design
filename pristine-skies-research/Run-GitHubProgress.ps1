param(
    [ValidateSet('Install', 'Status', 'Run', 'Pause', 'Resume')]
    [string]$Action = 'Status'
)

$ErrorActionPreference = 'Stop'
$appRoot = $PSScriptRoot
$runDirectory = [IO.Path]::GetFullPath((Join-Path $appRoot '../../work/airfoil_tandem'))
$stateDirectory = Join-Path $runDirectory 'github_progress'
$statusPath = Join-Path $stateDirectory 'status.json'
$python = Join-Path $runDirectory 'env/Scripts/python.exe'
$actionShell = (Get-Command powershell.exe -ErrorAction Stop).Source
$taskArguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Run' -f $PSCommandPath
$taskName = 'PAVANA Aerospace - GitHub Progress Sync'
$taskPath = '\'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$taskOwner = $identity.Name

function Get-ProgressTask {
    Get-ScheduledTask -TaskName $taskName -TaskPath $taskPath -ErrorAction SilentlyContinue
}

function Confirm-ProgressTask($Task) {
    $ownerMatches = $Task.Principal.UserId -in @($taskOwner, $env:USERNAME, $identity.User.Value)
    $signIn = @($Task.Triggers | Where-Object {
        $_.CimClass.CimClassName -eq 'MSFT_TaskLogonTrigger' -and $_.Enabled -and
        $_.UserId -in @($taskOwner, $env:USERNAME, $identity.User.Value)
    })
    $recurring = @($Task.Triggers | Where-Object {
        $_.CimClass.CimClassName -eq 'MSFT_TaskTimeTrigger' -and $_.Enabled -and
        $_.Repetition.Interval -eq 'PT30M' -and -not $_.Repetition.Duration
    })
    if (-not $ownerMatches -or @($Task.Actions).Count -ne 1 -or
        $Task.Actions[0].Execute -ne $actionShell -or $Task.Actions[0].Arguments -ne $taskArguments -or
        $Task.Actions[0].WorkingDirectory -ne $appRoot -or
        $Task.Principal.LogonType -ne 'Interactive' -or $Task.Principal.RunLevel -ne 'Limited' -or
        $Task.Settings.MultipleInstances -ne 'IgnoreNew' -or $Task.Settings.ExecutionTimeLimit -ne 'PT10M' -or
        @($Task.Triggers).Count -ne 2 -or $signIn.Count -ne 1 -or $recurring.Count -ne 1) {
        throw "The existing task named $taskName has a different launcher or schedule."
    }
}

function Get-PublisherStatus {
    try {
        $share = [IO.FileShare]::ReadWrite -bor [IO.FileShare]::Delete
        $file = [IO.File]::Open($statusPath, [IO.FileMode]::Open, [IO.FileAccess]::Read, $share)
    } catch [IO.FileNotFoundException], [IO.DirectoryNotFoundException] {
        return
    }
    try {
        $reader = [IO.StreamReader]::new($file)
        try {
            $reader.ReadToEnd() | ConvertFrom-Json
        } finally {
            $reader.Dispose()
        }
    } finally {
        $file.Dispose()
    }
}

function Show-ProgressStatus {
    $task = Get-ProgressTask
    $state = 'NotRegistered'
    $lastResult = $null
    $nextRun = $null
    if ($task) {
        $state = [string]$task.State
        $info = Get-ScheduledTaskInfo -TaskName $taskName -TaskPath $taskPath
        $lastResult = $info.LastTaskResult
        $nextRun = $info.NextRunTime
    }
    [ordered]@{
        task = $taskName
        task_state = $state
        last_task_result = $lastResult
        next_run = $nextRun
        status_path = $statusPath
        publisher = Get-PublisherStatus
    } | ConvertTo-Json -Depth 16
}

function Confirm-Publisher {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf) -or
        -not (Test-Path -LiteralPath (Join-Path $appRoot 'integrations/github_progress.py') -PathType Leaf)) {
        throw 'The GitHub progress publisher or its Python runtime is missing.'
    }
}

if ($Action -eq 'Status') {
    Show-ProgressStatus
    return
}

if ($Action -eq 'Run') {
    Confirm-Publisher
    Push-Location -LiteralPath $appRoot
    try {
        & $python -u -B -m integrations.github_progress
        $result = $LASTEXITCODE
    } finally {
        Pop-Location
    }
    exit $result
}

$task = Get-ProgressTask
if ($task) { Confirm-ProgressTask $task }
if ($Action -eq 'Pause') {
    if ($task) { Disable-ScheduledTask -InputObject $task | Out-Null }
    Show-ProgressStatus
    return
}

Confirm-Publisher
if (-not $task) {
    $taskAction = New-ScheduledTaskAction -Execute $actionShell -Argument $taskArguments -WorkingDirectory $appRoot
    $signIn = New-ScheduledTaskTrigger -AtLogOn -User $taskOwner
    $repeat = New-ScheduledTaskTrigger -Once -At ([datetime]::Now.AddMinutes(30)) -RepetitionInterval ([TimeSpan]::FromMinutes(30))
    $repeat.Repetition.StopAtDurationEnd = $false
    $principal = New-ScheduledTaskPrincipal -UserId $taskOwner -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -StartWhenAvailable `
        -ExecutionTimeLimit ([TimeSpan]::FromMinutes(10)) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
    $task = Register-ScheduledTask -TaskName $taskName -TaskPath $taskPath -Action $taskAction `
        -Trigger @($signIn, $repeat) -Principal $principal -Settings $settings `
        -Description 'Publish PAVANA progress snapshots to the existing private GitHub repository.'
    Confirm-ProgressTask $task
}
if ($Action -eq 'Resume') {
    if (-not $task.Settings.Enabled) { Enable-ScheduledTask -InputObject $task | Out-Null }
    Start-ScheduledTask -TaskName $taskName -TaskPath $taskPath
}
Show-ProgressStatus
