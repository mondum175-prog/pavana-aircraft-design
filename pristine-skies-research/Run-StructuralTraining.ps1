param(
    [ValidateSet('Start', 'Status', 'Pause', 'Resume', 'Stop', 'Worker')]
    [string]$Action = 'Status'
)

$ErrorActionPreference = 'Stop'
$project = $PSScriptRoot
$runtime = [IO.Path]::GetFullPath((Join-Path $project '../../work/qwen_rl_runtime'))
$trainingPython = Join-Path $runtime 'windows/Scripts/python.exe'
$workDirectory = Join-Path $runtime 'structural_continuous'
$taskName = 'PAVANA Aerospace - Structural Qwen Training'
$taskPath = '\'
$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$taskOwner = $identity.Name
$shell = (Get-Command powershell.exe).Source
$script = Join-Path $project 'Run-StructuralTraining.ps1'
$taskArguments = '-NoProfile -NonInteractive -WindowStyle Hidden -ExecutionPolicy RemoteSigned -File "{0}" -Action Worker' -f $script

function Get-StructuralTask {
    Get-ScheduledTask -TaskName $taskName -TaskPath $taskPath -ErrorAction SilentlyContinue
}

function Confirm-StructuralTask($Task) {
    if (@($Task.Actions).Count -ne 1 -or
        $Task.Actions[0].Execute -ne $shell -or
        $Task.Actions[0].Arguments -ne $taskArguments -or
        $Task.Actions[0].WorkingDirectory -ne $project -or
        $Task.Settings.MultipleInstances -ne 'IgnoreNew' -or
        $Task.Settings.ExecutionTimeLimit -ne 'PT0S' -or
        $Task.Principal.LogonType -ne 'Interactive' -or
        $Task.Principal.RunLevel -ne 'Limited' -or
        $Task.Principal.UserId -notin @($taskOwner, $env:USERNAME, $identity.User.Value)) {
        throw "An existing scheduled task has a different structural training action or owner."
    }
}

function Invoke-StructuralControl([string]$Command) {
    Push-Location -LiteralPath $project
    try {
        $snapshot = & $trainingPython -X utf8 -B -m qwen_rl.structural_supervisor $Command --work-dir $workDirectory
        if ($LASTEXITCODE -ne 0) {
            throw "Structural training control failed with exit code $LASTEXITCODE."
        }
        $snapshot | ConvertFrom-Json
    } finally {
        Pop-Location
    }
}

function Show-StructuralStatus {
    $task = Get-StructuralTask
    $taskState = 'NotRegistered'
    $lastTaskResult = $null
    if ($task) {
        Confirm-StructuralTask $task
        $taskState = [string]$task.State
        $lastTaskResult = (Get-ScheduledTaskInfo -TaskName $taskName -TaskPath $taskPath).LastTaskResult
    }
    [ordered]@{
        task = $taskName
        task_state = $taskState
        last_task_result = $lastTaskResult
        work_directory = $workDirectory
        worker = Invoke-StructuralControl 'status'
    } | ConvertTo-Json -Depth 12
}

if (-not (Test-Path -LiteralPath $trainingPython -PathType Leaf)) {
    throw "The isolated local Python runtime is missing at $trainingPython."
}

if ($Action -eq 'Worker') {
    [IO.Directory]::CreateDirectory($workDirectory) | Out-Null
    $stamp = [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssfffZ')
    $process = Start-Process -FilePath $trainingPython -WorkingDirectory $project -WindowStyle Hidden -PassThru `
        -ArgumentList @('-X', 'utf8', '-B', '-u', '-m', 'qwen_rl.structural_supervisor', 'run',
            '--work-dir', ('"{0}"' -f $workDirectory)) `
        -RedirectStandardOutput (Join-Path $workDirectory "supervisor-$stamp.out.log") `
        -RedirectStandardError (Join-Path $workDirectory "supervisor-$stamp.err.log")
    try {
        $process.WaitForExit()
        $workerExit = $process.ExitCode
    } finally {
        $process.Dispose()
    }
    exit $workerExit
}

if ($Action -eq 'Status') {
    Show-StructuralStatus
    return
}
if ($Action -in @('Pause', 'Stop')) {
    $null = Invoke-StructuralControl ($Action.ToLowerInvariant())
    Show-StructuralStatus
    return
}

if (-not (Test-Path -LiteralPath (Join-Path $project 'qwen_rl/structural_train.py') -PathType Leaf)) {
    throw 'The structural trainer has not been installed.'
}
$task = Get-StructuralTask
if ($task) {
    Confirm-StructuralTask $task
} else {
    $scheduledAction = New-ScheduledTaskAction -Execute $shell -Argument $taskArguments -WorkingDirectory $project
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $taskOwner
    $principal = New-ScheduledTaskPrincipal -UserId $taskOwner -LogonType Interactive -RunLevel Limited
    $settings = New-ScheduledTaskSettingsSet -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
        -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)
    $task = Register-ScheduledTask -TaskName $taskName -TaskPath $taskPath -Action $scheduledAction -Trigger $trigger `
        -Principal $principal -Settings $settings -Description 'Resume local PAVANA structural Qwen training at sign-in.'
    Confirm-StructuralTask $task
}

$null = Invoke-StructuralControl 'resume'
if (-not $task.Settings.Enabled) { Enable-ScheduledTask -InputObject $task | Out-Null }
if ($task.State -ne 'Running') { Start-ScheduledTask -TaskName $taskName -TaskPath $taskPath }
Show-StructuralStatus
