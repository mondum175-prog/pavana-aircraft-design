param([Parameter(ValueFromRemainingArguments=$true)][string[]]$Controls)
$ErrorActionPreference = 'Stop'
$campaignPython = Join-Path $PSScriptRoot '../../work/ps_pipeline_env/Scripts/python.exe'
Push-Location -LiteralPath $PSScriptRoot
try {
    & $campaignPython -X utf8 -B -m integrations.research_campaign @Controls
    $campaignExit = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $campaignExit
