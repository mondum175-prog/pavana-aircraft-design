param([Parameter(ValueFromRemainingArguments=$true)][string[]]$PipelineArgs)
$ErrorActionPreference = 'Stop'
$researchPython = Join-Path $PSScriptRoot '../../work/ps_pipeline_env/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $researchPython)) { throw 'Missing isolated Python environment. See README.md for setup.' }
& $researchPython (Join-Path $PSScriptRoot 'run.py') @PipelineArgs
exit $LASTEXITCODE
