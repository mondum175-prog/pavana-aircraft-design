$publisherLocal = Join-Path (Split-Path $PSScriptRoot) '.local/lab-publisher'
New-Item -ItemType File -Path (Join-Path $publisherLocal 'STOP') -Force | Out-Null
Write-Output 'Publisher stop requested. It will finish its current request and stop.'
