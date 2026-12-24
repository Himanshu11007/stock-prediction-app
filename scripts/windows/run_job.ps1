# StockLens - run one scheduled job with .env loaded (used by Task Scheduler)
param([Parameter(Mandatory=$true)][string]$Job)
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Root
if (Test-Path ".env") {
  Get-Content ".env" | ForEach-Object {
    if ($_ -match '^\s*([^#=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($matches[1].Trim(), $matches[2].Trim(), "Process") }
  }
}
New-Item -ItemType Directory -Force logs | Out-Null
& venv\Scripts\python.exe scripts\scheduled_jobs.py $Job *>> "logs\$Job.log"
exit $LASTEXITCODE
