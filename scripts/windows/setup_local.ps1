# StockLens - one-time local setup for Windows
# Run from the repository root in PowerShell:
#   powershell -ExecutionPolicy Bypass -File scripts\windows\setup_local.ps1
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Root
Write-Host "StockLens local setup in $Root"

# 1. Python 3.11
$py = Get-Command py -ErrorAction SilentlyContinue
if ($py) { & py -3.11 --version } else { & python --version }

# 2. Virtual environment
if (-not (Test-Path "venv\Scripts\python.exe")) {
  if ($py) { & py -3.11 -m venv venv } else { & python -m venv venv }
}
& venv\Scripts\python.exe -m pip install --upgrade pip
& venv\Scripts\python.exe -m pip install -r requirements-cloud.txt

# 3. Local environment file (created once, never overwritten)
if (-not (Test-Path ".env")) {
  $secret = & venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
  @"
APP_ENV=development
JWT_SECRET_KEY=$secret
ENGINE_RUN_ALLOW_ML=false
ENGINE_RUN_MAX_WORKERS=2
"@ | Set-Content -Encoding UTF8 .env
  Write-Host "Created .env with a generated JWT_SECRET_KEY (keep it private, do not commit)."
} else { Write-Host ".env already exists - left unchanged." }

# 4. Local SQLite database
New-Item -ItemType Directory -Force storage, logs | Out-Null
& venv\Scripts\python.exe -m alembic upgrade head

Write-Host ""
Write-Host "Next steps:"
Write-Host "  1. Create your admin login:  venv\Scripts\python.exe scripts\seed_admin.py"
Write-Host "  2. Create scheduled tasks:  powershell -ExecutionPolicy Bypass -File scripts\windows\install_tasks.ps1"
Write-Host "  3. Start the API anytime:   powershell -ExecutionPolicy Bypass -File scripts\windows\start_api.ps1"
