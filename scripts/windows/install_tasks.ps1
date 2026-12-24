# StockLens - create Windows Task Scheduler jobs (all times IST; PC clock should be IST)
# Run from the repository root in PowerShell (no admin needed for current-user tasks):
#   powershell -ExecutionPolicy Bypass -File scripts\windows\install_tasks.ps1
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
$Python = Join-Path $Root "venv\Scripts\python.exe"
if (-not (Test-Path $Python)) { throw "venv not found. Run scripts\windows\setup_local.ps1 first." }
New-Item -ItemType Directory -Force (Join-Path $Root "logs") | Out-Null

function New-StockLensTask($Name, $Job, $Triggers) {
  $wrapper = Join-Path $Root "scripts\windows\run_job.ps1"
  $arg = "-NoProfile -ExecutionPolicy Bypass -File `"$wrapper`" -Job $Job"
  $action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $arg -WorkingDirectory $Root
  $settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 3)
  Register-ScheduledTask -TaskName "StockLens\$Name" -Action $action -Trigger $Triggers -Settings $settings -Force | Out-Null
  Write-Host "Created StockLens\$Name ($Job)"
}
function Weekly($Time) { New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $Time }
function Daily($Time) { New-ScheduledTaskTrigger -Daily -At $Time }
function RepeatWeekly($Start, $Minutes, $Hours) {
  $t = Weekly $Start
  $t.Repetition = (New-ScheduledTaskTrigger -Once -At $Start -RepetitionInterval (New-TimeSpan -Minutes $Minutes) -RepetitionDuration (New-TimeSpan -Hours $Hours)).Repetition
  $t
}

# Prediction snapshots
New-StockLensTask "PredictPreopen" "predict_preopen" @((Weekly "07:37"),(Weekly "08:07"),(Weekly "08:37"))
New-StockLensTask "PredictEod" "predict_eod" @((Weekly "16:22"),(Weekly "19:37"))
New-StockLensTask "PredictionOutcomes" "prediction_outcomes" @((Weekly "16:43"),(Weekly "21:13"))
New-StockLensTask "PredictionMonitor" "prediction_monitor" @((Weekly "10:23"),(Weekly "16:53"),(Weekly "20:53"))
# Core jobs
New-StockLensTask "Prices" "prices" @((RepeatWeekly "08:30" 15 8))
New-StockLensTask "Ranking" "ranking" @((RepeatWeekly "15:30" 15 6))
New-StockLensTask "Notifications" "notifications" @((RepeatWeekly "08:00" 15 14))
New-StockLensTask "Outcomes" "outcomes" @((Daily "21:00"))
New-StockLensTask "NewsIngestion" "news_ingestion" @((Daily "06:10"),(Daily "07:10"),(Daily "08:10"),(Daily "09:10"),(Daily "10:10"),(Daily "11:10"),(Daily "12:10"),(Daily "13:10"),(Daily "14:10"),(Daily "15:10"),(Daily "16:10"),(Daily "17:10"),(Daily "18:10"),(Daily "19:10"),(Daily "20:10"),(Daily "21:10"),(Daily "22:10"))
# predict_confirmed intentionally skipped: disabled by design without an approved intraday feed.

Write-Host ""
Write-Host "Done. Tasks wake the PC and catch up after sleep (StartWhenAvailable)."
Write-Host "Check them in Task Scheduler under the StockLens folder. Logs: $Root\logs"
Write-Host "Remember: disable the GitHub Actions scheduler triggers / Render services so cloud jobs stop failing."
