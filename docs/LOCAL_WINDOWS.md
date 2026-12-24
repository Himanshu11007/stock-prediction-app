# Running StockLens locally on Windows (no cloud)

Everything runs on your PC: SQLite database (`storage/app.db`), background
jobs via Windows Task Scheduler, and the API/admin console only when you open
them. No Render, no GitHub Actions, no scheduler token.

## One-time setup

```powershell
git clone https://github.com/Himanshu11007/stock-prediction-app.git
cd stock-prediction-app
powershell -ExecutionPolicy Bypass -File scripts\windows\setup_local.ps1
venv\Scripts\python.exe scripts\seed_admin.py
powershell -ExecutionPolicy Bypass -File scripts\windows\install_tasks.ps1
```

## Daily use

- Jobs run automatically (see Task Scheduler > StockLens folder). Logs are in `logs\`.
- Start the API when needed: `powershell -ExecutionPolicy Bypass -File scripts\windows\start_api.ps1`
  then open http://127.0.0.1:8000/docs
- Admin console: `venv\Scripts\python.exe -m streamlit run admin_console\app.py`

## Important

- The PC must be on/asleep-with-wake-timers at job times (first job 07:37 IST).
  Tasks are set to wake the PC and catch up missed runs; jobs are idempotent.
- Keep the PC clock on IST, or adjust task times in `install_tasks.ps1`.
- `.env` holds your local `JWT_SECRET_KEY` — never commit it.
- This is a fresh local database. Cloud (Render Postgres) history is not copied.
- After switching, disable the GitHub Actions scheduler workflows (or set
  `STOCKLENS_SCHEDULER_ENABLED` / `STOCKLENS_DAILY_RANKING_ENABLED` to false)
  and pause/delete the Render services to stop failure alerts and cost.
- The mobile app points at the cloud API by default; locally the API is
  reachable on your home network at `http://<PC-LAN-IP>:8000`.
