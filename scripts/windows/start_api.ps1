# StockLens - start the local API (http://127.0.0.1:8000, docs at /docs)
$Root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $Root
& venv\Scripts\python.exe -m uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1
