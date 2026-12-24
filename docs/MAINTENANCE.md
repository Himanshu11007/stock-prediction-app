# Maintenance

StockLens scheduler workflows (TODAY_PREOPEN, TODAY_CONFIRMED, SNAPSHOT_MONITOR, TOMORROW_EOD, OUTCOME_EVALUATION, NEWS_INGESTION, Daily Ranking) run on GitHub Actions and call the Render stocklens-api service.

Note added 24 Dec 2026 during diagnosis of scheduler failures: the workflows were failing because the API health endpoint did not respond within the scheduler client wake window. See Render logs for stocklens-api and the stocklens-db database status if this recurs.
