# news_v1 "News catcher" (paper trading)

**What it does:** when an outcome's price jumps on heavy buying shortly before kickoff (usually news: line-ups, injuries, a postponement), it buys that outcome right after and holds it to the result. Paper only; no orders are sent.

## Rules (constants at the top of `news.py`)

| | |
|---|---|
| Games | Winner games matched to Polymarket (`meta/sweep_universe`, written every 3 h by predict_winner_model), from 3 h to 5 min before kickoff; all 3 outcomes (Yes share) |
| Signal | price now (last taker trade, ≤ 30 min old) − price 30 min ago **≥ 10¢**, **≥ $1,000** of taker buying that pushed it up in those 30 min, price ≤ 95¢; once per (game, outcome) |
| Buy | $100 (`NEWS_STAKE`) at the live `/book` asks (VWAP, never below the last trade price), taker fee `fee_rate·p·(1−p)` per share |
| Exit | held to the result; settled from gamma `outcomePrices` ≥ 2 h after kickoff |

## Expected results (backtest, `research/ideas/news_catcher/REPORT.md`)
- About 3 signals a month, +8% / +12% / +43% per $ in train / val / test.
- The 90% range includes zero, so it is an **experiment**.
- Buying draws after buying waves lost in the backtest. Draws are still tracked (the owner's original idea).
- Clean live test: kickoffs after 2026-11-18.

## Architecture
- **Lambda `news_catch`** (il-central-1): same image as predict_winner_model, handler `news.lambda_handler`, EventBridge `news_catch-5min`, 180 s timeout, 1 GB.
  - Deployed by `deploy_docker_lambda.sh`.
  - Each run reads 2 h of taker trades (data-api v2, up to 9 conditions per call) for the games in the window.
- **Firestore:**
  - `news_positions/{uid}_{o}`: `price_before`, `price_now`, `move`, `buy_usd`, `entry`, `shares`, `stake`, `status` (open / closed), `won`, `pnl`, `ret`.
  - `meta/news_status`: last run, games watched, rule, `top` (the biggest 30-min moves now).
- **Site:** `/news` tab "News catcher" ("תופס חדשות"), `templates/news.html`, data via `db.get_news()`.
- **Local dry run:** `GOOGLE_APPLICATION_CREDENTIALS=service-account.json python -c "import news; print(news.run(dry=True))"`
