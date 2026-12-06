# News catcher (news_v2_draw) — RETIRED 2026-12-06, replaced by the Insider follower (INSIDER_V1.md); Lambda news_catch deleted

**What it does (since 2026-12-06, model `news_v2_draw`):** the owner's rule. Heavy buying of the **draw** shortly before kickoff is taken as a sign of inside information, so the bot buys the draw too and holds it to the result. Paper only; no orders are sent.

## Rules (constants at the top of `news.py`)

| | |
|---|---|
| Games | Winner games matched to Polymarket (`meta/sweep_universe`, written every 3 h by predict_winner_model), from 3 h to 5 min before kickoff; **draw market only** |
| Signal | **≥ $5,000** of taker buying of the draw in the last 30 min, **≥ 2×** the draw selling, draw price (last trade, ≤ 30 min old) **≤ 90¢**; once per game |
| Buy | $100 (`NEWS_STAKE`) of the draw's Yes share at the live `/book` asks (VWAP, never below the last trade price), taker fee `fee_rate·p·(1−p)` per share |
| Exit | held to the result; settled from gamma `outcomePrices` ≥ 2 h after kickoff |

## Expected results (backtest, `research/ideas/news_catcher/s03_draw.py`)
- **This rule lost in the backtest:** about 25 signals a month, **−10% / −26% / −36% per $** in train / val / test.
- Buying "No" on the favourite or on both teams instead also lost.
- The owner chose to track it live anyway, knowing this.
- **Earlier rule (news_v1, live 6 Dec 2026 for a few hours):** any outcome rising ≥ 10¢ in 30 min on ≥ $1k of buying, held to the result. Backtest +8% / +12% / +43% per $, about 3 a month, unproven. Replaced at the owner's request. It is documented in the research report.
- Clean live test: kickoffs after 2026-11-18.

## Architecture
- **Lambda `news_catch`** (il-central-1): same image as predict_winner_model, handler `news.lambda_handler`, EventBridge `news_catch-5min`, 180 s timeout, 1 GB.
  - Deployed by `deploy_docker_lambda.sh`.
  - Each run reads 2 h of taker trades (data-api v2, up to 9 conditions per call) for the games in the window.
- **Firestore:**
  - `news_positions/{uid}_{o}`: `price_before` (may be empty), `price_now`, `buy_usd`, `sell_usd`, `entry`, `shares`, `stake`, `status` (open / closed), `won`, `pnl`, `ret`.
  - `meta/news_status`: last run, games watched, rule, `top` (the biggest draw buying of the last 30 min, now).
- **Site:** `/news` tab "News catcher" ("תופס חדשות"), `templates/news.html`, data via `db.get_news()`.
- **Local dry run:** `GOOGLE_APPLICATION_CREDENTIALS=service-account.json python -c "import news; print(news.run(dry=True))"`
