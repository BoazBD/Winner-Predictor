# Notes for AI agents

Winner (Israeli bookmaker) odds → betting models, paper-traded against Polymarket.
- **Pipeline:** AWS Lambdas in il-central-1, writing to Firestore.
- **Site:** Flask on GCP Cloud Run (`site/`).

## Production systems (all paper trading, no real money)
- **`predict_winner_model` Lambda** (`lambdas/predict_winner_model/lambda_function.py`, every 3 h): models value_v1, slack_v1, oddsflow_v1, move_v1 and longshot_v1, plus Polymarket matching (team names are translated with Bedrock Haiku 4.5).
- **`sweep_catch` Lambda** (`lambdas/predict_winner_model/sweep.py`, every 5 min): **sweep_v1 "Panic catcher"**. Full context: **`lambdas/predict_winner_model/SWEEP_V1.md`**.
- **`sweep_cs` Lambda** (`lambdas/predict_winner_model/sweep_cs.py`, every 5 min, since 2026-12-15): **cs_v1**, the Panic catcher on Polymarket Counter-Strike match-winner markets, paper only. Same engine as sweep_v1 (`sweep.run(book=..., uni=...)`) without the Winner check; universe from Gamma (series `counter-strike`). Firestore `cs_positions`, `meta/cs_state`, `meta/cs_status`; site `/cs`. Research: `research/ideas/sweep_wide/REPORT.md`.
- **`sweep_live` Lambda** (`lambdas/predict_winner_model/live.py`, every minute): **REAL MONEY**. It trades the owner's Polymarket account with the Panic catcher rule. Switch: Firestore `meta/live_control.mode` (off / observe / exit_only / live). Key in AWS Secrets Manager `polymarket/live-trading`; never read, print or copy it. Full context: **`lambdas/predict_winner_model/LIVE_V1.md`**. Offline test: `python3 test_live.py`.
- Our matcher module is `poly_match.py`, renamed from `polymarket.py` because the Polymarket SDK's import name is `polymarket`.
- **Site shows 3 models** (value_v1, move_v1, longshot_v1) since 2026-12-15; slack_v1 and oddsflow_v1 still run in the Lambda but are hidden.
- **One ECR image (`predict-winner-model`) for every Lambda, pinned by digest.** ECR keeps the last 5 images; a Lambda whose image is deleted goes `Inactive` (ImageDeleted) and silently stops. When deploying a new image, move every Lambda still on an old digest within the next few pushes (this stopped sweep_live and sweep_catch on 2026-12-16).
- **`game_archive`** (Firestore): the predictor copies each game there at kickoff and settles its score, so finished games keep a page (site `/game/<id>`: prediction vs result).
- **Polymarket price history** moved to `data-api.polymarket.com/v2/prices-history` (`tokenId`, `start`, `end`); the CLOB `/prices-history` was retired on 2026-12-14 (`poly_match.price_at`).
- **Retired experiments:**
  - News catcher (`news.py`, deleted 2026-12-06).
  - Insider follower (`insider.py`, deleted 2026-12-08). From 14 Dec 2026 Polymarket settles cancelled games at the last fair market price, not as a draw.
  - Docs: `NEWS_V1.md`, `INSIDER_V1.md`.

## Rules
- Never commit, print or share `service-account.json` (Firestore credentials).
- Don't change the existing models' strategies unless asked.
- Commit only when asked.
- **Research hold-out:** all data through 2026-11-18 has been used. Clean evaluation = kickoffs after 2026-11-18.
- **Polymarket data pitfall:** round prices to 4 decimal places before fill comparisons (float32 artefacts once faked an edge).
- Research lives in `research/` (one folder per study, with `REPORT.md`). Large data and caches there are not in git.
