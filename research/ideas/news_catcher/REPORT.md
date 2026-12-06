# News catcher: follow sudden price jumps before kickoff

*Data: every pre-kickoff taker trade of 15,333 Winner-matched soccer games on Polymarket (Sep 2025 – Nov 18 2026,
`research/wallets/data/trades_marked.parquet`). Decision every 5 minutes in the last 6 h before kickoff, using only trades
up to that moment. Entry = what buyers actually paid in the next 3 minutes (never below the last price), taker fee paid,
held to the result. Periods: train = kickoffs before 1 Jul 2026, val = Jul–Sep, test = 1 Oct – 18 Nov.*

## Verdict
1. **The original idea (buy the draw after heavy draw buying) loses.**
   - Draw jumps of 5¢+ before kickoff are very rare: 13 in 15k games.
   - Those that happened lost in validation and test.
   - Big draw buying waves without a jump lost too: −2% / −6% / −18% per $ ($2k+ in 15 min); −3% / −38% / −29% ($20k+ in 30 min).
2. **Following ordinary buying waves loses about the fee and spread** (−2% to −5% per $). Polymarket's pre-kickoff prices are efficient.
3. **The best variant, now paper-traded as `news_v1`:**
   - **Rule:** any outcome's price rises **≥ 10¢ in 30 minutes** with **≥ $1,000** of buying, price ≤ 95¢, 3 h to 5 min before kickoff.
   - **Trade:** buy right after the jump and hold to the result.
   - **Result:** 42 signals (~3 a month); **+8% / +12% / +43% per $**.
   - **Not proven:** the 90% range over all signals is −9% to +42%, and the rule was picked among ~60 tried.
4. **Holding to the result is essential.** Selling at the closing price instead lost (−11% / −7% / −2%). Any edge is the market under-reacting to the news, which shows up only in the result.

## Rule comparison (per $, train / val / test; n = signals)

| Rule (team outcomes unless noted) | n | Return per $ |
|---|---|---|
| Jump ≥ 8¢ / 30 min, ≥ $1k bought | 41 / 41 / 20 | −17% / +5% / +10% |
| **Jump ≥ 10¢ / 30 min, ≥ $1k bought** | **19 / 14 / 9** | **+8% / +12% / +43%** |
| Jump ≥ 10¢ / 30 min, any outcome (incl. draw) | 19 / 14 / 10 | +8% / +12% / +28% |
| Jump ≥ 12¢ / 30 min, ≥ $1k bought | 8 / 7 / 7 | +46% / −56% / +37% |
| Jump ≥ 15¢ / 30 min, ≥ $1k bought | 4 / 2 / 3 | +21% / +56% / +98% |
| Jump ≥ 10¢ / 60 min, ≥ $1k bought | 22 / 26 / 10 | −1% / 0% / +11% |
| Draw, ≥ $2k bought in 15 min (no jump needed) | 442 / 154 / 87 | −2% / −6% / −18% |
| Every decision point (calibration) | — | −5% / −3% / −2% |

- **Extra slippage:** another 1¢ of slippage costs about 2–3 points (+5% / +10% / +39%).

## Production (`lambdas/predict_winner_model/news.py`, Lambda `news_catch`, every 5 min, paper)
- **Rule:** the "any outcome" version of the jump rule, so draws are measured live too.
- **Trade:** $100 per signal, bought at the live order book's asks (never below the last trade), fee paid, held to the result.
- **Site:** tab `/news` ("News catcher").
- **Clean evaluation:** kickoffs after 2026-11-18.

## Scripts
- `s01_signals.py`: the decision points.
- `s02_eval.py`: the rule grid.
- The tables above come from `s02_eval.py` plus the follow-up checks written into this report.

## The owner's draw-only rule (s03_draw.py), live since 2026-12-06 as `news_v2_draw`
**Rule:** heavy taker buying of the draw (≥ $N in the last W minutes, ≥ 2× the selling, draw ≤ 90¢), 3 h to 5 min before kickoff. Buy $100 and hold to the result. Entry is the last price + 1¢.

| Signal | n (train / val / test) | Buy the draw | Buy "No" on the favourite | $50 "No" on each team |
|---|---|---|---|---|
| ≥ $2k in 30 min | 516 / 172 / 104 | −7% / 0% / −32% | −1% / −7% / −17% | −2% / −3% / −8% |
| **≥ $5k in 30 min (live rule)** | **260 / 68 / 45** | **−10% / −26% / −36%** | +4% / −14% / −28% | −1% / −9% / −14% |
| ≥ $10k in 30 min | 156 / 34 / 23 | −10% / −15% / +12% | −2% / −13% / −13% | −2% / −8% / −4% |
| ≥ $20k in 30 min | 90 / 21 / 9 | −7% / −27% / −37% | −6% / −28% / −43% | −3% / −13% / −20% |
| ≥ $50k in 30 min | 30 / 10 / 1 | −8% / −4% / −100% | −22% / −10% / −100% | −7% / −7% / −48% |

- No version is positive in all three periods.
- Heavy draw buyers were usually wrong, or the price already reflected what they knew.
- The owner chose to track it live anyway. The earlier jump rule (above) was replaced.
