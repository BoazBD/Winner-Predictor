# insider_v1 "Insider follower" — RETIRED 2026-12-08 (live 6–8 Dec 2026, no copies made)

**Why retired:** from 14 Dec 2026 Polymarket settles new soccer, tennis and esports markets that would have settled 50-50 or as a draw (for example cancelled games) at the **last fair market price (LFMP)**. Betting on "nobody wins" before a cancellation no longer pays $1. The owner asked to remove it. Lambda `insider_follow` and its schedule were deleted, and the site tab was removed (`/insider` redirects to the dashboard). The research and the wallet lists are kept in `research/ideas/cancel_insider/`.

---


**What it does:** copies a few Polymarket wallets that bet "nobody wins" (the draw, or "team X won't win") shortly before a soccer game is postponed or cancelled. On Polymarket a cancelled game resolves as a **draw**, so the draw jumps to about $1 once the news is public. These wallets act minutes to hours earlier. Paper only; no orders are sent.

## Rules (constants at the top of `insider.py`)

| | |
|---|---|
| Wallets | `WATCHLIST` in `insider.py` + Firestore `meta/insider_watchlist.wallets` (a map wallet → note; add or remove wallets there without a redeploy) |
| Qualifying trade | a watched wallet **BUYS** "Will A vs. B end in a draw?" → Yes, or "Will A win on …?" → No, before kickoff |
| Signal | that wallet's qualifying buys on the market reach **≥ $200** (`INSIDER_MIN_USD`) within 30 min; kickoff ≥ 2 min away; one copy per market |
| Copy | $100 (`INSIDER_STAKE`) at the live `/book` asks (VWAP); skipped above 90¢; taker fee 0.05·p·(1−p) if the market has fees |
| Exit | held to the result; settled from gamma `outcomePrices` ≥ 2 h after kickoff |

## Evidence (`research/ideas/cancel_insider/`)
- **How it was found:** in Ballymena–Larne (1 Dec 2026, called off; it counts as a draw), several wallets bet the draw or "No" on both teams up to 40 min before the market repriced at 20:25 Israel time.
- **Main wallet `0x99f0d31fdced5b3a0e5ee2867730a6644a6c9495`:**
  - won 48 of 59 pre-kickoff "nobody wins" bets (May – Dec 2026), +$32.8k on $61.4k;
  - many of them were postponements in small leagues (Dutch 2nd division, Bulgaria, Northern Ireland);
  - copying its $200+ result-market bets 5 min late (prices-history, +1¢, fee) won 11 of 13, ≈ +130% per $ (median +112%). Over all its bets, copying at 1 / 5 / 15 / 30 min late gave ≈ +120% / +104% / +85% / +72%.
- **Caveats:**
  - It is one wallet with about a month of dense data, found through the Ballymena game (not an independent test).
  - Cheap draw supply in small games is a few hundred dollars.
  - The wallet can change its behaviour or be copied by others.
- **Other candidates:** systematic discovery (`s05_discover.py`) over the 16 games whose draw jumped to ≥ 90¢ before kickoff (Jul–Dec 2026) found 25 wallets early in ≥ 3 of them. Many are bots that buy "No" on everything. Their scoring (`s03_score.py` on `candidates.parquet`) decides who gets added to `meta/insider_watchlist`.

## Watchlist additions (2026-12-07, Firestore `meta/insider_watchlist`)
The candidates from `s05_discover.py` were scored (`s03_score.py`), and the strongest were copy-tested with `s04_copy.py`: each wallet's own "nobody wins" bets, copied 1 / 5 / 30 min late.

| Wallet | Games | Copies won | Copy +1 min | +5 min | +30 min | Added |
|---|---|---|---|---|---|---|
| 0xa927cdfe… | 18 | 14 | +200% | +162% | +137% | yes |
| 0x66ca7fee… | 27 | 24 | +67% | +35% | +15% | yes |
| 0x04fbd55b… | 12 | 8 | +77% | +44% | −7% | yes (only works when copied fast) |
| 0x2277c18f… | 31 | 21 | +46% | +28% | +26% | no (also buys "No" on the draw: arbitrage-like) |
| 0xc0f89d4e… | 458 | 314 | +17% | +7% | +5% | no (too weak) |

- Most other early wallets earned −17% to +20% on these bets: bots, or ordinary bettors.
- These wallets were picked on their full history (no time split), so live results are the real test.

## Architecture
- **Lambda `insider_follow`** (il-central-1): same image, handler `insider.lambda_handler`, EventBridge `insider_follow-2min`, 100 s timeout, 512 MB.
  - Deployed by `deploy_docker_lambda.sh`.
  - Each run makes one data-api call per wallet (`/v2/trades?user=`) plus gamma lookups.
- **Firestore:**
  - `insider_positions/{conditionId}`: wallet, `their_usd`, `their_px`, `delay_min`, `entry`, `shares`, `status`, `won`, `pnl`, `ret`.
  - `meta/insider_state`: last trade seen per wallet.
  - `meta/insider_status`: watchlist, rule, `feed` (their qualifying bets of the last 2 days).
- **Site:** `/insider` tab "Insider follower" ("עוקב מקורבים"), `templates/insider.html`. `/news` redirects there.
- **Retired:** the News catcher (`news.py`, Lambda `news_catch` deleted on 2026-12-06). Its data stays in `news_positions`.
