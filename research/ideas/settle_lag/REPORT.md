# Settlement lag ("finished but not settled"): real and safe if done right, but tiny and crowded

*Research only; nothing was built, deployed or traded. Data: 16,488 matched soccer games (kickoffs 4 Sep 2025 – 17 Nov 2026), every trade with wallets (`research/wallets/cache/trades`), plus Gamma resolution data. Periods: train = kickoffs before 1 Jul 2026, val = Jul–Sep, test = 1 Oct – 18 Nov.*

## Verdict
1. **The edge is a tenth of a cent.**
   - In test, 99.8% of the winning shares bought after the final whistle traded at **0.999**.
   - The 0.99 window that existed in 2025 (about 1% for about 10 minutes) is gone.
   - There are **no asks below $1** to take: 0 of 70 winning tokens checked live on 28 Nov 2026 had one.
2. **It is crowded.**
   - A median of about 11,000 shares already wait in the 0.999 bid queue on each winning token.
   - 188 wallets did this in 100+ games.
   - All post-game buyers together earned about $21k a month in test.
3. **Capital, not the edge, limits profit.**
   - Money is locked about 2 h (median) from fill to settlement.
   - With $1,000 the best rule makes **about $50 a month, range $20–100 (2–10% a month)**.
   - That assumes we get 10–25% of the 0.999 trades.
4. **The risk is lopsided.**
   - One wrong position at 0.999 costs as much as about 1,000 good fills.
   - Rules based on price alone lost money in validation.
   - Only one rule had zero losers (0 in 27,650 sides): Polymarket's feed says the game ended, its score says this side wins, and the price agrees.
5. **Recommendation:** don't build it for profit.
   - At most, run a 1-minute paper version to measure our real share of the queue.
   - US sports settle 4–6× faster and may deserve a separate look.

## 1. Timeline per game

| Step | Median | p90 | p99 | Worst |
|---|---|---|---|---|
| Kickoff → game decided (hindsight: the winning side never again trades below 0.97) | 114 min | 124 min | 254 min | — |
| Kickoff → Polymarket feed "finished" (`finishedTimestamp`, present for 59% of games) | 120 min | 150 min | 160 min | — |
| Finished → trading stops and the market resolves (`closedTime` = `umaEndDate`) | **2.7 h** | 4.1 h | 10 h | 155 days |
| — same, test period only | **2.0 h** | 2.9 h | 5.6 h | < 24 h |
| Decided → resolved | 3.0 h | 4.5 h | 11.5 h | — |

- **Disputes:** 30 of 16,488 games (0.18%) had a disputed proposal. Decided → resolved had a median of 3.9 h, up to **197 h (8 days)**. Another 148 games (0.9%) took more than 12 h without a dispute.
- **Voids:** no market resolved 50/50. A postponed game stays open until it is played; a cancelled game resolves No on all three markets.
- **How resolution works (docs):**
  - UMA proposal ($750 bond), then a 2 h challenge window.
  - A first dispute leads to a re-proposal.
  - A second dispute goes to a UMA vote: 24–48 h of debate plus about 48 h of voting, so 4–6 days in all.
  - Sports markets show `automaticallyResolved: true` and resolve 2–3 h after the game. I found no documented fast path for sports.

## 2. Prices and volume after the end

Winning-side shares traded per game, by minutes after the feed's "finished" time (9,642 games):

| Minutes after finish | < 0.90 | 0.90–0.99 | 0.99–0.995 | 0.995–0.998 | 0.999 |
|---|---|---|---|---|---|
| 0–5 | 69* | 3 | 372 | 184 | 9,580 |
| 5–15 | 2 | 2 | 60 | 192 | 5,044 |
| 15–30 | 1 | 3 | 12 | 29 | 3,000 |
| 30–60 | 2 | 1 | 16 | 35 | 2,729 |
| 60–120 | 25 | 7 | 72 | 44 | 3,337 |
| 120+ | 9 | 6 | 13 | 14 | 2,389 |

\* Almost all from one game, Atlético–Málaga (19 Aug 2026). One seller dumped about 1M winning shares 6 seconds after the finish and pushed the bids down to 0.10.

- 97% of these shares are taker sells into resting bids. A resting bid is the right tool; taking asks is not possible.
- What all buyers together earned (1 − price) after the finish:

| Period | at 0.999 | at 0.99–0.995 | below 0.99 (sweeps) |
|---|---|---|---|
| Train (10 months) | $170k | $47k | $127k |
| Val (3 months) | $48k | $4k | $576k (one event: $542k) |
| Test (1.6 months) | $33k | **$0.6k** | $23k (5 games) |

- Buying "No" on the losers is the same trade. The "winning side" above includes it: Yes of the winner and No of both losers.

## 3. Risk: when a share at ≥ 0.95 after the "end" did not pay $1

A "side" is one token of one market: Yes or No of home, draw or away.

| Rule for "the game is over" | Sides that met it | Paid $0 |
|---|---|---|
| Price only: from minute 90, all trades ≥ 0.95 for 2 min | 33,150 | 475 (1.4%) |
| Price only: from minute 125, all trades ≥ 0.99 for 20 min | 30,055 | 6 (0.02%) |
| Feed `finished` + last trade ≥ 0.90 | 27,778 | 8 (0.03%) |
| Feed + last 10 min of trades all ≥ 0.98 | 6,636 | 1 |
| **Feed + feed score says this side wins + last trade ≥ 0.90** | **27,650** | **0** |
| Feed score alone (vs how the market settled) | 11,006 games | **64 disagree (0.58%)** |

- **Why price-only rules fail:**
  - kickoffs delayed by hours (for example Ukrainian league games and Korean K2);
  - late equalisers;
  - single stale trades in thin markets.
- **Why the score feed alone fails:**
  - cup games where the score includes extra time but the market covers 90 minutes only (Copa del Rey, FA Cup);
  - J-League scores that disagree with the settled result;
  - cancelled friendlies.
- **Break-even:** at a 0.1% edge, fewer than 1 in 1,000 fills may go wrong. Feed + score + price had 0 losers in about 6,700 simulated fills. Its 95% upper bound (0.045%) could still eat up to half the edge.
- **Money stuck:** median 2 h; up to 8 days in a dispute.

## 4. Capacity and competition
- **Buyers:**
  - 6,630 wallets bought winning shares at ≥ 0.99 after the finish.
  - The top 10 took 39% of the profit, and 188 wallets did it in 100+ games.
  - The concentration is rising: the top 5 took 25% in train and 53% in test.
- **Prices they got:** the volume-weighted price in test was 0.99898. The biggest players rest bids at 0.999, and their median first fill comes 6–50 min after the finish.
- **Live books (28 Nov 2026, 70 winning tokens of games that had ended but not settled):**
  - 0.999 bid queue: median 11.3k shares, up to 72k;
  - bids at 0.99–0.997: about 1.9k shares;
  - a large wall of deep bids below 0.99 (to catch sweeps);
  - **no asks below $1.**
- **Turnover:** $1,000 can cycle about 4–6 times a day when games are ending. With $250 orders, the best rule made about 27 fills a day in test, so a bot would have to run every minute.

## 5. Strategy comparison

Setup:
- $1,000 bankroll, reset at the start of each period; $250 per order; figures are $/month.
- A bid fills only when real trades go **strictly below** it, capped by that volume.
- "Queue q" variants also count trades **at** our price, times an assumed queue share q.
- Positions pay out at `closedTime`, and the collateral of a resting bid stays locked while it rests.
- Prices are rounded to 4 dp.

| Rule | Train | Val | Test | Losers (train/val/test) |
|---|---|---|---|---|
| **Feed + score + price, bid 0.999, queue 25%** | **$58** | **$74** | **$95** | 0/0/0 |
| same, queue 10% | $46 | $54 | $66 | 0/0/0 |
| same, queue 100% (impossible upper bound) | $73 | $100 | $132 | 0/0/0 |
| same, bid 0.995 strict (no queue assumption) | $83 | $21 | $22 | 0/0/0 |
| same, bid 0.99, queue 25% | $96 | $21 | $15 | 0/0/0 |
| same, deep bid 0.95 / 0.90 strict (post-game sweeps) | $41 / $54 | $15 / $12 | $0 / $0 | 0/0/0 |
| Feed without the score check, 0.999 q25 | −$17 | $35 | $96 | 2/1/0 |
| Price only (minute 125, ≥ 0.99 for 20 min), 0.999 q25 | $22 | −$13 | $85 | 1/1/0 |
| Price only, bid 0.995 strict | $18 | **−$248** | $23 | 1/4/0 |
| Price only, deep bid 0.50 (minute 90) | $395 | **−$201** | $488 | 5/6/0 |
| Taker (buy asks ≤ 0.97–0.999 after the feed), any size | ≤ $8 | ≈ $0 | ≈ $0 | — |

- The shallow levels (0.99–0.995) made money in 2025 and have since collapsed.
- The deep price-only bids are a disguised in-play bet. They win big when a winner gets swept and lose whole positions on late goals.
- With $1,000 orders, one loser costs −$1,000.
- **Chosen rule:** feed + score + price, bid 0.999, about $250 per order. In test the median hold was 2.0 h. The worst calendar month in the whole backtest was +$24 (queue 10%).

## 6. $1,000 projection

| | Value |
|---|---|
| Expected profit | **≈ $50 a month, range $20–100 (2–10% a month)**, after fees (makers pay 0) |
| Capital locked | Fully used while games end; median 2 h per fill (p90 2.3–3.8 h); disputes up to 8 days |
| Worst month in backtest | +$24 (queue 10%); never negative for the chosen rule |
| Worst single loss in backtest | $0. A single error would cost **−$250**, about 3–5 months of profit |

**What drives the range:**
- our unknown share of the 0.999 queue (the strict-fill floor is $21 a month);
- the feed and score covering only about 60% of games;
- rising competition.

**Why it could fail:**
- more bots at 0.999, so our queue share goes toward 0;
- faster settlement (already happening);
- a change to the tick size or the rules;
- a feed score error on a game we bought;
- geo-restrictions on the account;
- costs to redeem shares (proxy wallets are normally gasless, not verified for redemptions);
- deposit and withdrawal costs, which matter at a 0.1% margin.

## Worked example: Millonarios vs O'Higgins (Copa Sudamericana, 26 May 2026, kickoff 22:00 UTC, final 1–2)
- **23:58:54 (minute 119):** O'Higgins Yes jumps from 0.94 to 0.99.
- **00:00:38:** the feed marks the game finished.
- **00:00–00:13:** about 4,400 winning shares sell into bids at **0.99** (1% edge), to 3–4 bots.
- **From 00:13:** every sale is at **0.999**, still at 06:19.
- **07:08:** the market resolves, 7.1 h after the finish.
- **Our rule:** a $250 bid at 0.995 placed at 00:01:38 fills by 00:02:24 and earns **$1.26 for 7 h of lock-up**. At test-period prices (0.999 only) it would be **$0.25**.

## Caveats
- The feed score is Gamma's *final* value. We assume it was already correct 1 minute after `finishedTimestamp`; the live timing is not verified.
- The queue position at 0.999 can't be seen in history, so the q variants are assumptions, not measurements.
- Collateral locking for open orders is assumed, as found in sweep_catch.
- 54 triggers × 20 prices × 3 windows × 3 sizes were searched on train. The chosen rule is the obvious safe one, not a tuned optimum.
- The test period was used by earlier studies. Kickoffs after 18 Nov 2026 are the clean evaluation set.

## Next steps (only if wanted)
1. **US sports and tennis** settle in 0.4–0.6 h, against 2–3 h for soccer (300-market sample, `s12`). That means 4–6× faster capital turnover, and they showed more volume at 0.99–0.995 15–30 min after the decided time. Repeat this study with their `finishedTimestamp` (Gamma events) to see whether the 0.99 window still exists there.
2. **Paper pilot (plan only, not built):**
   - **Lambda:** a `settle_lag` Lambda every **1 min**, modelled on `sweep.py`.
   - **Signal:** poll Gamma soccer events with `ended=true` and `closed=false`. Keep a side only when the feed score, the 1X2 group and the CLOB best bid (≥ 0.99) all agree.
   - **Paper bid:** at 0.999 (or the best bid if lower), sized min($250, free cash). Record the queue ahead of us from `/book` at posting.
   - **Fills:** count a fill only after cumulative sells at our price exceed that queue. This measures our real queue share.
   - **Settlement and storage:** settle from `outcomePrices`. Write to Firestore `settle_lag_orders` and show it in a site tab `/settle`.
   - **Cost:** about 3–10 API calls a run; no LLM needed.
3. **Deep post-finish bids** (0.90–0.95 after the score is confirmed) are risk-free when right. Their train profit came from a handful of events, and test had none. They could be folded into sweep_v1 later instead of becoming a separate system.

## Files
In this folder:
- **Scripts:**
  - `s01_gamma.py`: Gamma resolution data;
  - `s02_extract.py`, `s03_fills.py`: post-minute-45 fills from the local wallet trades;
  - `s04_timeline.py`: timelines;
  - `s05_post_prices.py`: price and volume after the end;
  - `s06_orders.py`: triggers;
  - `s07_eval.py`: the unlimited-bankroll grid;
  - `s08_score_check.py`: the score feed vs settlement;
  - `s09_bankroll.py`: the $1,000 simulation;
  - `s10_live_books.py`: live books;
  - `s11_competition.py`: wallets;
  - `s12_other_sports.py`: the other-sports sample.
- **Outputs:** in `out/`, plus logs `logs_s*.txt`. Data (not in git) is in `data/` and `cache/`.
