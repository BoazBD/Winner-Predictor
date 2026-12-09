# Cancellation insiders: follow the wallets that know

**Question (the owner's):** can we tell that a small game is about to be cancelled *before* the news, from the behaviour of people who know? On Polymarket a cancelled or postponed soccer game resolves as a **draw**.

## Findings
1. **The market itself reacts too late.**
   - Ballymena–Larne (1 Dec 2026) went from about 28¢ to 97¢ on the draw in 3 minutes (20:25–20:28 Israel time). Heavy draw buying came only after that.
   - Postponements announced days ahead (5 English League One/Two games, 14 Nov) were priced at 95–99¢ from the first trade after the news.
   - Price- or volume-based rules can't win here (see `../news_catcher/REPORT.md`).
2. **The informed trail is in the wallets.**
   - Before the Ballymena news, wallets were betting "nobody wins" (draw Yes, "No" on both teams, Under goals) up to 40 minutes earlier.
   - Four of them also traded Rudeš–Istra (5 Dec, draw jumped 29¢ → 90¢ before kickoff) the same way.
3. **Wallet `0x99f0d31f…` is a repeat early bird.**
   - Since May 2026 it won 48 of 59 pre-kickoff "nobody wins" bets (+53%; `s03_score.py`).
   - Many of the wins were postponements in small leagues: Dunav–CSKA (draw 16¢ → paid $1), Dordrecht–Vitesse, Emmen–Helmond, two Bulgarian games and Ballymena.
4. **Copying it works even when late** (`s04_copy.py`; the token's price after its first buy, +1¢, fee, held to the result):

| Copy | Games | Won | Return per $ |
|---|---|---|---|
| all main result bets, +5 min | 35 | 28 | +66% (median +36%) |
| its $200+ bets, +5 min | 13 | 11 | +133% (median +112%) |
| all bets, +1 / +5 / +15 / +30 min | 58 | — | +120% / +104% / +85% / +72% |

5. **Systematic discovery** (`s01_find.py` + `s05_discover.py`):
   - 4,270 paid draw markets (Jun–Dec 2026) were scanned.
   - In 75 the draw reached ≥ 90¢ before kickoff; 16 of those were real jumps (≤ 60¢ 30 min earlier).
   - 25 wallets were early in ≥ 3 of the 16. Many are bots that buy "No" everywhere.
   - Their records are scored in `s03_score.py` (`data/scored_candidates.parquet`). Vetted ones get added to the production watchlist.

## Caveats
- **One wallet, dense data only since November, found through the motivating game.** The live paper test is the real check.
- **Limited supply:** a few hundred dollars of cheap draw in small games.
- **Fragile edge:** the wallet can stop or change, and copying competition will shrink the window.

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

## Production
`insider_v1` (Lambda `insider_follow`, every 2 min, paper; doc `lambdas/predict_winner_model/INSIDER_V1.md`). It copies $200+ "nobody wins" bets of watched wallets, $100 each, held to the result.
