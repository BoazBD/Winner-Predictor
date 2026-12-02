# sweep_wide: the panic catcher on markets Winner does not list

## Setup
- **Question:** do sweep_v1's rules work on Polymarket sports match-winner markets that are not Winner soccer games?
- **Rules:** as in production, minus the Winner check.
  - Both sides, last 3 h to 10 min before kickoff.
  - Bids A/B at min(c − 15¢, 0.6c) and min(c − 20¢, 0.5c).
  - Sell at the pre-dump price.
  - Liquidate at kick − 5 min; otherwise hold to the result.
  - 500 shares per order, with the fill size capped by the real volume that traded through our price.
- **Data:**
  - 50,127 markets with kickoffs from 1 Jul to 18 Nov 2026 and at least $1k volume (golf and motorsport excluded): 47,127 non-Winner markets plus a random 3,000 Winner markets as a check.
  - Maker prints from the last 4 h before kickoff (data-api v2) and 1-minute prices (prices-history).
- **Scripts:**
  - `s01_catalogue.py`: Gamma catalogue of all closed sports moneyline markets.
  - `s02_download.py`: trades and prices.
  - `s03_sim.py`: replay of the rules.
- The rules were fixed from the soccer study and **not tuned here**, so both periods are out of sample for these markets.

## Results (500-share orders, $ a month)

| Group | Period | Fills/month | $/month | Return per $ | Avg $ per fill |
|---|---|---|---|---|---|
| Winner soccer (check sample) | Jul–Sep | 2.0 | 115 | +79% | 73 |
| **Counter-Strike** | Jul–Sep | 77.7 | 416 | +24% | 22 |
| **Counter-Strike** | Oct–Nov | 49.4 | 235 | +48% | 10 |
| Dota 2 | Jul–Sep | 9.3 | 51 | +14% | 40 |
| Dota 2 | Oct–Nov | 26.2 | 63 | +21% | 11 |
| Other esports | Jul–Sep | 33.3 | −151 | −21% | 22 |
| Other esports | Oct–Nov | 20.0 | 53 | +20% | 13 |
| Everything else | Jul–Sep | 114.3 | 90 | +5% | 17 |
| Everything else | Oct–Nov | 122.5 | 389 | +20% | 16 |

- **The Winner check sample reproduces the soccer study** (+79% against about +70%), so the pipeline is sound.
- **Everything else is noise:**
  - Its profit comes from a handful of markets: table tennis +$943 from 4 fills, The Hundred, MLB, FIFA friendlies.
  - Tennis (ATP), UFC, rugby and several basketball and soccer leagues lose money.
  - About 20–27% of fills are held through the game.
- **Esports:**
  - All esports together: Jul–Sep +11% [90% CI −3, +25]; Oct–Nov +32% [+17, +53].
  - The top 3 markets made 85% / 58% of the profit.
- **Counter-Strike** is the only group that is positive in both periods with many fills.
  - Its fills are small: median 19 shares through our price, and only 19% reach 100 shares.
  - So the dollars come from many small catches, not big sweeps.

## Verdict
- **The panic catcher works much better with Winner's fair price** (+70% per $) than without it (+5–20% across sports).
- **Counter-Strike is the one extension worth a paper test:** +24% / +48% per $, about $235–415 a month at the paper size.
  - Its universe would come from Gamma (series `counter-strike`) instead of Winner.
  - With a $1,000 account its value is unclear. It would compete for the same $800 as Winner soccer near kickoff, which earns more per locked dollar.
