"""s04: could we copy a wallet's pre-kickoff 'nobody wins' bets? Per (game, token) the wallet bought: its first buy time
and price, the token's price 1/5/15/30 min later (CLOB prices-history, fidelity 1), the payout, and the return of
copying at each delay (+1c slippage, taker fee 0.05 p (1-p), held to the result)."""
import os, sys, time, requests, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
S = requests.Session()
d = pd.read_parquet(os.path.join(HERE, "data", sys.argv[1]))
d = d[d.wallet.str.startswith(sys.argv[2]) & d.nobody_wins & d.pre & d.payout.notna()]
d = d[d.slug.fillna("").str.contains("-20")]
g = (d.sort_values("ts").groupby(["event_slug", "token_id"])
       .agg(q=("q", "first"), outcome=("outcome", "first"), t0=("ts", "first"), p0=("px", "first"), usd=("usd", "sum"),
            vwap=("px", lambda s: s.mean()), payout=("payout", "first"), start_ts=("start_ts", "first")).reset_index())
g = g.sort_values("usd", ascending=False).drop_duplicates("event_slug")          # the wallet's main bet per game
rows = []
for r in g.itertuples():
    for k in range(4):
        try:
            h = S.get("https://clob.polymarket.com/prices-history", params=dict(market=r.token_id, startTs=r.t0 - 3600, endTs=r.t0 + 3 * 3600, fidelity=1), timeout=30).json().get("history") or []
            break
        except Exception: time.sleep(2 ** k)
    t = np.array([x["t"] for x in h]); p = np.array([float(x["p"]) for x in h])
    row = dict(game=r.event_slug, bet=f"{r.q} -> {r.outcome}", mins_before_kick=round((r.start_ts - r.t0) / 60), usd=round(r.usd), their_px=round(r.p0, 3),
               payout=r.payout)
    for lag in (-10, 1, 5, 15, 30):
        tt = r.t0 + 60 * lag
        i = np.searchsorted(t, tt, side="right") - 1
        row[f"p{lag:+d}"] = round(float(p[i]), 3) if i >= 0 and tt < r.start_ts else np.nan
    rows.append(row); time.sleep(0.2)
R = pd.DataFrame(rows)
f = lambda e: 0.05 * e * (1 - e)
for lag in (1, 5, 15, 30):
    e = np.minimum(R[f"p{lag:+d}"] + 0.01, 0.99)
    R[f"ret{lag}"] = (R.payout - e - f(e)) / (e + f(e))
R.to_parquet(os.path.join(HERE, "data", f"copy_{sys.argv[2]}.parquet"))
pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 60)
print(R.drop(columns=[c for c in R.columns if c.startswith("ret")]).sort_values("game").to_string(index=False))
print("\nCopy return per $ by delay (mean over games, games with a price):")
for lag in (1, 5, 15, 30):
    x = R[f"ret{lag}"].dropna(); print(f"  +{lag} min: {len(x)} games, {100*x.mean():+.0f}% per $, won {int((R.loc[x.index,'payout']>0.5).sum())}")
print("their own entry:", f"{100*((R.payout - R.their_px)/R.their_px).mean():+.0f}% per $")
