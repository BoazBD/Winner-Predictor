"""s03: the owner's rule — heavy buying of the DRAW is a sign of inside information. Signal at a 5-minute decision point
(3 h .. 5 min before kickoff): taker USD that pushed the draw up in the last W minutes >= N (and >= 2x the selling),
optionally with a draw price rise >= M. What to buy after the signal (each $100, taker fee, held to the result):
  draw      = the draw's Yes share
  not_fav   = "No" on the team with the higher price (pays on a draw or an upset)
  not_both  = $50 "No" on each team (pays $1 per share pair on any result, $2 on a draw)
Entry prices: the last trade at the decision time + 1c (the order book is not in history), never below the last price.
"""
import os
import duckdb, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "wallets", "data", "trades_marked.parquet")
c = duckdb.connect(config=dict(threads=4, memory_limit="6GB"))
d = c.sql(f"""select unique_id uid, k, ts, ypx, usd, dir, kick_ts, won from '{SRC}'
              where taker and rel_min >= -240 and rel_min < 0 order by uid, k, ts""").df()
sig = []
for uid, g in d.groupby("uid", sort=False):
    kick = int(g.kick_ts.iloc[0])
    per_k = {k: x for k, x in g.groupby("k")}
    if 1 not in per_k or len(per_k) < 3:
        continue
    dr = per_k[1]; ts = dr.ts.to_numpy(); up = dr.dir.to_numpy() > 0; usd = dr.usd.to_numpy(float); px = np.round(dr.ypx.to_numpy(float), 4)
    cb = np.concatenate([[0], np.cumsum(np.where(up, usd, 0))]); cs = np.concatenate([[0], np.cumsum(np.where(~up, usd, 0))])
    won = {k: float(x.won.iloc[0]) for k, x in per_k.items()}
    for m in range(180, 4, -5):
        t = kick - 60 * m
        i = np.searchsorted(ts, t, side="right")
        if i == 0 or ts[i - 1] < t - 1800:
            continue
        row = dict(uid=uid, m=m, kick=kick, won_draw=won[1])
        for W in (15, 30):
            j = np.searchsorted(ts, t - 60 * W, side="right")
            row[f"b{W}"] = cb[i] - cb[j]; row[f"s{W}"] = cs[i] - cs[j]
            row[f"mv{W}"] = px[i - 1] - (px[j - 1] if j > 0 else np.nan)
        if max(row["b15"], row["b30"]) < 1000:
            continue
        row["pd"] = px[i - 1]
        for k in (0, 2):
            x = per_k[k]; ii = np.searchsorted(x.ts.to_numpy(), t, side="right")
            row[f"p{k}"] = float(x.ypx.iloc[ii - 1]) if ii > 0 else np.nan
            row[f"won{k}"] = won[k]
        sig.append(row)
S = pd.DataFrame(sig)
S["per"] = np.select([S.kick < pd.Timestamp("2026-07-01").timestamp(), S.kick < pd.Timestamp("2026-10-01").timestamp()], [0, 1], 2)
S.to_parquet(os.path.join(HERE, "data", "draw_slots.parquet"))
f = lambda p: 0.05 * p * (1 - p)
def ret_buy(price, won):                       # $1 into a share bought at price (+1c), held to the result
    e = np.minimum(price + 0.01, 0.99); return (won - e - f(e)) / (e + f(e))
S["r_draw"] = ret_buy(S.pd, S.won_draw)
fav = np.where(S.p0 >= S.p2, 0, 2)
pf = np.where(fav == 0, S.p0, S.p2); wf = np.where(fav == 0, S.won0, S.won2)
S["r_notfav"] = ret_buy(1 - pf, 1 - wf)
S["r_notboth"] = 0.5 * ret_buy(1 - S.p0, 1 - S.won0) + 0.5 * ret_buy(1 - S.p2, 1 - S.won2)
MON = {0: 10.0, 1: 3.0, 2: 1.6}
rows = []
for W in (15, 30):
    for N in (1000, 2000, 5000, 10000, 20000, 50000):
        for M in (None, 0.0, 0.03, 0.05):
            q = (S[f"b{W}"] >= N) & (S[f"b{W}"] >= 2 * S[f"s{W}"]) & (S.pd <= 0.90)
            if M is not None:
                q &= S[f"mv{W}"] >= M
            x = S[q].sort_values("m", ascending=False).drop_duplicates("uid")
            r = dict(W=W, N=N, M=M)
            for p in (0, 1, 2):
                z = x[x.per == p]
                r[f"n{p}"] = len(z)
                for col in ("r_draw", "r_notfav", "r_notboth"):
                    r[f"{col[2:]}{p}"] = round(100 * z[col].mean(), 1) if len(z) else None
            rows.append(r)
R = pd.DataFrame(rows)
pd.set_option("display.width", 250)
print(R.to_string())
R.to_csv(os.path.join(HERE, "data", "draw_grid.csv"), index=False)
