"""s01: every 5-minute decision slot in the last 6 h before kickoff, per (game, outcome k), with the taker flow and price
move that preceded it, the price we would pay right after it and how the outcome resolved.

Source: research/wallets/data/trades_marked.parquet (all pre-kickoff fills with taker/maker rows, ~15.3k games,
Sep 2025 - Nov 2026). Taker rows only; dir = +1 when the taker got longer outcome k (bought Yes k or sold No k).
Decision slot t (minutes before kickoff, multiple of 5, 5..360): features use trades with time <= t only:
  p   = last taker price of k at or before t (within 30 min), p_W = last price at or before t - W
  buyW = taker USD that got longer k in (t-W, t], sellW = taker USD that got shorter k, for W = 5, 15, 30
Entry: VWAP of taker BUYS of k in (t, t + 3 min] (what buyers actually paid right after our decision; none -> NaN),
plus 'p1' = p + 1c (a marketable order at the touch). Result: won (1/0) of outcome k; mc = closing mid (pre-kickoff).
Output: data/slots.parquet (only slots where buy15 >= $500, to keep it small) and data/games.parquet.
"""
import os, time
import duckdb, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "..", "..", "wallets", "data", "trades_marked.parquet")


def main():
    t0 = time.time()
    c = duckdb.connect(config=dict(threads=4, memory_limit="6GB"))
    d = c.sql(f"""select unique_id uid, k, ts, ypx, usd, dir, kick_ts, won, mc, poly_volume, tier
                  from '{SRC}' where taker and rel_min >= -390 and rel_min < 0 order by uid, k, ts""").df()
    print("rows", len(d), round(time.time() - t0), "s", flush=True)
    games = d.groupby("uid").agg(kick_ts=("kick_ts", "first"), vol=("poly_volume", "first"), tier=("tier", "first")).reset_index()
    games.to_parquet(os.path.join(HERE, "data", "games.parquet"))
    out = []
    for (uid, k), g in d.groupby(["uid", "k"], sort=False):
        kick = int(g.kick_ts.iloc[0]); won = g.won.iloc[0]; mc = g.mc.iloc[0]
        ts = g.ts.to_numpy(); px = np.round(g.ypx.to_numpy(float), 4); usd = g.usd.to_numpy(float); dr = g.dir.to_numpy()
        buy = np.where(dr > 0, usd, 0.0); sell = np.where(dr < 0, usd, 0.0)
        cb, cs = np.concatenate([[0], np.cumsum(buy)]), np.concatenate([[0], np.cumsum(sell)])
        for m in range(5, 361, 5):
            t = kick - 60 * m
            i = np.searchsorted(ts, t, side="right")          # trades [0, i) are at or before t
            j15 = np.searchsorted(ts, t - 900, side="right")
            b15 = cb[i] - cb[j15]
            if b15 < 500:
                continue
            row = dict(uid=uid, k=int(k), m=m, t=t, won=won, mc=mc, b15=b15, s15=cs[i] - cs[j15])
            for W in (5, 30):
                jw = np.searchsorted(ts, t - 60 * W, side="right")
                row[f"b{W}"] = cb[i] - cb[jw]; row[f"s{W}"] = cs[i] - cs[jw]
            if i == 0 or ts[i - 1] < t - 1800:
                continue
            row["p"] = px[i - 1]
            for W in (15, 30, 60):
                jw = np.searchsorted(ts, t - 60 * W, side="right")
                row[f"p{W}"] = px[jw - 1] if jw > 0 else np.nan
            e = (ts > t) & (ts <= t + 180) & (dr > 0)
            row["entry"] = float((px[e] * usd[e]).sum() / usd[e].sum()) if e.any() else np.nan
            row["n_after"] = int(e.sum())
            out.append(row)
    s = pd.DataFrame(out)
    s.to_parquet(os.path.join(HERE, "data", "slots.parquet"))
    print("slots", len(s), "games", s.uid.nunique(), round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
