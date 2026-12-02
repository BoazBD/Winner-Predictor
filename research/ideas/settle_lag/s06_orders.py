"""s06: candidate order times (trigger rules) per side, plus the prints after them (no bankroll yet; that is s07).

A 'side' = one token of one market (Yes or No of home / draw / away). sp = fill price in that side's terms, 4 dp.
Triggers (real-time information only):
  price(M, X, P): earliest t >= kick + M min such that the window (t - X, t] holds >= 1 print of the market and every
                  print in it is >= P in side terms. Uses only prints seen up to t.
  window rule: >= 3 prints and >= 50 shares in the window; t0 must be >= 1 min before the market's closedTime.
  feedP(d):       feed(d) plus: the side's prints in the last 10 min (>= 3, >= 50 sh) are all >= 0.98.
  feedS(d):       feed(d) plus Polymarket's score (Gamma event score, home-away) says this side wins.
  feed(d):        t = Gamma finishedTimestamp + d min (Polymarket's own sports feed marks the game over) and the side's
                  last print before t was >= 0.90.
Outputs:
  data/sides.parquet   side_id, event_id, k, is_yes, payout, closed (trading stop / resolution), fees, kick, finished
  data/orders.parquet  side_id, trig, t0
  data/prints.parquet  side_id, ts, sp, size, buy_side (taker bought this side) for prints after the side's earliest
                       trigger with sp <= 0.999 (a price that could fill one of our buys)
"""
import os
import numpy as np, pandas as pd, duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")

PRICE_TRIG = [(M, X, P) for M in (90, 105, 115, 125) for X in (2, 5, 10, 20) for P in (0.95, 0.98, 0.99)]
FEED_D = (1, 3, 5)
MIN_N, MIN_SH = 3, 50  # window must hold >= 3 prints and >= 50 shares (one odd print is not a signal)


def load():
    con = duckdb.connect()
    return con.execute(f"""
      SELECT f.event_id, f.k, f.ts, f.ypx, f.size, f.lift, mk.pay_yes, mk.closed_ts AS closed, mk.fees, mk.kick,
             tl.finished, mk."group" AS grp, sc.pred
      FROM '{D}/fills.parquet' f JOIN '{D}/markets_k.parquet' mk USING (event_id, k)
      JOIN '{D}/timeline.parquet' tl USING (event_id)
      LEFT JOIN (SELECT event_id, pred FROM '{D}/score_check.parquet') sc USING (event_id)
      ORDER BY f.event_id, f.k, f.ts""").df()


def price_trigger(ts, bad_cum, size_cum, start, X, end):
    c = np.concatenate([[start], ts, ts + X]); c = np.unique(c[(c >= start) & (c < end)])
    if not len(c):
        return np.nan
    lo = np.searchsorted(ts, c - X, "right"); hi = np.searchsorted(ts, c, "right")
    ok = (hi - lo >= MIN_N) & (size_cum[hi] - size_cum[lo] >= MIN_SH) & (bad_cum[hi] - bad_cum[lo] == 0)
    i = np.argmax(ok)
    return c[i] if ok[i] else np.nan


def main():
    f = load()
    print("fills", len(f), flush=True)
    sides, orders, prints = [], [], []
    sid = 0
    for (ev, k), g in f.groupby(["event_id", "k"], sort=False):
        ts = g.ts.values.astype(np.float64); ypx = g.ypx.values; size = g["size"].values; lift = g.lift.values
        pay_yes = g.pay_yes.values[0]; closed = g.closed.values[0]; fees = bool(g.fees.values[0])
        kick = float(g.kick.values[0]); fin = g.finished.values[0]
        pred, grp = g.pred.values[0], g.grp.values[0] or ""
        # score-implied Yes payout of this market (None when no usable score): Polymarket's own feed, as a 2nd source
        sy = None
        if isinstance(pred, str) and pred != "bad":
            sy = 1.0 if (pred == "draw" and grp.startswith("Draw")) or pred == grp else 0.0
        for is_yes in (True, False):
            sp = ypx if is_yes else np.round(1 - ypx, 4)
            if sp.max() < 0.95:
                continue
            buy_side = lift if is_yes else ~lift
            payout = pay_yes if is_yes else 1 - pay_yes
            trig = []
            for P in (0.95, 0.98, 0.99):
                bad_cum = np.concatenate([[0], np.cumsum(sp < P)])
                size_cum = np.concatenate([[0], np.cumsum(size)])
                for M in (90, 105, 115, 125):
                    for X in (2, 5, 10, 20):
                        t0 = price_trigger(ts, bad_cum, size_cum, kick + M * 60, X * 60, closed - 60)
                        if not np.isnan(t0):
                            trig.append((f"price_M{M}_X{X}_P{P}", t0))
            if not np.isnan(fin):
                for d in FEED_D:
                    t0 = fin + d * 60
                    if t0 >= closed - 60:
                        continue
                    before = sp[ts <= t0]
                    if len(before) and before[-1] >= 0.9:
                        trig.append((f"feed_d{d}", t0))
                    # feed + price confirmation: prints of the last 10 min (>= MIN_N, >= MIN_SH) all >= 0.98
                    w = (ts > t0 - 600) & (ts <= t0)
                    if w.sum() >= MIN_N and size[w].sum() >= MIN_SH and sp[w].min() >= 0.98:
                        trig.append((f"feedP_d{d}", t0))
                    # feed + score agrees with this side + last print >= 0.9
                    if sy is not None and (sy if is_yes else 1 - sy) == 1 and len(before) and before[-1] >= 0.9:
                        trig.append((f"feedS_d{d}", t0))
            if not trig:
                continue
            sides.append((sid, ev, int(k), is_yes, payout, closed, fees, kick, fin))
            for name, t0 in trig:
                orders.append((sid, name, t0))
            t0min = min(t for _, t in trig)
            m = (ts > t0min) & (ts < closed) & (sp <= 0.999)
            if m.any():
                prints.append(pd.DataFrame(dict(side_id=sid, ts=ts[m].astype(np.int64), sp=sp[m],
                                                size=size[m].astype(np.float32), buy_side=buy_side[m])))
            sid += 1
    s = pd.DataFrame(sides, columns=["side_id", "event_id", "k", "is_yes", "payout", "closed", "fees", "kick", "finished"])
    o = pd.DataFrame(orders, columns=["side_id", "trig", "t0"])
    p = pd.concat(prints, ignore_index=True); p["sp"] = p.sp.round(4)
    s.to_parquet(os.path.join(D, "sides.parquet")); o.to_parquet(os.path.join(D, "orders.parquet"))
    p.to_parquet(os.path.join(D, "prints.parquet"))
    print("sides", len(s), "orders", len(o), "prints", len(p), flush=True)
    j = o.merge(s, on="side_id")
    print(j.groupby("trig").agg(n=("side_id", "size"), losers=("payout", lambda x: int((x == 0).sum()))).to_string())


if __name__ == "__main__":
    main()
