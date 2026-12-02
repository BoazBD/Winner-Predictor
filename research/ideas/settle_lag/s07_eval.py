"""s07: evaluate every (trigger, entry, order life, size cap) without a bankroll limit, per period.

Entry modes (prices are side-terms, 4 dp):
  maker L : resting bid at L placed at t0; filled by prints strictly below L (cum shares capped at C / L).
  makerEq L: same but prints AT L also count (we would sit in the queue at L; optimistic upper bound).
  taker A : buy the shares that real takers bought at sp <= A (asks existed there); we conservatively pay A (not the
            print price: a few fat-finger asks at 0.001-0.5 would otherwise dominate) + fee 0.05*A*(1-A) if the market
            charges fees; cap C dollars.
Order lives from t0 to min(t0 + W, close). Payout at the market's closedTime (resolution).
Per order: shares, cost, fee, pnl, $-days locked (position from fill to close + the unfilled bid's collateral while it
rests). Output out/eval_grid.csv with sums per config x period; data/eval_orders/<config>.parquet is not saved (big).
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data"); O = os.path.join(HERE, "out")

MAKER_L = [0.5, 0.8, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
MAKER_EQ = [0.99, 0.995, 0.998, 0.999]
TAKER_A = [0.97, 0.98, 0.99, 0.995, 0.998, 0.999]
WIN = {"15m": 900, "60m": 3600, "close": 10**9}
CAPS = [100, 300, 1000]


def period(kick):
    k = pd.to_datetime(kick, unit="s")
    return np.select([k < "2026-07-01", k < "2026-10-01", k < "2026-11-19"], ["train", "val", "test"], "after")


def eval_orders(j, mode, price, wsec, cap):
    """j: merged orders x prints (ts > t0, ts < closed) sorted by oid, ts. Returns per-order frame."""
    end = np.minimum(j.t0 + wsec, j.closed)
    m = j.ts.values < end.values
    if mode == "maker":
        m &= j.sp.values < price
    elif mode == "makerEq":
        m &= j.sp.values <= price
    else:
        m &= j.buy_side.values & (j.sp.values <= price)
    x = j.loc[m, ["oid", "ts", "sp", "size", "payout", "closed", "fees", "t0"]].copy()
    if not len(x):
        return None
    fill_px = np.full(len(x), price)  # taker: conservatively pay our limit A, not the (sometimes absurd) print price
    x["px"] = fill_px
    maxsh = cap / x.px.values
    cum = x.groupby("oid")["size"].cumsum().values
    prev = cum - x["size"].values
    sh = np.clip(np.minimum(cum, maxsh) - prev, 0, None)
    x["sh"] = sh
    x = x[x.sh > 0]
    x["cost"] = x.sh * x.px
    x["fee"] = np.where((mode == "taker") & x.fees.values, 0.05 * x.px * (1 - x.px) * x.sh, 0.0)
    x["pnl"] = x.sh * x.payout - x.cost - x.fee
    x["dd"] = x.cost * (x.closed - x.ts) / 86400  # $-days of the position
    o = x.groupby("oid").agg(sh=("sh", "sum"), cost=("cost", "sum"), fee=("fee", "sum"), pnl=("pnl", "sum"),
                             dd=("dd", "sum"), first=("ts", "min"), last=("ts", "max"), payout=("payout", "first"))
    return o


def main():
    sides = pd.read_parquet(os.path.join(D, "sides.parquet"))
    orders = pd.read_parquet(os.path.join(D, "orders.parquet"))
    prints = pd.read_parquet(os.path.join(D, "prints.parquet"))
    sides["period"] = period(sides.kick)
    orders = orders.merge(sides[["side_id", "event_id", "payout", "closed", "fees", "kick", "period"]], on="side_id")
    orders = orders[orders.period != "after"].reset_index(drop=True)
    orders["oid"] = np.arange(len(orders))
    rows = []
    trigs = sorted(orders.trig.unique())
    if len(sys.argv) > 1:
        trigs = [t for t in trigs if any(a in t for a in sys.argv[1:])]
    for ti, trig in enumerate(trigs):
        oo = orders[orders.trig == trig]
        j = oo[["oid", "side_id", "t0", "payout", "closed", "fees"]].merge(prints, on="side_id")
        j = j[(j.ts > j.t0) & (j.ts < j.closed)].sort_values(["oid", "ts"]).reset_index(drop=True)
        n_per = oo.groupby("period").size()
        for mode, prices in (("maker", MAKER_L), ("makerEq", MAKER_EQ), ("taker", TAKER_A)):
            for price in prices:
                for wn, ws in WIN.items():
                    for cap in CAPS:
                        o = eval_orders(j, mode, price, ws, cap)
                        if o is None:
                            continue
                        o = o.join(oo.set_index("oid")[["period", "t0", "event_id"]])
                        o["rest_dd"] = cap * (np.minimum(o["last"], o.t0 + min(ws, 10**7)) - o.t0) / 86400
                        for per, g in o.groupby("period"):
                            lose = g[g.payout == 0]
                            rows.append(dict(trig=trig, mode=mode, price=price, win=wn, cap=cap, period=per,
                                             n_orders=int(n_per.get(per, 0)), n_fill=len(g),
                                             n_events=g.event_id.nunique(), sh=g.sh.sum(), cost=g.cost.sum(),
                                             fee=g.fee.sum(), pnl=g.pnl.sum(), n_lose=len(lose),
                                             lose_usd=float(-lose.pnl.sum()), worst=float(g.pnl.min()),
                                             dd=g.dd.sum(), rest_dd=g.rest_dd.sum()))
        print(ti, trig, len(rows), flush=True)
    r = pd.DataFrame(rows)
    r["roi"] = r.pnl / r.cost
    r.to_csv(os.path.join(O, "eval_grid.csv" if len(sys.argv) == 1 else f"eval_grid_{'_'.join(sys.argv[1:])}.csv"),
             index=False)


if __name__ == "__main__":
    main()
