"""s09: $1,000 bankroll simulation for a shortlist of rules (chronological, with collateral lock-up).

Mechanics per order (side x trigger), as in s07, plus money:
  * at t0 the bot posts a bid of min(cap, free cash) dollars; Polymarket locks that collateral while the bid rests;
  * fills come from real prints (strictly below L; 'Eq' rules also count prints AT L, times queue share q);
  * the unfilled part is released when the order expires (t0 + W, or market close); the filled part comes back as
    $1 per share (or $0) when the market resolves (closedTime);
  * one order per side; up to 3 sides per game (Yes of the winner, No of the two losers).
Reports per period: fills, turnover, profit, profit per month, % per month, worst single loss, worst month, average
locked capital. Output out/bankroll.csv and out/bankroll_monthly.csv.
"""
import os, heapq
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data"); O = os.path.join(HERE, "out")
MONTHS = {"train": 9.6, "val": 3.0, "test": 1.6}  # kickoffs 2025-09-01..06-30 (data starts ~Sep 4), Jul-Sep, Oct 1-Nov 18

RULES = [  # name, trigger, mode, price, queue share at L ('eq' only), order life (s)
    ("feedS1_eq999_q100", "feedS_d1", "eq", 0.999, 1.0, 10**9),   # upper bound: every 0.999 print is ours
    ("feedS1_eq999_q25", "feedS_d1", "eq", 0.999, 0.25, 10**9),
    ("feedS1_eq999_q10", "feedS_d1", "eq", 0.999, 0.10, 10**9),
    ("feedS1_s999", "feedS_d1", "strict", 0.999, 1.0, 10**9),
    ("feedS1_s998", "feedS_d1", "strict", 0.998, 1.0, 10**9),
    ("feedS1_s995", "feedS_d1", "strict", 0.995, 1.0, 10**9),
    ("feedS1_eq99_q25", "feedS_d1", "eq", 0.99, 0.25, 10**9),
    ("feedS1_s99", "feedS_d1", "strict", 0.99, 1.0, 10**9),
    ("feedS1_s98", "feedS_d1", "strict", 0.98, 1.0, 10**9),
    ("feedS1_s95", "feedS_d1", "strict", 0.95, 1.0, 10**9),
    ("feedS1_s90", "feedS_d1", "strict", 0.90, 1.0, 10**9),
    ("feed1_eq999_q25", "feed_d1", "eq", 0.999, 0.25, 10**9),       # feed without the score check
    ("M125X20P99_eq999_q25", "price_M125_X20_P0.99", "eq", 0.999, 0.25, 10**9),  # price-only (no feed)
    ("M125X20P99_s995", "price_M125_X20_P0.99", "strict", 0.995, 1.0, 10**9),
    ("M90X20P99_s50", "price_M90_X20_P0.99", "strict", 0.5, 1.0, 10**9),  # deep bid, price-only
]
CAPS = [100, 250, 1000]
BANK = 1000.0


def period(kick):
    k = pd.to_datetime(kick, unit="s")
    return np.select([k < "2026-07-01", k < "2026-10-01", k < "2026-11-19"], ["train", "val", "test"], "after")


def fill_curves(orders, prints, mode, L, q, wsec):
    j = orders[["oid", "side_id", "t0", "closed"]].merge(prints, on="side_id")
    end = np.minimum(j.t0 + wsec, j.closed)
    m = (j.ts > j.t0) & (j.ts < end) & ((j.sp < L) if mode == "strict" else (j.sp <= L))
    j = j[m].sort_values(["oid", "ts"])
    j["sh"] = j["size"] * np.where(j.sp == L, q, 1.0)
    j["cum"] = j.groupby("oid").sh.cumsum()
    return {oid: (g.ts.values, g.cum.values) for oid, g in j.groupby("oid")}


def simulate(orders, curves, L, cap, wsec):
    """orders sorted by t0. Cash comes back via a heap of (time, amount): unfilled bid collateral at expiry, and
    shares * payout at the market's resolution."""
    free = BANK; heap = []; res = []
    for r in orders.itertuples():
        while heap and heap[0][0] <= r.t0:
            free += heapq.heappop(heap)[1]
        stake = min(cap, free)
        if stake < 5 or r.oid not in curves:
            continue
        ts, cum = curves[r.oid]
        want = stake / L
        sh = min(cum[-1], want)
        end = min(r.t0 + wsec, r.closed)
        cost = sh * L
        free -= stake
        if stake - cost > 1e-9:
            heapq.heappush(heap, (end, stake - cost))
        heapq.heappush(heap, (r.closed, sh * r.payout))
        res.append((r.oid, r.event_id, r.period, r.kick, ts[0], sh, cost, sh * r.payout - cost, r.payout,
                    r.closed - ts[0]))
    return pd.DataFrame(res, columns=["oid", "event_id", "period", "kick", "first_fill", "sh", "cost", "pnl", "payout",
                                      "hold_s"])


def main():
    sides = pd.read_parquet(os.path.join(D, "sides.parquet"))
    orders = pd.read_parquet(os.path.join(D, "orders.parquet"))
    prints = pd.read_parquet(os.path.join(D, "prints.parquet"))
    sides["period"] = period(sides.kick)
    orders = orders.merge(sides[["side_id", "event_id", "payout", "closed", "kick", "period"]], on="side_id")
    orders = orders[orders.period != "after"].reset_index(drop=True)
    orders["oid"] = np.arange(len(orders))
    rows, monthly = [], []
    for name, trig, mode, L, q, wsec in RULES:
        oo = orders[orders.trig == trig].sort_values("t0").reset_index(drop=True)
        curves = fill_curves(oo, prints, mode, L, q, wsec)
        for cap in CAPS:
            # a fresh $1,000 at the start of each period (so one period's blow-up does not starve the next)
            res = pd.concat([simulate(oo[oo.period == p], curves, L, cap, wsec) for p in ("train", "val", "test")])
            res["month"] = pd.to_datetime(res.first_fill, unit="s").dt.to_period("M")
            mo = res.groupby("month").pnl.sum()
            for per, g in res.groupby("period"):
                mon = g.groupby("month").pnl.sum()
                rows.append(dict(rule=name, cap=cap, period=per, fills=len(g), events=g.event_id.nunique(),
                                 turnover=g.cost.sum(), pnl=g.pnl.sum(), pnl_pm=g.pnl.sum() / MONTHS[per],
                                 pct_pm=100 * g.pnl.sum() / MONTHS[per] / BANK, n_lose=int((g.payout == 0).sum()),
                                 worst_loss=g.pnl.min(), worst_month=mon.min(), best_month=mon.max(),
                                 hold_h_med=g.hold_s.median() / 3600, hold_h_p90=g.hold_s.quantile(.9) / 3600,
                                 roi=g.pnl.sum() / max(g.cost.sum(), 1e-9)))
            for m, v in mo.items():
                monthly.append(dict(rule=name, cap=cap, month=str(m), pnl=v))
        print(name, flush=True)
    r = pd.DataFrame(rows)
    r.to_csv(os.path.join(O, "bankroll.csv"), index=False)
    pd.DataFrame(monthly).to_csv(os.path.join(O, "bankroll_monthly.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
    print(r.round(3).to_string())


if __name__ == "__main__":
    main()
