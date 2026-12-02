"""s04: per-game timeline (kickoff, decided, finished, last trade, closed / umaEnd) and per-market payout table.

Definitions (all UTC seconds):
  kick      tokmap start (seconds; checked against Gamma startTime)
  finished  Gamma event finishedTimestamp (Polymarket's sports feed marks the game over; only newer events have it)
  t_dec     hindsight 'decided' time: first fill after which EVERY later fill of all three markets is within 3c of the
            final payout (winning side >= 0.97)
  last_fill last fill in any of the three markets
  closed    max market closedTime (= umaEndDate in practice): trading stops and the market is resolved
Outputs data/markets_k.parquet (event_id, k, pay_yes, closed, uma_end, statuses, fees) and data/timeline.parquet.
"""
import os, json
import duckdb, pandas as pd, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")


def main():
    gm = pd.read_parquet(os.path.join(D, "gamma_markets.parquet"))
    tm = json.load(open(os.path.join(HERE, "..", "..", "scalp", "data", "tokmap.json")))
    tk = {t: v for t, v in tm.items() if v[2]}  # Yes tokens -> (event, k, True, start)
    gm["k"] = gm.tok_yes.map(lambda t: tk[t][1] if t in tk else np.nan)
    gm["kick"] = gm.tok_yes.map(lambda t: tk[t][3] if t in tk else np.nan)
    gm = gm[gm.k.notna()].copy(); gm["k"] = gm.k.astype(int)
    for c in ["closed", "uma_end", "finished", "ev_start", "ev_closed"]:
        gm[c + "_ts"] = (gm[c] - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta("1s")  # unit-safe -> seconds
    gm["n_status"] = gm.uma_statuses.fillna("[]").map(lambda s: len(json.loads(s)))
    gm["disputed"] = gm.uma_statuses.fillna("").str.contains("disputed")
    mk = gm[["event_id", "k", "kick", "pay_yes", "closed_ts", "uma_end_ts", "uma_statuses", "n_status", "disputed",
             "fees", "fee_type", "group", "series", "score", "period", "finished_ts", "ev_start_ts", "vol"]]
    mk.to_parquet(os.path.join(D, "markets_k.parquet"))
    print("markets", len(mk), "events", mk.event_id.nunique(), "kick vs gamma start diff (min) quantiles",
          ((mk.kick - mk.ev_start_ts) / 60).quantile([.01, .5, .99]).round(1).tolist())
    print("pay_yes values", mk.pay_yes.value_counts(dropna=False).to_dict())
    print("statuses", gm.uma_statuses.value_counts().head(12).to_dict())

    con = duckdb.connect(); con.register("mk", mk)
    f = con.execute(f"""
      SELECT f.event_id, f.k, f.ts, f.ypx, mk.pay_yes FROM '{D}/fills.parquet' f JOIN mk USING (event_id, k)
      WHERE mk.pay_yes IN (0, 1)""").df()
    f["wcp"] = np.where(f.pay_yes == 1, f.ypx, 1 - f.ypx)  # price of the side that paid $1
    f = f.sort_values("ts")
    # last 'bad' fill (winning side < 0.97) per event -> decided = first fill after it
    bad = f[f.wcp < 0.97].groupby("event_id").ts.max().rename("last_bad")
    ev = f.groupby("event_id").agg(last_fill=("ts", "max"), first_fill=("ts", "min"))
    ev = ev.join(bad)
    f2 = f.merge(bad, on="event_id", how="left")
    dec = f2[(f2.last_bad.isna()) | (f2.ts > f2.last_bad)].groupby("event_id").ts.min().rename("t_dec")
    ev = ev.join(dec)
    e = mk.groupby("event_id").agg(kick=("kick", "first"), finished=("finished_ts", "first"),
                                   closed=("closed_ts", "max"), closed_min=("closed_ts", "min"),
                                   uma_end=("uma_end_ts", "max"), disputed=("disputed", "any"),
                                   n_status=("n_status", "max"), pays=("pay_yes", lambda s: tuple(sorted(s.fillna(-1)))),
                                   series=("series", "first"), score=("score", "first"), period=("period", "first"),
                                   fees=("fees", "any"), vol=("vol", "sum"))
    e = e.join(ev, how="left")
    e.to_parquet(os.path.join(D, "timeline.parquet"))
    print(e.describe().T.to_string())


if __name__ == "__main__":
    main()
