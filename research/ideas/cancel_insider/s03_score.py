"""s03: score wallets' pre-kickoff soccer bets against the final results.
For each trade: the market (gamma: gameStartTime, outcomePrices, question), whether it happened before kickoff, the
payout of the token bought/sold, and its P&L = shares x (payout - price) for buys (reverse for sells).
'nobody_wins' = a bet that pays on a draw or a cancellation: BUY Yes on 'end in a draw', BUY No on 'X win',
BUY Under on 'O/U 0.5 / 1.5'."""
import os, sys, json, time, requests, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
S = requests.Session()


def gamma(conds):
    out = {}
    for i in range(0, len(conds), 40):
        for k in range(5):
            try:
                ms = []
                for cl in ("true", "false"):
                    r = S.get("https://gamma-api.polymarket.com/markets", params=[("condition_ids", c) for c in conds[i:i + 40]] + [("limit", 100), ("closed", cl)], timeout=60)
                    r.raise_for_status(); ms += r.json()
                break
            except requests.RequestException: pass
            time.sleep(2 ** k)
        for m in ms:
            try: op = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
            except ValueError: op = []
            out[m["conditionId"]] = dict(start=m.get("gameStartTime"), closed=m.get("closed"), op=op, q=m.get("question"),
                                         smt=m.get("sportsMarketType"))
        time.sleep(0.2)
    return out


if __name__ == "__main__":
    d = pd.read_parquet(os.path.join(HERE, "data", sys.argv[1]))
    d = d[d.wallet.isin(sys.argv[2].split(","))] if len(sys.argv) > 2 else d
    g = gamma(sorted(d.condition_id.unique()))
    m = pd.DataFrame.from_dict(g, orient="index")
    d = d.join(m, on="condition_id")
    d["start_ts"] = (pd.to_datetime(d.start, utc=True, errors="coerce") - pd.Timestamp("1970-01-01", tz="UTC")) // pd.Timedelta(seconds=1)
    d["ts"] = d.timestamp.astype(int); d["px"] = d.price.astype(float); d["sh"] = d["size"].astype(float)
    d["pre"] = d.ts < d.start_ts
    oi = d.outcome_index.astype(int)
    d["payout"] = [op[i] if isinstance(op, list) and len(op) == 2 else np.nan for op, i in zip(d.op, oi)]
    d.loc[~d.closed.fillna(False).astype(bool), "payout"] = np.nan
    buy = d.side == "BUY"
    d["pnl"] = np.where(buy, d.sh * (d.payout - d.px), d.sh * (d.px - d.payout))
    d["usd"] = d.sh * d.px
    q = d.q.fillna("")
    d["nobody_wins"] = buy & ((q.str.contains("end in a draw") & (d.outcome == "Yes")) | (q.str.contains(" win on ") & (d.outcome == "No"))
                              | (q.str.contains("O/U 0.5|O/U 1.5", regex=True) & (d.outcome == "Under")))
    d.drop(columns=["op"]).to_parquet(os.path.join(HERE, "data", "scored_" + sys.argv[1]))
    s = d[d.pre & d.payout.notna() & (d.smt.isin(["moneyline", "totals"]) | q.str.contains("draw|win on|O/U", regex=True))]
    s = s[s.slug.fillna("").str.contains("-20")]
    for w, x in s.groupby("wallet"):
        nw = x[x.nobody_wins]
        ev = nw.groupby("event_slug").agg(usd=("usd", "sum"), pnl=("pnl", "sum"))
        print(f"{w[:10]}: pre-kickoff soccer bets {len(x)} (${x.usd.sum():,.0f}, P&L ${x.pnl.sum():,.0f}, {100*x.pnl.sum()/max(x.usd.sum(),1):+.0f}%)"
              f" | 'nobody wins' bets in {len(ev)} games: ${ev.usd.sum():,.0f}, P&L ${ev.pnl.sum():,.0f} ({100*ev.pnl.sum()/max(ev.usd.sum(),1):+.0f}%),"
              f" won in {(ev.pnl > 0).sum()} of {len(ev)} games")
