"""s12: quick check of the same post-game pattern in other sports (sample, Sep 1 - Nov 18 2026).

Sample: 30 random closed moneyline markets per series from research/ideas/sweep_wide/data/markets.parquet.
Trades: data-api v2 by condition_id, newest first, paging stops once trades are older than kickoff + 30 min (we only need
the end of the game and after). Gamma closedTime by condition_ids. <= 4 req/s, backoff on 429/5xx, no identifying headers.
Per market: hindsight 'decided' time (first print after which the winning side never trades < 0.97), then the winning
side's volume by price band after it, the pie (1 - p) * shares, and the gap decided -> closedTime.
Output data/other_trades.parquet, out/other_sports.csv.
"""
import os, json, time
import requests, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data"); O = os.path.join(HERE, "out"); C = os.path.join(HERE, "cache", "other")
os.makedirs(C, exist_ok=True)
S = requests.Session()
SERIES = ["mlb", "nfl-2026", "nba-2026", "nhl-2026", "cfb-2026", "atp", "wta", "counter-strike", "league-of-legends", "ufc"]


def get(url, params):
    for i in range(8):
        time.sleep(0.25)
        try:
            r = S.get(url, params=params, timeout=60)
        except requests.RequestException:
            time.sleep(2 ** i); continue
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(60, 2 ** i)); continue
        return None
    return None


def trades(cond, stop_ts):
    f = os.path.join(C, cond + ".parquet")
    if os.path.exists(f):
        return pd.read_parquet(f)
    rows, cur = [], None
    while True:
        p = dict(condition_id=cond, taker_only="true", limit=1000)
        if cur:
            p["cursor"] = cur
        j = get("https://data-api.polymarket.com/v2/trades", p)
        if not j or not j.get("data"):
            break
        for x in j["data"]:
            rows.append((x["asset"] if "asset" in x else x.get("token_id"), x["side"], float(x["price"]), float(x["size"]),
                         int(x["timestamp"])))
        cur = (j.get("pagination") or {}).get("next_cursor")
        if not cur or rows[-1][4] < stop_ts:
            break
    d = pd.DataFrame(rows, columns=["token", "side", "price", "size", "ts"])
    d.to_parquet(f)
    return d


def main():
    m = pd.read_parquet(os.path.join(HERE, "..", "sweep_wide", "data", "markets.parquet"))
    m = m[m.series.isin(SERIES) & (m.start >= "2026-09-01") & (m.start < "2026-11-19") & m.res0.isin([0, 1])]
    m = m.groupby("series").sample(n=30, random_state=1, replace=False) if m.groupby("series").size().min() >= 30 else pd.concat([g.sample(min(30, len(g)), random_state=1) for _, g in m.groupby("series")])
    # gamma closed times
    closed = {}
    conds = m.cond.tolist()
    for i in range(0, len(conds), 20):
        j = get("https://gamma-api.polymarket.com/markets", [("condition_ids", c) for c in conds[i:i + 20]] +
                [("closed", "true"), ("limit", 50)]) or []
        for x in j:
            closed[x["conditionId"]] = x.get("closedTime")
    out = []
    for r in m.itertuples():
        t = trades(r.cond, r.kick_ts + 1800)
        if not len(t):
            continue
        win_tok = r.tok0 if r.res0 == 1 else r.tok1
        t["wcp"] = np.where(t.token == win_tok, t.price, 1 - t.price).round(4)
        t["buyer_taker"] = np.where(t.token == win_tok, t.side == "BUY", t.side == "SELL")
        t = t.sort_values("ts")
        bad = t[t.wcp < 0.97].ts.max()
        after = t[t.ts > bad] if not np.isnan(bad) else t
        if not len(after):
            continue
        dec = after.ts.min()
        cl = pd.Timestamp(closed.get(r.cond)) if closed.get(r.cond) else None
        cl_ts = cl.timestamp() if cl is not None else np.nan
        a = after[after.ts < cl_ts] if cl is not None else after
        band = pd.cut(a.wcp, [0, .99, .995, .9985, 1.01], right=False, labels=["lt99", "99_995", "995_998", "999"])
        sh = a.groupby(band, observed=False)["size"].sum()
        out.append(dict(series=r.series, cond=r.cond, dec_after_kick_h=(dec - r.kick_ts) / 3600,
                        close_after_dec_h=(cl_ts - dec) / 3600, sh_total=a["size"].sum(),
                        pie=float(((1 - a.wcp) * a["size"]).sum()),
                        pie_seller_taker=float(((1 - a.wcp) * a["size"])[~a.buyer_taker].sum()),
                        **{f"sh_{k}": v for k, v in sh.items()}, volume=r.volume))
    d = pd.DataFrame(out)
    d.to_csv(os.path.join(O, "other_sports.csv"), index=False)
    g = d.groupby("series").agg(n=("cond", "size"), close_after_dec_h_med=("close_after_dec_h", "median"),
                                close_after_dec_h_p90=("close_after_dec_h", lambda s: s.quantile(.9)),
                                pie_med=("pie", "median"), pie_mean=("pie", "mean"),
                                sh999=("sh_999", "sum"), sh_tot=("sh_total", "sum"))
    g["share_at_999"] = g.sh999 / g.sh_tot
    pd.set_option("display.width", 250)
    print(g.round(3).to_string())


if __name__ == "__main__":
    main()
