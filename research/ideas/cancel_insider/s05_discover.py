"""s05: discover 'early bird' wallets systematically. For every game whose draw jumped to >= 90c before kickoff
(data/draw_paths.parquet: t90 >= 5 min before kickoff and the draw <= 60c 30 min before t90), read all trades
(taker AND maker rows, with wallets) of its 3 result markets for the 3 hours before t90 and record every wallet that
took a 'nobody wins' position (bought the draw's Yes, or bought 'No' on a team) BEFORE t90 - 5 min.
Output: data/early.parquet (event, wallet, $ before the jump, minutes before the jump, avg price)."""
import os, time, json, requests, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
S = requests.Session()


def get(url, params):
    for k in range(6):
        try:
            r = S.get(url, params=params, timeout=60)
            if r.status_code == 200: return r.json()
            if r.status_code < 500 and r.status_code != 429: return None
        except requests.RequestException: pass
        time.sleep(2 ** k)
    return None


def trades(cond, t_lo, max_pages=40):
    rows, cur = [], None
    for _ in range(max_pages):
        j = get("https://data-api.polymarket.com/v2/trades", dict(condition_id=cond, limit=1000, taker_only="false", **({"cursor": cur} if cur else {})))
        d = (j or {}).get("data") or []; rows += d
        cur = (j or {}).get("pagination", {}).get("next_cursor") if j else None
        time.sleep(0.2)
        if not d or not cur or min(int(x["timestamp"]) for x in d) < t_lo: break
    return rows


if __name__ == "__main__":
    P = pd.read_parquet(os.path.join(HERE, "data", "draw_paths.parquet"))
    J = P[P.t90.notna() & (P.mins_before_kick >= 5) & (P.p_30 <= 0.6)].copy()
    print("draw jumps before kickoff:", len(J), flush=True)
    out = []
    for n, r in enumerate(J.itertuples()):
        ev = get(f"https://gamma-api.polymarket.com/events/{r.event_id}", {})
        if not ev: continue
        t90 = int(r.t90)
        for m in ev.get("markets") or []:
            if m.get("sportsMarketType") != "moneyline": continue
            is_draw = (m.get("groupItemTitle") or "").lower().startswith("draw")
            for x in trades(m["conditionId"], t90 - 3 * 3600):
                ts = int(x["timestamp"])
                if not (t90 - 3 * 3600 <= ts <= t90 - 300) or x["side"] != "BUY": continue
                yes = int(x["outcome_index"]) == 0
                if (is_draw and yes) or (not is_draw and not yes):
                    out.append(dict(event_id=r.event_id, slug=r.slug, t90=t90, kick=int(r.kick_ts), wallet=x["proxy_wallet"],
                                    ts=ts, px=float(x["price"]), usd=float(x["size"]) * float(x["price"]), draw=is_draw))
        if n % 20 == 0: print(n, len(out), flush=True)
    E = pd.DataFrame(out)
    E.to_parquet(os.path.join(HERE, "data", "early_rows.parquet"))
    g = E.groupby(["event_id", "slug", "wallet"]).agg(usd=("usd", "sum"), first=("ts", "min"), t90=("t90", "first"),
                                                       px=("px", "mean")).reset_index()
    g["mins_early"] = (g.t90 - g["first"]) / 60
    g.to_parquet(os.path.join(HERE, "data", "early.parquet"))
    rep = g[g.usd >= 100].groupby("wallet").agg(games=("event_id", "nunique"), usd=("usd", "sum"), early=("mins_early", "median")).sort_values("games", ascending=False)
    print(rep.head(25).to_string())
