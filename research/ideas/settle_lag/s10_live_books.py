"""s10: live snapshot of order books in soccer games that have ENDED but are not yet settled (run on 2026-11-28).

Gamma /events (tag soccer, closed=false, kickoff in the last 14 h) -> games with ended=true -> CLOB /book for the token
that will pay $1 (decided by price: best bid >= 0.9). Records the bid queue at each price near $1 and the asks below $1.
Output out/live_books.csv (one row per winning-side token) and printed summary. <= 4 req/s, no identifying headers.
"""
import os, sys, json, time, datetime as dt
import requests, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(HERE, "out")
S = requests.Session()
TAG = sys.argv[1] if len(sys.argv) > 1 else "soccer"  # other sports: e.g. ncaaf, nba, nhl, tennis


def get(url, params=None):
    for i in range(6):
        time.sleep(0.25)
        r = S.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 ** i); continue
        return None
    return None


def main():
    now = dt.datetime.now(dt.timezone.utc)
    evs, off = [], 0
    while True:
        j = get("https://gamma-api.polymarket.com/events", dict(
            tag_slug=TAG, closed="false", limit=50, offset=off,
            end_date_min=(now - dt.timedelta(hours=14)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            end_date_max=now.strftime("%Y-%m-%dT%H:%M:%SZ")))
        if not j:
            break
        evs += j; off += 50
        if len(j) < 50:
            break
    ended = [e for e in evs if e.get("ended") or (e.get("period") in ("FT", "VFT", "Final"))]
    print("open soccer events kicked off in last 14h:", len(evs), "ended:", len(ended), flush=True)
    rows = []
    for e in ended:
        fin = e.get("finishedTimestamp")
        for m in e.get("markets") or []:
            if m.get("sportsMarketType") not in (None, "moneyline") or m.get("closed") or not m.get("acceptingOrders", True):
                continue
            toks = json.loads(m.get("clobTokenIds") or "[]")
            for side, tok in zip(("Yes", "No"), toks):
                b = get("https://clob.polymarket.com/book", dict(token_id=tok))
                if not b:
                    continue
                bids = sorted(((float(x["price"]), float(x["size"])) for x in b.get("bids", [])), reverse=True)
                asks = sorted((float(x["price"]), float(x["size"])) for x in b.get("asks", []))
                if not bids or bids[0][0] < 0.9:
                    continue
                q = lambda lo, hi: sum(s for p, s in bids if lo <= round(p, 4) <= hi)
                rows.append(dict(event=e.get("slug"), market=m.get("groupItemTitle"), side=side,
                                 mins_since_finish=(now - pd.Timestamp(fin)).total_seconds() / 60 if fin else None,
                                 tick=b.get("tick_size"), best_bid=bids[0][0], best_ask=asks[0][0] if asks else None,
                                 bid_999=q(0.999, 0.999), bid_9975_998=q(0.9975, 0.998), bid_99_997=q(0.99, 0.997),
                                 bid_below_99=q(0, 0.9899), ask_size_below_1=sum(s for p, s in asks if p < 1),
                                 ask_usd_below_1=sum(s * p for p, s in asks if p < 1),
                                 n_bid_levels=len(bids)))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(O, f"live_books_{TAG}.csv"), index=False)
    pd.set_option("display.width", 250)
    print(d.drop(columns=["event", "market"]).round(4).to_string())
    print(d[["bid_999", "bid_9975_998", "bid_99_997", "bid_below_99", "ask_size_below_1"]].describe().round(0).to_string())


if __name__ == "__main__":
    main()
