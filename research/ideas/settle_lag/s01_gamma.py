"""s01: fetch Gamma resolution metadata for every matched soccer event (kickoff >= 2025-09-01).

GET https://gamma-api.polymarket.com/events?id=..&id=.. (20 per call, <= 4 req/s, backoff on 429/5xx, no identifying headers).
Output data/gamma_markets.parquet: one row per market (event_id, cond, question, group, tokens yes/no, payout yes/no,
umaEndDate, closedTime, umaResolutionStatuses, automaticallyResolved, gameStartTime) plus event-level
finishedTimestamp, score, period, ended, event closedTime.
"""
import os, json, time
import requests, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data"); C = os.path.join(HERE, "cache", "gamma"); os.makedirs(C, exist_ok=True)
URL = "https://gamma-api.polymarket.com/events"
S = requests.Session()


def get(ids):
    for i in range(10):
        time.sleep(0.25)
        try:
            r = S.get(URL, params=[("id", x) for x in ids] + [("limit", 100)], timeout=60)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(min(60, 2 ** i)); continue
            raise RuntimeError(f"{r.status_code} {r.text[:200]}")
        except requests.RequestException:
            time.sleep(min(60, 2 ** i))
    raise RuntimeError("gamma failed")


def main():
    g = pd.read_parquet(os.path.join(HERE, "..", "..", "lead_lag", "data", "games_meta.parquet"))
    g = g[(g.ok == True) & (pd.to_datetime(g.kick_utc) >= "2025-09-01")]
    evs = sorted(set(g.event_id.astype(str)))
    B = 20
    for bi in range(0, len(evs), B):
        f = os.path.join(C, f"{bi // B:05d}.json")
        if os.path.exists(f):
            continue
        j = get(evs[bi:bi + B])
        json.dump(j, open(f, "w"))
        if bi // B % 50 == 0:
            print(bi, len(evs), flush=True)
    rows = []
    for fn in sorted(os.listdir(C)):
        for e in json.load(open(os.path.join(C, fn))):
            for m in e.get("markets") or []:
                toks = json.loads(m.get("clobTokenIds") or "[]"); px = json.loads(m.get("outcomePrices") or "[]")
                outs = json.loads(m.get("outcomes") or "[]")
                if len(toks) != 2:
                    continue
                rows.append(dict(
                    event_id=str(e["id"]), slug=e.get("slug"), series=e.get("seriesSlug"),
                    ev_start=e.get("startTime"), finished=e.get("finishedTimestamp"), score=e.get("score"),
                    period=e.get("period"), ended=e.get("ended"), ev_closed=e.get("closedTime"),
                    cond=m.get("conditionId"), question=m.get("question"), group=m.get("groupItemTitle"),
                    smt=m.get("sportsMarketType"), out0=outs[0] if outs else None,
                    tok_yes=toks[0], tok_no=toks[1],
                    pay_yes=float(px[0]) if px else None, pay_no=float(px[1]) if len(px) > 1 else None,
                    uma_end=m.get("umaEndDate"), closed=m.get("closedTime"),
                    uma_statuses=m.get("umaResolutionStatuses"), uma_status=m.get("umaResolutionStatus"),
                    auto=m.get("automaticallyResolved"), game_start=m.get("gameStartTime"),
                    fees=m.get("feesEnabled"), fee_type=m.get("feeType"), neg_risk=m.get("negRisk"),
                    liveness=m.get("customLiveness"), mech=m.get("resolutionMechanism"),
                    vol=float(m.get("volumeNum") or 0)))
    df = pd.DataFrame(rows)
    for c in ["ev_start", "finished", "ev_closed", "uma_end", "closed", "game_start"]:
        df[c] = pd.to_datetime(df[c], utc=True, errors="coerce", format="mixed")
    df.to_parquet(os.path.join(D, "gamma_markets.parquet"))
    print("markets", len(df), "events", df.event_id.nunique(), flush=True)


if __name__ == "__main__":
    main()
