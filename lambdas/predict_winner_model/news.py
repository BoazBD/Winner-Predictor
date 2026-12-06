"""news_v1 — "News catcher" (research/ideas/news_catcher). PAPER ONLY: no order is ever sent.

Idea (the owner's, Dec 2026): heavy buying of the DRAW shortly before kickoff means someone knows something (an
insider), so we buy the draw too and hold it to the result.

Every 5 minutes (its own Lambda, same image as predict_winner_model, handler news.lambda_handler):
  1. For every Winner-matched game kicking off in 5 min – 3 h (meta/sweep_universe, written every 3 h by
     predict_winner_model), read the real Polymarket taker trades of the last 2 hours of each outcome's market.
  2. Signal, on the DRAW market only, first time per game:
        >= $5,000 of taker buying of the draw in the last 30 minutes, at least twice the selling,
        and the draw's price (last trade, within 30 min) <= 90c
  3. Paper buy: $STAKE of the draw's Yes share at the live order book's asks (VWAP; never below the last trade price),
     taker fee paid.
  4. Hold to the result; settled from Polymarket's resolution (outcomePrices).
Backtest (research/ideas/news_catcher/s03_draw.py, Winner-matched games, Sep 2025 – Nov 2026): about 25 signals a month
and −10% / −26% / −36% per $ in train / validation / test (buying "not the favourite" or "not either team" instead
also lost). The owner chose to track it live anyway (paper). The earlier jump rule (any outcome +10c in 30 min) is
documented in NEWS_V1.md and the research report.

Firestore: news_positions/{uid}_{o} (one per signal), meta/news_status (last run, biggest moves now, for the site).
"""
import os, json, time, logging, traceback
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np, pandas as pd

from sweep import _db, _get, fee, GAMMA_MARKETS, TRADES

log = logging.getLogger("news"); log.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO)

MODEL = "news_v2_draw"
POS_COL = "news_positions"
WINDOW_MIN, STOP_MIN = 180, 5          # decide from kick-3h until kick-5min
OUTCOME = 1                            # the draw
LOOKBACK_MIN, MIN_BUY_USD, BUY_SELL_RATIO, MAX_PRICE = 30, 5000.0, 2.0, 0.90
STAKE = float(os.environ.get("NEWS_STAKE", "100"))
HISTORY_MIN = 120                      # trades read per run (the price 30 min ago needs some history before it)
UNIVERSE_MAX_AGE_H = 6.5
BOOK = "https://clob.polymarket.com/book"
_S = requests.Session()


def taker_rows(conds, since_ts, max_pages=10):
    """TAKER trades of up to ~9 markets since `since_ts` (newest first API, paged). Per market a DataFrame of ts,
    ypx = price of the market's Yes share, up = the taker pushed Yes up (bought Yes or sold No), usd."""
    rows, cur = [], None
    for _ in range(max_pages):
        j = _get(TRADES, dict(condition_id=",".join(conds), limit=1000, **({"cursor": cur} if cur else {})))
        data = (j or {}).get("data") or []
        rows.extend(data)
        cur = ((j or {}).get("pagination") or {}).get("next_cursor")
        if not data or not cur or min(int(x["timestamp"]) for x in data) < since_ts:
            break
    empty = pd.DataFrame(dict(ts=pd.Series(dtype=int), ypx=pd.Series(dtype=float), up=pd.Series(dtype=bool),
                              usd=pd.Series(dtype=float)))
    out = {c: empty for c in conds}
    if not rows:
        return out
    d = pd.DataFrame(rows)
    d = d[d.timestamp.astype(int) >= since_ts]
    yes = d.outcome_index.astype(int) == 0
    px = d.price.astype(float)
    buy = d.side == "BUY"
    t = pd.DataFrame(dict(cond=d.condition_id.values, ts=d.timestamp.astype(int).values,
                          ypx=np.round(np.where(yes, px, 1 - px), 4), up=np.where(yes, buy, ~buy),
                          usd=(d["size"].astype(float) * px).values))
    for c, g in t.groupby("cond"):
        if c in out:
            out[c] = g.drop(columns="cond").sort_values("ts", kind="stable").reset_index(drop=True)
    return out


def signal(m, now_ts):
    """Price now, price LOOKBACK_MIN ago, the move, and the buying/selling $ of the last LOOKBACK_MIN, or None."""
    t0 = now_ts - LOOKBACK_MIN * 60
    now_w = m[(m.ts <= now_ts) & (m.ts > now_ts - 1800)]
    before = m[m.ts <= t0]
    if now_w.empty:
        return None
    p = float(now_w.ypx.iloc[-1])
    p0 = float(before.ypx.iloc[-1]) if not before.empty else None      # only shown on the site; not part of the rule
    w = m[(m.ts > t0) & (m.ts <= now_ts)]
    return dict(p=p, p0=p0, move=round(p - p0, 4) if p0 is not None else None, buy_usd=round(float(w.usd[w.up].sum()), 2),
                sell_usd=round(float(w.usd[~w.up].sum()), 2), n=int(len(w)))


def book_buy(token, usd, floor):
    """Paper market buy of `usd` dollars of `token` at the live asks. (avg price, shares, $ actually filled)."""
    r = _S.get(BOOK, params=dict(token_id=token), timeout=20)
    r.raise_for_status()
    asks = sorted(((float(a["price"]), float(a["size"])) for a in (r.json().get("asks") or [])), key=lambda a: a[0])
    left, cost, sh = usd, 0.0, 0.0
    for px, size in asks:
        take = min(size, left / px)
        cost += take * px; sh += take; left -= take * px
        if left <= 1e-6:
            break
    if sh <= 0:
        return None
    return max(cost / sh, floor), sh, cost


def run(now=None, dry=False):
    now = pd.Timestamp.now("UTC") if now is None else pd.Timestamp(now)
    now_ts = int(now.timestamp())
    db = _db()
    meta = db.collection("meta")
    uni = meta.document("sweep_universe").get().to_dict() or {}
    games = {g["uid"]: g for g in uni.get("games", [])}
    res = dict(run=now.isoformat(), games=0, markets=0, signals=0, settled=0, errors=0)

    # ---------------- settle positions held to the result
    open_docs = [(d.id, d.to_dict()) for d in db.collection(POS_COL).where("status", "==", "open").stream()]
    have = {d.id for d in db.collection(POS_COL).select([]).stream()}
    updates = {}
    for pid, p in open_docs:
        if now_ts < p["kick_ts"] + 2 * 3600:
            continue
        try:
            j = _get(GAMMA_MARKETS, dict(condition_ids=p["cond"], closed="true"))
            if not j:
                continue
            op = [float(x) for x in json.loads(j[0].get("outcomePrices") or "[]")]
            if len(op) != 2 or abs(sum(op) - 1) > 0.01:
                continue
            won = op[0]
            pnl = p["shares"] * won - p["stake"]
            updates[pid] = dict(p, status="closed", won=won, payout=round(p["shares"] * won, 4), pnl=round(pnl, 4),
                                ret=round(pnl / p["stake"], 4) if p["stake"] else None, closed_at=now.isoformat())
            res["settled"] += 1
        except Exception as e:
            log.warning("settle %s failed: %s", pid, e)

    # ---------------- watch games in the window
    age_h = (now - pd.Timestamp(uni["updated"])).total_seconds() / 3600 if uni.get("updated") else 99
    todo = [g for g in games.values() if STOP_MIN * 60 <= g["kick_ts"] - now_ts <= WINDOW_MIN * 60] if age_h <= UNIVERSE_MAX_AGE_H else []
    if age_h > UNIVERSE_MAX_AGE_H:
        res["skipped"] = f"universe is {age_h:.1f} h old"
    res["games"] = len(todo)
    conds = [(g["uid"], oc) for g in todo for oc in g["outcomes"] if oc["o"] == OUTCOME]
    res["markets"] = len(conds)
    tape = {}
    groups = [[oc["cond"] for _, oc in conds[i:i + 9]] for i in range(0, len(conds), 9)]

    def fetch(grp):
        try:
            return taker_rows(grp, now_ts - HISTORY_MIN * 60)
        except Exception as e:
            log.warning("trades %s failed: %s", grp, e); return None
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(fetch, groups):
            if r is None:
                res["errors"] += 1
            else:
                tape.update(r)

    watch, new_pos = [], []
    for uid, oc in conds:
        m = tape.get(oc["cond"])
        if m is None:
            continue
        s = signal(m, now_ts)
        if s is None:
            continue
        g = games[uid]
        mins = round((g["kick_ts"] - now_ts) / 60, 1)
        watch.append(dict(uid=uid, o=oc["o"], title=g.get("poly_title"), home=g.get("home"), away=g.get("away"),
                          kick_ts=g["kick_ts"], mins=mins, **s))
        pid = f"{uid}_{oc['o']}"
        if not (s["buy_usd"] >= MIN_BUY_USD and s["buy_usd"] >= BUY_SELL_RATIO * s["sell_usd"] and s["p"] <= MAX_PRICE) \
                or pid in have:
            continue
        try:
            fill = book_buy(oc["token"], STAKE, s["p"])
        except Exception as e:
            log.warning("book %s failed: %s", pid, e); res["errors"] += 1; continue
        if not fill:
            continue
        e, sh_avail, cost = fill
        rate = oc.get("fee_rate", 0.05)
        per_share = e + fee(e, rate)
        shares = STAKE / per_share
        doc = dict(model_name=MODEL, game_id=uid, outcome=oc["o"], cond=oc["cond"], token=oc["token"], fee_rate=rate,
                   home_team=g.get("home"), away_team=g.get("away"), english_home_team=g.get("en_home"),
                   english_away_team=g.get("en_away"), league=g.get("league"), english_league=g.get("en_league"),
                   poly_title=g.get("poly_title"), poly_slug=g.get("poly_slug"), match_time=g.get("match_time"),
                   kick_ts=g["kick_ts"], wf=oc.get("wf"), signal_ts=now_ts, mins_to_kick=mins,
                   price_before=s["p0"], price_now=s["p"], move=s["move"], buy_usd=s["buy_usd"], sell_usd=s["sell_usd"],
                   trades_30m=s["n"], entry=round(e, 4), fee_per_share=round(fee(e, rate), 5), shares=round(shares, 4),
                   stake=STAKE, book_usd=round(cost, 2), status="open",
                   signal_at=now.strftime("%Y-%m-%d %H:%M"), recorded_at=now.isoformat())
        new_pos.append((pid, doc)); have.add(pid); res["signals"] += 1

    watch.sort(key=lambda w: -w["buy_usd"])
    if dry:
        res["new_positions"] = [d for _, d in new_pos]; res["top_moves"] = watch[:8]
        return res
    batch = db.batch()
    for pid, p in list(updates.items()) + new_pos:
        batch.set(db.collection(POS_COL).document(pid), p)
    batch.commit()
    meta.document("news_status").set(dict(
        last_run=now.isoformat(), universe_updated=uni.get("updated"), games_watched=len(todo), markets=len(conds),
        rule=dict(outcome="draw", lookback_min=LOOKBACK_MIN, min_buy_usd=MIN_BUY_USD, buy_sell_ratio=BUY_SELL_RATIO,
                  max_price=MAX_PRICE, stake=STAKE, window_min=WINDOW_MIN, stop_min=STOP_MIN),
        result=res, top=watch[:15]))
    return res


def lambda_handler(event, context):
    dry = bool((event or {}).get("dry_run")) or os.environ.get("DRY_RUN") == "1"
    try:
        out = run(dry=dry)
    except Exception as e:
        log.error("news failed: %s\n%s", e, traceback.format_exc())
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}
    log.info("result %s", {k: v for k, v in out.items() if k not in ("new_positions", "top_moves")})
    return {"statusCode": 200, "body": json.dumps(out, default=str)}
