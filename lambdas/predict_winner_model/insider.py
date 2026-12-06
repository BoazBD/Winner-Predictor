"""insider_v1 — "Insider follower" (research/ideas/cancel_insider). PAPER ONLY: no order is ever sent.

Some Polymarket wallets bet "nobody wins" (the draw, or "team X won't win") minutes to hours before a small game is
postponed or cancelled — on Polymarket a cancelled soccer game resolves as a DRAW — and they are right far more often
than chance. Wallet 0x99f0d31f… won 48 of 59 such pre-kickoff bets (May – Dec 2026); copying its $200+ bets 5 minutes
late won 11 of 13 (≈ +130% per $). The market takes 10–30 minutes to reprice, so copying within minutes still pays.

Every 2 minutes (its own Lambda, same image as predict_winner_model, handler insider.lambda_handler):
  1. Read the newest trades of every watched wallet (WATCHLIST + Firestore meta/insider_watchlist.wallets).
  2. A trade qualifies when it BUYS a "nobody wins" share of a soccer match-result market before kickoff:
       "Will A vs. B end in a draw?" -> Yes,   or   "Will A win on <date>?" -> No.
  3. Signal: the wallet's qualifying buys on that market reach >= MIN_USD within 30 minutes, kickoff is still >= 2 min
     away and the share costs <= MAX_PRICE. First signal per market only (any wallet).
  4. Paper buy: $STAKE at the live order book's asks (VWAP), taker fee 0.05 p (1 - p) per share. Held to the result,
     settled from Polymarket's resolution (outcomePrices).
Firestore: insider_positions/{conditionId}, meta/insider_state (last trade seen per wallet), meta/insider_status (site).
"""
import os, json, time, logging, traceback
import requests
import numpy as np, pandas as pd

from sweep import _db, _get, fee, GAMMA_MARKETS, TRADES

log = logging.getLogger("insider"); log.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO)

MODEL = "insider_v1"
POS_COL = "insider_positions"
WATCHLIST = {  # wallet -> why it is watched (research/ideas/cancel_insider)
    "0x99f0d31fdced5b3a0e5ee2867730a6644a6c9495": "48 of 59 pre-kickoff 'nobody wins' bets won (May–Dec 2026); early in Ballymena, Dunav, Dordrecht, Emmen",
}
MIN_USD = float(os.environ.get("INSIDER_MIN_USD", "200"))
STAKE = float(os.environ.get("INSIDER_STAKE", "100"))
MAX_PRICE, MIN_MINS_TO_KICK, AGG_WINDOW_MIN = 0.90, 2, 30
BOOK = "https://clob.polymarket.com/book"
_S = requests.Session()


def nobody_wins(question, outcome):
    q = question or ""
    return ("end in a draw" in q and outcome == "Yes") or (" win on " in q and outcome == "No")


def market_info(conds):
    """gameStartTime, question, tokens, event of markets (open or closed)."""
    out = {}
    conds = list(conds)
    for i in range(0, len(conds), 40):
        for closed in ("false", "true"):
            j = _get(GAMMA_MARKETS, [("condition_ids", c) for c in conds[i:i + 40]] + [("closed", closed), ("limit", 100)]) or []
            for m in j:
                ev = (m.get("events") or [{}])[0]
                try:
                    op = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                except ValueError:
                    op = []
                st = pd.to_datetime(m.get("gameStartTime"), utc=True, errors="coerce")
                out[m["conditionId"]] = dict(question=m.get("question"), kick_ts=int(st.timestamp()) if st is not pd.NaT and pd.notna(st) else None,
                                             tokens=json.loads(m.get("clobTokenIds") or "[]"), outcomes=json.loads(m.get("outcomes") or "[]"),
                                             closed=bool(m.get("closed")), op=op, sport=m.get("sportsMarketType"),
                                             title=ev.get("title"), slug=ev.get("slug"), fees=bool(m.get("feesEnabled")))
    return out


def book_buy(token, usd):
    r = _S.get(BOOK, params=dict(token_id=token), timeout=20)
    r.raise_for_status()
    asks = sorted(((float(a["price"]), float(a["size"])) for a in (r.json().get("asks") or [])), key=lambda a: a[0])
    left, cost, sh = usd, 0.0, 0.0
    for px, size in asks:
        take = min(size, left / px)
        cost += take * px; sh += take; left -= take * px
        if left <= 1e-6:
            break
    return (cost / sh, sh, cost) if sh > 0 else None


def run(now=None, dry=False):
    now = pd.Timestamp.now("UTC") if now is None else pd.Timestamp(now)
    now_ts = int(now.timestamp())
    db = _db()
    meta = db.collection("meta")
    st_ref = meta.document("insider_state"); st = st_ref.get().to_dict() or {}
    extra = (meta.document("insider_watchlist").get().to_dict() or {}).get("wallets") or {}
    watch = {**WATCHLIST, **extra}
    seen = st.get("seen") or {}
    res = dict(run=now.isoformat(), wallets=len(watch), new_trades=0, qualifying=0, signals=0, settled=0, errors=0)

    # ---------------- settle
    for d in db.collection(POS_COL).where("status", "==", "open").stream():
        p = d.to_dict()
        if now_ts < (p.get("kick_ts") or 0) + 2 * 3600:
            continue
        info = market_info([p["cond"]]).get(p["cond"])
        if not info or not info["closed"] or len(info["op"]) != 2:
            continue
        won = info["op"][p["outcome_index"]]
        pnl = p["shares"] * won - p["stake"]
        if not dry:
            db.collection(POS_COL).document(d.id).set(dict(p, status="closed", won=won, payout=round(p["shares"] * won, 4),
                                                         pnl=round(pnl, 4), ret=round(pnl / p["stake"], 4), closed_at=now.isoformat()))
        res["settled"] += 1

    # ---------------- new trades of watched wallets
    recent, new_seen = [], dict(seen)
    for w in watch:
        try:
            j = _get(TRADES, dict(user=w, limit=200)) or {}
        except Exception as e:
            log.warning("trades of %s failed: %s", w, e); res["errors"] += 1; continue
        rows = [x for x in (j.get("data") or []) if int(x["timestamp"]) > now_ts - 3600]
        last = int(seen.get(w, now_ts - 600))
        for x in rows:
            x["_new"] = int(x["timestamp"]) > last
        if rows:
            new_seen[w] = max(last, max(int(x["timestamp"]) for x in rows))
        res["new_trades"] += sum(x["_new"] for x in rows)
        recent += [dict(x, wallet=w) for x in rows]
    q = [x for x in recent if x["side"] == "BUY" and nobody_wins(x.get("title"), x.get("outcome"))]
    res["qualifying"] = sum(x["_new"] for x in q)
    have = {d.id for d in db.collection(POS_COL).select([]).stream()}
    info = market_info({x["condition_id"] for x in q}) if q else {}
    groups = {}
    for x in q:
        groups.setdefault((x["wallet"], x["condition_id"]), []).append(x)
    new_pos, feed = [], []
    for (w, c), xs in groups.items():
        m = info.get(c)
        if not m or not m["kick_ts"]:
            continue
        xs = [x for x in xs if int(x["timestamp"]) >= now_ts - AGG_WINDOW_MIN * 60 and int(x["timestamp"]) < m["kick_ts"]]
        if not xs:
            continue
        usd = sum(float(x["size"]) * float(x["price"]) for x in xs)
        sh = sum(float(x["size"]) for x in xs)
        first = min(int(x["timestamp"]) for x in xs)
        oi = int(xs[0]["outcome_index"])
        mins = round((m["kick_ts"] - now_ts) / 60, 1)
        item = dict(wallet=w, cond=c, question=m["question"], outcome=xs[0]["outcome"], title=m["title"], slug=m["slug"],
                    usd=round(usd, 2), avg_px=round(usd / sh, 4) if sh else None, first_ts=first, kick_ts=m["kick_ts"], mins_to_kick=mins)
        feed.append(item)
        if usd < MIN_USD or c in have or mins < MIN_MINS_TO_KICK:
            continue
        try:
            fill = book_buy(m["tokens"][oi], STAKE)
        except Exception as e:
            log.warning("book %s failed: %s", c, e); res["errors"] += 1; continue
        if not fill or fill[0] > MAX_PRICE:
            item["skipped"] = "no asks" if not fill else f"price {fill[0]:.2f} above {MAX_PRICE}"
            continue
        e, _, cost = fill
        rate = 0.05 if m["fees"] else 0.0
        shares = STAKE / (e + fee(e, rate))
        doc = dict(model_name=MODEL, cond=c, token=m["tokens"][oi], outcome_index=oi, outcome=xs[0]["outcome"], question=m["question"],
                   title=m["title"], poly_slug=m["slug"], kick_ts=m["kick_ts"], wallet=w, wallet_note=watch.get(w),
                   their_usd=round(usd, 2), their_px=item["avg_px"], their_first_ts=first, signal_ts=now_ts,
                   delay_min=round((now_ts - first) / 60, 1), mins_to_kick=mins, entry=round(e, 4), fee_rate=rate,
                   shares=round(shares, 4), stake=STAKE, book_usd=round(cost, 2), status="open",
                   signal_at=now.strftime("%Y-%m-%d %H:%M"), recorded_at=now.isoformat())
        new_pos.append((c, doc)); have.add(c); res["signals"] += 1

    if dry:
        res["feed"] = feed; res["new_positions"] = [d for _, d in new_pos]
        return res
    batch = db.batch()
    for c, doc in new_pos:
        batch.set(db.collection(POS_COL).document(c), doc)
    batch.commit()
    st_ref.set(dict(seen=new_seen, last_run=now.isoformat()))
    prev = (meta.document("insider_status").get().to_dict() or {}).get("feed") or []
    keep = {(f["wallet"], f["cond"]): f for f in prev if f.get("first_ts", 0) > now_ts - 2 * 86400}
    keep.update({(f["wallet"], f["cond"]): f for f in feed})
    meta.document("insider_status").set(dict(
        last_run=now.isoformat(), result=res, watchlist=[dict(wallet=w, note=n) for w, n in watch.items()],
        rule=dict(min_usd=MIN_USD, stake=STAKE, max_price=MAX_PRICE, window_min=AGG_WINDOW_MIN, every_min=2),
        feed=sorted(keep.values(), key=lambda f: -f["first_ts"])[:30]))
    return res


def lambda_handler(event, context):
    dry = bool((event or {}).get("dry_run")) or os.environ.get("DRY_RUN") == "1"
    try:
        out = run(dry=dry)
    except Exception as e:
        log.error("insider failed: %s\n%s", e, traceback.format_exc())
        return {"statusCode": 500, "body": json.dumps({"error": str(e)})}
    log.info("result %s", {k: v for k, v in out.items() if k not in ("feed", "new_positions")})
    return {"statusCode": 200, "body": json.dumps(out, default=str)}
