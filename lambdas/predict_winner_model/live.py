"""sweep_live — the Panic catcher with REAL money (Polymarket, owner's account). Doc: LIVE_V1.md.

Every minute (Lambda sweep_live, same image, handler live.lambda_handler, reserved concurrency 1):
  1. Read the switch meta/live_control: mode = halt | off | exit_only | observe | live, budget_usd, shares_per_order,
     daily_loss_limit_usd. Missing document = off.
  2. Read the account: open orders, trades of the last hours, pUSD cash. ONLY orders this bot placed (registered in
     live_orders/{order_id} the moment they are accepted) are ever touched: the owner's own orders and bets in the same
     account are never cancelled, sold or counted.
  3. Book-keeping: every fill of one of our orders becomes part of a position (one per token). Trades that FAIL
     on-chain are dropped again (a closed position re-opens if a sale fails).
  4. Exits (every mode except observe/halt): a held position rests a GTC SELL at the paper target T (the pre-panic
     price); from kickoff - 5 min what is left is sold at once (FAK, never below mid - 5c; never without a mid); what
     cannot be sold is held to the result and settled from Polymarket's resolution (winnings are claimed on the site).
  5. Entries (live): the paper bot's current orders (meta/sweep_state, refreshed every 5 min) are re-checked against the
     live mid with the paper level rule, re-sized for the real budget (paper $1,000 book priority) and synced to the
     book as post-only GTD BUYs that expire by themselves within 15 minutes (never later than kickoff - 10 min; kickoff =
     the earlier of Winner's and Polymarket's start time). One order per (game, outcome, side, level); after a fill the
     same one is not quoted for 60 minutes.
Modes: live = trade; observe = read everything and show the plan, send nothing; off / exit_only = cancel our buys, no
new buys, keep managing what we hold; halt = cancel every order of ours (sells too) and send nothing.
Safety: no buys when geoblocked, the paper data is stale, gamma is down or the kickoff times disagree; daily loss limit
-> exit_only; a cancel that fails blocks new orders for that run; an order whose registration fails is cancelled at
once; an order whose placement timed out is adopted later if it turns out to exist (intents).
Firestore: meta/live_control (owner's switch), live_orders/{order_id} (our orders), meta/live_state (cooldowns, market
cache, intents), meta/live_status (site), live_positions/{id}.
Secret: AWS Secrets Manager LIVE_SECRET_ID (default polymarket/live-trading) = {"private_key": ..., "wallet": ...}.
"""
import os, re, json, time, math, logging, traceback
import requests
import pandas as pd

from sweep import _db, fee, floor_c, GAMMA_MARKETS, MIDPOINTS, STOP_MIN, LIQ_MIN, COOL_MIN, SM_PRIORITY, LEVELS, BAND

log = logging.getLogger("live"); log.setLevel(logging.INFO)
logging.basicConfig(level=logging.INFO)

MODEL = "sweep_live_v1"
POS_COL, ORD_COL = "live_positions", "live_orders"
MODES = ("halt", "off", "exit_only", "observe", "live")
DEFAULT_CONTROL = dict(mode="off", budget_usd=50.0, shares_per_order=15.0, daily_loss_limit_usd=25.0)
BUY_LIFE_MIN = 15          # a buy expires by itself after this long (it is re-placed while still wanted)
MIN_LIFE_MIN = 4           # Polymarket wants expiry >= 3 min ahead; orders that would live shorter are not placed
REFRESH_MIN = 5            # a kept buy with less life than this is cancelled and re-placed
SWEEP_FRESH_MIN = 8        # paper orders older than this = the paper bot is down -> no buys
KICK_TOL_MIN = 15          # Winner vs Polymarket start time may differ this much; more = no buys (mismatch?)
TRADES_LOOKBACK_H = 6
INTENT_KEEP_MIN = 30
MARKET_CACHE_MIN = 30
LIQ_SLIP = 0.05            # liquidation never sells below mid - 5c (the rest is held to the result)
MIN_SHARES_DEFAULT = 5.0
TIME_RESERVE_S = 15        # stop placing new orders when less than this is left of the Lambda's time
SECRET_ID = os.environ.get("LIVE_SECRET_ID", "polymarket/live-trading")
GEOBLOCK = "https://polymarket.com/api/geoblock"
_S = requests.Session()


def clean(msg):
    """Never let key material reach logs / Firestore / the site: blank out any long hex string."""
    return re.sub(r"(0x)?[0-9a-fA-F]{60,}", "[redacted]", str(msg))[:400]


def floor2(x):
    return float(math.floor(float(x) * 100 + 1e-6) / 100)


# ======================================================================= exchange adapter (real; tests use a fake)
class Exchange:
    """Thin wrapper over polymarket-client's SecureClient: plain dicts/floats in and out. Orders are created and posted
    without the SDK's automatic on-chain approval retry (approvals are a one-off set-up, not something to do mid-run)."""

    def __init__(self, private_key, wallet):
        from polymarket import SecureClient
        from polymarket._internal.wallet import try_classify_wallet_type
        from polymarket._internal.environment import get_environment_config
        from polymarket.environments import PRODUCTION
        from eth_account import Account
        signer = Account.from_key(private_key).address
        cfg = get_environment_config(PRODUCTION)
        if try_classify_wallet_type(signer=signer, wallet=wallet, config=cfg.wallet_derivation) is None:
            raise RuntimeError("the private key does not belong to the configured Polymarket wallet")
        self.c = SecureClient.create(private_key=private_key, wallet=wallet)
        self.wallet, self.wallet_type = str(self.c.wallet), str(self.c.wallet_type)
        if self.wallet.lower() != wallet.lower():
            raise RuntimeError("SDK resolved a different wallet than configured")

    def close(self):
        try:
            self.c.close()
        except Exception:
            pass

    @staticmethod
    def _order(o):
        return dict(id=o.id, cond=str(o.condition_id), token=str(o.asset_id), side=str(o.side), price=float(o.price),
                    size=float(o.original_size), matched=float(o.size_matched), status=str(o.status),
                    created_ts=int(o.created_at.timestamp()), expires_ts=int(o.expires_at.timestamp()) if o.expires_at else None)

    def open_orders(self):
        return [self._order(o) for o in self.c.list_open_orders().iter_items()]

    def get_order(self, order_id):
        from polymarket.errors import RequestRejectedError
        try:
            return self._order(self.c.get_order(order_id=order_id))
        except RequestRejectedError as e:
            if e.status == 404:
                return None
            raise

    def trades(self, after_ts):
        out = []
        for t in self.c.list_account_trades(after=str(int(after_ts))).iter_items():
            out.append(dict(id=t.id, status=str(t.status), taker_order_id=t.taker_order_id, side=str(t.side),
                            price=float(t.price), size=float(t.size), token=str(t.asset_id), cond=str(t.condition_id),
                            ts=int(t.matched_at.timestamp()), tx=t.transaction_hash,
                            maker_address=str(t.maker_address),
                            makers=[dict(order_id=m.order_id, side=str(m.side), price=float(m.price),
                                         size=float(m.matched_amount), token=str(m.asset_id),
                                         maker_address=str(m.maker_address)) for m in t.maker_orders]))
        return out

    def balance(self):
        return self.c.get_balance_allowance(asset_type="COLLATERAL").balance / 1e6

    def approvals(self):
        try:
            return clean(self.c.get_trading_approvals_state())[:400]
        except Exception as e:
            return f"unknown ({type(e).__name__})"

    def _post(self, signed):
        """-> dict(ok, order_id) | dict(ok=False, code, msg, unknown). unknown=True: we cannot tell whether the
        exchange accepted it (time-out, 5xx): the caller keeps an intent to adopt it later."""
        from polymarket.errors import RequestRejectedError, PolymarketError, RateLimitError
        try:
            r = self.c.post_order(signed)
        except RateLimitError as e:                 # 429: definitely not accepted
            return dict(ok=False, code="rate_limited", msg=clean(e), unknown=False)
        except RequestRejectedError as e:
            if e.status >= 500 or e.status == 425:
                return dict(ok=False, code="server", msg=clean(e), unknown=True)
            m = str(e).lower()
            code = ("not_enough_balance" if ("balance" in m or "allowance" in m) else
                    "post_only_would_cross" if "cross" in m else "rate_limited" if e.status == 429 else "rejected")
            return dict(ok=False, code=code, msg=clean(e), unknown=False)
        except PolymarketError as e:
            return dict(ok=False, code="transport", msg=clean(e), unknown=True)
        if r.ok:
            return dict(ok=True, order_id=r.order_id, status=r.status)
        return dict(ok=False, code=r.code, msg=clean(r.message), unknown=False)

    def place_limit(self, token, side, price, size, post_only, expiration=None):
        signed = self.c.create_limit_order(asset_id=token, side=side, price=f"{price:.2f}", size=f"{size:.2f}",
                                           post_only=post_only, expiration=expiration)
        return self._post(signed)

    def sell_now(self, token, shares, min_price):
        signed = self.c.create_market_order(asset_id=token, side="SELL", shares=f"{shares:.2f}",
                                            min_price=f"{min_price:.2f}", order_type="FAK")
        return self._post(signed)

    def cancel(self, ids):
        """-> (cancelled ids, {id: reason} not cancelled)"""
        if not ids:
            return [], {}
        r = self.c.cancel_orders(order_ids=list(ids))
        return list(r.canceled), {str(k): clean(v) for k, v in (r.not_canceled or {}).items()}

    def midpoints(self, tokens):
        return mids_public(tokens)


def mids_public(tokens):
    out = {}
    tokens = list(tokens)
    for i in range(0, len(tokens), 100):
        r = _S.post(MIDPOINTS, json=[{"token_id": t} for t in tokens[i:i + 100]], timeout=20)
        r.raise_for_status()
        out.update({k: float(v) for k, v in (r.json() or {}).items() if v is not None})
    return out


_EX = {}


def get_exchange():
    """One logged-in client per warm Lambda container (re-created after an error)."""
    s = load_secret()
    pk, w = str(s.get("private_key") or ""), str(s.get("wallet") or "")
    if "PASTE" in pk or "PASTE" in w or not pk or not w:
        del load_secret.v
        raise RuntimeError("the secret polymarket/live-trading is not filled in yet")
    if not (w.startswith("0x") and len(w) == 42):
        del load_secret.v
        raise RuntimeError("the wallet in the secret is not a 0x... address")
    if _EX.get("w") != w.lower():
        _EX.clear()
        _EX.update(w=w.lower(), ex=Exchange(private_key=pk, wallet=w), at=time.time())
    return _EX["ex"]


def drop_exchange():
    if _EX.get("ex"):
        _EX["ex"].close()
    _EX.clear()


def load_secret():
    if not hasattr(load_secret, "v"):
        import boto3
        sm = boto3.client("secretsmanager", region_name=os.environ.get("AWS_REGION", "il-central-1"))
        load_secret.v = json.loads(sm.get_secret_value(SecretId=SECRET_ID)["SecretString"])
    return load_secret.v


def geoblocked():
    try:
        j = _S.get(GEOBLOCK, timeout=10).json()
        return bool(j.get("blocked")), j.get("country")
    except Exception as e:
        return None, f"check failed: {type(e).__name__}"


# ======================================================================= helpers
def market_meta(conds, cache, now_ts):
    """Yes/No tokens, tick, min size, fee rate, start time of markets (cached 30 min in state). Raises on gamma errors."""
    need = [c for c in conds if c not in cache or now_ts - cache[c].get("fetched_ts", 0) > MARKET_CACHE_MIN * 60]
    for i in range(0, len(need), 40):
        for closed in ("false", "true"):
            r = _S.get(GAMMA_MARKETS, params=[("condition_ids", c) for c in need[i:i + 40]] + [("closed", closed), ("limit", 100)], timeout=20)
            r.raise_for_status()
            for m in r.json() or []:
                toks = json.loads(m.get("clobTokenIds") or "[]")
                outs = json.loads(m.get("outcomes") or "[]")
                if len(toks) != 2 or outs != ["Yes", "No"]:
                    continue
                fs = m.get("feeSchedule") or {}
                st = pd.to_datetime(m.get("gameStartTime"), utc=True, errors="coerce")
                cache[m["conditionId"]] = dict(
                    yes=str(toks[0]), no=str(toks[1]), tick=float(m.get("orderPriceMinTickSize") or 0.01),
                    min_size=float(m.get("orderMinSize") or MIN_SHARES_DEFAULT),
                    fee_rate=float(fs.get("rate", 0.05)) if m.get("feesEnabled") else 0.0,
                    accepting=bool(m.get("acceptingOrders")) and not m.get("closed"), question=m.get("question"),
                    start_ts=int(st.timestamp()) if pd.notna(st) else None, fetched_ts=now_ts)
    return cache


def on_tick(price, tick):
    return abs(round(price / tick) * tick - price) < 1e-9


def allocate(orders, budget, shares, now_ts):
    """Real sizes: whole orders of SHARES, handed out in the paper $1,000 book's priority ("No" side first, nearest
    kickoff first, cell by cell; level A before B within a game) until `budget` $ runs out. An order that would end up
    under the market's minimum size gets nothing (a small budget concentrates on fewer, full-size orders instead of
    spreading crumbs that Polymarket would reject)."""
    cell = lambda o: (o["s"], min(int((o["kick_ts"] - now_ts) // 3600), 2))
    rank = {k: i for i, k in enumerate(SM_PRIORITY)}
    left = max(budget, 0.0)
    for i, o in enumerate(sorted(orders, key=lambda o: (rank.get(cell(o), 99), o["kick_ts"], o.get("lvl", "A"), o["L"]))):
        o["rank"] = i
        q = float(min(shares, math.floor(left / o["L"] + 1e-9))) if o["L"] > 0 else 0.0
        if q < o.get("min_size", MIN_SHARES_DEFAULT):
            q = 0.0
        o["q"] = q
        left -= q * o["L"]
    return orders


def position_totals(p):
    ok = lambda f: f.get("status") != "FAILED"
    bq = sum(f["size"] for f in p.get("buys", {}).values() if ok(f))
    bc = sum(f["size"] * f["price"] for f in p.get("buys", {}).values() if ok(f))
    sq = sum(f["size"] for f in p.get("sells", {}).values() if ok(f))
    sv = sum(f["size"] * f["price"] - f.get("fee", 0.0) for f in p.get("sells", {}).values() if ok(f))
    return bq, bc, sq, sv


def reg_get(db, ids):
    """Our registered orders among `ids` -> {order_id: doc}."""
    ids = sorted({str(i) for i in ids if i})
    out = {}
    for i in range(0, len(ids), 100):
        refs = [db.collection(ORD_COL).document(x) for x in ids[i:i + 100]]
        for snap in db.get_all(refs):
            if snap.exists:
                out[snap.id] = snap.to_dict()
    return out


# ======================================================================= one run
def run(ex_factory=None, now=None, db=None, control=None, deadline=None):
    now = pd.Timestamp.now("UTC") if now is None else pd.Timestamp(now)
    now_ts = int(now.timestamp())
    deadline = deadline or (time.time() + 45)
    db = db or _db()
    meta = db.collection("meta")
    ctl = dict(DEFAULT_CONTROL, **(control if control is not None else (meta.document("live_control").get().to_dict() or {})))
    mode = ctl["mode"] if ctl.get("mode") in MODES else "off"
    st = meta.document("live_state").get().to_dict() or {}
    cool = {k: v for k, v in (st.get("cool") or {}).items() if v > now_ts}
    mcache = {k: v for k, v in (st.get("markets") or {}).items()
              if (v.get("start_ts") or now_ts) > now_ts - 6 * 3600 and now_ts - v.get("fetched_ts", now_ts) < 86400}
    intents = [i for i in (st.get("intents") or []) if now_ts - i["ts"] < INTENT_KEEP_MIN * 60]
    pending_reg = dict(st.get("pending_reg") or {})       # accepted orders we could not register: retried every run
    res = dict(run=now.isoformat(), mode=mode, placed=0, cancelled=0, new_fills=0, sells=0, liquidations=0,
               settled=0, adopted=0, errors=[], plan=[], skipped={})
    status = dict(last_run=now.isoformat(), mode=mode, control=ctl)

    blocked, country = geoblocked()
    status.update(geoblocked=blocked, country=country)

    israel_day = lambda ts: pd.Timestamp(ts).tz_convert("Asia/Jerusalem").strftime("%Y-%m-%d")
    today = israel_day(now)
    closed_docs = {d.id: d.to_dict() for d in db.collection(POS_COL).where("status", "in", ["closed", "settled"]).stream()}
    day_before = sum((p.get("pnl") or 0.0) for p in closed_docs.values() if p.get("closed_at") and israel_day(p["closed_at"]) == today)
    if mode == "live" and day_before <= -abs(float(ctl["daily_loss_limit_usd"])):
        mode = res["mode"] = status["mode"] = "exit_only"
        meta.document("live_control").set(dict(mode="exit_only", reason=f"daily loss limit hit ({day_before:.2f} today)",
                                               changed_at=now.isoformat()), merge=True)
        res["errors"].append("daily loss limit hit: switched to exit_only")

    pos = {d.id: d.to_dict() for d in db.collection(POS_COL).where("status", "in", ["open", "held"]).stream()}
    if mode in ("off", "exit_only") and not pos and not st.get("had_orders") and not intents and not pending_reg and ex_factory is None:
        status.update(note="idle", result=res)          # nothing of ours can be on the book: no need to log in
        meta.document("live_status").set(status)
        return res

    try:
        ex = ex_factory() if ex_factory else get_exchange()
    except Exception as e:
        drop_exchange()
        res["errors"].append(clean(f"login: {type(e).__name__}: {e}"))
        status.update(result=res, login_ok=False)
        meta.document("live_status").set(status)
        return res
    status.update(login_ok=True, wallet_type=ex.wallet_type)

    open_orders = ex.open_orders()
    trades = ex.trades(now_ts - TRADES_LOOKBACK_H * 3600)
    cash = ex.balance()
    status["cash_usd"] = round(cash, 2)

    # ------------------------------------------------ our orders (registered ones only; adopt timed-out placements)
    for oid, doc in list(pending_reg.items()):
        try:
            db.collection(ORD_COL).document(oid).set(doc); pending_reg.pop(oid)
        except Exception:
            pass
    adopted_sells = []
    reg = reg_get(db, [o["id"] for o in open_orders] + [t["taker_order_id"] for t in trades]
                  + [m["order_id"] for t in trades for m in t["makers"]])
    if intents:
        for i in list(intents):
            match = [o for o in open_orders if o["id"] not in reg and o["token"] == i["token"] and o["side"] == i["side"]
                     and abs(o["price"] - i["price"]) < 1e-9 and abs(o["size"] - i["size"]) < 1e-6
                     and i["ts"] - 10 <= o["created_ts"] <= i["ts"] + 90]
            if not match:        # maybe it filled completely already: look among the trades' unknown maker orders
                for t in trades:
                    for m in t["makers"]:
                        if m["order_id"] not in reg and m["token"] == i["token"] and abs(m["price"] - i["price"]) < 1e-9:
                            o = ex.get_order(m["order_id"])
                            if o and o["side"] == i["side"] and abs(o["size"] - i["size"]) < 1e-6 \
                                    and i["ts"] - 10 <= o["created_ts"] <= i["ts"] + 90:
                                match = [o]; break
                    if match:
                        break
            if match:
                oid = match[0]["id"]
                doc = dict(i["fields"], placed_ts=i["ts"], adopted=True)
                db.collection(ORD_COL).document(oid).set(doc)
                reg[oid] = doc; intents.remove(i); res["adopted"] += 1
                if doc.get("pid") and doc.get("side") == "SELL":
                    adopted_sells.append((doc["pid"], oid))

    # ------------------------------------------------ book-keeping of fills
    since = now_ts - (TRADES_LOOKBACK_H + 12) * 3600
    for d in db.collection(POS_COL).where("first_fill_ts", ">=", since).stream():
        pos.setdefault(d.id, d.to_dict())
    for pid, oid in adopted_sells:
        if pid in pos and oid not in pos[pid].setdefault("sell_orders", []):
            pos[pid]["sell_orders"].append(oid)
    where = {k: (pid, book) for pid, p in pos.items() for book in ("buys", "sells") for k in p.get(book, {})}
    active = lambda tok, sts: next((q for q, p in pos.items() if p["token"] == tok and p["status"] in sts), None)
    changed, filled_by_order = set(), {}
    for pid, p in pos.items():
        for book in ("buys", "sells"):
            for f in p.get(book, {}).values():
                if f.get("status") != "FAILED" and f.get("order_id"):
                    filled_by_order[f["order_id"]] = filled_by_order.get(f["order_id"], 0.0) + f["size"]
    for t in sorted(trades, key=lambda t: t["ts"]):
        mine = []
        for m in t["makers"]:
            if m["order_id"] in reg:                       # we rested: we trade at our own price
                o = reg[m["order_id"]]
                px = m["price"] if m["token"] == o["token"] else round(1 - m["price"], 4)
                mine.append((m["order_id"], m["size"], px))
        if t["taker_order_id"] in reg:                     # we took: price from the makers we matched
            o = reg[t["taker_order_id"]]
            if t["makers"]:
                sz = sum(m["size"] for m in t["makers"])
                px = sum(m["size"] * (m["price"] if m["token"] == o["token"] else 1 - m["price"]) for m in t["makers"]) / sz if sz else t["price"]
            else:
                sz, px = t["size"], t["price"]
            mine.append((t["taker_order_id"], sz, round(px, 4)))
        if mine and getattr(ex, "wallet", None):
            w = ex.wallet.lower()
            others = [m for m in t["makers"] if m["order_id"] not in reg and str(m.get("maker_address", "")).lower() == w]
            if others or (t["taker_order_id"] not in reg and str(t.get("maker_address", "")).lower() == w and any(m["order_id"] in reg for m in t["makers"])):
                res["errors"].append(f'trade {t["id"]}: our order traded against one of the owner\'s own orders')
        for oid, sz, px in mine:
            o = reg[oid]
            k = f'{t["id"]}:{oid}'
            if k in where:                                 # already recorded: only follow its on-chain status
                pid, book = where[k]
                if pos[pid][book][k].get("status") != t["status"]:
                    pos[pid][book][k]["status"] = t["status"]; changed.add(pid)
                continue
            if filled_by_order.get(oid, 0.0) + sz > o["size"] + 1e-6:
                res["errors"].append(f"fill {k}: size {sz} exceeds our order ({o['size']}); not recorded"); continue
            if o["side"] == "BUY" and px > o["price"] + 0.005 or o["side"] == "SELL" and o["kind"] == "exit" and px < o["price"] - 0.005:
                res["errors"].append(f"fill {k}: price {px} worse than our order {o['price']}")
            if o["side"] == "BUY":
                pid = active(o["token"], ("open",))
                if pid is None:
                    pid = f'{o["key"]}_{t["ts"]}'
                    pos[pid] = dict(model_name=MODEL, status="open", token=o["token"], cond=o["cond"], key=o["key"],
                                    uid=o["uid"], o=o["o"], s=o["s"], T=o["T"], kick_ts=o["kick_ts"],
                                    fee_rate=o.get("fee_rate", 0.05), title=o.get("title"), home=o.get("home"),
                                    away=o.get("away"), league=o.get("league"), question=o.get("question"),
                                    first_fill_ts=t["ts"], buys={}, sells={}, opened_at=now.isoformat())
                cool[o["key"]] = max(cool.get(o["key"], 0), t["ts"] + COOL_MIN * 60)
            else:
                pid = o.get("pid") if o.get("pid") in pos else active(o["token"], ("open", "held", "closed"))
                if pid is None:
                    res["errors"].append(f"sell fill {k} without a position"); continue
            book = "buys" if o["side"] == "BUY" else "sells"
            f = dict(price=round(px, 4), size=round(sz, 4), ts=t["ts"], order_id=oid, status=t["status"], tx=t.get("tx"),
                     level=o.get("lvl"), kind=o["kind"])
            if o["side"] == "SELL" and oid == t["taker_order_id"]:
                f["fee"] = round(sz * fee(px, pos[pid].get("fee_rate", 0.05)), 4)    # we took liquidity
            pos[pid][book][k] = f
            where[k] = (pid, book)
            filled_by_order[oid] = filled_by_order.get(oid, 0.0) + sz
            changed.add(pid); res["new_fills"] += 1

    # ------------------------------------------------ exits
    my_open = {o["id"]: o for o in open_orders if o["id"] in reg}
    to_cancel, actions = set(), []
    for pid, p in pos.items():
        bq, bc, sq, sv = position_totals(p)
        held = floor2(bq - sq)
        if p["status"] == "closed" and held >= 0.01 and bq > 0:      # a sale failed on-chain: shares are back
            p.update(status="open" if now_ts < p["kick_ts"] else "held", how=None, note="a sale failed on-chain")
            changed.add(pid)
        if p["status"] not in ("open", "held"):
            continue
        sells = [o for o in my_open.values() if reg[o["id"]]["kind"] == "exit" and o["token"] == p["token"]]
        if bq <= 0:                               # every buy of it failed on-chain
            p.update(status="void", how="trade failed on-chain", closed_at=now.isoformat())
            to_cancel |= {o["id"] for o in sells}; changed.add(pid); continue
        if held < 0.01:
            p.update(status="closed", how=p.get("how") or "sold at target", closed_at=now.isoformat())
            to_cancel |= {o["id"] for o in sells}; changed.add(pid); continue
        if p["status"] != "open" or mode in ("observe", "halt"):
            continue
        min_size = (mcache.get(p["cond"]) or {}).get("min_size", MIN_SHARES_DEFAULT)
        if now_ts >= p["kick_ts"]:
            to_cancel |= {o["id"] for o in sells}
            p.update(status="held"); changed.add(pid); continue
        if now_ts >= p["kick_ts"] - LIQ_MIN * 60:
            to_cancel |= {o["id"] for o in sells}
            actions.append(("liquidate", pid, held))
            continue
        rest = sum(o["size"] - o["matched"] for o in sells)
        if held >= min_size and abs(rest - held) > 0.01:
            to_cancel |= {o["id"] for o in sells}
            actions.append(("sell", pid, held))

    # ------------------------------------------------ entries
    desired = []
    sw = meta.document("sweep_state").get().to_dict() or {}
    sw_age = (now - pd.Timestamp(sw["last_run"])).total_seconds() / 60 if sw.get("last_run") else 1e9
    status["paper_age_min"] = round(sw_age, 1)

    def remaining_cost(p):
        bq, bc, sq, _ = position_totals(p)
        return max(bq - sq, 0.0) * (bc / bq if bq else 0.0)
    pos_cost = sum(remaining_cost(p) for p in pos.values() if p["status"] in ("open", "held"))
    resting_ours = sum(o["price"] * (o["size"] - o["matched"]) for o in my_open.values() if o["side"] == "BUY")
    budget_left = max(0.0, min(float(ctl["budget_usd"]) - pos_cost, cash + resting_ours))
    status.update(positions_cost=round(pos_cost, 2), budget_left=round(budget_left, 2))
    can_buy = mode in ("live", "observe") and blocked is False and sw_age <= SWEEP_FRESH_MIN
    if mode in ("live", "observe") and not can_buy:
        res["errors"].append("no buys: " + ("location blocked by Polymarket" if blocked else "location check failed" if blocked is None
                                            else f"paper bot data {sw_age:.0f} min old"))
    if can_buy:
        games = {g["uid"]: g for g in (meta.document("sweep_universe").get().to_dict() or {}).get("games", [])}
        cand = [dict(o, key=f'{o["uid"]}_{o["o"]}_{o["s"]}_{o["lvl"]}') for o in sw.get("orders") or []]
        cand = [o for o in cand if o["key"] not in cool]
        mids = {}
        try:
            mcache = market_meta(sorted({o["cond"] for o in cand}), mcache, now_ts)
            mids = ex.midpoints(sorted({mcache[o["cond"]]["yes"] for o in cand if o["cond"] in mcache}))
        except Exception as e:
            res["errors"].append(clean(f"no buys: market data unavailable ({type(e).__name__})")); cand = []
        ok = []
        for o in cand:
            m = mcache.get(o["cond"])
            g = games.get(o["uid"], {})
            why = None
            if not m:
                why = "market not found"
            else:
                yes_tok = next((oc["token"] for oc in g.get("outcomes", []) if oc["cond"] == o["cond"]), None)
                kick = min(o["kick_ts"], m["start_ts"]) if m.get("start_ts") else o["kick_ts"]
                mid = mids.get(m["yes"])
                cs = None if mid is None else round(mid if o["s"] > 0 else 1 - mid, 4)
                dm, f = LEVELS[o["lvl"]]
                if yes_tok is None or str(yes_tok) != m["yes"]:
                    why = "token mismatch"
                elif not m.get("start_ts") or abs(m["start_ts"] - o["kick_ts"]) > KICK_TOL_MIN * 60:
                    why = "kickoff times disagree"
                elif kick - now_ts <= (STOP_MIN + MIN_LIFE_MIN) * 60:
                    why = "too close to kickoff"
                elif not m["accepting"]:
                    why = "market not accepting orders"
                elif not on_tick(o["L"], m["tick"]):
                    why = "price not on tick"
                elif cs is None or not BAND[0] <= cs <= BAND[1]:
                    why = "no live price"
                elif o["L"] > floor_c(min(cs - dm, cs * (1 - f))) + 1e-9:
                    why = "price moved since the paper run"
                o.update(kick_ts=kick, token=m["yes"] if o["s"] > 0 else m["no"], min_size=m["min_size"],
                         fee_rate=m["fee_rate"], question=m.get("question"))
            o.update(title=g.get("poly_title"), home=g.get("home"), away=g.get("away"), league=g.get("league"), skip=why)
            if why:
                res["skipped"][why] = res["skipped"].get(why, 0) + 1
            else:
                ok.append(o)
        allocate(ok, budget_left, float(ctl["shares_per_order"]), now_ts)
        for o in ok:
            if o["q"] < o["min_size"]:
                why = "below min size" if o["q"] > 0 else "budget used up"
                res["skipped"][why] = res["skipped"].get(why, 0) + 1
            else:
                desired.append(o)
        desired.sort(key=lambda o: o["rank"])          # if cash runs out, the lowest-priority buys are the ones skipped
        res["plan"] = [dict(key=o["key"], title=o["title"], side="Yes" if o["s"] > 0 else "No", o=o["o"], s=o["s"],
                            home=o["home"], away=o["away"], L=o["L"], q=o["q"], usd=round(o["L"] * o["q"], 2),
                            kick_ts=o["kick_ts"]) for o in desired]

    # match desired buys with our open buys: at most ONE kept order per key
    want = {o["key"]: o for o in desired}
    keep = set()
    for oid, o in sorted(my_open.items(), key=lambda x: -(x[1]["expires_ts"] or 0)):
        r = reg[oid]
        if r["kind"] != "entry":
            if mode == "halt":
                to_cancel.add(oid)
            continue
        d = want.get(r["key"])
        good = (mode == "live" and d is not None and r["key"] not in keep and d["token"] == o["token"]
                and abs(d["L"] - o["price"]) < 1e-9 and abs(d["q"] - o["size"]) < 1e-9 and o["matched"] == 0
                and (o["expires_ts"] or 0) - now_ts > REFRESH_MIN * 60)
        if good:
            keep.add(r["key"])
        elif mode != "observe":
            to_cancel.add(oid)

    # ------------------------------------------------ act
    blocked_keys = set()
    if to_cancel and mode != "observe":
        try:
            done, failed = ex.cancel(sorted(to_cancel))
            res["cancelled"] = len(done)
            if failed:
                res["errors"].append(f"{len(failed)} cancel(s) refused: {list(failed.values())[:2]}")
                blocked_keys = {reg[i]["key"] for i in failed if i in reg}
                blocked_tokens = {reg[i]["token"] for i in failed if i in reg}
                actions = [a for a in actions if pos[a[1]]["token"] not in blocked_tokens]
        except Exception as e:
            res["errors"].append(clean(f"cancel failed: {type(e).__name__}: {e}"))
            actions, desired = [], []           # never stack new orders on top of ones we could not cancel

    flags = dict(had_orders_written=False)

    def record(order_id, fields):
        """Register an accepted order (3 tries). If that fails, cancel it at once (an unregistered order is invisible);
        if the cancel is refused (e.g. it already filled) keep trying to register it on later runs (pending_reg)."""
        for i in range(3):
            try:
                db.collection(ORD_COL).document(order_id).set(dict(fields, placed_ts=now_ts))
                if not flags["had_orders_written"]:
                    try:
                        meta.document("live_state").set(dict(had_orders=True), merge=True); flags["had_orders_written"] = True
                    except Exception:
                        pass
                return True
            except Exception as e:
                err = e
                time.sleep(0.5 * (i + 1))
        res["errors"].append(clean(f"could not register order: {type(err).__name__}"))
        try:
            done, _ = ex.cancel([order_id])
            ok_cancel = order_id in done
        except Exception:
            ok_cancel = False
        if not ok_cancel:
            pending_reg[order_id] = dict(fields, placed_ts=now_ts)
        return False

    def place(fields, call):
        r = call()
        if r["ok"]:
            return r if record(r["order_id"], fields) else None
        if r.get("unknown"):
            intents.append(dict(token=fields["token"], side=fields["side"], price=fields["price"], size=fields["size"],
                                ts=now_ts, fields=fields))
        return r

    pid_of = lambda p: next((q for q, x in pos.items() if x is p), None)

    def sold_unseen(p):
        """(shares our sell orders sold that the trade list does not show yet, a sale still pending?)"""
        unseen, pending = 0.0, any(i["fields"].get("pid") == pid_of(p) and i["side"] == "SELL" for i in intents)
        recorded = {}
        for f in p.get("sells", {}).values():
            if f.get("status") != "FAILED":
                recorded[f["order_id"]] = recorded.get(f["order_id"], 0.0) + f["size"]
        for oid in p.get("sell_orders", []):
            info = ex.get_order(oid)
            if info is None:
                continue
            unseen += max(0.0, info["matched"] - recorded.get(oid, 0.0))
            stt = (info.get("status") or "").lower()
            if "delay" in stt or (reg.get(oid, {}).get("kind") == "liquidate" and "live" in stt):
                pending = True
        return unseen, pending

    if mode not in ("observe", "halt"):
        for what, pid, held in actions:
            if time.time() > deadline:
                res["errors"].append("out of time: some exits wait for the next run"); break
            p = pos[pid]
            base = dict(key=p["key"], token=p["token"], cond=p["cond"], uid=p["uid"], o=p["o"], s=p["s"], T=p["T"],
                        kick_ts=p["kick_ts"], fee_rate=p.get("fee_rate", 0.05), pid=pid, side="SELL",
                        title=p.get("title"), home=p.get("home"), away=p.get("away"), question=p.get("question"))
            try:
                unseen, pending = sold_unseen(p)        # after the cancels above: what did our sell orders really sell?
                if pending:
                    res["errors"].append(f"{what} {pid}: an earlier sale is still being processed; waiting"); continue
                held = floor2(held - unseen)
                min_size = (mcache.get(p["cond"]) or {}).get("min_size", MIN_SHARES_DEFAULT)
                if held < 0.01 or (what == "sell" and held < min_size):
                    continue
                if what == "sell":
                    r = place(dict(base, kind="exit", price=p["T"], size=held),
                              lambda: ex.place_limit(p["token"], "SELL", p["T"], held, post_only=False))
                    if r and r["ok"]:
                        res["sells"] += 1
                        p.setdefault("sell_orders", []).append(r["order_id"]); changed.add(pid)
                    elif r:
                        res["errors"].append(f'sell {pid}: {r["code"]} {r["msg"]}')
                else:
                    mid = ex.midpoints([p["token"]]).get(p["token"])
                    if mid is None:
                        res["errors"].append(f"liquidate {pid}: no mid price, not selling blind"); continue
                    floor_px = max(0.01, floor2(mid - LIQ_SLIP))
                    r = place(dict(base, kind="liquidate", price=floor_px, size=held),
                              lambda: ex.sell_now(p["token"], held, floor_px))
                    if r and r["ok"]:
                        res["liquidations"] += 1; p["how"] = "liquidated"
                        p.setdefault("sell_orders", []).append(r["order_id"]); changed.add(pid)
                    elif r:
                        res["errors"].append(f'liquidate {pid}: {r["code"]} {r["msg"]}')
            except Exception as e:
                res["errors"].append(clean(f"{what} {pid}: {type(e).__name__}: {e}"))

    if mode == "live":
        for d in desired:
            if d["key"] in keep or d["key"] in blocked_keys:
                continue
            if time.time() > deadline:
                res["errors"].append("out of time: some buys wait for the next run"); break
            exp = min(now_ts + BUY_LIFE_MIN * 60, d["kick_ts"] - STOP_MIN * 60)
            if exp - now_ts < MIN_LIFE_MIN * 60:
                continue
            fields = dict(kind="entry", side="BUY", price=d["L"], size=d["q"], expires_ts=int(exp),
                          **{k: d.get(k) for k in ("key", "token", "cond", "uid", "o", "s", "lvl", "T", "c", "wf", "kick_ts",
                                                   "fee_rate", "title", "home", "away", "league", "question")})
            try:
                r = place(fields, lambda: ex.place_limit(d["token"], "BUY", d["L"], d["q"], post_only=True, expiration=int(exp)))
            except Exception as e:
                res["errors"].append(clean(f'buy {d["key"]}: {type(e).__name__}: {e}')); continue
            if r and r["ok"]:
                res["placed"] += 1
            elif r and r["code"] == "not_enough_balance":
                res["errors"].append("not enough free cash for more buys"); break
            elif r and r["code"] == "rate_limited":
                res["errors"].append("rate limited: rest of the buys next run"); break
            elif r and r["code"] != "post_only_would_cross":
                res["errors"].append(f'buy {d["key"]}: {r["code"]} {r["msg"]}')

    # ------------------------------------------------ settle held positions, P&L
    for pid, p in pos.items():
        bq, bc, sq, sv = position_totals(p)
        summary = dict(shares_bought=round(bq, 4), cost=round(bc, 4), shares_sold=round(sq, 4), proceeds=round(sv, 4),
                       avg_buy=round(bc / bq, 4) if bq else None, held_shares=round(max(bq - sq, 0.0), 4))
        if p["status"] == "closed":
            summary["pnl"] = round(sv - bc, 4)
        elif p["status"] == "void":
            summary["pnl"] = 0.0
        if any(p.get(k) != v for k, v in summary.items()):
            p.update(summary); changed.add(pid)
        if p["status"] == "held" and now_ts >= p["kick_ts"] + 2 * 3600:
            try:
                j = _S.get(GAMMA_MARKETS, params=dict(condition_ids=p["cond"], closed="true"), timeout=20).json() or []
                m = j[0] if j else {}
                op = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
                resolved = m.get("closed") and len(op) == 2 and (sorted(op) == [0.0, 1.0] or m.get("umaResolutionStatus") == "resolved")
                if resolved:
                    won = op[0] if p["s"] > 0 else op[1]
                    rest = bq - sq
                    p.update(status="settled", won=won, payout=round(rest * won, 4), pnl=round(sv + rest * won - bc, 4),
                             closed_at=now.isoformat(), note="winnings must be claimed on polymarket.com" if won > 0 else None)
                    changed.add(pid); res["settled"] += 1
            except Exception as e:
                res["errors"].append(clean(f"settle {pid}: {type(e).__name__}"))

    done_all = dict(closed_docs)
    done_all.update({q: p for q, p in pos.items() if p["status"] in ("closed", "settled")})
    for q in [q for q, p in pos.items() if p["status"] not in ("closed", "settled")]:
        done_all.pop(q, None)
    day_pnl = sum(p.get("pnl") or 0.0 for p in done_all.values() if p.get("closed_at") and israel_day(p["closed_at"]) == today)
    status.update(today_pnl=round(day_pnl, 2), total_pnl=round(sum(p.get("pnl") or 0.0 for p in done_all.values()), 2),
                  positions_closed=len(done_all))

    # ------------------------------------------------ write
    batch = db.batch()
    for pid in changed:
        batch.set(db.collection(POS_COL).document(pid), pos[pid])
    batch.commit()
    try:
        open_now = ex.open_orders()
    except Exception:
        open_now = open_orders
    reg.update(reg_get(db, [o["id"] for o in open_now if o["id"] not in reg]))
    book = []
    for o in open_now:
        r = reg.get(o["id"])
        if r:
            book.append(dict(kind=r["kind"], side=o["side"], price=o["price"], size=o["size"], matched=o["matched"],
                             title=r.get("title"), home=r.get("home"), away=r.get("away"), o=r.get("o"), s=r.get("s"),
                             kick_ts=r["kick_ts"], expires_ts=o.get("expires_ts")))
    still_open = any(p["status"] in ("open", "held") for p in pos.values())
    meta.document("live_state").set(dict(cool=cool, markets=mcache, intents=intents, pending_reg=pending_reg,
                                         last_run=now.isoformat(), had_orders=bool(book) or still_open or bool(pending_reg)))
    res["errors"] = [clean(e) for e in res["errors"]]
    status.update(result=res, book=sorted(book, key=lambda b: (b["kick_ts"], b["kind"]))[:200],
                  resting_buy_usd=round(sum(b["price"] * (b["size"] - b["matched"]) for b in book if b["side"] == "BUY"), 2),
                  approvals=ex.approvals() if mode == "observe" else st.get("approvals"))
    meta.document("live_status").set(status)
    return res


def lambda_handler(event, context):
    db = _db()
    lock = db.collection("meta").document("live_lock")
    now = time.time()
    from google.cloud import firestore

    @firestore.transactional
    def take(tx):
        cur = lock.get(transaction=tx).to_dict() or {}
        if cur.get("until", 0) > now:
            return False
        tx.set(lock, dict(until=now + 75, at=now))
        return True
    if not take(db.transaction()):
        log.warning("another run holds the lock; skipping")
        return {"statusCode": 200, "body": "locked"}
    left = context.get_remaining_time_in_millis() / 1000 if context else 55
    try:
        out = run(db=db, deadline=time.time() + left - TIME_RESERVE_S)
    except Exception as e:
        drop_exchange()
        log.error("live failed: %s\n%s", clean(e), clean(traceback.format_exc()))
        out = {"error": clean(e)}
        try:
            db.collection("meta").document("live_status").set(dict(last_error=clean(e), last_error_at=pd.Timestamp.now("UTC").isoformat()), merge=True)
        except Exception:
            pass
    finally:
        lock.set(dict(until=0))
    log.info("result %s", {k: v for k, v in out.items() if k != "plan"})
    return {"statusCode": 200, "body": json.dumps({k: v for k, v in out.items() if k != "plan"}, default=str)}
