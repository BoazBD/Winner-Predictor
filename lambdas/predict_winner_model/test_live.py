"""Offline simulation of live.py: fake Polymarket account + fake Firestore. Run: python3 test_live.py (no network)."""
import copy, itertools
import pandas as pd
import live

# ---------------------------------------------------------------- fake Firestore
class Snap:
    def __init__(self, id, d): self.id, self._d = id, d
    def to_dict(self): return copy.deepcopy(self._d) if self._d is not None else None
    @property
    def exists(self): return self._d is not None


def deep_merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            deep_merge(a[k], v)
        else:
            a[k] = copy.deepcopy(v)


class Doc:
    def __init__(self, store, id): self.s, self.id = store, id
    def get(self, transaction=None): return Snap(self.id, self.s.get(self.id))
    def set(self, d, merge=False):
        if merge and self.id in self.s:
            deep_merge(self.s[self.id], d)
        else:
            self.s[self.id] = copy.deepcopy(d)


class Query:
    def __init__(self, store, conds): self.s, self.c = store, conds
    def where(self, f, op, v): return Query(self.s, self.c + [(f, op, v)])
    def stream(self):
        for k, d in list(self.s.items()):
            ok = True
            for f, op, v in self.c:
                x = d.get(f)
                ok &= (x in v) if op == "in" else (x is not None and x >= v) if op == ">=" else (x == v)
            if ok:
                yield Snap(k, d)


class Coll(Query):
    def __init__(self, store): super().__init__(store, [])
    def document(self, id): return Doc(self.s, id)


class Batch:
    def __init__(self): self.ops = []
    def set(self, ref, d): self.ops.append((ref, d))
    def commit(self):
        for r, d in self.ops: r.set(d)


class FakeDB:
    def __init__(self): self.data = {}
    def collection(self, n): return Coll(self.data.setdefault(n, {}))
    def batch(self): return Batch()
    def get_all(self, refs): return [r.get() for r in refs]


# ---------------------------------------------------------------- fake exchange
class FakeEx:
    wallet, wallet_type = "0xWALLET", "POLY_PROXY"

    def __init__(self, cash=1000.0):
        self.orders, self.trades_, self.cash, self.ids, self.calls = {}, [], cash, itertools.count(1), []
        self.now = 0; self.mid = {}; self.liq_px = None

    def open_orders(self):
        return [dict(o) for o in self.orders.values()
                if o["status"] == "LIVE" and o["matched"] < o["size"] - 1e-9 and (o["expires_ts"] is None or o["expires_ts"] > self.now)]

    def trades(self, after_ts): return [copy.deepcopy(t) for t in self.trades_ if t["ts"] >= after_ts]
    def balance(self): return self.cash
    def approvals(self): return "ok"

    def place_limit(self, token, side, price, size, post_only, expiration=None):
        self.calls.append(("limit", token, side, price, size, post_only, expiration))
        oid = f"o{next(self.ids)}"
        self.orders[oid] = dict(id=oid, token=token, side=side, price=price, size=size, matched=0.0, status="LIVE",
                                expires_ts=expiration, cond="c", created_ts=self.now)
        return dict(ok=True, order_id=oid, status="live")

    def sell_now(self, token, shares, min_price):
        self.calls.append(("fak", token, shares, min_price))
        oid = f"o{next(self.ids)}"
        self.orders[oid] = dict(id=oid, token=token, side="SELL", price=min_price, size=shares, matched=shares,
                                status="MATCHED", expires_ts=None, cond="c", created_ts=self.now)
        px = self.liq_px if self.liq_px is not None else min_price      # the buyers we hit pay this
        self.trades_.append(dict(id=f"t{next(self.ids)}", status="MATCHED", taker_order_id=oid, side="SELL", price=min_price,
                                 size=shares, token=token, cond="c", ts=self.now, tx=None,
                                 makers=[dict(order_id="someone", side="BUY", price=px, size=shares, token=token)]))
        return dict(ok=True, order_id=oid, status="matched")

    def cancel(self, ids):
        self.calls.append(("cancel", tuple(ids)))
        for i in ids:
            self.orders[i]["status"] = "CANCELED"
        return list(ids), {}

    def midpoints(self, tokens):
        out = {}
        for t in tokens:
            if t in self.mid:
                if self.mid[t] is not None: out[t] = self.mid[t]
            else:
                out[t] = 0.55 if t == YES else 0.45
        return out

    def get_order(self, oid):
        o = self.orders.get(oid)
        return dict(o) if o else None

    def maker_fill(self, oid, size, status="MATCHED"):
        o = self.orders[oid]; o["matched"] += size
        tid = f"t{next(self.ids)}"
        self.trades_.append(dict(id=tid, status=status, taker_order_id="someone", side="SELL" if o["side"] == "BUY" else "BUY",
                                 price=o["price"], size=size, token=o["token"], cond="c", ts=self.now, tx="0xabc",
                                 makers=[dict(order_id=oid, side=o["side"], price=o["price"], size=size, token=o["token"])]))
        return tid


# ---------------------------------------------------------------- scenario
T0 = int(pd.Timestamp("2026-12-10 18:00", tz="UTC").timestamp())
KICK = T0 + 2 * 3600 + 30 * 60
YES, NO = "111", "222"
live.geoblocked = lambda: (False, "IL")
START = {"ts": None}
live.market_meta = lambda conds, cache, now_ts: cache.update({"cond1": dict(yes=YES, no=NO, tick=0.01, min_size=5.0, fee_rate=0.05,
    accepting=True, question="Will A win?", start_ts=START["ts"] or KICK, fetched_ts=now_ts)}) or cache
_settle = {}
class R:
    def __init__(self, j): self.j = j
    def json(self): return self.j
    def raise_for_status(self): pass
live._S.get = lambda url, params=None, timeout=None: R(_settle.get("j", []))


def paper(db, ts, L_yes=0.30, L_no=0.27):
    db.collection("meta").document("sweep_state").set(dict(last_run=pd.Timestamp(ts, unit="s", tz="UTC").isoformat(), orders=[
        dict(uid="g1", o=0, s=1, lvl="A", cond="cond1", fee_rate=0.05, kick_ts=KICK, c=0.55, L=L_yes, T=0.55, wf=0.54, placed_ts=ts),
        dict(uid="g1", o=0, s=-1, lvl="A", cond="cond1", fee_rate=0.05, kick_ts=KICK, c=0.45, L=L_no, T=0.45, wf=0.46, placed_ts=ts),
    ]))
    db.collection("meta").document("sweep_universe").set(dict(games=[dict(uid="g1", poly_title="A vs B", home="A", away="B",
        league="L", outcomes=[dict(o=0, cond="cond1", token=YES)])]))


def go(db, ex, ts, ctl):
    ex.now = ts
    return live.run(ex_factory=lambda: ex, now=pd.Timestamp(ts, unit="s", tz="UTC"), db=db, control=ctl)


def check(cond, msg):
    assert cond, msg
    print("ok  ", msg)


db, ex = FakeDB(), FakeEx(cash=60.0)
ctl = dict(mode="live", budget_usd=50.0, shares_per_order=10.0, daily_loss_limit_usd=25.0)

# 1. observe: plans but sends nothing
paper(db, T0)
r = go(db, ex, T0 + 30, dict(ctl, mode="observe"))
check(not ex.calls and len(r["plan"]) == 2, "observe: 2 planned buys, nothing sent")

# 2. live: two post-only GTD buys, sized 10 shares, expiring <= 15 min
r = go(db, ex, T0 + 60, ctl)
buys = [c for c in ex.calls if c[0] == "limit"]
check(r["placed"] == 2 and all(c[2] == "BUY" and c[4] == 10 and c[5] is True for c in buys), "live: 2 post-only buys of 10 shares")
check(all(c[6] == T0 + 60 + 15 * 60 for c in buys), "buys expire after 15 minutes")
check({c[1] for c in buys} == {YES, NO}, "Yes token for side +1, No token for side -1")

# 3. next minute: nothing changes -> no churn
n = len(ex.calls)
r = go(db, ex, T0 + 120, ctl)
check(len(ex.calls) == n and r["placed"] == 0, "unchanged paper orders: no cancels, no re-placing")

# 4. paper moves the No price: that order is cancelled and replaced
paper(db, T0 + 300, L_no=0.26)
r = go(db, ex, T0 + 330, ctl)
check(r["cancelled"] == 1 and r["placed"] == 1, "price change: 1 cancel + 1 new buy")

# 5. a panic seller fills our No buy (10 shares @ 0.26)
no_buy = next(o for o in ex.orders.values() if o["token"] == NO and o["status"] == "LIVE")
ex.now = T0 + 400; ex.maker_fill(no_buy["id"], 10)
n5 = len(ex.calls)
r = go(db, ex, T0 + 420, ctl)
P = db.data["live_positions"]
check(len(P) == 1 and r["new_fills"] == 1, "fill recorded as one position")
p = next(iter(P.values()))
check(p["shares_bought"] == 10 and abs(p["cost"] - 2.6) < 1e-9, "position: 10 shares, cost $2.60")
sell = [c for c in ex.calls if c[0] == "limit" and c[2] == "SELL"]
check(len(sell) == 1 and sell[0][3] == 0.45 and sell[0][4] == 10 and sell[0][5] is False, "exit: GTC SELL 10 @ target 0.45")
check(not any(c[0] == "limit" and c[2] == "BUY" and c[1] == NO for c in ex.calls[n5:]), "the filled order is not re-quoted (cooldown)")

# 6. same trades again next minute: no duplicate fill/position
r = go(db, ex, T0 + 480, ctl)
check(len(db.data["live_positions"]) == 1 and r["new_fills"] == 0 and r["sells"] == 0, "re-reading old trades: no duplicates")

# 7. part of the exit fills (4 @ 0.57) -> sell order kept
sell_o = next(o for o in ex.orders.values() if o["side"] == "SELL" and o["status"] == "LIVE")
ex.now = T0 + 500; ex.maker_fill(sell_o["id"], 4)
r = go(db, ex, T0 + 540, ctl)
p = next(iter(db.data["live_positions"].values()))
check(p["shares_sold"] == 4 and r["sells"] == 0 and r["cancelled"] == 0, "partial exit: 4 sold, sell order kept")

# 8. rest fills -> closed, P&L = 10 * (0.45 - 0.26) = 1.90
ex.now = T0 + 600; ex.maker_fill(sell_o["id"], 6)
r = go(db, ex, T0 + 660, ctl)
p = next(iter(db.data["live_positions"].values()))
check(p["status"] == "closed" and abs(p["pnl"] - 1.9) < 1e-9, f"closed at target, P&L {p['pnl']}")
r = go(db, ex, T0 + 720, ctl)
check(len(db.data["live_positions"]) == 1, "closed position is not re-opened by old trades")

# 9. a new fill on the Yes side close to kickoff -> liquidated at kick-5 at not below mid-5c
yes_buy = next(o for o in ex.orders.values() if o["token"] == YES and o["status"] == "LIVE")
ex.now = KICK - 20 * 60; ex.maker_fill(yes_buy["id"], 10)
go(db, ex, KICK - 19 * 60, ctl)
ex.mid[YES] = 0.40
r = go(db, ex, KICK - 4 * 60, ctl)
fak = [c for c in ex.calls if c[0] == "fak"]
check(len(fak) == 1 and fak[0][2] == 10 and abs(fak[0][3] - 0.35) < 1e-9, "liquidation: FAK sell 10, floor mid-5c = 0.35")
r = go(db, ex, KICK - 3 * 60, ctl)
yp = [p for p in db.data["live_positions"].values() if p["token"] == YES][0]
fee = 10 * 0.05 * 0.35 * 0.65
check(yp["status"] == "closed" and abs(yp["pnl"] - (10 * 0.35 - fee - 3.0)) < 1e-3, f"liquidated P&L {yp['pnl']:.4f} incl. taker fee")
check(len([c for c in ex.calls if c[0] == "fak"]) == 1, "no second liquidation")

# 10. buys are not placed inside the last 14 minutes
n = len([c for c in ex.calls if c[0] == "limit" and c[2] == "BUY"])
paper(db, KICK - 12 * 60)
go(db, ex, KICK - 11 * 60, ctl)
check(len([c for c in ex.calls if c[0] == "limit" and c[2] == "BUY"]) == n, "no buys within 14 min of kickoff")

# 11. stale paper data -> no buys, existing buys cancelled
db2, ex2 = FakeDB(), FakeEx(cash=60.0)
paper(db2, T0); go(db2, ex2, T0 + 60, ctl)
r = go(db2, ex2, T0 + 60 + 9 * 60, ctl)
check(r["cancelled"] == 2 and "paper bot data" in " ".join(r["errors"]), "paper bot down: buys cancelled, none placed")

# 12. off: everything cancelled
paper(db2, T0 + 700); go(db2, ex2, T0 + 720, ctl)
r = go(db2, ex2, T0 + 780, dict(ctl, mode="off"))
check(not ex2.open_orders(), "off: all our orders cancelled")

# 13. failed trade -> position void, nothing to sell
db3, ex3 = FakeDB(), FakeEx(cash=60.0)
paper(db3, T0); go(db3, ex3, T0 + 60, ctl)
b = next(o for o in ex3.orders.values() if o["token"] == NO)
ex3.now = T0 + 100; tid = ex3.maker_fill(b["id"], 10)
go(db3, ex3, T0 + 120, ctl)
next(t for t in ex3.trades_ if t["id"] == tid)["status"] = "FAILED"
r = go(db3, ex3, T0 + 180, ctl)
p3 = next(iter(db3.data["live_positions"].values()))
check(p3["status"] == "void", "trade failed on-chain: position void")
check(all(o["status"] != "LIVE" or o["side"] != "SELL" for o in ex3.orders.values()), "its exit order is cancelled")

# 14. budget: $50, 10 shares/order; huge paper list gets cut to the budget
db4, ex4 = FakeDB(), FakeEx(cash=1000.0)
orders = [dict(uid="g1", o=0, s=-1 if i % 2 else 1, lvl="A", cond="cond1", fee_rate=0.05, kick_ts=KICK, c=0.5, L=0.30,
               T=0.5, wf=0.5, placed_ts=T0) for i in range(40)]
db4.collection("meta").document("sweep_state").set(dict(last_run=pd.Timestamp(T0, unit="s", tz="UTC").isoformat(), orders=orders))
db4.collection("meta").document("sweep_universe").set(dict(games=[dict(uid="g1", poly_title="A vs B", outcomes=[dict(o=0, cond="cond1", token=YES)])]))
r = go(db4, ex4, T0 + 30, dict(ctl, mode="observe"))
check(len(r["plan"]) >= 5 and sum(x["usd"] for x in r["plan"]) <= 50 + 1e-9, f"budget respected: ${sum(x['usd'] for x in r['plan']):.2f} of $50")

# 15. loss limit: a -$30 day switches to exit_only
db5, ex5 = FakeDB(), FakeEx()
db5.collection("live_positions").document("x").set(dict(status="closed", pnl=-30.0, token="9", closed_at=pd.Timestamp(T0, unit="s", tz="UTC").isoformat(), first_fill_ts=T0,
    buys={"a:1": dict(price=0.5, size=100, status="CONFIRMED")}, sells={"b:2": dict(price=0.2, size=100, status="CONFIRMED")}))
paper(db5, T0)
r = go(db5, ex5, T0 + 60, ctl)
check(db5.data["meta"]["live_control"]["mode"] == "exit_only" and r["placed"] == 0, "daily loss limit -> exit_only, no buys placed")

# 16. liquidation finds no buyers -> held through kickoff -> settled from the result
db6, ex6 = FakeDB(), FakeEx(cash=60.0)
paper(db6, T0); go(db6, ex6, T0 + 60, ctl)
b = next(o for o in ex6.orders.values() if o["token"] == NO)
ex6.now = KICK - 30 * 60; ex6.maker_fill(b["id"], 10)
go(db6, ex6, KICK - 29 * 60, ctl)
ex6.sell_now = lambda token, shares, min_price: dict(ok=False, code="fak_not_filled", msg="no bids")
go(db6, ex6, KICK - 4 * 60, ctl)
go(db6, ex6, KICK + 60, ctl)
p6 = next(iter(db6.data["live_positions"].values()))
check(p6["status"] == "held" and p6["held_shares"] == 10, "unsold at kickoff: held to the result")
_settle["j"] = [dict(closed=True, outcomePrices='["0", "1"]')]
go(db6, ex6, KICK + 2 * 3600 + 60, ctl)
p6 = next(iter(db6.data["live_positions"].values()))
check(p6["status"] == "settled" and abs(p6["pnl"] - (10 * 1.0 - 2.7)) < 1e-6, f"settled: 'No' won, P&L {p6['pnl']}")
_settle["j"] = []

# 17. orders we did not place (the owner's own, or anything unknown) are never touched
db7, ex7 = FakeDB(), FakeEx(cash=60.0)
paper(db7, T0); go(db7, ex7, T0 + 60, ctl)
ex7.orders["mine_by_hand"] = dict(id="mine_by_hand", token=NO, side="BUY", price=0.2, size=5, matched=0, status="LIVE", expires_ts=None, cond="c", created_ts=T0)
ex7.orders["other_mkt"] = dict(id="other_mkt", token="999", side="BUY", price=0.2, size=5, matched=0, status="LIVE", expires_ts=None, cond="c", created_ts=T0)
go(db7, ex7, T0 + 120, ctl); go(db7, ex7, T0 + 180, dict(ctl, mode="halt"))
check(ex7.orders["mine_by_hand"]["status"] == "LIVE" and ex7.orders["other_mkt"]["status"] == "LIVE",
      "owner's own orders untouched, even in our markets and in halt")

# 18. cancel fails -> nothing new is placed in that run
db8, ex8 = FakeDB(), FakeEx(cash=60.0)
paper(db8, T0); go(db8, ex8, T0 + 60, ctl)
paper(db8, T0 + 300, L_no=0.32)
def boom(ids): raise RuntimeError("503")
ex8.cancel = boom
n = len(ex8.calls)
r = go(db8, ex8, T0 + 330, ctl)
check(r["placed"] == 0 and len(ex8.calls) == n, "cancel failed: no new orders stacked")

def fresh(cash=60.0):
    d, e = FakeDB(), FakeEx(cash=cash); paper(d, T0); return d, e

# 19. a duplicate order for the same key (missed read) -> only one is kept
d, e = fresh(); go(d, e, T0 + 60, ctl)
first = next(o for o in e.orders.values() if o["token"] == YES)
e.orders["dup"] = dict(first, id="dup"); d.collection("live_orders").document("dup").set(d.data["live_orders"][first["id"]])
go(d, e, T0 + 120, ctl)
check(sum(1 for o in e.orders.values() if o["token"] == YES and o["status"] == "LIVE") == 1, "duplicate buy for one key: extra one cancelled")

# 20. liquidation without a mid price -> does not sell blind
d, e = fresh(); go(d, e, T0 + 60, ctl)
b = next(o for o in e.orders.values() if o["token"] == NO); e.now = KICK - 30 * 60; e.maker_fill(b["id"], 10)
go(d, e, KICK - 29 * 60, ctl); e.mid[NO] = None
r = go(d, e, KICK - 4 * 60, ctl)
check(not any(c[0] == "fak" for c in e.calls) and "no mid price" in " ".join(r["errors"]), "no mid at kick-5: no blind FAK")

# 21. off with an open position: buys cancelled, but the position is still sold before kickoff
d, e = fresh(); go(d, e, T0 + 60, ctl)
b = next(o for o in e.orders.values() if o["token"] == NO); e.now = KICK - 30 * 60; e.maker_fill(b["id"], 10)
go(d, e, KICK - 29 * 60, ctl)
r = go(d, e, KICK - 20 * 60, dict(ctl, mode="off"))
check(not any(o["side"] == "BUY" for o in e.open_orders()), "off: our buys cancelled")
check(any(o["side"] == "SELL" for o in e.open_orders()), "off: the exit sell stays")
go(d, e, KICK - 4 * 60, dict(ctl, mode="off"))
check(any(c[0] == "fak" for c in e.calls), "off: still sold before kickoff")

# 22. halt: every order of ours cancelled (sells too), nothing sent
d, e = fresh(); go(d, e, T0 + 60, ctl)
b = next(o for o in e.orders.values() if o["token"] == NO); e.now = T0 + 100; e.maker_fill(b["id"], 10)
go(d, e, T0 + 120, ctl); n = len([c for c in e.calls if c[0] in ("limit", "fak")])
go(d, e, T0 + 180, dict(ctl, mode="halt"))
check(not e.open_orders() and len([c for c in e.calls if c[0] in ("limit", "fak")]) == n, "halt: all ours cancelled, nothing new")

# 23. Polymarket's start time is 20 min earlier than Winner's -> no buys (times disagree)
START["ts"] = KICK - 20 * 60
d, e = fresh(); r = go(d, e, T0 + 60, ctl)
check(r["placed"] == 0 and r["skipped"].get("kickoff times disagree") == 2, "kickoff mismatch: no buys")
START["ts"] = KICK - 10 * 60
d, e = fresh(); r = go(d, e, KICK - 25 * 60, ctl)
check(all(c[6] <= KICK - 10 * 60 - 10 * 60 for c in e.calls if c[0] == "limit"), "earlier Polymarket start: expiry uses it")
START["ts"] = None

# 24. price fell since the paper run -> the paper bid is too close now -> skipped
d, e = fresh(); e.mid[YES] = 0.45
r = go(d, e, T0 + 60, ctl)
check(r["skipped"].get("price moved since the paper run") == 1 and r["placed"] == 1, "stale paper price: that bid skipped")

# 25. gamma down -> no buys, but exits still run
d, e = fresh(); go(d, e, T0 + 60, ctl)
b = next(o for o in e.orders.values() if o["token"] == NO); e.now = KICK - 30 * 60; e.maker_fill(b["id"], 10)
go(d, e, KICK - 29 * 60, ctl)
mm = live.market_meta
def down(*a): raise RuntimeError("gamma 502")
live.market_meta = down
paper(d, KICK - 5 * 60)          # fresh paper data, so the bot does try to fetch market data
r = go(d, e, KICK - 4 * 60, ctl)
live.market_meta = mm
check(any(c[0] == "fak" for c in e.calls) and "market data unavailable" in " ".join(r["errors"]), "gamma down: no buys, liquidation still done")

# 26. a 3-share fill (under the 5-share minimum) is still sold before kickoff
d, e = fresh(); go(d, e, T0 + 60, ctl)
b = next(o for o in e.orders.values() if o["token"] == NO); e.now = KICK - 30 * 60; e.maker_fill(b["id"], 3)
go(d, e, KICK - 29 * 60, ctl); go(d, e, KICK - 4 * 60, ctl)
check(any(c[0] == "fak" and c[2] == 3 for c in e.calls), "small fill: FAK-sold at kick-5")

# 27. a sale that fails on-chain re-opens the position
d, e = fresh(); go(d, e, T0 + 60, ctl)
b = next(o for o in e.orders.values() if o["token"] == NO); e.now = T0 + 100; e.maker_fill(b["id"], 10)
go(d, e, T0 + 120, ctl)
so = next(o for o in e.orders.values() if o["side"] == "SELL" and o["status"] == "LIVE")
e.now = T0 + 130; tid = e.maker_fill(so["id"], 10); go(d, e, T0 + 180, ctl)
p = next(iter(d.data["live_positions"].values())); check(p["status"] == "closed", "sold -> closed")
next(t for t in e.trades_ if t["id"] == tid)["status"] = "FAILED"
go(d, e, T0 + 240, ctl)
p = next(iter(d.data["live_positions"].values()))
check(p["status"] == "open" and p["held_shares"] == 10, "sale failed on-chain -> position re-opened with 10 shares")

# 28. taker sale priced from the buyers we hit, not our limit
d, e = fresh(); go(d, e, T0 + 60, ctl)
b = next(o for o in e.orders.values() if o["token"] == NO); e.now = KICK - 30 * 60; e.maker_fill(b["id"], 10)
go(d, e, KICK - 29 * 60, ctl); e.liq_px = 0.42
go(d, e, KICK - 4 * 60, ctl); go(d, e, KICK - 3 * 60, ctl)
p = next(iter(d.data["live_positions"].values()))
check(abs(p["proceeds"] - (10 * 0.42 - 10 * 0.05 * 0.42 * 0.58)) < 1e-3, f"liquidation proceeds at the real 42c, not the 40c floor ({p['proceeds']})")

# 29. registering an order fails -> it is cancelled at once
d, e = fresh()
orig = live.ORD_COL
class BadDB(FakeDB):
    def collection(self, n):
        if n == "live_orders" and getattr(self, "fail", False):
            class C(Coll):
                def document(s2, id):
                    class D(Doc):
                        def set(s3, d, merge=False): raise RuntimeError("firestore down")
                    return D(s2.s, id)
            return C(self.data.setdefault(n, {}))
        return super().collection(n)
d = BadDB(); paper(d, T0); d.fail = True
r = go(d, e, T0 + 60, ctl)
check(r["placed"] == 0 and not e.open_orders(), "registration failed: order cancelled right away")

# 30. placement timed out but the order exists -> adopted next run, its fill recorded
d, e = fresh()
real = e.place_limit
def timeout_once(*a, **k):
    r = real(*a, **k); e.place_limit = real
    return dict(ok=False, code="transport", msg="timeout", unknown=True)
e.place_limit = timeout_once
go(d, e, T0 + 60, ctl)
lost = next(iter(e.orders.values()))
e.now = T0 + 100; e.maker_fill(lost["id"], 10)
r = go(d, e, T0 + 120, ctl)
check(r["adopted"] == 1 and len(d.data.get("live_positions", {})) == 1, "timed-out order adopted, its fill recorded")


# 31. registration fails AND the cancel is refused (it filled in that second) -> registered later, fill recorded
d = BadDB(); e = FakeEx(cash=60.0); paper(d, T0); d.fail = True
real_cancel = e.cancel
def refuse(ids):
    for i in ids:
        e.now = T0 + 61; e.maker_fill(i, e.orders[i]["size"])          # filled before the cancel arrived
    return [], {i: "order already matched" for i in ids}
e.cancel = refuse
go(d, e, T0 + 60, ctl)
d.fail = False; e.cancel = real_cancel
r = go(d, e, T0 + 120, ctl)
check(len(d.data.get("live_positions", {})) == 2 and r["new_fills"] == 2, "unregistered-but-filled orders: registered next run, fills recorded")

# 32. a liquidation whose trade is not listed yet is NOT repeated (it would sell the owner's shares)
d, e = fresh(); go(d, e, T0 + 60, ctl)
b = next(o for o in e.orders.values() if o["token"] == NO); e.now = KICK - 30 * 60; e.maker_fill(b["id"], 10)
go(d, e, KICK - 29 * 60, ctl)
real_sell = e.sell_now
def silent_fak(token, shares, min_price):
    r = real_sell(token, shares, min_price); e.trades_.pop()       # filled, but the trade list lags
    return r
e.sell_now = silent_fak
go(d, e, KICK - 4 * 60, ctl); go(d, e, KICK - 3 * 60, ctl); go(d, e, KICK - 2 * 60, ctl)
check(len([c for c in e.calls if c[0] == "fak"]) == 1, "lagging trade list: liquidation not repeated")

# 33. part of the target sell fills between the trade read and the cancel -> replacement is smaller
d, e = fresh(); go(d, e, T0 + 60, ctl)
bs = [o for o in e.orders.values() if o["side"] == "BUY"]
e.now = T0 + 100; e.maker_fill(bs[0]["id"], 10)
go(d, e, T0 + 120, ctl)
so = next(o for o in e.orders.values() if o["side"] == "SELL" and o["status"] == "LIVE")
# the second level of the same token fills (more shares -> sell order must be replaced); 4 of the old sell fill unseen
yes_or_no = bs[0]["token"]
paper(d, T0 + 300, L_yes=0.29, L_no=0.26) if yes_or_no == YES else paper(d, T0 + 300, L_yes=0.30, L_no=0.26)
nb = next((o for o in e.orders.values() if o["side"] == "BUY" and o["token"] == yes_or_no and o["status"] == "LIVE"), None)
real_cancel = e.cancel
def cancel_after_fill(ids):
    if so["id"] in ids and so["matched"] == 0:
        so["matched"] = 4.0                                         # sold 4, trade not listed yet
    return real_cancel(ids)
e.cancel = cancel_after_fill
d.data["live_positions"][next(iter(d.data["live_positions"]))]["buys"]["x:extra"] = dict(price=0.3, size=5, ts=T0 + 200, order_id="extra", status="MATCHED")
go(d, e, T0 + 330, ctl)
new_sells = [c for c in e.calls if c[0] == "limit" and c[2] == "SELL"]
check(new_sells[-1][4] == 11, f"replacement sell sized 15 - 4 unseen = 11 (got {new_sells[-1][4]})")
e.cancel = real_cancel

# 34. a crash after placing (final state never written) + switch to off -> still logs in and records the fill
d, e = fresh()
class CrashAtEnd(Exception): pass
orig_set = Doc.set
def crash_on_full_state(self, dd, merge=False):
    if self.id == "live_state" and not merge and CRASH["on"]:
        raise CrashAtEnd()
    return orig_set(self, dd, merge)
CRASH = {"on": True}; Doc.set = crash_on_full_state
try:
    go(d, e, T0 + 60, ctl)
except CrashAtEnd:
    pass
Doc.set = orig_set
b = next(o for o in e.orders.values() if o["token"] == NO); e.now = T0 + 100; e.maker_fill(b["id"], 10)
live_run = live.run
r = live.run(ex_factory=None, now=pd.Timestamp(T0 + 120, unit="s", tz="UTC"), db=d, control=dict(ctl, mode="off")) if False else None
# the idle shortcut only applies without ex_factory; emulate production: get_exchange -> our fake
live.get_exchange = lambda: e
e.now = T0 + 120
r = live.run(now=pd.Timestamp(T0 + 120, unit="s", tz="UTC"), db=d, control=dict(ctl, mode="off"))
check(r["new_fills"] == 1, "crash before saving state, then off: fill still recorded (had_orders written at placement)")

print("\nall checks passed")
