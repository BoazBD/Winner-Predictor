"""s01: find games whose DRAW traded at >= 90c before kickoff (the signature of a cancellation / postponement or a
known outcome). Universe: every closed soccer draw market that paid Yes, Jun 2026 - Dec 2026 (sweep_wide catalogue +
an extra catalogue of Nov 19 - Dec 6). Draw price path from CLOB prices-history (fidelity 1) over the 12 h before kickoff.
Output: data/draw_paths.parquet (one row per market: max pre-kick price, first time >= 0.9, price 60/30 min before it)."""
import os, sys, json, time, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests

HERE = os.path.dirname(os.path.abspath(__file__))
PH = "https://clob.polymarket.com/prices-history"
_lock = threading.Lock(); _next = [time.time()]; _loc = threading.local()


def get(params):
    if not hasattr(_loc, "s"):
        _loc.s = requests.Session()
    for i in range(6):
        with _lock:
            now = time.time(); t = max(now, _next[0]); _next[0] = t + 1 / 5.0
        if t > now:
            time.sleep(t - now)
        try:
            r = _loc.s.get(PH, params=params, timeout=30)
            if r.status_code == 200:
                return r.json().get("history") or []
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    return None


def one(r):
    k = int(r.kick_ts)
    h = get(dict(market=r.tok0, startTs=k - 12 * 3600, endTs=k, fidelity=1))
    if h is None:
        return None
    if not h:
        return dict(cond=r.cond, n=0)
    t = np.array([x["t"] for x in h]); p = np.array([float(x["p"]) for x in h])
    pre = t < k
    if not pre.any():
        return dict(cond=r.cond, n=0)
    t, p = t[pre], p[pre]
    out = dict(cond=r.cond, n=len(p), pmax=p.max(), p_first=p[0], p_last=p[-1])
    hit = np.flatnonzero(p >= 0.9)
    if len(hit):
        i = hit[0]; th = int(t[i])
        out.update(t90=th, mins_before_kick=(k - th) / 60,
                   p_60=float(p[np.searchsorted(t, th - 3600, side="right") - 1]) if t[0] <= th - 3600 else np.nan,
                   p_30=float(p[np.searchsorted(t, th - 1800, side="right") - 1]) if t[0] <= th - 1800 else np.nan,
                   p_10=float(p[np.searchsorted(t, th - 600, side="right") - 1]) if t[0] <= th - 600 else np.nan)
    return out


if __name__ == "__main__":
    a = pd.read_parquet(os.path.join(HERE, "..", "sweep_wide", "data", "markets.parquet"))
    b = pd.read_parquet(os.path.join(HERE, "data", "markets_late.parquet"))
    m = pd.concat([a, b]).drop_duplicates("cond")
    m = m[m.group.fillna("").str.lower().str.startswith("draw") & (m.res0 == 1)]
    m.to_parquet(os.path.join(HERE, "data", "draw_markets.parquet"))
    print("draw markets that paid:", len(m), flush=True)
    rows = []
    with ThreadPoolExecutor(5) as ex:
        for i, r in enumerate(ex.map(one, m.itertuples())):
            if r: rows.append(r)
            if i % 500 == 0: print(i, flush=True)
    d = pd.DataFrame(rows).merge(m[["cond", "event_id", "slug", "title", "series", "start", "kick_ts", "volume"]], on="cond")
    d.to_parquet(os.path.join(HERE, "data", "draw_paths.parquet"))
    print("done; draw >= 90c before kickoff:", d.t90.notna().sum())
