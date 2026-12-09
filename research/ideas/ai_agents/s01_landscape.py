"""Live landscape: which open Polymarket markets could an AI agent work on? Counts by theme + negRisk sum check."""
import requests, json, re, collections, time
S = requests.Session(); G = "https://gamma-api.polymarket.com/events"
evs, off = [], 0
while off < 6000:
    j = S.get(G, params=dict(active="true", closed="false", limit=500, offset=off), timeout=30).json()
    if not isinstance(j, list) or not j: break
    evs += j; off += 500
themes = dict(weather=r"temperature|°F|°C|rain|snow|hurricane", mentions=r"\bsay\b|mention|tweets?\b|post .* times",
              econ=r"CPI|Fed |rate cut|jobs report|unemployment|GDP|inflation", crypto=r"Bitcoin|Ethereum|Solana|XRP|price of",
              politics=r"election|president|senate|prime minister|out before|nominee", sports=r" vs\.? |win on|FIFA|NBA|NFL|UFC|Premier")
cnt, vol = collections.Counter(), collections.Counter()
arb = []
for e in evs:
    t = e.get("title") or ""
    th = next((k for k, p in themes.items() if re.search(p, t, re.I)), "other")
    cnt[th] += 1; vol[th] += float(e.get("volume24hr") or 0)
    ms = [m for m in e.get("markets") or [] if m.get("active") and not m.get("closed")]
    if e.get("negRisk") and len(ms) >= 3:
        asks = [float(m.get("bestAsk") or 0) for m in ms]
        if all(a > 0 for a in asks):
            s = sum(asks)
            if s < 0.995: arb.append((round(s, 3), len(ms), t[:70]))
print("events", len(evs))
for k in cnt: print(f"{k:9s} events {cnt[k]:5d}  24h volume ${vol[k]/1e6:7.1f}M")
print("negRisk events with sum of Yes asks < 99.5c:", len(arb))
for a in sorted(arb)[:15]: print(a)
