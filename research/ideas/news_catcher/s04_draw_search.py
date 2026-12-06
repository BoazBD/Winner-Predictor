"""s04: is there ANY version of the draw-insider rule that works? Searches thresholds and filters on TRAIN
(kickoff < 2026-07-01) only, then reports the chosen rules on VAL (Jul-Sep) and TEST (Oct 1 - Nov 18) untouched.
Bet: $1 of the draw at the last price + 1c, taker fee, held to the result. First signal per game.
Filters: draw bought in 15/30 min (N), buy/sell ratio, draw price band, favourite strength, minutes to kickoff,
game volume, the buying as a share of the game's total volume, league tier, league (Winner league name)."""
import os, itertools
import duckdb, numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
S = pd.read_parquet(os.path.join(HERE, "data", "draw_slots.parquet"))
c = duckdb.connect()
meta = c.sql("""select unique_id uid, any_value(tier) tier, any_value(poly_volume) vol from
                '../../wallets/data/trades_marked.parquet' group by 1""").df().set_index("uid")
lg = pd.read_parquet("../../lead_lag/data/matches.parquet", columns=["unique_id", "league"]).drop_duplicates("unique_id").set_index("unique_id").league
S["tier"] = S.uid.map(meta.tier); S["vol"] = S.uid.map(meta.vol); S["league"] = S.uid.map(lg)
f = lambda p: 0.05 * p * (1 - p)
e = np.minimum(S.pd + 0.01, 0.99); S["ret"] = (S.won_draw - e - f(e)) / (e + f(e))
S["fav"] = S[["p0", "p2"]].max(axis=1)
MON = {0: 10.0, 1: 3.0, 2: 1.6}


def run(q):
    x = S[q].sort_values("m", ascending=False).drop_duplicates("uid")
    out = {}
    for p in (0, 1, 2):
        z = x[x.per == p]
        out[p] = (len(z), z.ret.mean() if len(z) else np.nan)
    return out


cands = []
Ws, Ns, Rs = (15, 30), (1000, 2000, 3000, 5000, 10000, 20000), (1, 2, 4, 10)
price = {"any": (0, .9), "<25c": (0, .25), "25-35c": (.25, .35), ">35c": (.35, .9)}
favs = {"any": (0, 1), "fav<50c": (0, .5), "fav50-70c": (.5, .7), "fav>70c": (.7, 1)}
mins = {"any": (0, 999), "<60m": (0, 60), "60-120m": (60, 120), ">120m": (120, 999)}
vols = {"any": (0, 1e12), "vol<50k": (0, 5e4), "vol50-500k": (5e4, 5e5), "vol>500k": (5e5, 1e12)}
share = {"any": 0, "buy>=2%vol": 0.02, "buy>=5%vol": 0.05}
for W, N, R in itertools.product(Ws, Ns, Rs):
    base = (S[f"b{W}"] >= N) & (S[f"b{W}"] >= R * S[f"s{W}"])
    for (pk, (pa, pb)), (fk, (fa, fb)), (mk, (ma, mb)), (vk, (va, vb)), (sk, sh) in itertools.product(
            price.items(), favs.items(), mins.items(), vols.items(), share.items()):
        if sum(k != "any" for k in (pk, fk, mk, vk, sk)) > 2:         # at most two extra filters at once
            continue
        q = base & S.pd.between(pa, pb) & S.fav.between(fa, fb) & S.m.between(ma, mb - 1e-9) & S.vol.between(va, vb) \
            & (S[f"b{W}"] >= sh * S.vol)
        r = run(q)
        cands.append(dict(W=W, N=N, R=R, price=pk, fav=fk, mins=mk, vol=vk, share=sk,
                          n0=r[0][0], r0=r[0][1], n1=r[1][0], r1=r[1][1], n2=r[2][0], r2=r[2][1]))
C = pd.DataFrame(cands)
C.to_parquet(os.path.join(HERE, "data", "draw_search.parquet"))
print("rules tried:", len(C))
ok = C[C.n0 >= 40]
print("train-positive rules (n0>=40):", (ok.r0 > 0).sum(), "of", len(ok))
best = ok.sort_values("r0", ascending=False).head(15)
pd.set_option("display.width", 250)
print("\nTOP 15 BY TRAIN (chosen without looking at val/test):")
print(best.assign(r0=lambda d: (100 * d.r0).round(1), r1=lambda d: (100 * d.r1).round(1), r2=lambda d: (100 * d.r2).round(1)).to_string(index=False))
pos = ok[ok.r0 > 0]
both = pos[(pos.n1 >= 10) & (pos.r1 > 0) & (pos.n2 >= 5) & (pos.r2 > 0)]
print(f"\nOf {len(pos)} train-positive rules, {len(both)} were also positive in BOTH val and test.")
# a null check: shuffle results within period and repeat the train->val/test survival count
rng = np.random.default_rng(0)
# leagues and tiers on their own, all draw-buying signals ($2k / 30 min, 2x)
x = S[(S.b30 >= 2000) & (S.b30 >= 2 * S.s30)].sort_values("m", ascending=False).drop_duplicates("uid")
for col in ("tier", "league"):
    g = x.groupby([col, "per"]).ret.agg(["size", "mean"]).unstack("per")
    g.columns = [f"{a}{b}" for a, b in g.columns]
    g = g[g.get("size0", 0) >= 15].sort_values("mean0", ascending=False)
    print(f"\nBy {col} ($2k+ draw buying in 30 min; n and mean return per period):")
    print((g.assign(**{k: (100 * g[k]).round(0) for k in g.columns if k.startswith("mean")})).head(12).to_string())
