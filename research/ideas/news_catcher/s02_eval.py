"""s02: evaluate 'follow the buying wave' rules on data/slots.parquet. First qualifying slot per (game, outcome);
buy at the price buyers actually paid in the next 3 minutes (else last price + 1c), pay the taker fee, hold to the
result. Periods by kickoff: train < 2026-07-01, val Jul-Sep, test Oct 1 - Nov 18."""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
S = pd.read_parquet(os.path.join(HERE, "data", "slots.parquet"))
G = pd.read_parquet(os.path.join(HERE, "data", "games.parquet")).set_index("uid")
S["kick"] = S.uid.map(G.kick_ts)
S["per"] = np.select([S.kick < pd.Timestamp("2026-07-01").timestamp(), S.kick < pd.Timestamp("2026-10-01").timestamp()], [0, 1], 2)
S["vol"] = S.uid.map(G.vol)
S["e"] = np.where(S.entry.notna(), np.maximum(S.entry, S.p), S.p + 0.01).round(4)
S["fee"] = 0.05 * S.e * (1 - S.e)
S["ret"] = (S.won - S.e - S.fee) / (S.e + S.fee)
for W in (15, 30, 60):
    S[f"mv{W}"] = S.p - S[f"p{W}"]
MON = {0: 10.0, 1: 3.0, 2: 1.6}


def rule(q, first=True):
    x = S.query(q) if q else S
    if first:
        x = x.sort_values("m", ascending=False).drop_duplicates(["uid", "k"])
    return x


def stats(x, stake=100.0):
    r = {}
    for p in (0, 1, 2):
        z = x[x.per == p]
        n = len(z)
        r[p] = (n, round(n / MON[p], 1), round(100 * z.ret.mean(), 1) if n else None,
                round(stake * z.ret.sum() / MON[p]) if n else 0)
    return r


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    print("calibration (every slot, no rule):", stats(rule("", first=False)))
    rows = []
    for kk in ("k==1", "k!=1", "k>=0"):
        for W in (15, 30):
            for N in (1000, 2000, 5000, 10000, 20000):
                for M in (0.0, 0.05, 0.10, 0.15, 0.20):
                    for cap in (0.80, 0.95):
                        q = f"{kk} and b{W} >= {N} and b{W} >= 2 * s{W} and mv{W if W != 15 else 15} >= {M} and p <= {cap} and m <= 180"
                        x = rule(q)
                        st = stats(x)
                        rows.append(dict(k=kk, W=W, N=N, M=M, cap=cap, **{f"n{p}": st[p][0] for p in st},
                                         **{f"ret{p}": st[p][2] for p in st}, **{f"usd{p}": st[p][3] for p in st}))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(HERE, "data", "grid.csv"), index=False)
    print(R.sort_values("ret0", ascending=False).head(25).to_string())
    print(R[(R.n0 >= 30)].sort_values("ret0", ascending=False).head(25).to_string())
