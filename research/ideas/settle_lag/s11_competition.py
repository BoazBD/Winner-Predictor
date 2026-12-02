"""s11: who buys the winning side after the final whistle (Gamma finishedTimestamp), at what prices, how concentrated.

Buyer of a fill = the maker when a taker SOLD the winning side (resting bid), or the taker when it lifted an ask.
Per buyer wallet: shares, $ cost, pie (= $1 - price, their profit at settlement), games covered, median price.
Also how quickly after the finish each wallet's first buy comes (speed race), by period.
Output out/competition_wallets.csv. Wallet addresses are public on-chain identifiers; only prefixes are printed.
"""
import os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data"); O = os.path.join(HERE, "out")


def main():
    f = pd.read_parquet(os.path.join(D, "post_win.parquet"))
    f = f[f.finished.notna() & (f.ts >= f.finished) & (f.ts < f.closed)].copy()
    f["buyer"] = np.where(f.buyer_taker, f.taker, f.maker)
    f["as_maker"] = ~f.buyer_taker
    f["pie"] = (1 - f.wcp) * f["size"]; f["usd"] = f.wcp * f["size"]
    f["period"] = np.select([pd.to_datetime(f.kick, unit="s") < "2026-07-01",
                             pd.to_datetime(f.kick, unit="s") < "2026-10-01"], ["train", "val"], "test")
    f["mins"] = (f.ts - f.finished) / 60
    hi = f[f.wcp >= 0.99]
    print("post-finish buys of the winning side at >= 0.99:", f"{hi['size'].sum():,.0f} shares, ${hi.pie.sum():,.0f} pie,",
          f"{hi.buyer.nunique():,} wallets, {hi.event_id.nunique():,} games; maker share of shares",
          round(hi[hi.as_maker]['size'].sum() / hi['size'].sum(), 3))
    w = hi.groupby("buyer").agg(sh=("size", "sum"), usd=("usd", "sum"), pie=("pie", "sum"), games=("event_id", "nunique"),
                                maker_share=("as_maker", "mean"), med_px=("wcp", "median"), med_min=("mins", "median"))
    w = w.sort_values("pie", ascending=False)
    w["pie_share"] = w.pie / w.pie.sum(); w["sh_share"] = w.sh / w.sh.sum()
    print("top-10 wallets' share of pie:", round(w.pie_share.head(10).sum(), 3), " of shares:",
          round(w.sh_share.head(10).sum(), 3), "; wallets with >= 100 games:", int((w.games >= 100).sum()))
    out = w.head(15).copy(); out.index = [x[:8] + ".." for x in out.index]
    pd.set_option("display.width", 250)
    print(out.round(4).to_string())
    w.to_csv(os.path.join(O, "competition_wallets.csv"))
    # by period: wallets that do this systematically, prices obtained
    for per, g in hi.groupby("period"):
        ww = g.groupby("buyer").agg(games=("event_id", "nunique"), pie=("pie", "sum"))
        print(per, "games", g.event_id.nunique(), "buyer wallets", len(ww), ">=50 games:", int((ww.games >= 50).sum()),
              "top5 pie share", round(ww.pie.nlargest(5).sum() / ww.pie.sum(), 3),
              "vwap", round(float((g.wcp * g['size']).sum() / g['size'].sum()), 5),
              "share of shares at 0.999", round(float(g[g.wcp >= 0.999]['size'].sum() / g['size'].sum()), 3))
    # pie per game and per month after the finish, by price band, all buyers
    f["band"] = pd.cut(f.wcp, [0, .99, .995, .9985, 1.01], right=False, labels=["<0.99", "0.99-0.995", "0.995-0.998", "0.999"])
    t = f.groupby(["period", "band"], observed=True).agg(sh=("size", "sum"), pie=("pie", "sum"), games=("event_id", "nunique"))
    print(t.round(0).to_string())


if __name__ == "__main__":
    main()
