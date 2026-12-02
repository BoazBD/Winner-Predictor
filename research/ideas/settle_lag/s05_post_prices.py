"""s05: prices and volume of the WINNING side after the game is over.

Winning side of a market = the token that paid $1 (Yes of the winner market, No of the two loser markets).
wcp = fill price in winning-side terms. buyer_taker = the taker was buying the winning side (lifting an ask, pays fee);
otherwise a taker sold the winning side into a resting bid (a maker bought it: the trade a resting bid catches).
'pie' = (1 - wcp) * shares = what the buyers of those shares make at settlement.
Clock: minutes since Gamma finishedTimestamp (events that have it) and minutes since the hindsight decided time t_dec.
Outputs out/post_price_volume.csv, out/pie_by_month.csv.
"""
import os
import duckdb, pandas as pd, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data"); O = os.path.join(HERE, "out")


def main():
    con = duckdb.connect()
    con.execute(f"CREATE VIEW mk AS SELECT * FROM '{D}/markets_k.parquet'")
    con.execute(f"CREATE VIEW tl AS SELECT * FROM '{D}/timeline.parquet'")
    f = con.execute(f"""
      SELECT f.event_id, f.k, f.ts, f.size, f.maker, f.taker,
             CASE WHEN mk.pay_yes = 1 THEN f.ypx ELSE round(1 - f.ypx, 4) END AS wcp,
             CASE WHEN mk.pay_yes = 1 THEN f.lift ELSE NOT f.lift END AS buyer_taker,
             mk.pay_yes, tl.finished, tl.t_dec, tl.closed, tl.kick
      FROM '{D}/fills.parquet' f JOIN mk USING (event_id, k) JOIN tl USING (event_id)
      WHERE f.ts >= tl.t_dec - 1800""").df()
    f["wcp"] = f.wcp.round(4)
    f.to_parquet(os.path.join(D, "post_win.parquet"))
    lv = pd.cut(f.wcp, [0, .9, .97, .98, .99, .995, .9985, .99901, 1.0001], right=False,
                labels=["<0.90", "0.90-0.97", "0.97-0.98", "0.98-0.99", "0.99-0.995", "0.995-0.998", "0.999", "1.0"])
    out = []
    for clock in ["finished", "t_dec"]:
        g = f[f[clock].notna()].copy()
        g["mins"] = (g.ts - g[clock]) / 60
        g["bin"] = pd.cut(g.mins, [-30, -10, 0, 5, 15, 30, 60, 120, 240, 1e6], right=False,
                          labels=["-30..-10", "-10..0", "0-5", "5-15", "15-30", "30-60", "60-120", "120-240", "240+"])
        g["lv"] = lv[g.index]
        g["pie"] = (1 - g.wcp) * g["size"]
        g["usd"] = g.wcp * g["size"]
        t = g.groupby(["bin", "lv", "buyer_taker"], observed=True).agg(sh=("size", "sum"), usd=("usd", "sum"),
                                                                      pie=("pie", "sum"), n=("size", "size"))
        t["clock"] = clock; out.append(t.reset_index())
        n_ev = g.event_id.nunique()
        piv = g[g.mins >= 0].pivot_table(index="bin", columns="lv", values="size", aggfunc="sum", observed=True) / n_ev
        print(f"\n== clock {clock}: {n_ev} events; winning-side shares per game by minutes after end x price ==")
        print(piv.round(0).to_string())
        piv2 = g[g.mins >= 0].pivot_table(index="bin", columns="buyer_taker", values="pie", aggfunc="sum", observed=True) / n_ev
        print("pie $ per game (False = taker SOLD winner into a bid = maker's profit; True = taker lifted an ask)")
        print(piv2.round(2).to_string())
    pd.concat(out).to_csv(os.path.join(O, "post_price_volume.csv"), index=False)
    # whole-market pie per month after the hindsight decided time, excluding 0.999+ (fully competed)
    g = f[f.ts >= f.t_dec].copy(); g["pie"] = (1 - g.wcp) * g["size"]
    g["m"] = pd.to_datetime(g.kick, unit="s").dt.to_period("M")
    g["lv"] = lv[g.index]
    p = g.pivot_table(index="m", columns="lv", values="pie", aggfunc="sum", observed=True).round(0)
    p["events"] = g.groupby("m").event_id.nunique()
    print("\n== pie $ per month after decided, by price level (all buyers) ==\n", p.to_string())
    p.to_csv(os.path.join(O, "pie_by_month.csv"))


if __name__ == "__main__":
    main()
