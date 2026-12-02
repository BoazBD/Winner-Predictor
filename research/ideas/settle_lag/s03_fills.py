"""s03: turn data/post.parquet into one row per real fill (maker row joined to its taker), in Yes terms of one market.

For a maker row on token X of market (event, k) with its taker in the same market:
  ypx      = Yes-equivalent price of the fill (price if X is Yes else 1 - price), 4 dp
  size     = shares of the fill (maker row size)
  lift     = True when the taker was BUYING Yes-equivalent (taker BUY Yes or taker SELL No); False = taker selling Yes-eq
  maker / taker wallets, maker_long_yes (maker ends longer Yes)
Joined with Gamma payout (pay_yes) and times. Output data/fills.parquet.
Maker rows whose taker is in a different market (neg-risk cross matches) are dropped (counted).
"""
import os
import duckdb

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")


def main():
    con = duckdb.connect(); con.execute("SET threads TO 6")
    con.execute(f"CREATE VIEW p AS SELECT * FROM '{D}/post.parquet'")
    q = f"""
    WITH t AS (SELECT fileno, tx, event_id, k, is_yes, side, wallet FROM p WHERE taker),
         m AS (SELECT * FROM p WHERE NOT taker)
    SELECT m.event_id, m.k, m.ts, m.rel_min,
           round(CASE WHEN m.is_yes THEN m.price ELSE 1 - m.price END, 4) AS ypx,
           m.size::FLOAT AS size,
           ((t.is_yes AND t.side = 'BUY') OR (NOT t.is_yes AND t.side = 'SELL')) AS lift,
           ((m.is_yes AND m.side = 'BUY') OR (NOT m.is_yes AND m.side = 'SELL')) AS maker_long_yes,
           m.is_yes AS maker_tok_yes, t.is_yes AS taker_tok_yes,
           m.wallet AS maker, t.wallet AS taker, m.fileno, m.tx
    FROM m JOIN t ON m.fileno = t.fileno AND m.tx = t.tx AND m.event_id = t.event_id AND m.k = t.k
    """
    con.execute(f"COPY ({q}) TO '{D}/fills.parquet' (FORMAT PARQUET)")
    print(con.execute(f"SELECT count(*), sum(size), count(DISTINCT event_id) FROM '{D}/fills.parquet'").fetchall())
    print("maker rows total", con.execute("SELECT count(*) FROM p WHERE NOT taker").fetchall())


if __name__ == "__main__":
    main()
