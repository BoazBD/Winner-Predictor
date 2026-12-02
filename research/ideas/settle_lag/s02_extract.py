"""s02: pull every trade row from minute 45 after kickoff onwards out of research/wallets/cache/trades (local, no API).

Each raw row = one wallet's own side of one fill; the first row (lowest seq) of each tx inside a file is the taker.
Output data/post.parquet: event_id, k, is_yes, token, wallet, side, price (4dp), size, ts, rel_min, taker, tx, fileno.
"""
import os, json, glob
import duckdb, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
W = os.path.join(HERE, "..", "..", "wallets", "cache", "trades")
D = os.path.join(HERE, "data")


def main():
    tm = json.load(open(os.path.join(HERE, "..", "..", "scalp", "data", "tokmap.json")))
    tk = pd.DataFrame([(t, str(v[0]), int(v[1]), bool(v[2]), float(v[3])) for t, v in tm.items()],
                      columns=["token", "event_id", "k", "is_yes", "start"])
    con = duckdb.connect()
    con.register("tk", tk)
    con.execute("SET threads TO 6")
    q = f"""
    WITH r AS (
      SELECT *, regexp_extract(filename, '(\\d+)\\.parquet', 1)::INT AS fileno,
             row_number() OVER (PARTITION BY filename, tx ORDER BY seq) = 1 AS taker
      FROM read_parquet('{W}/*.parquet', filename=true)
    )
    SELECT tk.event_id, tk.k, tk.is_yes, r.token, r.wallet, r.side, round(r.price, 4) AS price, r.size, r.ts,
           ((r.ts - tk.start) / 60.0)::FLOAT AS rel_min, r.taker, r.tx, r.fileno, r.seq
    FROM r JOIN tk ON r.token = tk.token
    WHERE r.ts >= tk.start + 45 * 60
    """
    con.execute(f"COPY ({q}) TO '{D}/post.parquet' (FORMAT PARQUET)")
    print(con.execute(f"SELECT count(*), count(DISTINCT event_id), sum(taker::INT) FROM '{D}/post.parquet'").fetchall())


if __name__ == "__main__":
    main()
