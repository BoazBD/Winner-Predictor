"""s02: full trade history of wallets (data-api v2 /trades?user=...), saved to data/wallet_trades.parquet."""
import sys, os, time, requests, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
S = requests.Session()


def history(w, max_pages=20):
    rows, cur = [], None
    for _ in range(max_pages):
        for i in range(5):
            try:
                r = S.get("https://data-api.polymarket.com/v2/trades", params=dict(user=w, limit=1000, **({"cursor": cur} if cur else {})), timeout=60)
                if r.status_code == 200: break
            except requests.RequestException: pass
            time.sleep(2 ** i)
        j = r.json(); d = j.get("data") or []; rows += d
        cur = (j.get("pagination") or {}).get("next_cursor")
        time.sleep(0.25)
        if not d or not cur: break
    return pd.DataFrame(rows).assign(wallet=w)


if __name__ == "__main__":
    ws = sys.argv[2].split(",")
    out = pd.concat([history(w) for w in ws], ignore_index=True)
    out.to_parquet(os.path.join(HERE, "data", sys.argv[1]))
    print(len(out), out.columns.tolist())
