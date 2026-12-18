"""
Download daily prices from Yahoo Finance for every ticker that was in the
S&P 500 at any point since 2011 (membership list: fja05680/sp500 on GitHub).

For each ticker we save date, close and adjusted close (adjusted for splits
and dividends). Tickers Yahoo no longer carries (mostly companies that were
acquired or delisted) are written to missing_tickers.txt so we can count them.
"""
import json
import os
import time
import urllib.error
import urllib.request

import pandas as pd

OUT = "data/raw/sp500_prices"
os.makedirs(OUT, exist_ok=True)
START, END = 1293840000, 1767225600          # 2011-01-01 to 2026-01-01 (unix seconds)
URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}?period1={}&period2={}&interval=1d&events=div%2Csplits"

members = pd.read_csv("data/raw/sp500_repo/S&P 500 Historical Components & Changes (Updated).csv")
members["date"] = pd.to_datetime(members["date"])
tickers = set()
for row in members[members["date"] >= "2011-01-01"]["tickers"]:
    tickers.update(row.split(","))

missing = []
for ticker in sorted(tickers):
    path = os.path.join(OUT, ticker + ".csv")
    if os.path.exists(path):
        continue
    yahoo_name = ticker.replace(".", "-")     # Yahoo writes BRK.B as BRK-B
    result = None
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL.format(yahoo_name, START, END), headers={"User-Agent": "Mozilla/5.0"})
            result = json.load(urllib.request.urlopen(req, timeout=40))["chart"]["result"]
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                break
            time.sleep(3 + 3 * attempt)
        except Exception:
            time.sleep(3 + 3 * attempt)
    if not result or "timestamp" not in result[0]:
        missing.append(ticker)
        continue
    r = result[0]
    frame = pd.DataFrame({
        "date": pd.to_datetime(r["timestamp"], unit="s").normalize(),
        "close": r["indicators"]["quote"][0]["close"],
        "adj_close": r["indicators"]["adjclose"][0]["adjclose"],
        "volume": r["indicators"]["quote"][0]["volume"],
    })
    frame.to_csv(path, index=False)
    time.sleep(0.25)

open(os.path.join(OUT, "missing_tickers.txt"), "w").write("\n".join(missing))
print("downloaded", len(os.listdir(OUT)) - 1, "missing", len(missing))
