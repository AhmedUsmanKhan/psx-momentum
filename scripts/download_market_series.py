"""
Download the small supporting series:
  - S&P 500 index level and the USD/PKR exchange rate (Yahoo Finance, monthly)
  - Pakistan Treasury bill rate (IMF International Financial Statistics, via DBnomics)
The Kenneth French files and the SBP policy-rate table are saved by hand in data/raw.
"""
import json
import urllib.request

import pandas as pd

HEADERS = {"User-Agent": "Mozilla/5.0"}


def yahoo_monthly(symbol: str) -> pd.Series:
    """Return the month-end adjusted close for one Yahoo symbol, 2010 to 2025."""
    url = (f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
           "?period1=1262304000&period2=1767225600&interval=1d")
    result = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60))["chart"]["result"][0]
    dates = pd.to_datetime(result["timestamp"], unit="s")
    prices = pd.Series(result["indicators"]["adjclose"][0]["adjclose"], index=dates).dropna()
    return prices.groupby(prices.index.to_period("M")).last()


def imf_series(code: str) -> pd.Series:
    """Return one monthly IMF IFS series from the DBnomics mirror."""
    url = f"https://api.db.nomics.world/v22/series/IMF/IFS/{code}?observations=1"
    doc = json.load(urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60))["series"]["docs"][0]
    values = pd.to_numeric(pd.Series(doc["value"], index=pd.PeriodIndex(doc["period"], freq="M")), errors="coerce")
    return values.dropna()


if __name__ == "__main__":
    yahoo_monthly("%5EGSPC").to_csv("data/raw/sp500_index_monthly.csv", header=["sp500"])
    yahoo_monthly("PKR%3DX").to_csv("data/raw/usdpkr_monthly.csv", header=["pkr_per_usd"])
    imf_series("M.PK.FITB_PA").to_csv("data/raw/pk_tbill_imf.csv", header=["tbill_percent"])
    print("saved")
