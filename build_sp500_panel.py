"""
Build the monthly S&P 500 panel.

Input:  data/raw/sp500_prices/TICKER.csv   daily prices from Yahoo Finance
        data/raw/sp500_repo/...csv          who was in the index on each date
                                            (fja05680/sp500 on GitHub)

Output: data/clean/sp500_monthly_returns.csv   month x ticker, return for the month
        data/clean/sp500_membership.csv         month x ticker, True if in the index
        data/clean/sp500_quality_log.txt        coverage numbers for the report

Membership is point-in-time: a company counts as an S&P 500 stock in a month
only if it was in the index at the end of that month, not because it is in
the index today.
"""
import glob
import os

import pandas as pd

PRICE_FOLDER = "data/raw/sp500_prices"
MEMBERSHIP_FILE = "data/raw/sp500_repo/S&P 500 Historical Components & Changes (Updated).csv"
CLEAN_FOLDER = "data/clean"
FIRST_MONTH, LAST_MONTH = "2011-01", "2025-12"
REUSED_TICKERS = {"CPWR"}


def load_monthly_returns() -> pd.DataFrame:
    """Turn each ticker's daily adjusted close into month-on-month returns."""
    month_end_prices, dropped = {}, []
    for path in sorted(glob.glob(os.path.join(PRICE_FOLDER, "*.csv"))):
        ticker = os.path.basename(path)[:-4]
        prices = pd.read_csv(path, parse_dates=["date"]).dropna(subset=["adj_close"])
        if prices.empty:
            continue
        # Yahoo sometimes reuses an old ticker for an unrelated instrument. PARA is now a
        # series quoted in the millions, and CPWR is a penny stock, not the Compuware
        # that left the index in 2014. Those prices do not belong to the index member.
        if prices["close"].median() > 100_000 or ticker in REUSED_TICKERS:
            dropped.append(ticker)
            continue
        # The adjusted close already includes dividends and splits.
        month_end_prices[ticker] = prices.groupby(prices["date"].dt.to_period("M"))["adj_close"].last()
    prices = pd.DataFrame(month_end_prices).sort_index()
    # fill_method=None: a month with no price stays missing; it is not treated as a 0% month.
    returns = prices.pct_change(fill_method=None)
    print("tickers dropped because Yahoo now shows a different instrument:", dropped)
    return returns.loc[FIRST_MONTH:LAST_MONTH]


def load_membership(months: pd.PeriodIndex) -> pd.DataFrame:
    """Return a month x ticker table that is True where the ticker was in the index."""
    snapshots = pd.read_csv(MEMBERSHIP_FILE, parse_dates=["date"]).sort_values("date")
    rows = {}
    for month in months:
        # The last list published on or before the month's final day.
        known = snapshots[snapshots["date"] <= month.end_time]
        rows[month] = {ticker: True for ticker in known.iloc[-1]["tickers"].split(",")}
    return pd.DataFrame.from_dict(rows, orient="index").fillna(False).astype(bool)


def main() -> None:
    os.makedirs(CLEAN_FOLDER, exist_ok=True)
    returns = load_monthly_returns()
    membership = load_membership(returns.index)

    # How much of the true index do I actually have prices for?
    members_per_month = membership.sum(axis=1)
    all_tickers = membership.columns.union(returns.columns)
    has_price = returns.reindex(columns=all_tickers).notna()
    is_member = membership.reindex(columns=all_tickers, fill_value=False)
    covered_per_month = (is_member & has_price).sum(axis=1)
    coverage = covered_per_month / members_per_month

    log = [
        f"months: {len(returns)} ({returns.index[0]} to {returns.index[-1]})",
        f"tickers ever in the index over the period: {int(is_member.any().sum())}",
        f"of those, tickers with Yahoo prices: {int((is_member.any() & has_price.any()).sum())}",
        f"member-months with a return: {coverage.mean():.1%} on average, "
        f"lowest month {coverage.min():.1%} ({coverage.idxmin()}), latest month {coverage.iloc[-1]:.1%}",
    ]
    # Align the two tables on the same columns before saving.
    returns.reindex(columns=all_tickers).to_csv(os.path.join(CLEAN_FOLDER, "sp500_monthly_returns.csv"))
    is_member.to_csv(os.path.join(CLEAN_FOLDER, "sp500_membership.csv"))
    open(os.path.join(CLEAN_FOLDER, "sp500_quality_log.txt"), "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
