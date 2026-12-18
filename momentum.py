"""
The momentum backtest engine.

One function, run_momentum, runs the Jegadeesh and Titman (1993) strategy on any
market: rank shares on their past return, skip a month, buy the winners, short
the losers, hold for a month, repeat. The market is only an input, so the PSX
and the S&P 500 go through exactly the same code.

Everything here works on two tables with the same shape:
    monthly_returns   rows = months, columns = shares, values = that month's return
    in_universe       rows = months, columns = shares, True if the share may be
                      picked using only what was known at the end of that month
"""
import numpy as np
import pandas as pd

MONTHS_PER_YEAR = 12
MIN_RANKED_SHARES = 10      # skip a month if fewer shares than this have a full signal


def formation_returns(
    monthly_returns: pd.DataFrame,
    formation_months: int,
    skip_months: int,
) -> pd.DataFrame:
    """
    Return each share's total return over the formation window, as known at each month end.

    The result has the same shape as monthly_returns (rows = months, columns = shares).

    For the row of month t, the window is the formation_months months that end
    skip_months before t. With 6 and 1 that is months t-6 to t-1: month t itself
    is skipped, because last month's winners tend to bounce back the other way.
    A share with any missing month in the window gets NaN and cannot be ranked.
    """
    growth = 1 + monthly_returns
    # rolling(...).apply(np.prod) multiplies the window; min_periods makes it all-or-nothing.
    full_windows = growth.rolling(formation_months, min_periods=formation_months)
    window_growth = full_windows.apply(np.prod, raw=True)
    return window_growth.shift(skip_months) - 1


def pick_winners_and_losers(signal: pd.Series, fraction: float) -> tuple[list, list]:
    """
    Sort one month's shares by their signal and return (winners, losers).

    signal holds one formation return per share. fraction is the share of the
    ranked list that goes on each side, so 0.20 gives the top and bottom fifth.
    """
    ranked = signal.dropna().sort_values()
    # At least one share a side, so a very small universe still produces a portfolio.
    count = max(1, int(round(len(ranked) * fraction)))
    losers = list(ranked.index[:count])
    winners = list(ranked.index[-count:])
    return winners, losers


def one_way_turnover(old_holdings: list, new_holdings: list) -> float:
    """Return the share of an equal-weighted portfolio that has to be replaced."""
    if not old_holdings:
        return 1.0                      # the first month buys everything
    kept = len(set(old_holdings) & set(new_holdings))
    return 1 - kept / len(new_holdings)


def run_momentum(
    monthly_returns: pd.DataFrame,
    in_universe: pd.DataFrame,
    formation_months: int = 6,
    skip_months: int = 1,
    fraction: float = 0.20,
) -> pd.DataFrame:
    """
    Run the strategy and return one row per holding month.

    monthly_returns and in_universe are the two tables described at the top of
    this file. formation_months is how far back the ranking looks, skip_months
    is the gap between ranking and buying, and fraction is the share of the
    ranked list bought (winners) and shorted (losers).

    Columns: winners, losers, long_short (winners minus losers), universe (every
    eligible share, equally weighted), n_per_side, n_universe, and the one-way
    turnover of each side. All portfolios are equally weighted and rebuilt from
    scratch every month.
    """
    signal = formation_returns(monthly_returns, formation_months, skip_months)
    months = list(monthly_returns.index)
    rows = []
    old_winners, old_losers = [], []

    # Stop one month early: the last month has no "next month" to hold in.
    for position in range(len(months) - 1):
        formation_month, holding_month = months[position], months[position + 1]

        # Only shares in the universe that also traded in the formation month can be bought.
        eligible = in_universe.loc[formation_month] & monthly_returns.loc[formation_month].notna()
        month_signal = signal.loc[formation_month][eligible]
        if month_signal.notna().sum() < MIN_RANKED_SHARES:
            continue                    # not enough history yet (the first few months)

        winners, losers = pick_winners_and_losers(month_signal, fraction)
        ranked_shares = list(month_signal.dropna().index)

        # A share that does not trade in the holding month earns nothing that month.
        next_returns = monthly_returns.loc[holding_month].fillna(0.0)
        rows.append({
            "month": holding_month,
            "winners": next_returns[winners].mean(),
            "losers": next_returns[losers].mean(),
            "universe": next_returns[ranked_shares].mean(),
            "n_per_side": len(winners),
            "n_universe": len(ranked_shares),
            "turnover_winners": one_way_turnover(old_winners, winners),
            "turnover_losers": one_way_turnover(old_losers, losers),
        })
        old_winners, old_losers = winners, losers

    result = pd.DataFrame(rows).set_index("month")
    result["long_short"] = result["winners"] - result["losers"]
    return result


def after_costs(returns: pd.Series, turnover: pd.Series, round_trip_cost: float) -> pd.Series:
    """
    Take trading costs off a monthly return series.

    turnover is the share of the portfolio replaced each month, and
    round_trip_cost is the cost of one sale plus one purchase (0.004 = 0.4%).

    Replacing a share means one sale and one purchase, which together are one
    round trip. So replacing 60% of the portfolio at a 0.4% round-trip cost
    takes 0.6 * 0.4% = 0.24% off that month's return.
    """
    return returns - turnover * round_trip_cost


def max_drawdown(returns: pd.Series) -> float:
    """Return the worst peak-to-trough fall of the compounded series, as a negative number."""
    wealth = (1 + returns).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def summarise(returns: pd.Series, risk_free: pd.Series | None = None) -> dict:
    """
    Return the statistics the report uses for one monthly return series.

    risk_free is the monthly T-bill return. Pass it for a portfolio that ties up
    money (long-only), and leave it out for a long-short return, which is already
    a difference between two portfolios.
    """
    returns = returns.dropna()
    if risk_free is None:
        excess = returns
    else:
        excess = returns - risk_free.reindex(returns.index).fillna(0.0)
    months = len(returns)
    years = months / MONTHS_PER_YEAR
    return {
        "months": months,
        "mean_monthly": returns.mean(),
        "annual_return": (1 + returns).prod() ** (1 / years) - 1,      # compounded
        "annual_volatility": returns.std() * np.sqrt(MONTHS_PER_YEAR),
        "sharpe": excess.mean() / excess.std() * np.sqrt(MONTHS_PER_YEAR),
        # Is the average monthly return different from zero? Above about 2 is the usual bar.
        "t_stat": returns.mean() / (returns.std() / np.sqrt(months)),
        "max_drawdown": max_drawdown(returns),
        "share_positive_months": (returns > 0).mean(),
    }


def top_by_trading_value(
    monthly_value: pd.DataFrame,
    size: int = 100,
    lookback_months: int = 6,
) -> pd.DataFrame:
    """
    Build a rule-based universe: each month, the `size` shares with the most money traded.

    monthly_value is a month x share table of the money traded. The result is a
    True/False table of the same shape, ready to pass to run_momentum as in_universe.
    The ranking uses the average of the last lookback_months months up to and
    including the current one, so it only uses what was known at the time. A
    share must have traded in every one of those months to qualify.
    """
    average_value = monthly_value.rolling(lookback_months, min_periods=lookback_months).mean()
    rank = average_value.rank(axis=1, ascending=False, method="first")
    return rank <= size
