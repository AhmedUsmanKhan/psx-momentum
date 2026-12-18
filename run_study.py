"""
Run the whole study and write every table and figure in the report.

Run the two panel builders first (build_psx_panel.py, build_sp500_panel.py),
then:  python run_study.py

Tables go to results/ as CSV files and figures go to figures/ as PNG files.
Nothing in the report is typed by hand: every number comes from one of them.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from momentum import MONTHS_PER_YEAR, after_costs, run_momentum, summarise, top_by_trading_value

# ---- Settings (the decisions are explained in the report's Data and Method sections) ----
FIRST_HOLDING_MONTH = "2014-08"      # first month both markets have a full 6-1-1 signal
LAST_HOLDING_MONTH = "2025-12"
SPLIT_MONTH = "2020-01"              # sub-period split: before and after the start of 2020
FORMATION, SKIP, FRACTION = 6, 1, 0.20
PSX_UNIVERSE_SIZE = 100
PSX_UNIVERSE_LOOKBACK = 6            # months of trading value used to rank shares into the universe
OTHER_UNIVERSE_SIZES = [50, 150]     # does the PSX result depend on choosing 100?
ROUND_TRIP_COST = {"PSX": 0.004, "S&P 500": 0.001}
GRID_FORMATIONS = [3, 6, 9, 12]
GRID_FRACTIONS = [0.10, 0.20, 0.30]
COST_SWEEP = np.arange(0, 0.0101, 0.001)      # round-trip costs from 0% to 1%
CHECK_YEARS = range(2015, 2026)               # full calendar years in the sample
COLOUR = {"PSX": "#1B7F4B", "S&P 500": "#1F4E9C"}

# KSE-100 calendar-year returns in percent, from the index's annual table
# (Wikipedia, "KSE 100 Index", which reproduces the PSX year-end closes).
KSE100_ANNUAL = {2015: 2.13, 2016: 45.68, 2017: -15.34, 2018: -8.41, 2019: 9.90, 2020: 7.41,
                 2021: 1.92, 2022: -9.36, 2023: 54.50, 2024: 84.35, 2025: 51.18}

os.makedirs("results", exist_ok=True)
os.makedirs("figures", exist_ok=True)


# ----------------------------------------------------------------------------- loading

def read_month_table(path: str) -> pd.DataFrame:
    """Read a month x share CSV and turn the first column into monthly periods."""
    table = pd.read_csv(path, index_col=0)
    table.index = pd.PeriodIndex(table.index, freq="M")
    return table


def pakistan_risk_free() -> pd.Series:
    """
    Monthly risk-free return for Pakistan.

    Up to December 2021 this is the Treasury bill rate from the IMF's
    International Financial Statistics. The IMF series stops there, so from
    January 2022 I use the State Bank of Pakistan policy rate, which T-bill
    yields track closely. Both are annual percentages, converted to a monthly return.
    """
    months = pd.period_range("2014-01", LAST_HOLDING_MONTH, freq="M")
    tbill = pd.read_csv("data/raw/pk_tbill_imf.csv", index_col=0)["tbill_percent"]
    tbill.index = pd.PeriodIndex(tbill.index, freq="M")
    annual = tbill.reindex(months).ffill()            # a few months are blank in the IMF file

    policy = pd.read_csv("data/raw/pk_policy_rate.csv", parse_dates=["effective_date"])
    for month in months[months >= pd.Period("2022-01", freq="M")]:
        in_force = policy[policy["effective_date"] <= month.end_time]
        annual[month] = in_force.iloc[-1]["policy_rate_percent"]
    return (1 + annual / 100) ** (1 / MONTHS_PER_YEAR) - 1


def read_french_column(path: str, position: int) -> pd.Series:
    """
    Read one column of a Kenneth French file as a monthly return series.

    The files mix monthly rows, yearly rows and text. Monthly rows are the ones
    that start with a six-digit date such as 201408. Values are in percent.
    """
    rows = {}
    with open(path) as file:
        for line in file:
            parts = [part.strip() for part in line.split(",")]
            date = parts[0]
            if len(parts) > position and len(date) == 6 and date.isdigit():
                month = pd.Period(f"{date[:4]}-{date[4:]}", freq="M")
                rows[month] = float(parts[position]) / 100
    return pd.Series(rows)


def us_risk_free_and_momentum_factor() -> tuple[pd.Series, pd.Series]:
    """Read the US T-bill return and the published momentum factor from the French files."""
    # Columns of the factors file: date, Mkt-RF, SMB, HML, RF. So RF is in position 4.
    risk_free = read_french_column("data/raw/F-F_Research_Data_Factors.csv", 4)
    # Columns of the momentum file: date, Mom.
    momentum_factor = read_french_column("data/raw/F-F_Momentum_Factor.csv", 1)
    return risk_free, momentum_factor


def load_markets() -> dict:
    """Load both markets into the same shape: returns, universe, risk-free rate, cost."""
    psx_returns = read_month_table("data/clean/psx_monthly_returns.csv")
    psx_value = read_month_table("data/clean/psx_monthly_value.csv")
    us_returns = read_month_table("data/clean/sp500_monthly_returns.csv")
    us_members = read_month_table("data/clean/sp500_membership.csv").astype(bool)
    us_risk_free, _ = us_risk_free_and_momentum_factor()
    psx_universe = top_by_trading_value(psx_value, PSX_UNIVERSE_SIZE, PSX_UNIVERSE_LOOKBACK)
    return {
        "PSX": {"returns": psx_returns, "universe": psx_universe,
                "risk_free": pakistan_risk_free()},
        "S&P 500": {"returns": us_returns, "universe": us_members, "risk_free": us_risk_free},
    }


def backtest(market: dict, formation: int = FORMATION, fraction: float = FRACTION) -> pd.DataFrame:
    """Run one specification on one market and keep the common sample window."""
    result = run_momentum(market["returns"], market["universe"], formation, SKIP, fraction)
    return result.loc[FIRST_HOLDING_MONTH:LAST_HOLDING_MONTH]


# ----------------------------------------------------------------------------- tables

def headline_table(results: dict, markets: dict) -> pd.DataFrame:
    """Headline table: every portfolio in both markets, before and after trading costs."""
    rows = []
    for name, result in results.items():
        risk_free, cost = markets[name]["risk_free"], ROUND_TRIP_COST[name]
        winners_net = after_costs(result["winners"], result["turnover_winners"], cost)
        long_short_net = after_costs(result["long_short"],
                                     result["turnover_winners"] + result["turnover_losers"], cost)
        series = {
            "Winners (long-only)": (result["winners"], risk_free),
            "Winners after costs": (winners_net, risk_free),
            "Market (all universe shares)": (result["universe"], risk_free),
            "Losers": (result["losers"], risk_free),
            "Winners minus market": (result["winners"] - result["universe"], None),
            "Long-short (winners minus losers)": (result["long_short"], None),
            "Long-short after costs": (long_short_net, None),
        }
        for label, (returns, rf) in series.items():
            rows.append({"market": name, "portfolio": label, **summarise(returns, rf)})
    return pd.DataFrame(rows)


def subperiod_table(results: dict) -> pd.DataFrame:
    """Sub-period table: the same statistics before and after the start of 2020."""
    split = pd.Period(SPLIT_MONTH, freq="M")
    rows = []
    for name, result in results.items():
        periods = {"2014-2019": result[result.index < split],
                   "2020-2025": result[result.index >= split]}
        for period, part in periods.items():
            series = {"Winners minus market": part["winners"] - part["universe"],
                      "Long-short": part["long_short"]}
            for label, returns in series.items():
                rows.append({"market": name, "period": period, "portfolio": label,
                             **summarise(returns)})
    return pd.DataFrame(rows)


def robustness_grid(markets: dict) -> pd.DataFrame:
    """Robustness grid: rerun every formation window and cut-off, not only 6 months / 20%."""
    rows = []
    for name, market in markets.items():
        for formation in GRID_FORMATIONS:
            for fraction in GRID_FRACTIONS:
                result = backtest(market, formation, fraction)
                long_short = summarise(result["long_short"])
                versus_market = summarise(result["winners"] - result["universe"])
                rows.append({"market": name, "formation_months": formation, "fraction": fraction,
                             "long_short_mean_monthly": long_short["mean_monthly"],
                             "long_short_t": long_short["t_stat"],
                             "winners_minus_market_mean_monthly": versus_market["mean_monthly"],
                             "winners_minus_market_t": versus_market["t_stat"]})
    return pd.DataFrame(rows)


def cost_sweep(results: dict) -> pd.DataFrame:
    """Cost sweep: how the winners' edge over the market shrinks as trading gets more expensive."""
    rows = []
    for name, result in results.items():
        edge = result["winners"] - result["universe"]
        for cost in COST_SWEEP:
            net = after_costs(edge, result["turnover_winners"], cost)
            rows.append({"market": name, "round_trip_cost": round(cost, 4),
                         "annual_edge_after_costs": net.mean() * MONTHS_PER_YEAR,
                         "t_stat": summarise(net)["t_stat"]})
    return pd.DataFrame(rows)


def yearly_check(results: dict) -> pd.DataFrame:
    """Yearly check: my universe's calendar-year return next to the published index return."""
    sp500 = pd.read_csv("data/raw/sp500_total_return_monthly.csv", index_col=0).iloc[:, 0]
    sp500.index = pd.PeriodIndex(sp500.index, freq="M")
    sp500_annual = sp500.groupby(sp500.index.year).last().pct_change() * 100

    rows = []
    for year in CHECK_YEARS:
        row = {"year": year}
        for name, result in results.items():
            in_year = result["universe"][result.index.year == year]
            row[f"{name} my universe %"] = ((1 + in_year).prod() - 1) * 100
        row["KSE-100 %"] = KSE100_ANNUAL[year]
        row["S&P 500 total return %"] = sp500_annual.get(year, np.nan)
        rows.append(row)
    return pd.DataFrame(rows)


def dollar_table(results: dict) -> pd.DataFrame:
    """Dollar table: Pakistani portfolios measured in US dollars instead of rupees."""
    rate = pd.read_csv("data/raw/usdpkr_monthly.csv", index_col=0)["pkr_per_usd"]
    rate.index = pd.PeriodIndex(rate.index, freq="M")
    # If the rupee goes from 100 to 110 per dollar, a rupee holding loses 100/110 - 1 in dollars.
    currency_return = rate.shift(1) / rate - 1
    rows = []
    for label in ["winners", "universe"]:
        rupee = results["PSX"][label]
        dollar = (1 + rupee) * (1 + currency_return.reindex(rupee.index)) - 1
        rows.append({"portfolio": f"PSX {label}", "currency": "PKR", **summarise(rupee)})
        rows.append({"portfolio": f"PSX {label}", "currency": "USD", **summarise(dollar)})
    for label in ["winners", "universe"]:
        us_returns = results["S&P 500"][label]
        rows.append({"portfolio": f"S&P 500 {label}", "currency": "USD", **summarise(us_returns)})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures

def style(axis, title: str, y_label: str) -> None:
    """Shared look for every chart: light grid, no top or right border."""
    axis.set_title(title, fontsize=11, loc="left")
    axis.set_ylabel(y_label)
    axis.grid(alpha=0.3)
    for side in ["top", "right"]:
        axis.spines[side].set_visible(False)


def dates(result: pd.DataFrame) -> pd.DatetimeIndex:
    """Month-end timestamps, because matplotlib cannot plot Period objects directly."""
    return result.index.to_timestamp(how="end")


def figure_growth(results: dict) -> None:
    """Growth chart: what 1 unit of local currency grew to in winners, the market and losers."""
    # column in the results table, legend label, line style, line width
    lines = [("winners", "Winners (top 20%)", "-", 2.2),
             ("universe", "Market (whole universe)", "--", 1.5),
             ("losers", "Losers (bottom 20%)", ":", 1.5)]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=False)
    for axis, (name, result) in zip(axes, results.items()):
        for column, shown, line, width in lines:
            wealth = (1 + result[column]).cumprod()
            axis.plot(dates(result), wealth, line, color=COLOUR[name], linewidth=width, label=shown)
        axis.set_yscale("log")
        axis.set_yticks([0.5, 1, 2, 4, 8, 16])
        axis.set_yticklabels(["0.5", "1", "2", "4", "8", "16"])
        currency = "rupee" if name == "PSX" else "dollar"
        style(axis, f"{name}: growth of 1 {currency}, Aug 2014 to Dec 2025",
              f"Value of 1 {currency} (log scale)")
        axis.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig("figures/fig3_growth.png", dpi=200)
    plt.close(figure)


def figure_long_short(results: dict) -> None:
    """Long-short chart: cumulative winners-minus-losers return in both markets on one axis."""
    figure, axis = plt.subplots(figsize=(8, 4))
    for name, result in results.items():
        wealth = (1 + result["long_short"]).cumprod()
        axis.plot(dates(result), wealth, color=COLOUR[name], linewidth=2, label=name)
    axis.axhline(1, color="black", linewidth=0.8)
    axis.axvspan(pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-30"), color="grey", alpha=0.2)
    label_height = axis.get_ylim()[1] * 0.97
    axis.text(pd.Timestamp("2020-05-15"), label_height, "Covid crash", fontsize=8, va="top")
    style(axis, "Winners minus losers (6-1-1, top and bottom 20%), before costs",
          "Growth of 1 unit")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig("figures/fig4_long_short.png", dpi=200)
    plt.close(figure)


def figure_drawdown(results: dict) -> None:
    """Drawdown chart: how far below its previous peak each long-only portfolio was."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for axis, (name, result) in zip(axes, results.items()):
        for label, line in [("winners", "-"), ("universe", "--")]:
            wealth = (1 + result[label]).cumprod()
            drawdown = (wealth / wealth.cummax() - 1) * 100
            shown = "Winners" if label == "winners" else "Market"
            axis.plot(dates(result), drawdown, line, color=COLOUR[name], linewidth=1.6, label=shown)
        style(axis, f"{name}: drawdown from previous peak", "Percent below peak")
        axis.legend(frameon=False, fontsize=9, loc="lower left")
    figure.tight_layout()
    figure.savefig("figures/fig5_drawdown.png", dpi=200)
    plt.close(figure)


def figure_grid(grid: pd.DataFrame) -> None:
    """Robustness chart: heatmaps of the long-short t-statistic for every window and cut-off."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, name in zip(axes, ["PSX", "S&P 500"]):
        part = grid[grid["market"] == name]
        t_values = part.pivot(index="formation_months", columns="fraction", values="long_short_t")
        monthly = part.pivot(index="formation_months", columns="fraction",
                             values="long_short_mean_monthly")
        image = axis.imshow(t_values.values, cmap="RdYlGn", vmin=-3, vmax=3, aspect="auto")
        for row in range(t_values.shape[0]):
            for column in range(t_values.shape[1]):
                t = t_values.values[row, column]
                axis.text(column, row, f"{monthly.values[row, column] * 100:+.2f}%\n(t = {t:.2f})",
                          ha="center", va="center", fontsize=8.5,
                          color="white" if abs(t) > 2.2 else "black")   # dark cells, light text
        axis.set_xticks(range(len(t_values.columns)))
        axis.set_xticklabels([f"{int(f * 100)}%" for f in t_values.columns])
        axis.set_xlabel("Share of the universe bought and shorted")
        axis.set_yticks(range(len(t_values.index)))
        axis.set_yticklabels([f"{m} months" for m in t_values.index])
        axis.set_title(f"{name}: winners minus losers, per month", fontsize=10, loc="left")
    axes[0].set_ylabel("Formation window")
    figure.colorbar(image, ax=axes, label="t-statistic", shrink=0.85)
    figure.savefig("figures/fig6_robustness.png", dpi=200)
    plt.close(figure)


def figure_costs(sweep: pd.DataFrame) -> None:
    """Cost chart: the winners' yearly edge over the market at different trading costs."""
    figure, axis = plt.subplots(figsize=(7, 3.8))
    for name in ["PSX", "S&P 500"]:
        part = sweep[sweep["market"] == name]
        axis.plot(part["round_trip_cost"] * 100, part["annual_edge_after_costs"] * 100,
                  marker="o", color=COLOUR[name], label=name)
        axis.axvline(ROUND_TRIP_COST[name] * 100, color=COLOUR[name], linestyle=":", linewidth=1)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xlabel("Round-trip trading cost (percent of the amount traded)")
    style(axis, "Winners minus market, per year, after trading costs", "Percent per year")
    axis.legend(frameon=False)
    figure.tight_layout()
    figure.savefig("figures/fig7_costs.png", dpi=200)
    plt.close(figure)


def figure_summary(results: dict, headline: pd.DataFrame) -> None:
    """Executive-summary visual: one bar per market for the yearly winners-minus-losers return."""
    figure, axis = plt.subplots(figsize=(6, 3.4))
    long_short_rows = headline["portfolio"] == "Long-short (winners minus losers)"
    rows = headline[long_short_rows].set_index("market")
    names = ["PSX", "S&P 500"]
    values = [rows.loc[name, "mean_monthly"] * MONTHS_PER_YEAR * 100 for name in names]
    bars = axis.bar(["Pakistan (PSX)", "United States (S&P 500)"], values,
                    color=[COLOUR[name] for name in names], width=0.55)
    for bar, name, value in zip(bars, names, values):
        axis.text(bar.get_x() + bar.get_width() / 2, value + (0.4 if value >= 0 else -0.4),
                  f"{value:+.1f}% a year\n(t = {rows.loc[name, 't_stat']:.2f})", ha="center",
                  va="bottom" if value >= 0 else "top", fontsize=10)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_ylim(min(values + [0]) - 4, max(values + [0]) + 5)
    style(axis, "Past winners minus past losers, Aug 2014 to Dec 2025",
          "Percent per year, before costs")
    figure.tight_layout()
    figure.savefig("figures/fig0_summary.png", dpi=200)
    plt.close(figure)


# ----------------------------------------------------------------------------- checks

def facts_table(results: dict, markets: dict, check: pd.DataFrame) -> pd.DataFrame:
    """Single numbers quoted in the report: validation checks, averages and break-even costs."""
    psx, us = results["PSX"], results["S&P 500"]
    facts = []

    # Sanity check on my own code: my US series should move with the published momentum factor.
    _, published_factor = us_risk_free_and_momentum_factor()
    us_12_month = backtest(markets["S&P 500"], formation=12, fraction=0.30)["long_short"]
    facts.append({
        "fact": "correlation of my US long-short (12-1, 30%) "
                "with the Kenneth French momentum factor",
        "value": us_12_month.corr(published_factor.reindex(us_12_month.index))})
    facts.append({"fact": "correlation of PSX and US long-short returns (6-1-1, 20%)",
                  "value": psx["long_short"].corr(us["long_short"])})

    for name, result in results.items():
        facts.append({"fact": f"{name} average shares per side",
                      "value": result["n_per_side"].mean()})
    for name, result in results.items():
        facts.append({"fact": f"{name} average universe size",
                      "value": result["n_universe"].mean()})
    for name, result in results.items():
        facts.append({"fact": f"{name} winners average monthly turnover",
                      "value": result["turnover_winners"].mean()})
    facts.append({"fact": "holding months", "value": len(psx)})

    for name, result in results.items():
        edge = result["winners"] - result["universe"]
        # The round-trip cost at which trading uses up the winners' whole edge over the market.
        facts.append({"fact": f"{name} break-even round-trip cost for winners minus market",
                      "value": edge.mean() / result["turnover_winners"].mean()})
        wealth = (1 + result["long_short"]).cumprod()
        drawdown = wealth / wealth.cummax() - 1
        trough = drawdown.idxmin()
        peak = wealth.loc[:trough].idxmax()
        facts.append({"fact": f"{name} long-short worst drawdown ends in {trough} (peak {peak})",
                      "value": drawdown.min()})

    by_year = check.set_index("year")
    facts.append({"fact": "correlation of yearly returns: my PSX universe vs KSE-100",
                  "value": by_year["PSX my universe %"].corr(by_year["KSE-100 %"])})
    facts.append({"fact": "correlation of yearly returns: my S&P universe vs S&P 500 total return",
                  "value": by_year["S&P 500 my universe %"].corr(
                      by_year["S&P 500 total return %"])})

    # Does the PSX result depend on my choice of 100 shares for the universe?
    psx_value = read_month_table("data/clean/psx_monthly_value.csv")
    for size in OTHER_UNIVERSE_SIZES:
        universe = top_by_trading_value(psx_value, size, PSX_UNIVERSE_LOOKBACK)
        other_market = {"returns": markets["PSX"]["returns"], "universe": universe}
        stats = summarise(backtest(other_market)["long_short"])
        facts.append({"fact": f"PSX long-short mean monthly return with a top-{size} universe",
                      "value": stats["mean_monthly"]})
        facts.append({"fact": f"PSX long-short t-statistic with a top-{size} universe",
                      "value": stats["t_stat"]})
    return pd.DataFrame(facts)


# ----------------------------------------------------------------------------- main

def main() -> None:
    """Run both markets, then write every table to results/ and every figure to figures/."""
    markets = load_markets()
    results = {name: backtest(market) for name, market in markets.items()}
    for name, result in results.items():
        file_name = name.replace("&", "").replace(" ", "_").lower()      # "S&P 500" -> "sp_500"
        result.to_csv(f"results/monthly_{file_name}.csv")

    headline = headline_table(results, markets)
    grid = robustness_grid(markets)
    sweep = cost_sweep(results)
    check = yearly_check(results)
    facts = facts_table(results, markets, check)

    tables = {"table1_yearly_check": check, "table2_headline": headline,
              "table3_subperiods": subperiod_table(results), "table4_robustness_grid": grid,
              "table5_cost_sweep": sweep, "table6_dollars": dollar_table(results), "facts": facts}
    for name, table in tables.items():
        table.to_csv(f"results/{name}.csv", index=False)

    figure_summary(results, headline)
    figure_growth(results)
    figure_long_short(results)
    figure_drawdown(results)
    figure_grid(grid)
    figure_costs(sweep)

    pd.set_option("display.width", 200)
    print(headline.round(3).to_string(index=False))
    print(facts.to_string(index=False))


if __name__ == "__main__":
    main()
