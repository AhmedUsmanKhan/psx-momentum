"""Tests for the momentum engine. Run with: python -m unittest discover tests"""
import os
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from momentum import (  # noqa: E402
    after_costs,
    formation_returns,
    max_drawdown,
    one_way_turnover,
    pick_winners_and_losers,
    run_momentum,
    summarise,
    top_by_trading_value,
)


def make_market(n_shares: int, n_months: int, persistence: float, seed: int) -> pd.DataFrame:
    """
    Make a fake market where I control how much momentum exists.

    Each share has its own slow-moving trend plus noise. With persistence 0 the
    trend is zero and returns are pure noise; with persistence above 0 a share
    that did well recently tends to keep doing well.
    """
    random = np.random.default_rng(seed)
    months = pd.period_range("2010-01", periods=n_months, freq="M")
    trend = np.zeros((n_months, n_shares))
    for month in range(1, n_months):
        trend[month] = 0.9 * trend[month - 1] + random.normal(0, 0.02, n_shares)
    noise = random.normal(0, 0.05, (n_months, n_shares))
    returns = persistence * trend + noise
    return pd.DataFrame(returns, index=months, columns=[f"S{i}" for i in range(n_shares)])


def everything_allowed(returns: pd.DataFrame) -> pd.DataFrame:
    """A universe table that lets every share in every month."""
    return pd.DataFrame(True, index=returns.index, columns=returns.columns)


class FormationTests(unittest.TestCase):
    def test_six_month_window_skips_the_latest_month(self):
        months = pd.period_range("2020-01", periods=8, freq="M")
        # 10% in each of the first six months, then a crash the signal must not see yet.
        returns = pd.DataFrame({"A": [0.10] * 6 + [-0.50, 0.0]}, index=months)

        signal = formation_returns(returns, formation_months=6, skip_months=1)

        # At the end of July (row 6) the window is January to June: 1.1^6 - 1.
        self.assertAlmostEqual(signal.loc[months[6], "A"], 1.1 ** 6 - 1)

    def test_a_missing_month_means_no_signal(self):
        months = pd.period_range("2020-01", periods=8, freq="M")
        returns = pd.DataFrame({"A": [0.01, np.nan, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01]}, index=months)

        signal = formation_returns(returns, 6, 1)

        # February is inside the window that ends in June, so July has no signal.
        self.assertTrue(np.isnan(signal.loc[months[6], "A"]))

    def test_no_look_ahead(self):
        # The bug this guards against: using a month's own return to pick that month's shares.
        returns = make_market(30, 60, persistence=1.0, seed=1)
        allowed = everything_allowed(returns)
        before = run_momentum(returns, allowed)

        changed = returns.copy()
        changed.iloc[-1] = 9.99          # change only the final month
        after = run_momentum(changed, allowed)

        # Every holding month except the last one must be untouched.
        pd.testing.assert_frame_equal(before.iloc[:-1], after.iloc[:-1])


class PortfolioTests(unittest.TestCase):
    def test_top_and_bottom_fifth_are_picked(self):
        signal = pd.Series({f"S{i}": i for i in range(10)})

        winners, losers = pick_winners_and_losers(signal, 0.20)

        self.assertEqual(sorted(winners), ["S8", "S9"])
        self.assertEqual(sorted(losers), ["S0", "S1"])

    def test_both_sides_hold_the_same_number_of_shares(self):
        returns = make_market(53, 40, persistence=1.0, seed=2)
        result = run_momentum(returns, everything_allowed(returns), fraction=0.20)

        # 20% of 53 rounds to 11 a side, every month.
        self.assertTrue((result["n_per_side"] == 11).all())

    def test_shares_outside_the_universe_are_never_held(self):
        returns = make_market(20, 40, persistence=1.0, seed=3)
        returns["ROCKET"] = 0.50                      # the best share by far
        allowed = everything_allowed(returns)
        allowed["ROCKET"] = False

        with_rocket_banned = run_momentum(returns, allowed)

        # If ROCKET had been bought, winners would earn far more than 20% a month.
        self.assertLess(with_rocket_banned["winners"].max(), 0.20)

    def test_turnover_counts_replaced_shares(self):
        self.assertEqual(one_way_turnover([], ["A", "B"]), 1.0)
        self.assertEqual(one_way_turnover(["A", "B"], ["A", "B"]), 0.0)
        self.assertEqual(one_way_turnover(["A", "B"], ["A", "C"]), 0.5)


class StrategyTests(unittest.TestCase):
    def test_finds_momentum_that_was_planted(self):
        returns = make_market(150, 168, persistence=1.0, seed=7)

        result = run_momentum(returns, everything_allowed(returns))

        self.assertGreater(summarise(result["long_short"])["t_stat"], 3)

    def test_finds_nothing_in_pure_noise(self):
        returns = make_market(150, 168, persistence=0.0, seed=7)

        result = run_momentum(returns, everything_allowed(returns))

        # No planted effect, so the t-statistic should sit inside the usual +/-2 band.
        self.assertLess(abs(summarise(result["long_short"])["t_stat"]), 2.5)

    def test_costs_only_ever_reduce_returns(self):
        returns = make_market(60, 80, persistence=1.0, seed=4)
        result = run_momentum(returns, everything_allowed(returns))

        net = after_costs(result["winners"], result["turnover_winners"], round_trip_cost=0.004)

        self.assertTrue((net <= result["winners"]).all())
        self.assertLess(net.mean(), result["winners"].mean())


class StatisticsTests(unittest.TestCase):
    def test_max_drawdown_of_a_known_series(self):
        # 100 -> 110 -> 55 -> 66: the worst fall is from 110 to 55, which is -50%.
        returns = pd.Series([0.10, -0.50, 0.20])

        self.assertAlmostEqual(max_drawdown(returns), -0.50)

    def test_annual_return_compounds_rather_than_adds(self):
        months = pd.period_range("2020-01", periods=12, freq="M")
        returns = pd.Series([0.01] * 12, index=months)

        stats = summarise(returns)

        self.assertAlmostEqual(stats["annual_return"], 1.01 ** 12 - 1)

    def test_universe_rule_uses_only_past_trading_value(self):
        months = pd.period_range("2020-01", periods=8, freq="M")
        value = pd.DataFrame({"BIG": [100.0] * 8, "SMALL": [1.0] * 8, "NEW": [np.nan] * 5 + [500.0] * 3},
                             index=months)

        universe = top_by_trading_value(value, size=1, lookback_months=6)

        # NEW trades the most by the end, but it has under six months of history,
        # so BIG is still the one share in the universe.
        self.assertTrue(universe.loc[months[-1], "BIG"])
        self.assertFalse(universe.loc[months[-1], "NEW"])
        # Before six months of data exist, nobody qualifies.
        self.assertFalse(universe.loc[months[2]].any())


if __name__ == "__main__":
    unittest.main()
