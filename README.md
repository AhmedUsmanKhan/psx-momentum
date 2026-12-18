# PSX Momentum 📈

**Does momentum work in an emerging market?** This project backtests the classic Jegadeesh and Titman (1993) momentum strategy on the Pakistan Stock Exchange (PSX) and runs the exact same code on the S&P 500 as a control. It covers August 2014 to December 2025.

Built as my nano capstone for CP191 at Minerva University by [@AhmedUsmanKhan](https://github.com/AhmedUsmanKhan).

## Contents

1. [The idea](#the-idea)
2. [What I found](#what-i-found)
3. [How the strategy works](#how-the-strategy-works)
4. [Why two markets go through one function](#why-two-markets-go-through-one-function)
5. [How to run it](#how-to-run-it)
6. [How it's built](#how-its-built) (and how the code is written)
7. [Tests](#tests)
8. [Limits](#limits)

---

## The idea

Momentum is the observation that shares which went up over the last six months tend to keep going up for a little longer, and shares which went down tend to keep going down. It has been measured in US data since 1993.

The few studies on Pakistan disagree with each other, use different methods, and stop by 2017. So when they disagree, it is hard to tell whether the market changed or the method did. This project fixes one method, runs it on both markets over the same months, and compares the answers.

---

## What I found

| | PSX (rupees) | S&P 500 (dollars) |
| --- | --- | --- |
| Winners, compounded yearly return | 29.9% | 12.8% |
| Market (whole universe), yearly return | 18.5% | 11.5% |
| Winners minus losers, per month | 1.27% (t = 2.38) | 0.29% (t = 0.81) |
| Winners minus market, per month | 0.79% (t = 2.65) | 0.10% (t = 0.54) |

- **Momentum worked on the PSX and not in the S&P 500** over the same 137 months.
- The PSX result holds for all 12 combinations of formation window (3, 6, 9, 12 months) and cut-off (10%, 20%, 30%).
- It is **not unconditional**: most of it comes from 2020 to 2025, the long-short portfolio lost 52% in four months of 2019, and the result weakens when the universe is 50 or 150 shares instead of 100.
- The long-only version survives realistic trading costs.

![Growth of the winners, the market and the losers in each market](figures/fig3_growth.png)

![Robustness grid](figures/fig6_robustness.png)

Every table is in `results/` and every chart is in `figures/`.

---

## How the strategy works

This is the 6-1-1 strategy: six months of formation, one month skipped, one month held.

```
t-6 ─────────────── t-1 ── t ───── t+1
   formation (6 months)   skip    hold (1 month)
   rank on this return    1 mo    earn this return
```

Every month the code:

1. takes every share in the universe (PSX: the 100 most traded shares over the last six months; US: the S&P 500 members that month),
2. ranks them on their return over months t-6 to t-1 (month t is skipped, because last month's winners tend to bounce back briefly),
3. buys the top 20% (the winners) and shorts the bottom 20% (the losers), equally weighted,
4. holds for one month, then throws the portfolio away and starts again.

Three things are reported for each market: the winners on their own, the winners minus the whole market, and the winners minus the losers.

---

## Why two markets go through one function

The comparison only means something if nothing differs between the two runs except the market. So the engine has one entry point, and the market is an argument:

```python
from momentum import run_momentum, summarise

result = run_momentum(monthly_returns, in_universe, formation_months=6, skip_months=1, fraction=0.20)
print(summarise(result["long_short"]))
```

- `monthly_returns` is a table with one row per month and one column per share.
- `in_universe` has the same shape and says which shares could be picked that month, using only what was known at the time.

The PSX and the S&P 500 each produce these two tables, and from there they go through identical code. The robustness grid and the sub-period split are loops over the arguments, not new code. If the S&P 500 run had shown strong momentum and the PSX run none (or the other way round), the difference could not come from the implementation.

---

## How to run it

```bash
git clone https://github.com/AhmedUsmanKhan/psx-momentum.git
cd psx-momentum
pip install pandas numpy matplotlib

python -m unittest discover tests     # 13 tests on the engine
python run_study.py                   # rebuilds every table and figure
```

The monthly panels in `data/clean/` are included, so those two commands work straight from a clone.

To rebuild the panels from the original sources:

```bash
python scripts/download_psx_daily.py 2014-01-01 2025-12-31    # about an hour; resumable
python scripts/download_sp500_prices.py
python scripts/download_market_series.py
python build_psx_panel.py
python build_sp500_panel.py
```

---

## How it's built

| File | What it does |
| --- | --- |
| `momentum.py` | The engine. Formation returns, picking winners and losers, turnover, trading costs, summary statistics and the rule-based universe. |
| `run_study.py` | Runs both markets and writes every table and figure: headline results, sub-periods, the robustness grid, the cost sweep and the dollar comparison. |
| `build_psx_panel.py` | Turns daily exchange files into monthly returns for every share that traded, including ones that later disappeared. |
| `build_sp500_panel.py` | Turns daily prices and dated index membership into monthly returns. |
| `check_against_imsciences.py` | Optional cross-check of PSX closing prices against a second source. |
| `scripts/` | Download scripts for the raw inputs. |
| `tests/test_momentum.py` | Unit tests for the engine. |
| `results/`, `figures/` | The outputs. |

Two design choices are worth knowing about:

- **No look-ahead.** A share can only be picked using returns and trading activity from before the holding month. There is a test that changes the final month's returns and checks that no earlier portfolio moves.
- **No survivorship bias on the PSX side.** The panel is built from every share that traded on each day, so companies that later failed stay in for the months they existed. 268 of the 760 shares stopped trading before the end of the sample.

### How the code is written

The two files that do the backtesting, `momentum.py` and `run_study.py`, follow the same rules:

- **One job per function.** Ranking, picking, turnover, costs and statistics are separate functions, and `run_study.py` has one function per table and one per figure.
- **Every function has a docstring** that says what goes in, what comes out, and why the step exists.
- **Names use the vocabulary of the method**: `formation_months`, `winners`, `losers`, `in_universe`, `round_trip_cost`.
- **No magic numbers.** The sample window, the cut-offs, the costs and the robustness grid are named settings at the top of `run_study.py`.
- **Comments explain decisions**, such as why the month before the holding month is skipped. They do not repeat the code.
- **Type hints on every function**, lines of at most 100 characters, and no unused imports (checked with `pyflakes`).

---

## Tests

```bash
python -m unittest discover tests
```

The 13 tests check that the engine:

- uses the right six-month window and skips the latest month,
- gives no signal when a month is missing,
- cannot see the future (no look-ahead),
- picks the top and bottom fifth and keeps both sides the same size,
- never holds a share outside the universe,
- finds momentum that was planted in simulated data,
- finds nothing in pure noise,
- only ever loses return to trading costs,
- gets a known drawdown and a known compounded return right.

---

## Limits

- The sample is 137 months. One crash and one rally carry a lot of weight.
- The PSX universe is a traded-value proxy for the KSE-100, not the official index list.
- The US panel is missing companies that were later acquired or delisted: it covers 72% of index members in 2014 and 97% in 2025. My US long-short series still has a 0.90 correlation with the published Kenneth French momentum factor.
- Portfolios are equally weighted, and trading costs are an estimate.
- Raw exchange files are not stored here. The download scripts fetch them from the sources: the PSX Data Portal, Yahoo Finance, the Kenneth French Data Library and IMF International Financial Statistics.
