"""
Build the monthly Pakistan Stock Exchange (PSX) panel from the daily files.

Input:  data/raw/psx_daily/YYYY-MM-DD.Z, one file per trading day from the
        PSX Data Portal. Every line is one symbol:
        date|symbol|sector|name|open|high|low|close|volume|LDCP
        (LDCP is the "last day closing price" the exchange compares today to.)

Output: data/clean/psx_monthly_returns.csv   month x symbol, return for the month
        data/clean/psx_monthly_value.csv     month x symbol, rupees traded in the month
        data/clean/psx_symbols.csv           symbol, name, sector, first and last day seen
        data/clean/psx_quality_log.txt       what was dropped or repaired, and how many

I keep every company that ever traded, including ones that later disappeared,
so the panel has no survivorship bias from using today's list.
"""
import glob
import gzip
import io
import os
import zipfile

import numpy as np
import pandas as pd

RAW_FOLDER = "data/raw/psx_daily"
CLEAN_FOLDER = "data/clean"

FUTURES_SECTOR = "40"          # deliverable and cash-settled futures contracts
FUND_SECTOR = "8980"           # closed-end mutual funds (the KSE-100 excludes them too)
OTHER_NON_EQUITY = {"36"}      # bonds and other listed debt

# PSX circuit breakers stop a share moving more than 10% or 1 rupee in a day,
# whichever is bigger. A larger gap between LDCP and the close is a new listing
# or a data error, not a real return.
MAX_DAILY_MOVE = 0.105
MAX_RUPEE_MOVE = 1.05


def read_daily_file(path: str) -> pd.DataFrame:
    """Read one day's file into a table. Older files are gzip, newer ones are zip."""
    raw = open(path, "rb").read()
    if raw[:2] == b"PK":
        archive = zipfile.ZipFile(io.BytesIO(raw))
        text = archive.read(archive.namelist()[0]).decode("latin1")
    else:
        text = gzip.decompress(raw).decode("latin1")

    columns = ["date", "symbol", "sector", "name", "open", "high", "low", "close", "volume", "ldcp"]
    table = pd.read_csv(io.StringIO(text), sep="|", header=None, usecols=range(10),
                        names=columns, dtype={"symbol": str, "sector": str, "name": str})
    # Take the date from the file name: it is cleaner than the 01JAN2014 text inside.
    table["date"] = pd.Timestamp(os.path.basename(path)[:10])
    return table


def keep_ordinary_shares(table: pd.DataFrame) -> pd.DataFrame:
    """Drop futures, funds, debt, rights and preference shares; keep common stock."""
    name = table["name"].fillna("").str.upper()
    symbol = table["symbol"].fillna("")
    is_other_market = table["sector"].isin({FUTURES_SECTOR, FUND_SECTOR} | OTHER_NON_EQUITY)
    is_derivative = symbol.str.contains("-", regex=False)              # e.g. ENGRO-JAN
    is_right_or_pref = (name.str.contains(r"\(R\)|\bPREF|\bPR\b|RIGHT|\bETF\b|\bTFC\b|\bSUKUK\b|MODARABA CERT")
                        | symbol.str.contains(r"R\d?$") & name.str.contains(r"\(R")
                        | symbol.str.endswith("PS"))
    return table[~(is_other_market | is_derivative | is_right_or_pref)]


def load_all_days() -> pd.DataFrame:
    """Stack every daily file into one long table of ordinary shares."""
    days = []
    for path in sorted(glob.glob(os.path.join(RAW_FOLDER, "*.Z"))):
        days.append(keep_ordinary_shares(read_daily_file(path)))
    table = pd.concat(days, ignore_index=True)
    for column in ["close", "volume", "ldcp"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    return table[(table["close"] > 0)].sort_values(["symbol", "date"])


def add_daily_returns(table: pd.DataFrame, log: list) -> pd.DataFrame:
    """
    Add each share's return for the day: close / LDCP - 1.

    I use LDCP and not yesterday's close from my own files because the exchange
    already lowers LDCP on the day a share goes ex-dividend, ex-bonus or
    ex-rights. Example from the data: Allied Bank closed at 95.62 on 19 March
    2014 and the next day's LDCP was 85.56, because of a bonus issue and a
    dividend. Close-to-close would call that a 10% loss. Close-to-LDCP does not,
    so these returns include dividends and are correct across share splits.

    A few rows break the exchange's own price limit (for example the first day
    of a new listing, where LDCP is the 10-rupee face value). Those are not
    returns anyone earned, so I set them to zero and count them.
    """
    limit = np.maximum(MAX_DAILY_MOVE * table["ldcp"], MAX_RUPEE_MOVE)
    beyond_limit = (table["close"] - table["ldcp"]).abs() > limit
    no_reference = ~(table["ldcp"] > 0)

    table["daily_return"] = table["close"] / table["ldcp"] - 1
    table.loc[beyond_limit | no_reference, "daily_return"] = 0.0

    log.append(f"daily observations: {len(table):,}")
    log.append(f"rows beyond the exchange price limit, set to zero return: {int(beyond_limit.sum()):,}")
    log.append(f"rows with no LDCP, set to zero return: {int(no_reference.sum()):,}")
    table["value_traded"] = table["close"] * table["volume"].fillna(0)
    return table


def to_monthly(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compound daily returns into monthly returns and add up rupees traded per month."""
    table["month"] = table["date"].dt.to_period("M")
    grouped = table.groupby(["month", "symbol"])
    monthly_return = grouped["daily_return"].apply(lambda r: (1 + r).prod() - 1).unstack("symbol")
    monthly_value = grouped["value_traded"].sum().unstack("symbol")
    return monthly_return, monthly_value


def main() -> None:
    os.makedirs(CLEAN_FOLDER, exist_ok=True)
    log = []

    table = load_all_days()
    log.append(f"trading days read: {table['date'].nunique():,} "
               f"({table['date'].min().date()} to {table['date'].max().date()})")
    log.append(f"ordinary-share symbols ever seen: {table['symbol'].nunique():,}")

    table = add_daily_returns(table, log)
    monthly_return, monthly_value = to_monthly(table)

    symbols = table.groupby("symbol").agg(name=("name", "last"), sector=("sector", "last"),
                                          first_day=("date", "min"), last_day=("date", "max"))
    last_day_in_data = table["date"].max()
    gone = symbols["last_day"] < last_day_in_data - pd.Timedelta(days=180)
    log.append(f"symbols that stopped trading before the end of the sample (kept in the panel): {int(gone.sum()):,}")

    monthly_return.to_csv(os.path.join(CLEAN_FOLDER, "psx_monthly_returns.csv"))
    monthly_value.to_csv(os.path.join(CLEAN_FOLDER, "psx_monthly_value.csv"))
    symbols.to_csv(os.path.join(CLEAN_FOLDER, "psx_symbols.csv"))
    open(os.path.join(CLEAN_FOLDER, "psx_quality_log.txt"), "w").write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
