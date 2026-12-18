"""
Cross-check my PSX prices against a second, independent source.

The IMSciences "Open Doors" files (Institute of Management Sciences, Peshawar)
give daily prices for KSE companies up to 20 February 2015. Only the companies
starting with A and B are still downloadable, so this is a spot check, not a
second panel: for every share and day that appears in both sources between
January 2014 and February 2015, do the two closing prices agree?
"""
import glob
import io
import os
import zipfile

import pandas as pd

from build_psx_panel import read_daily_file

IMS_FOLDERS = ["data/raw/imsciences/folder1.zip", "data/raw/imsciences/folder2.zip"]


def load_imsciences() -> pd.DataFrame:
    """Read every Excel file in the two IMSciences folders into one table."""
    parts = []
    for folder in IMS_FOLDERS:
        archive = zipfile.ZipFile(folder)
        for name in archive.namelist():
            if not name.endswith(".xls"):
                continue
            sheet = pd.read_excel(io.BytesIO(archive.read(name)), usecols=[0, 1, 5], names=["symbol", "date", "close"], header=0)
            parts.append(sheet)
    table = pd.concat(parts, ignore_index=True)
    table["date"] = pd.to_datetime(table["date"], errors="coerce")
    table["close"] = pd.to_numeric(table["close"], errors="coerce")
    return table.dropna()


def load_psx(first_day: str, last_day: str) -> pd.DataFrame:
    """Read my PSX daily files for the overlap period."""
    days = []
    for path in sorted(glob.glob("data/raw/psx_daily/*.Z")):
        day = os.path.basename(path)[:10]
        if first_day <= day <= last_day:
            days.append(read_daily_file(path)[["date", "symbol", "close"]])
    table = pd.concat(days, ignore_index=True)
    table["close"] = pd.to_numeric(table["close"], errors="coerce")
    return table


def main() -> None:
    theirs = load_imsciences()
    mine = load_psx("2014-01-01", "2015-02-20")
    both = mine.merge(theirs, on=["symbol", "date"], suffixes=("_psx", "_ims"))
    gap = (both["close_psx"] / both["close_ims"] - 1).abs()

    lines = [
        f"IMSciences files read: {theirs['symbol'].nunique()} symbols, last day {theirs['date'].max().date()}",
        f"share-days in both sources (Jan 2014 to Feb 2015): {len(both):,} across {both['symbol'].nunique()} symbols",
        f"closing prices that agree to within 0.5%: {(gap <= 0.005).mean():.2%}",
        f"closing prices that differ by more than 5%: {(gap > 0.05).mean():.2%}",
        f"median absolute difference: {gap.median():.4%}",
    ]
    os.makedirs("results", exist_ok=True)
    open("results/imsciences_check.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(both[gap > 0.05].head(10).to_string())


if __name__ == "__main__":
    main()
