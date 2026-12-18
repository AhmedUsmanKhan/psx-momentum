"""
Download the PSX daily market-summary file for every weekday in a date range.

Source: PSX Data Portal, https://dps.psx.com.pk/download/mkt_summary/YYYY-MM-DD.Z
Each file lists every symbol traded that day (open, high, low, close, volume,
and LDCP = last day's closing price).

The script is resumable: files already on disk are skipped, and days the
portal has no file for (weekends, holidays) are written to missing_days.txt
so we do not ask for them again.

Usage: python scripts/download_psx_daily.py 2014-01-01 2025-12-31
"""
import datetime
import os
import sys
import time
import urllib.error
import urllib.request

OUT = "data/raw/psx_daily"
URL = "https://dps.psx.com.pk/download/mkt_summary/{}.Z"
os.makedirs(OUT, exist_ok=True)

start = datetime.date.fromisoformat(sys.argv[1])
end = datetime.date.fromisoformat(sys.argv[2])
step = int(sys.argv[3]) if len(sys.argv) > 3 else 1   # worker count
offset = int(sys.argv[4]) if len(sys.argv) > 4 else 0  # this worker's index

missing_path = os.path.join(OUT, "missing_days.txt")
missing = set(open(missing_path).read().split()) if os.path.exists(missing_path) else set()

day, i = start, 0
while day <= end:
    i += 1
    name = day.isoformat()
    path = os.path.join(OUT, name + ".Z")
    wanted = day.weekday() < 5 and i % step == offset
    if wanted and name not in missing and not os.path.exists(path):
        for attempt in range(6):
            try:
                req = urllib.request.Request(URL.format(name), headers={"User-Agent": "Mozilla/5.0"})
                data = urllib.request.urlopen(req, timeout=40).read()
                if data[:2] in (b"PK", b"\x1f\x8b"):      # zip or gzip = a real file
                    open(path, "wb").write(data)
                else:                                      # an HTML page = no file
                    open(missing_path, "a").write(name + "\n")
                break
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    open(missing_path, "a").write(name + "\n")
                    break
                time.sleep(3)
            except Exception:
                time.sleep(2 + attempt * 2)                # server dropped us; wait and retry
        time.sleep(0.4)
    day += datetime.timedelta(days=1)
print("done", start, end, offset)
