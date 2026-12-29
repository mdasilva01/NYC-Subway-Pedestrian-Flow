"""
Hourly ridership, transfers and student-fare rides per station complex, in raw
counts, from the MTA's public datasets on data.ny.gov.

    python download_ridership.py 2024-04            one month
    python download_ridership.py 2023-01 2026-12    a range, inclusive

Writes data/months/YYYY-MM.parquet next to this file (ignored by git). Months
already there are skipped, so it can be rerun after a failure; delete a month's
file to fetch it again. Hours with no riders have no row. Buses and the
Roosevelt Island tram are left out, the Staten Island Railway is kept.
"""
import io
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "months")
LIMIT = 1_000_000


def fetch(month):
    path = f"{OUT}/{month}.parquet"
    if os.path.exists(path):
        return f"{month} already here"
    p = pd.Period(month, "M")
    query = urllib.parse.urlencode({
        "$select": "station_complex_id,transit_timestamp,sum(ridership) as rides,sum(transfers) as moves,"
                   "sum(case(fare_class_category like '%Student%',ridership,true,0)) as student_rides",
        "$where": f"transit_mode != 'tram' AND transit_timestamp >= '{p.start_time:%Y-%m-%dT%H:%M:%S}' "
                  f"AND transit_timestamp < '{(p + 1).start_time:%Y-%m-%dT%H:%M:%S}'",
        "$group": "station_complex_id,transit_timestamp",
        "$order": "station_complex_id,transit_timestamp",
        "$limit": LIMIT,
    })
    dataset = "wujg-7c2s" if p.year <= 2024 else "5wq4-mkjj"  # 2020-2024, and 2025 on
    t0 = time.time()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(f"https://data.ny.gov/resource/{dataset}.csv?{query}", timeout=300) as r:
                raw = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429 or attempt == 3:
                raise RuntimeError(f"{month}: {e.code} {e.read()[:300]}") from e
        except OSError:
            if attempt == 3:
                raise
        time.sleep(5 * 2**attempt)
    t = pd.read_csv(io.BytesIO(raw), parse_dates=["transit_timestamp"])
    if not 0 < len(t) < LIMIT:
        raise RuntimeError(f"{month}: got {len(t)} rows")
    t = t.rename(columns={"rides": "ridership", "moves": "transfers", "student_rides": "students"})
    t = t.astype({"station_complex_id": "int32", "ridership": "int32", "transfers": "int32", "students": "int32"})
    t.to_parquet(path + ".part", compression="zstd", index=False)
    os.replace(path + ".part", path)
    return f"{month} {len(t)} rows, {len(raw) / 1e6:.1f} MB, {time.time() - t0:.0f}s"


def main():
    os.makedirs(OUT, exist_ok=True)
    months = [str(m) for m in pd.period_range(sys.argv[1], sys.argv[-1], freq="M")]
    failed = 0
    with ThreadPoolExecutor(4) as pool:  # four at a time, to go easy on the server
        for job in [pool.submit(fetch, m) for m in months]:
            try:
                print(job.result(), flush=True)
            except Exception as e:
                failed += 1
                print("FAILED", e, flush=True)
    sys.exit(failed > 0)


if __name__ == "__main__":
    main()
