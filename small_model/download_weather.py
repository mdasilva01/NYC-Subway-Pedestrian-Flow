"""
Hourly weather at JFK, Central Park and LaGuardia, from NOAA's Local Climatological Data (the
National Weather Service stations' own reports), in New York clock time.

    python download_weather.py

Writes data/weather.parquet (JFK), weather_central_park.parquet and
weather_laguardia.parquet, one row per hour from January 2023: temperature
and dew point (C), wind (m/s), visibility (km), precipitation (mm) and whether
snow was falling. NOAA stamps local standard time all year and the team's
weather files are in UTC; ridership is on New York clock time, so the hours are
converted here. The routine report at 51 minutes past covers the hour it falls in.
"""
import io
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
STATIONS = {"weather": "USW00094789", "weather_central_park": "USW00094728", "weather_laguardia": "USW00014732"}
URL = "https://www.ncei.noaa.gov/oa/local-climatological-data/v2/access/{0}/LCD_{1}_{0}.csv"
COLUMNS = {"temp": "HourlyDryBulbTemperature", "dew_point": "HourlyDewPointTemperature", "wind": "HourlyWindSpeed",
           "visibility": "HourlyVisibility", "precipitation": "HourlyPrecipitation"}


def fetch(year, station):
    with urllib.request.urlopen(URL.format(year, station), timeout=240) as r:
        t = pd.read_csv(io.BytesIO(r.read()), dtype=str, low_memory=False)
    return t[t.REPORT_TYPE.str.strip() == "FM-15"]  # the routine hourly reports


def save(name, station):
    with ThreadPoolExecutor(4) as pool:
        raw = pd.concat(pool.map(lambda y: fetch(y, station), range(2023, 2027)))
    # Flags such as a trailing "s" are dropped; "T" is a trace of rain.
    number = lambda c: pd.to_numeric(raw[c].str.replace("T", "0.05").str.extract(r"(-?\d*\.?\d+)")[0], errors="coerce")
    w = pd.DataFrame({k: number(c) for k, c in COLUMNS.items()})
    w["snow"] = raw.HourlyPresentWeatherType.fillna("").str.contains("SN").astype(float)
    when = pd.DatetimeIndex(pd.to_datetime(raw.DATE)).tz_localize("Etc/GMT+5").tz_convert("America/New_York").tz_localize(None)
    w = w.groupby(when.floor("h")).last()
    w = w.reindex(pd.date_range(w.index[0], w.index[-1], freq="h"))
    print(name, "missing before filling:", w.isna().sum().to_dict())
    w[["precipitation", "snow"]] = w[["precipitation", "snow"]].fillna(0)  # left out of the report when dry
    w = w.ffill()
    w.to_parquet(f"{OUT}/{name}.part")
    os.replace(f"{OUT}/{name}.part", f"{OUT}/{name}.parquet")
    print(len(w), "hours", w.index[0], "to", w.index[-1])


if __name__ == "__main__":
    for name, station in STATIONS.items():
        save(name, station)
