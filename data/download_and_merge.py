"""Build the hourly meter and weather table from the public source archives."""
import json
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/processed/hourly.csv"
METER_URL = ("https://archive.ics.uci.edu/static/public/235/"
             "individual+household+electric+power+consumption.zip")
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
ZONE = "Europe/Paris"


def fetch(url, path):
    """Publish a complete response atomically and reuse it on later runs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        return
    for attempt in range(3):
        part = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                part = Path(out.name)
                with urlopen(Request(url, headers={"User-Agent": "SceauxPeakLedger/1.0"}),
                             timeout=120) as response:
                    while chunk := response.read(1024 * 1024):
                        out.write(chunk)
            part.replace(path)
            return
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if part:
                part.unlink(missing_ok=True)


def hourly_totals(minutes):
    wall = pd.to_datetime(minutes["Date"] + " " + minutes["Time"],
                          format="%d/%m/%Y %H:%M:%S", errors="raise")
    # The source has naive wall times and no DST fold marker.
    utc = wall.dt.tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
    power = pd.to_numeric(minutes["Global_active_power"], errors="raise")
    series = pd.Series(power.to_numpy(), index=pd.DatetimeIndex(utc))
    series = series.loc[series.index.notna()].sort_index()
    if not series.index.is_unique:
        raise ValueError("Duplicate unambiguous meter minutes")
    return series.resample("h").agg(["sum", "count"]), int(utc.isna().sum())


def hourly_means(totals):
    hour = pd.DataFrame({"load_kw": totals["sum"] / totals["count"].replace(0, float("nan")),
                         "meter_minutes": totals["count"]})
    hour.loc[hour.meter_minutes < 54, "load_kw"] = float("nan")
    return hour


def aggregate_meter(minutes):
    totals, unresolved = hourly_totals(minutes)
    return hourly_means(totals), unresolved


def read_meter(archive, chunksize=75000):
    parts, unresolved = [], 0
    with zipfile.ZipFile(archive) as z:
        with z.open("household_power_consumption.txt") as f:
            reader = pd.read_csv(f, sep=";", usecols=["Date", "Time", "Global_active_power"],
                                 na_values=["?"], dtype={"Date": str, "Time": str},
                                 chunksize=chunksize)
            for minutes in reader:
                totals, skipped = hourly_totals(minutes)
                parts.append(totals)
                unresolved += skipped
    totals = pd.concat(parts).groupby(level=0).sum().resample("h").sum()
    if totals["count"].gt(60).any():
        raise ValueError("More than 60 valid readings in one UTC hour")
    return hourly_means(totals), unresolved


def read_weather(index):
    frames = []
    for year in sorted(set(index.year)):
        dates = index[index.year == year]
        params = {"latitude": 48.78, "longitude": 2.29, "timezone": "GMT",
                  "start_date": str(dates.min().date()), "end_date": str(dates.max().date()),
                  "hourly": "temperature_2m,relative_humidity_2m", "models": "era5_land"}
        path = RAW / f"era5-land-{params['start_date']}-{params['end_date']}.json"
        fetch(WEATHER_URL + "?" + urlencode(params), path)
        payload = json.loads(path.read_bytes())
        if payload["utc_offset_seconds"] != 0:
            raise ValueError("Expected UTC weather")
        hourly = pd.DataFrame(payload["hourly"])
        hourly.index = pd.to_datetime(hourly.pop("time"), utc=True)
        frames.append(hourly)
    weather = pd.concat(frames, verify_integrity=True)
    if not index.isin(weather.index).all():
        raise ValueError("Weather response omitted one or more hourly timestamps")
    return weather.rename(columns={"temperature_2m": "temperature_c",
                                  "relative_humidity_2m": "humidity_pct"})


def main():
    archive = RAW / "household.zip"
    fetch(METER_URL, archive)
    meter, dst_rows = read_meter(archive)
    merged = meter.join(read_weather(meter.index), validate="one_to_one")
    if merged[["temperature_c", "humidity_pct"]].isna().any().any():
        raise ValueError("Archive returned missing hourly weather values")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=OUTPUT.parent, delete=False, mode="w",
                                     newline="", encoding="utf-8") as f:
        merged.to_csv(f, index_label="time_utc", float_format="%.6f", lineterminator="\n")
    Path(f.name).replace(OUTPUT)
    print(f"{len(merged):,} UTC hours, {merged.load_kw.isna().sum():,} unusable load hours, "
          f"{dst_rows:,} unresolved local minute stamps. Saved {OUTPUT}")


if __name__ == "__main__":
    main()
