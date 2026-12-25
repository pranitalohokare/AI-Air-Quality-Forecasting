"""Download hourly Open-Meteo weather for each station, including what was forecast 1-3 days ahead."""
import time

import pandas as pd
import requests

from data_collection.check_openaq import ML_DIR, OUT as AVAILABILITY
from data_collection.download_openaq import select_sensors

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
START = "2025-02-01"
OUT_DIR = ML_DIR / "data" / "raw" / "weather"
VARIABLES = ["temperature_2m", "relative_humidity_2m", "precipitation",
             "surface_pressure", "wind_speed_10m", "wind_direction_10m"]
# "" = latest model run; _previous_dayN = value predicted N days before that hour
COLUMNS = [v + s for v in VARIABLES
           for s in ["", "_previous_day1", "_previous_day2", "_previous_day3"]]


def date_chunks(start, end, days=90):
    """Split the inclusive date range into inclusive (from, to) chunks."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    chunks = []
    while start <= end:
        stop = min(start + pd.Timedelta(days=days - 1), end)
        chunks.append((start.strftime("%Y-%m-%d"), stop.strftime("%Y-%m-%d")))
        start = stop + pd.Timedelta(days=1)
    return chunks


def fetch(latitude, longitude, start, end):
    params = {"latitude": latitude, "longitude": longitude, "start_date": start,
              "end_date": end, "hourly": ",".join(COLUMNS), "timezone": "GMT"}
    for attempt in range(5):
        try:
            r = requests.get(URL, params=params, timeout=90)
        except (requests.Timeout, requests.ConnectionError) as exc:
            problem = type(exc).__name__
        else:
            if r.status_code != 429 and r.status_code < 500:
                if not r.ok:
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                time.sleep(2)
                return pd.DataFrame(r.json()["hourly"])
            problem = f"HTTP {r.status_code}"
        wait = 20 * (attempt + 1)
        print(f"  {problem}: retrying in {wait} s")
        time.sleep(wait)
    raise RuntimeError(f"Gave up ({problem})")


def main():
    sensors = select_sensors(pd.read_csv(AVAILABILITY))
    stations = sensors.drop_duplicates("location_id").to_dict("records")
    end = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    failed = 0
    for i, s in enumerate(stations, 1):
        print(f"[{i}/{len(stations)}] {s['station']}")
        path = OUT_DIR / f"{s['location_id']}.csv"
        if path.exists():
            continue
        try:
            df = pd.concat([fetch(s["latitude"], s["longitude"], a, b)
                            for a, b in date_chunks(START, end)], ignore_index=True)
        except (RuntimeError, KeyError) as exc:
            print(f"  FAILED: {exc}")
            failed += 1
            continue
        df = df.rename(columns={"time": "datetime_utc"})
        df.to_csv(path, index=False)
        filled = (100 * df[COLUMNS].notna().mean()).round(1)
        print(f"  {len(df)} rows, least complete column: {filled.idxmin()} {filled.min()}%")
    print(f"Done. Failed stations: {failed}")


if __name__ == "__main__":
    main()
