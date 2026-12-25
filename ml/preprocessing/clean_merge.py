"""Clean hourly pollutant readings and merge them with weather. Gaps stay empty."""
import numpy as np
import pandas as pd

from data_collection.check_openaq import ML_DIR, OUT as AVAILABILITY
from data_collection.download_openaq import HOURLY_DIR, select_sensors
from data_collection.download_weather import OUT_DIR as WEATHER_DIR, START

PROCESSED = ML_DIR / "data" / "processed"
# Repeating the exact same value for this many hours suggests a stuck sensor (project choice).
STUCK_HOURS = {"pm25": 6, "pm10": 6}
DEFAULT_STUCK_HOURS = 24
PM_CEILING = 999      # CPCB excludes higher particulate readings from its AQI


def to_hourly(df):
    """Label each reading with the first whole hour by which its one-hour period has ended."""
    start = pd.to_datetime(df["datetime_utc"], utc=True)
    hour = (start + pd.Timedelta(hours=1)).dt.ceil("h")
    values = pd.Series(df["value"].to_numpy(dtype=float), index=hour)
    return values.groupby(level=0).mean()


def clean(series, pollutant):
    """Return (cleaned series, counts). `series` must be on a complete hourly index."""
    s = series.copy()
    is_pm = pollutant in ("pm25", "pm10")
    negative = s < 0
    zero = (s == 0) if is_pm else pd.Series(False, index=s.index)
    too_high = (s > PM_CEILING) if is_pm else pd.Series(False, index=s.index)
    s[negative | zero | too_high] = np.nan
    run = (s != s.shift()).cumsum()          # new number whenever the value changes
    length = s.groupby(run).transform("size")
    stuck = s.notna() & (length >= STUCK_HOURS.get(pollutant, DEFAULT_STUCK_HOURS))
    s[stuck] = np.nan
    return s, {"negative": int(negative.sum()), "zero_pm": int(zero.sum()),
               "above_ceiling": int(too_high.sum()), "stuck": int(stuck.sum())}


def build_station(station, sensors):
    series = {}
    for s in sensors.to_dict("records"):
        path = HOURLY_DIR / f"{s['location_id']}_{s['pollutant']}_{s['sensor_id']}.csv"
        new = to_hourly(pd.read_csv(path))
        old = series.get(s["pollutant"])
        series[s["pollutant"]] = new if old is None else old.combine_first(new)
    last = max(x.index.max() for x in series.values() if len(x))
    grid = pd.date_range(pd.Timestamp(START, tz="UTC"), last, freq="h")

    table, report = pd.DataFrame(index=grid), []
    for pollutant, raw in series.items():
        raw = raw.reindex(grid)
        table[pollutant], counts = clean(raw, pollutant)
        report.append({"station": station, "pollutant": pollutant,
                       "readings": int(raw.notna().sum()), **counts,
                       "kept": int(table[pollutant].notna().sum()),
                       "percent_hours": round(100 * table[pollutant].notna().mean(), 1),
                       "p99": round(table[pollutant].quantile(0.99), 1),
                       "max": table[pollutant].max()})
    return table, report


def main():
    sensors = select_sensors(pd.read_csv(AVAILABILITY))
    tables, report = [], []
    for location_id, group in sensors.groupby("location_id"):
        station = group["station"].iloc[0]
        print(station)
        table, rows = build_station(station, group)
        weather = pd.read_csv(WEATHER_DIR / f"{location_id}.csv")
        weather.index = pd.to_datetime(weather.pop("datetime_utc"), utc=True)
        table = table.join(weather, how="left")
        table.insert(0, "station", station)
        table.insert(0, "location_id", location_id)
        tables.append(table)
        report += rows
    PROCESSED.mkdir(parents=True, exist_ok=True)
    data = pd.concat(tables).rename_axis("datetime_utc").reset_index()
    data.to_csv(PROCESSED / "hourly.csv", index=False)
    pd.DataFrame(report).to_csv(PROCESSED / "cleaning_report.csv", index=False)
    print(f"Saved {len(data)} rows from {len(tables)} stations to {PROCESSED}")


if __name__ == "__main__":
    main()
