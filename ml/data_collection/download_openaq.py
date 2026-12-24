"""Download hourly OpenAQ data for stations with continuous history, then report completeness."""
import os

import pandas as pd
import requests
from dotenv import load_dotenv

from data_collection.check_openaq import ML_DIR, OUT as AVAILABILITY, get

START = "2025-02-01T00:00:00Z"
HOURLY_DIR = ML_DIR / "data" / "raw" / "openaq_hourly"
REPORT = ML_DIR / "data" / "raw" / "openaq_completeness.csv"


def select_sensors(avail):
    """Sensors of stations whose PM2.5 starts 2025-02, is still current, and misses <= 2 months."""
    pm = avail[avail["pollutant"] == "pm25"]
    good = pm[(pm["first"] == "2025-02") & (pm["last"] == pm["last"].max())
              & (pm["months_missing"] <= 2)]
    return avail[avail["location_id"].isin(good["location_id"]) & (avail["first"] == "2025-02")]


def to_rows(results):
    return [{"datetime_utc": d["period"]["datetimeFrom"]["utc"],
             "value": d["value"],
             "percent_complete": (d.get("coverage") or {}).get("percentComplete")}
            for d in results]


def completeness(df, start, end):
    """Percent of hours in [start, end) that have a non-negative reading."""
    times = pd.to_datetime(df.loc[df["value"] >= 0, "datetime_utc"], utc=True).dt.floor("h")
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    have = times[(times >= start) & (times < end)].nunique()
    return round(100 * have / ((end - start) / pd.Timedelta(hours=1)), 1)


def month_windows(start, end):
    """Split [start, end) into (from, to) pairs that break at month boundaries."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    edges = [start, *pd.date_range(start, end, freq="MS", inclusive="neither"), end]
    return [(a.strftime("%Y-%m-%dT%H:%M:%SZ"), b.strftime("%Y-%m-%dT%H:%M:%SZ"))
            for a, b in zip(edges, edges[1:])]


def download(session, sensor_id, end):
    rows = []
    for date_from, date_to in month_windows(START, end):
        # One month is at most 744 hours, so a single page of 1000 is enough.
        rows += to_rows(get(session, f"/sensors/{sensor_id}/hours", {
            "datetime_from": date_from, "datetime_to": date_to, "limit": 1000}))
    df = pd.DataFrame(rows, columns=["datetime_utc", "value", "percent_complete"])
    return df.drop_duplicates("datetime_utc").sort_values("datetime_utc")


def main():
    load_dotenv(ML_DIR / ".env")
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        raise SystemExit("OPENAQ_API_KEY is missing from ml/.env")
    session = requests.Session()
    session.headers["X-API-Key"] = key
    end = pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%dT00:00:00Z")

    sensors = select_sensors(pd.read_csv(AVAILABILITY))
    HOURLY_DIR.mkdir(parents=True, exist_ok=True)
    report, failed = [], 0
    for i, s in enumerate(sensors.to_dict("records"), 1):
        path = HOURLY_DIR / f"{s['location_id']}_{s['pollutant']}_{s['sensor_id']}.csv"
        print(f"[{i}/{len(sensors)}] {s['station']} / {s['pollutant']}")
        try:
            if path.exists():           # lets an interrupted run resume
                df = pd.read_csv(path)
            else:
                df = download(session, s["sensor_id"], end)
                df.to_csv(path, index=False)
        except (requests.RequestException, RuntimeError, KeyError) as exc:
            print(f"  FAILED: {exc}")
            failed += 1
            continue
        report.append({"location_id": s["location_id"], "station": s["station"],
                       "pollutant": s["pollutant"], "rows": len(df),
                       "negative_values": int((df["value"] < 0).sum()),
                       "median_value": df["value"].median(),
                       "percent_hours": completeness(df, START, end)})
    pd.DataFrame(report).to_csv(REPORT, index=False)
    print(f"Saved {REPORT}. Failed sensors: {failed}")


if __name__ == "__main__":
    main()
