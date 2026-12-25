"""Report how old the newest PM2.5 reading is at each selected station."""
import os

import pandas as pd
import requests
from dotenv import load_dotenv

from data_collection.check_openaq import ML_DIR, OUT as AVAILABILITY, get
from data_collection.download_openaq import select_sensors

REPORT = ML_DIR / "data" / "raw" / "openaq_latest.csv"


def age_hours(timestamp, now):
    return round((pd.Timestamp(now) - pd.Timestamp(timestamp)).total_seconds() / 3600, 1)


def main():
    load_dotenv(ML_DIR / ".env")
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        raise SystemExit("OPENAQ_API_KEY is missing from ml/.env")
    session = requests.Session()
    session.headers["X-API-Key"] = key

    sensors = select_sensors(pd.read_csv(AVAILABILITY))
    rows = []
    for s in sensors[sensors["pollutant"] == "pm25"].to_dict("records"):
        row = {"station": s["station"], "latest_utc": None, "age_hours": None}
        try:
            latest = get(session, f"/locations/{s['location_id']}/latest")
            times = [d["datetime"]["utc"] for d in latest if d["sensorsId"] == s["sensor_id"]]
            if times:
                row["latest_utc"] = times[0]
                row["age_hours"] = age_hours(times[0], pd.Timestamp.now(tz="UTC"))
        except (requests.RequestException, RuntimeError, KeyError) as exc:
            print(f"  {s['station']} FAILED: {exc}")
        rows.append(row)
    report = pd.DataFrame(rows)
    report.to_csv(REPORT, index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
