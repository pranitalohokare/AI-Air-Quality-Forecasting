"""Report which OpenAQ stations near a point have data, and for which months."""
import os
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

BASE = "https://api.openaq.org/v3"
LAT, LON = 18.5204, 73.8567          # Pune city centre
RADIUS_M = 25000                     # API maximum
POLLUTANTS = {"pm25", "pm10", "no2", "so2", "co", "o3", "nh3"}
ML_DIR = Path(__file__).resolve().parents[1]
OUT = ML_DIR / "data" / "raw" / "openaq_availability.csv"


def get(session, path, params=None):
    """GET one endpoint, waiting and retrying when rate limited or the server fails."""
    for attempt in range(5):
        try:
            r = session.get(f"{BASE}{path}", params=params, timeout=90)
        except (requests.Timeout, requests.ConnectionError) as exc:
            problem = type(exc).__name__
        else:
            if r.status_code not in (408, 429) and r.status_code < 500:
                r.raise_for_status()
                time.sleep(1.1)          # stay under the rate limit
                return r.json()["results"]
            problem = f"HTTP {r.status_code}"
        wait = 15 * (attempt + 1)
        print(f"  {problem}: retrying in {wait} s")
        time.sleep(wait)
    raise RuntimeError(f"Gave up on {path} ({problem})")


def summarise_months(months):
    """months: 'YYYY-MM' strings. Returns first, last, months present, months missing."""
    present = sorted(set(months))
    if not present:
        return {"first": None, "last": None, "months_present": 0, "months_missing": 0}
    span = pd.period_range(present[0], present[-1], freq="M")
    return {"first": present[0], "last": present[-1],
            "months_present": len(present),
            "months_missing": len(span) - len(present)}


def main():
    load_dotenv(ML_DIR / ".env")
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        raise SystemExit("OPENAQ_API_KEY is missing. Copy .env.example to .env and add it.")
    session = requests.Session()
    session.headers["X-API-Key"] = key

    stations = get(session, "/locations", {
        "coordinates": f"{LAT},{LON}", "radius": RADIUS_M, "limit": 1000})
    print(f"Found {len(stations)} locations")

    rows = []
    for st in stations:
        for sensor in st.get("sensors", []):
            name = sensor["parameter"]["name"]
            if name not in POLLUTANTS:
                continue
            base = {"location_id": st["id"], "station": st["name"],
                    "provider": (st.get("provider") or {}).get("name"),
                    "latitude": st["coordinates"]["latitude"],
                    "longitude": st["coordinates"]["longitude"],
                    "sensor_id": sensor["id"], "pollutant": name,
                    "units": sensor["parameter"]["units"]}
            try:
                data = get(session, f"/sensors/{sensor['id']}/days/monthly", {"limit": 1000})
                months = [d["period"]["datetimeFrom"]["local"][:7] for d in data]
                rows.append({**base, **summarise_months(months), "error": ""})
            except (requests.RequestException, RuntimeError, KeyError) as exc:
                rows.append({**base, "error": str(exc)})
            print(f"  checked {st['name']} / {name}")

    if not rows:
        raise SystemExit("No pollutant sensors found.")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print(f"Saved {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
