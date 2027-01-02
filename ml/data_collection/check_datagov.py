"""Show what CPCB's data.gov.in feed currently holds for Pune district."""
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from data_collection.check_openaq import ML_DIR

URL = "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
PAGE = 100


def get_page(key, offset):
    """One page of rows, retried up to 4 times. The key is never printed."""
    for attempt in range(4):
        try:
            r = requests.get(URL, timeout=180, headers={"User-Agent": "Mozilla/5.0"}, params={
                "api-key": key, "format": "json", "limit": PAGE, "offset": offset,
                "filters[state]": "Maharashtra"})
            if r.ok:
                return r.json()
            problem = f"HTTP {r.status_code}"
        except (requests.RequestException, ValueError) as exc:
            problem = type(exc).__name__
        print(f"  {problem}: retrying page at row {offset}")
        time.sleep(10 * (attempt + 1))
    raise SystemExit(f"data.gov.in failed ({problem}). Try again later.")


def fetch_all(key, page=get_page):
    records, total = [], None
    while total is None or len(records) < total:
        body = page(key, len(records))
        rows = body.get("records", [])
        total = int(body.get("total", 0))
        if not rows:
            break
        records += rows
        print(f"  {len(records)} of {total} rows")
    return records, total


def pune_only(records):
    """Stations inside a rough rectangle around Pune district."""
    df = pd.DataFrame(records)
    if df.empty:
        return df
    lat = pd.to_numeric(df["latitude"], errors="coerce")
    lon = pd.to_numeric(df["longitude"], errors="coerce")
    return df[lat.between(17.9, 19.4) & lon.between(73.3, 75.2)]


def main():
    load_dotenv(ML_DIR / ".env")
    key = os.getenv("DATA_GOV_IN_API_KEY")
    if not key:
        raise SystemExit("DATA_GOV_IN_API_KEY is missing from ml/.env")
    records, total = fetch_all(key)
    print(f"{len(records)} of {total} Maharashtra rows received")
    df = pune_only(records)
    if df.empty:
        raise SystemExit("No rows found around Pune district")
    out = ML_DIR / "data" / "raw" / "datagov_pune.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    summary = df.groupby(["city", "station"]).agg(
        last_update=("last_update", "max"), pollutants=("pollutant_id", "nunique"))
    print(summary.to_string())
    print(f"\n{df['station'].nunique()} stations. Saved to {out}")


if __name__ == "__main__":
    main()
