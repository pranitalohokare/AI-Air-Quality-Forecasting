"""Latest official station reading from CPCB's data.gov.in feed.

The feed gives AQI sub-indices (not concentrations) for the current time only, so it is shown
to users but never used as a model input.
"""
import logging
import os
import time

import pandas as pd
import requests
from dotenv import load_dotenv

from data_collection.check_datagov import PAGE, URL, fetch_all
from data_collection.check_openaq import ML_DIR
from preprocessing.aqi import category

NAMES = {"PM2.5": "pm25", "PM10": "pm10", "NO2": "no2", "SO2": "so2",
         "CO": "co", "OZONE": "o3", "NH3": "nh3"}
MAX_AGE_HOURS = 6          # project choice
MATCH_DEGREES = 0.005      # about 500 m: station names differ between sources
KEEP_SECONDS, RETRY_SECONDS = 1800, 300
_cache = {"until": 0.0, "records": []}


def _page(key, offset):
    r = requests.get(URL, timeout=30, headers={"User-Agent": "Mozilla/5.0"}, params={
        "api-key": key, "format": "json", "limit": PAGE, "offset": offset,
        "filters[state]": "Maharashtra"})
    r.raise_for_status()
    return r.json()


def feed_records():
    """Cached feed rows; an empty list if the key is missing or the service fails."""
    if time.time() < _cache["until"]:
        return _cache["records"]
    load_dotenv(ML_DIR / ".env")
    key = os.getenv("DATA_GOV_IN_API_KEY")
    records = []
    if key:
        try:
            records = fetch_all(key, page=_page)[0]
        except (requests.RequestException, ValueError) as exc:
            logging.warning("data.gov.in failed: %s", type(exc).__name__)   # never log the key
    _cache.update(records=records,
                  until=time.time() + (KEEP_SECONDS if records else RETRY_SECONDS))
    return records


def station_reading(records, latitude, longitude, now):
    """AQI for the feed station at these coordinates, or None if missing, old or incomplete."""
    subs, updated = {}, None
    for row in records:
        try:
            if (abs(float(row["latitude"]) - latitude) > MATCH_DEGREES
                    or abs(float(row["longitude"]) - longitude) > MATCH_DEGREES):
                continue
            pollutant = NAMES[row["pollutant_id"]]
            value = float(row["avg_value"])
            stamp = pd.to_datetime(row["last_update"], format="%d-%m-%Y %H:%M:%S")
        except (KeyError, TypeError, ValueError):
            continue                       # "NA" values and malformed rows
        if 0 <= value <= 500:
            subs[pollutant] = int(value + 0.5)
            updated = stamp.tz_localize("Asia/Kolkata").tz_convert("UTC")
    if len(subs) < 3 or not ({"pm25", "pm10"} & set(subs)):
        return None
    if (pd.Timestamp(now) - updated).total_seconds() > MAX_AGE_HOURS * 3600:
        return None
    main = max(subs, key=subs.get)
    return {"source": "cpcb_data_gov_in", "time": updated.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "aqi": subs[main], "category": category(subs[main]), "main_pollutant": main,
            "sub_indices": subs}


def latest_reading(station, openaq_observed, as_of=None):
    """CPCB first, then OpenAQ's last measured AQI, otherwise None. Replays skip CPCB."""
    if as_of is None:
        official = station_reading(feed_records(), station["latitude"], station["longitude"],
                                   pd.Timestamp.now(tz="UTC"))
        if official:
            return official
    return {"source": "openaq", **openaq_observed} if openaq_observed else None
