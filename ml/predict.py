"""Live 72-hour forecasts for the backend.

    from predict import get_forecast
    result = get_forecast(latitude, longitude)

One-time setup on the ML laptop:   python -m predict --export-stations
"""
import functools
import json
import logging
import math
import os
import sys

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from data_collection.check_openaq import ML_DIR, OUT as AVAILABILITY, get
from data_collection.download_openaq import select_sensors, to_rows
from data_collection.official_reading import latest_reading
from data_collection.regional_aqi import regional_aqi
from evaluation.evaluate_aqi import FixedLead, load_model
from explainability.shap_explain import explain_row
from preprocessing.aqi import aqi_from, forecast_average, rolling_average
from preprocessing.clean_merge import clean, to_hourly
from preprocessing.features import BLOCKS, DELAY, POLLUTANTS, WEATHER, station_features

STATIONS = ML_DIR / "models" / "stations.json"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"
WEATHER_NAMES = WEATHER + ["wind_direction_10m"]
MODEL_VERSION = "xgb-1.0"
NEARBY_KM = 5              # project choice, not validated
DELAYED_HOURS = 6          # project choice
MAX_AGE_HOURS = 36         # older than this: no station forecast (project choice)
MIN_HOURS = 12             # readings needed in 24 h, as in training
HISTORY_DAYS = 9           # enough for the 168-hour lag


def export_stations():
    stations = []
    for location_id, g in select_sensors(pd.read_csv(AVAILABILITY)).groupby("location_id"):
        first = g.iloc[0]
        stations.append({"location_id": int(location_id), "name": first["station"],
                         "latitude": float(first["latitude"]),
                         "longitude": float(first["longitude"]),
                         "sensors": {r.pollutant: int(r.sensor_id) for r in g.itertuples()}})
    STATIONS.write_text(json.dumps(stations, indent=2), encoding="utf-8")
    print(f"Saved {len(stations)} stations to {STATIONS}")


def load_stations():
    return json.loads(STATIONS.read_text(encoding="utf-8"))


def distance_km(lat1, lon1, lat2, lon2):
    a = (math.sin(math.radians(lat2 - lat1) / 2) ** 2 + math.cos(math.radians(lat1))
         * math.cos(math.radians(lat2)) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371 * math.asin(math.sqrt(a))


def nearest_station(latitude, longitude, stations):
    return min(((s, distance_km(latitude, longitude, s["latitude"], s["longitude"]))
                for s in stations), key=lambda pair: pair[1])


@functools.lru_cache(maxsize=1)
def load_models():
    return {(p, d): load_model(p, d) for p in POLLUTANTS for d in BLOCKS}


def fetch_readings(station, now):
    load_dotenv(ML_DIR / ".env")
    key = os.getenv("OPENAQ_API_KEY")
    if not key:
        raise RuntimeError("OPENAQ_API_KEY is not set")
    session = requests.Session()
    session.headers["X-API-Key"] = key
    start = now - pd.Timedelta(days=HISTORY_DAYS + 2)     # allow for delayed data
    return {p: to_rows(get(session, f"/sensors/{sensor}/hours", {
        "datetime_from": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datetime_to": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 1000}))
        for p, sensor in station["sensors"].items() if p in POLLUTANTS}


def fetch_weather(station):
    r = requests.get(WEATHER_URL, timeout=30, params={
        "latitude": station["latitude"], "longitude": station["longitude"],
        "hourly": ",".join(WEATHER_NAMES), "past_days": 7, "forecast_days": 5,
        "timezone": "GMT"})
    r.raise_for_status()
    weather = pd.DataFrame(r.json()["hourly"])
    weather.index = pd.to_datetime(weather.pop("time"), utc=True)
    return weather


def last_particulate_time(readings, now):
    """Newest hour that has a PM reading and enough PM history to forecast from, or None."""
    found = []
    for p in ("pm25", "pm10"):
        if not readings.get(p):
            continue
        s = to_hourly(pd.DataFrame(readings[p]))
        s = s[(s > 0) & (s <= 999) & (s.index <= now)]
        for t in s.index[::-1]:
            if ((s.index > t - pd.Timedelta(hours=24)) & (s.index <= t)).sum() >= MIN_HOURS:
                found.append(t)
                break
    return max(found) if found else None


def make_forecast(station, readings, weather, now, models, explain_hours=None):
    """Pure calculation: no network access.

    If data is late, the forecast is made from the last reading (as the models were trained,
    with a 3-hour gap) and only the hours still in the future are returned.
    """
    current = pd.Timestamp(now).floor("h")
    last_data = last_particulate_time(readings, current)
    age = None if last_data is None else (current - last_data).total_seconds() / 3600
    usable = age is not None and age <= MAX_AGE_HOURS
    issue = min(current, last_data + pd.Timedelta(hours=DELAY)) if usable else current
    skipped = int((current - issue) / pd.Timedelta(hours=1))      # forecast hours already past
    if not usable:
        readings = {}
    grid = pd.date_range(issue - pd.Timedelta(days=HISTORY_DAYS),
                         issue + pd.Timedelta(hours=72), freq="h")
    past = grid <= issue
    table = pd.DataFrame(index=grid)
    for p in POLLUTANTS:
        series = pd.Series(np.nan, index=grid)
        if readings.get(p):
            raw = to_hourly(pd.DataFrame(readings[p])).reindex(grid[past])
            series.loc[past] = clean(raw, p)[0]
        table[p] = series
    # training used forecasts made 1-3 days ahead; live we use the newest forecast for all
    for name in WEATHER_NAMES:
        for day in BLOCKS:
            table[f"{name}_previous_day{day}"] = weather[name].reindex(grid).astype(float)
    table["location_id"] = station["location_id"]
    table = table.rename_axis("datetime_utc").reset_index()
    here = int(past.sum()) - 1

    predicted, rows = {p: np.full(72, np.nan) for p in POLLUTANTS}, {}
    for p in POLLUTANTS:
        for day, (first, last) in BLOCKS.items():
            model, features = models[p, day]
            for lead in range(first, last + 1):
                X = station_features(table, p, day, FixedLead(lead))[0].iloc[[here]]
                if pd.isna(X[f"{p}_mean24"].iloc[0]):
                    continue
                if X[[c for c in WEATHER if c in features]].isna().any(axis=None):
                    continue
                row = X[features]
                predicted[p][lead - 1] = max(float(model.predict(row)[0]), 0)
                rows[p, lead] = (model, row)

    observed = table.loc[past].tail(24)
    averages = {p: forecast_average(observed[p].to_numpy(), predicted[p], p) for p in POLLUTANTS}
    latest = None
    if usable:
        recent = {p: rolling_average(table.loc[past, p], p) for p in POLLUTANTS}
        at = int(np.flatnonzero(grid == last_data)[0])
        result = aqi_from({p: recent[p][at] if pd.notna(table[p].iloc[at]) else np.nan
                           for p in POLLUTANTS})
        if result:
            latest = {"time": last_data.strftime("%Y-%m-%dT%H:%M:%SZ"), "aqi": result["aqi"],
                      "category": result["category"],
                      "main_pollutant": result["main_pollutant"]}
    wanted = list(range(skipped + 1, 73))
    if explain_hours is None:          # first, 24th, 48th and last returned hour
        explain_hours = [wanted[i] for i in (0, 23, 47, -1) if i < len(wanted)]
    forecast, first_with_aqi = [], True
    for lead in wanted:
        values = {p: predicted[p][lead - 1] for p in POLLUTANTS}
        result = aqi_from({p: averages[p][lead - 1] if pd.notna(values[p]) else np.nan
                           for p in POLLUTANTS})
        explanation = None
        main = result["main_pollutant"] if result else None
        # the first hour that has an AQI is always explained, even if earlier hours are empty
        explain_now = main and (lead in explain_hours or first_with_aqi)
        first_with_aqi = first_with_aqi and not main
        if explain_now:
            try:
                explanation = explain_row(*rows[main, lead], main)
            except Exception as exc:    # a failed explanation must not lose the forecast
                logging.warning("explanation failed: %s", exc)
        forecast.append({
            "time": (issue + pd.Timedelta(hours=lead)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "aqi": result["aqi"] if result else None,
            "category": result["category"] if result else None,
            "main_pollutant": main,
            "pollutants": {p: None if pd.isna(v) else round(float(v), 1)
                           for p, v in values.items()},
            "explanation": explanation})

    if all(entry["aqi"] is None for entry in forecast):
        status = "insufficient_data"
    else:
        status = "data_delayed" if age > DELAYED_HOURS else "ok"
    return {"source": "station_model", "status": status,
            "station_id": station["location_id"], "station_name": station["name"],
            "generated_at": pd.Timestamp(now).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "last_data_at": None if last_data is None else
            last_data.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data_age_hours": None if age is None else int(age),
            "latest_observed": latest,
            "model_version": MODEL_VERSION, "forecast": forecast}


def station_forecast(station, now=None):
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    return make_forecast(station, fetch_readings(station, now), fetch_weather(station),
                         now, load_models())


def get_forecast(latitude, longitude, as_of=None):
    """Station model near a station; regional estimate elsewhere or if station data is too old.

    as_of replays an earlier time (testing only); it does not affect the regional estimate.
    """
    station, km = nearest_station(latitude, longitude, load_stations())
    result = station_forecast(station, as_of) if km <= NEARBY_KM else None
    observed = result.get("latest_observed") if result else None
    if result is None:
        result = {**regional_aqi(latitude, longitude), "status": "ok"}
    elif result["status"] == "insufficient_data":
        try:
            result = {**regional_aqi(latitude, longitude), "status": "station_data_unavailable",
                      "station_last_data_at": result["last_data_at"]}
        except requests.RequestException as exc:
            # keep the empty station result instead of crashing
            result["regional_error"] = type(exc).__name__
    result["nearest_station"] = {"name": station["name"], "distance_km": round(km, 1)}
    # a station's reading is not shown as local to someone far from it
    result["latest_reading"] = (latest_reading(station, observed, as_of)
                                if km <= NEARBY_KM else None)
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--export-stations"]:
        export_stations()
    else:
        # optional third argument replays an earlier UTC time, for testing only
        out = get_forecast(float(sys.argv[1]), float(sys.argv[2]), *sys.argv[3:4])
        print({k: v for k, v in out.items() if k != "forecast"})
        print(json.dumps(out["forecast"][:1], indent=2, ensure_ascii=False))
        print(sum(e["aqi"] is not None for e in out["forecast"]), "future hours with AQI")
