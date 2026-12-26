"""Regional AQI estimate for any location, from Open-Meteo (CAMS model). Not a measurement.

Does not use our XGBoost model. No API key is needed for non-commercial use.
"""
import json
import sys

import pandas as pd
import requests

from preprocessing.aqi import aqi_from, rolling_average

URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
VARIABLES = {"pm25": "pm2_5", "pm10": "pm10", "no2": "nitrogen_dioxide",
             "so2": "sulphur_dioxide", "co": "carbon_monoxide", "o3": "ozone"}
ATTRIBUTION = "Modelled data: CAMS, via Open-Meteo.com (CC BY 4.0)"


def build_forecast(hourly, now, hours=72):
    """Turn Open-Meteo's `hourly` block into AQI entries for the hours after `now`."""
    times = pd.to_datetime(hourly["time"], utc=True)
    values = {p: pd.to_numeric(pd.Series(hourly[name]), errors="coerce").to_numpy(dtype=float)
              for p, name in VARIABLES.items()}
    averages = {p: rolling_average(v, p) for p, v in values.items()}
    wanted = [i for i, t in enumerate(times) if t > now][:hours]
    forecast = []
    for i in wanted:
        # do not report a pollutant whose value for this hour is missing
        result = aqi_from({p: averages[p][i] if pd.notna(values[p][i]) else float("nan")
                           for p in VARIABLES})
        forecast.append({
            "time": times[i].strftime("%Y-%m-%dT%H:%M:%SZ"),
            "aqi": result["aqi"] if result else None,
            "category": result["category"] if result else None,
            "main_pollutant": result["main_pollutant"] if result else None,
            "pollutants": {p: None if pd.isna(values[p][i]) else round(float(values[p][i]), 1)
                           for p in VARIABLES}})
    return forecast


def regional_aqi(latitude, longitude, hours=72):
    """Raises ValueError for bad input and requests.RequestException if the service fails."""
    if not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("latitude or longitude is out of range")
    response = requests.get(URL, timeout=30, params={
        "latitude": latitude, "longitude": longitude, "hourly": ",".join(VARIABLES.values()),
        "past_days": 2, "forecast_days": 5, "timezone": "GMT"})
    response.raise_for_status()
    now = pd.Timestamp.now(tz="UTC")
    return {"source": "regional_estimate",
            "label": "Regional model estimate (about 45 km), not a local measurement",
            "attribution": ATTRIBUTION,
            "latitude": latitude, "longitude": longitude,
            "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "forecast": build_forecast(response.json()["hourly"], now, hours)}


if __name__ == "__main__":
    lat, lon = (float(x) for x in sys.argv[1:3])
    result = regional_aqi(lat, lon)
    print(f"{len(result['forecast'])} hours. {result['label']}")
    print(json.dumps(result["forecast"][:3], indent=2))
