"""CPCB National AQI from pollutant averages. All inputs are in µg/m³, including CO."""
import numpy as np
import pandas as pd

INDEX = [0, 50, 100, 200, 300, 400, 500]
# Concentration at each INDEX point. The last (500) point is a project assumption,
# because CPCB leaves the Severe band open-ended. CO is in mg/m³ here.
BREAKPOINTS = {
    "pm25": [0, 30, 60, 90, 120, 250, 380],
    "pm10": [0, 50, 100, 250, 350, 430, 510],
    "no2": [0, 40, 80, 180, 280, 400, 520],
    "so2": [0, 40, 80, 380, 800, 1600, 2400],
    "co": [0, 1, 2, 10, 17, 34, 46],
    "o3": [0, 50, 100, 168, 208, 748, 948],
}
CATEGORIES = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
EIGHT_HOUR = ("co", "o3")


def sub_index(pollutant, concentration):
    if pollutant == "co":
        concentration = concentration / 1000
    return int(np.interp(concentration, BREAKPOINTS[pollutant], INDEX) + 0.5)


def category(aqi):
    return CATEGORIES[int(np.searchsorted([50, 100, 200, 300, 400], aqi))]


def aqi_from(averages):
    """averages: {pollutant: value or NaN}. Returns None if CPCB's minimum is not met."""
    subs = {p: sub_index(p, v) for p, v in averages.items() if pd.notna(v)}
    if len(subs) < 3 or not ({"pm25", "pm10"} & set(subs)):
        return None
    main = max(subs, key=subs.get)
    return {"aqi": subs[main], "category": category(subs[main]),
            "main_pollutant": main, "sub_indices": subs}


def rolling_average(values, pollutant):
    """CPCB averaging for each hour: last 8 h for CO and O3, last 24 h for the others."""
    window, needed = (8, 5) if pollutant in EIGHT_HOUR else (24, 16)
    s = pd.Series(np.asarray(values, dtype=float))
    return s.rolling(window, min_periods=needed).mean().to_numpy()


def forecast_average(observed_24h, predicted_72h, pollutant):
    """Averages for each forecast hour.

    observed_24h: the 24 hours ending at the forecast time, NaN where not yet received.
    predicted_72h: forecasts for the following 72 hours.
    """
    joined = np.concatenate([observed_24h, predicted_72h])
    return rolling_average(joined, pollutant)[len(observed_24h):]
