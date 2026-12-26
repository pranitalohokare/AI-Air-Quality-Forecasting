"""SHAP explanations for the XGBoost forecasts.

SHAP values come from XGBoost's built-in TreeSHAP (pred_contribs=True). They describe how the
model used its inputs. They do not show what caused the pollution.
"""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from evaluation.evaluate_aqi import FixedLead, load_model
from preprocessing.features import (BLOCKS, POLLUTANTS, TEST_START, WEATHER, build, load, split,
                                    station_features)
from training.train_random_forest import RESULTS

OUT = RESULTS / "shap"
NOTE = "This explains the model's prediction, not the physical cause of pollution."
NAMES = {"pm25": "PM2.5", "pm10": "PM10", "no2": "NO2", "so2": "SO2", "co": "CO", "o3": "ozone"}
FIXED = {"temperature_2m": ("forecast temperature", "°C"),
         "relative_humidity_2m": ("forecast humidity", "%"),
         "precipitation": ("forecast rainfall", "mm"),
         "surface_pressure": ("forecast air pressure", "hPa"),
         "wind_speed_10m": ("forecast wind speed", "km/h"),
         "wind_sin": ("forecast wind direction (east-west)", ""),
         "wind_cos": ("forecast wind direction (north-south)", ""),
         "hour": ("hour of day", ""), "day_of_week": ("day of week", ""),
         "month": ("month", ""), "season": ("season", ""),
         "lead_hours": ("hours ahead", ""), "location_id": ("station", "")}


def describe(feature):
    """Plain-language name and unit for a model input."""
    if feature in FIXED:
        return FIXED[feature]
    pollutant, kind = feature.split("_", 1)
    name = NAMES[pollutant]
    if kind.startswith("lag"):
        return f"{name} {kind[3:]} hours before the forecast was made", "µg/m³"
    if kind.startswith("mean"):
        return f"average {name} over a recent {kind[4:]}-hour period", "µg/m³"
    if kind == "same_hour":
        return f"latest known {name} at the same time of day", "µg/m³"
    return f"latest available {name}", "µg/m³"


def contributions(model, X):
    """SHAP values (rows x features) and the base value of each row."""
    matrix = xgb.DMatrix(X)
    values = model.get_booster().predict(matrix, pred_contribs=True)
    return values[:, :-1], values[:, -1]


def explain_row(model, row, pollutant, top=3):
    """Structured explanation of one prediction. `row` is a one-row DataFrame."""
    values, base = contributions(model, row)
    items = []
    for feature, amount in zip(row.columns, values[0]):
        label, unit = describe(feature)
        value = row[feature].iloc[0]
        value = None if pd.isna(value) else round(float(value), 2)
        shown = "not available" if value is None else f"{value:g} {unit}".strip()
        # codes such as station or season number mean nothing to a reader
        detail = "" if feature in ("location_id", "season", "wind_sin", "wind_cos") else f" ({shown})"
        direction = "raised" if amount > 0 else "lowered"
        items.append({"feature": feature, "label": label, "value": value,
                      "contribution": round(float(amount), 2),
                      "text": f"The {label}{detail} {direction} the {NAMES[pollutant]} "
                              f"forecast by {abs(amount):.1f} µg/m³."})
    items.sort(key=lambda i: -abs(i["contribution"]))
    return {"pollutant": pollutant, "unit": "µg/m³",
            "base_value": round(float(base[0]), 2),
            "prediction": round(max(float(base[0] + values[0].sum()), 0), 2),
            "increasing": [i for i in items if i["contribution"] > 0][:top],
            "decreasing": [i for i in items if i["contribution"] < 0][:top],
            "note": NOTE}


def explain_forecast(data, location_id, issue_time, lead_hours, pollutant):
    """Explain one station's forecast made at `issue_time` (UTC) for `lead_hours` ahead."""
    if not 1 <= lead_hours <= 72:
        raise ValueError("lead_hours must be between 1 and 72")
    day = next(d for d, (a, b) in BLOCKS.items() if a <= lead_hours <= b)
    g = data[data["location_id"] == location_id]
    if g.empty:
        raise ValueError(f"unknown station {location_id}")
    X, _, times = station_features(g, pollutant, day, FixedLead(lead_hours))
    match = (times["issue_time"] == pd.Timestamp(issue_time)).to_numpy()
    if not match.any():
        raise ValueError("no data for that forecast time")
    model, features = load_model(pollutant, day)
    row = X.loc[match, features]
    if pd.isna(X.loc[match, f"{pollutant}_mean24"].iloc[0]):
        raise ValueError("not enough recent readings to forecast this pollutant")
    if row[[c for c in WEATHER if c in row.columns]].isna().any(axis=None):
        raise ValueError("no weather forecast for that hour")
    result = explain_row(model, row, pollutant)
    result.update(location_id=int(location_id), lead_hours=lead_hours,
                  issue_time=str(pd.Timestamp(issue_time)))
    return result


def latest_example(data, lead_hours=12):
    """Newest PM2.5 forecast from any station that has enough recent readings."""
    readings = data.dropna(subset=["pm25"]).sort_values("datetime_utc", ascending=False)
    for row in readings.itertuples():
        try:
            return explain_forecast(data, row.location_id, row.datetime_utc, lead_hours, "pm25")
        except ValueError:
            continue
    raise ValueError("no station has enough recent PM2.5 readings")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    OUT.mkdir(parents=True, exist_ok=True)
    data = load()
    importance = []
    for pollutant in POLLUTANTS:
        for day in BLOCKS:
            X, _, times = build(data, pollutant, day)
            X = X[split(times, TEST_START)[1]]
            X = X.sample(min(2000, len(X)), random_state=42)
            model, features = load_model(pollutant, day)
            X = X[features]
            values, _ = contributions(model, X)
            importance += [{"pollutant": pollutant, "day": day, "feature": f,
                            "mean_abs_shap": float(v)}
                           for f, v in zip(features, np.abs(values).mean(axis=0))]
            if day == 1:
                for kind, name in (("bar", "importance"), ("dot", "beeswarm")):
                    shap.summary_plot(values, X, plot_type=kind, show=False, max_display=15)
                    plt.title(f"{NAMES[pollutant]} day 1")
                    plt.tight_layout()
                    plt.savefig(OUT / f"{pollutant}_{name}.png", dpi=130)
                    plt.close("all")
        print(f"explained {pollutant}")
    pd.DataFrame(importance).to_csv(OUT / "global_importance.csv", index=False)

    example = latest_example(data)
    (OUT / "example_explanation.json").write_text(
        json.dumps(example, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(example, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
