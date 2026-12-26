"""Score hourly AQI forecasts for the next 72 hours from the saved XGBoost models, one forecast per station per day."""
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from preprocessing.aqi import CATEGORIES, aqi_from, forecast_average, rolling_average
from preprocessing.features import BLOCKS, DELAY, POLLUTANTS, TEST_START, load, station_features
from training.train_random_forest import RESULTS
from training.train_xgboost import MODEL_DIR

ISSUE_HOUR_UTC = 18            # 23:30 in India
POOR = CATEGORIES.index("Poor")


class FixedLead:
    """Stands in for the random generator so that every row gets the same lead hour."""
    def __init__(self, lead):
        self.lead = lead

    def integers(self, low, high, size):
        return np.full(size, self.lead)


def load_model(pollutant, day):
    model = xgb.XGBRegressor()
    model.load_model(MODEL_DIR / f"{pollutant}_day{day}.json")
    meta = json.loads((MODEL_DIR / f"{pollutant}_day{day}.meta.json").read_text())
    return model, meta["features"]


def forecast_station(g, models):
    """Returns issue times and {(pollutant, day): array of shape (issues, 24)}."""
    series = g.set_index("datetime_utc").sort_index()
    series = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="h"))
    index = series.index
    wanted = np.flatnonzero((index.hour == ISSUE_HOUR_UTC) & (index >= TEST_START))
    wanted = wanted[wanted + 72 < len(index)]
    out = {}
    for (pollutant, day), (model, features) in models.items():
        first, last = BLOCKS[day]
        columns = []
        for lead in range(first, last + 1):
            X = station_features(g, pollutant, day, FixedLead(lead))[0].iloc[wanted]
            predicted = model.predict(X[features]).clip(min=0).astype(float)
            # no recent readings for this pollutant: do not forecast it
            predicted[X[f"{pollutant}_mean24"].isna().to_numpy()] = np.nan
            columns.append(predicted)
        out[pollutant, day] = np.column_stack(columns)
    return series, wanted, out


def score(rows):
    d = pd.DataFrame(rows)
    results = []
    for (day, method), g in d.groupby(["day", "method"]):
        actual = g["actual_category"].map(CATEGORIES.index)
        forecast = g["category"].map(CATEGORIES.index)
        bad, warned = actual >= POOR, forecast >= POOR
        results.append({
            "day": day, "method": method, "n": len(g),
            "aqi_mae": round((g["aqi"] - g["actual_aqi"]).abs().mean(), 1),
            "category_accuracy": round(100 * (actual == forecast).mean(), 1),
            "within_one_category": round(100 * ((actual - forecast).abs() <= 1).mean(), 1),
            "poor_or_worse_hours": int(bad.sum()),
            "poor_hours_caught_pct": round(100 * warned[bad].mean(), 1) if bad.any() else np.nan,
            "false_alarm_pct": round(100 * (~bad)[warned].mean(), 1) if warned.any() else np.nan,
            "main_pollutant_match": round(100 * (g["main"] == g["actual_main"]).mean(), 1)})
    return pd.DataFrame(results)


def station_rows(location_id, series, wanted, forecasts):
    empty = np.full(len(series), np.nan)
    observed = {p: series[p].to_numpy(dtype=float) if p in series else empty for p in POLLUTANTS}
    actual = {p: rolling_average(observed[p], p) for p in POLLUTANTS}
    rows = []
    for i, pos in enumerate(wanted):
        predicted, persisted = {}, {}
        for p in POLLUTANTS:
            recent = observed[p][pos - 23:pos + 1].copy()
            recent[-DELAY:] = np.nan            # not yet received at forecast time
            future = np.concatenate([forecasts[p, day][i] for day in BLOCKS])
            predicted[p] = forecast_average(recent, future, p)
            persisted[p] = actual[p][pos - DELAY]    # last known value, held constant
        for lead in range(1, 73):
            truth_values = {p: actual[p][pos + lead] for p in POLLUTANTS}
            forecast_values = {p: predicted[p][lead - 1] for p in POLLUTANTS}
            # compare all three on exactly the same pollutants
            shared = [p for p in POLLUTANTS if all(
                pd.notna(x[p]) for x in (truth_values, forecast_values, persisted))]
            truth = aqi_from({p: truth_values[p] for p in shared})
            if truth is None:
                continue
            for method, values in (("xgboost", forecast_values), ("persistence", persisted)):
                f = aqi_from({p: values[p] for p in shared})
                rows.append({"location_id": location_id, "issue_time": series.index[pos],
                             "lead_hours": lead, "day": (lead - 1) // 24 + 1,
                             "method": method, "aqi": f["aqi"], "category": f["category"],
                             "main": f["main_pollutant"], "actual_aqi": truth["aqi"],
                             "actual_category": truth["category"],
                             "actual_main": truth["main_pollutant"]})
    return rows


def main():
    data = load()
    models = {(p, d): load_model(p, d) for p in POLLUTANTS for d in BLOCKS}
    rows = []
    for location_id, g in data.groupby("location_id"):
        print(g["station"].iloc[0])
        series, wanted, forecasts = forecast_station(g, models)
        rows += station_rows(location_id, series, wanted, forecasts)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS / "predictions" / "aqi_hourly.csv", index=False)
    results = score(rows)
    results.to_csv(RESULTS / "aqi_metrics.csv", index=False)
    print(results.to_string(index=False))
    d = pd.DataFrame(rows)
    d = d[(d["day"] == 1) & (d["method"] == "xgboost")]
    for column, label in (("actual_main", "actual"), ("main", "forecast")):
        print(f"Main pollutant share, {label} (%):",
              (100 * d[column].value_counts(normalize=True)).round(1).to_dict())


if __name__ == "__main__":
    main()
