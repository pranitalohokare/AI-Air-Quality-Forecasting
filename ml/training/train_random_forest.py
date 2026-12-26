"""Train the Random Forest comparison models and score them against a simple baseline."""
import json
import time

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from data_collection.check_openaq import ML_DIR
from evaluation.metrics import by_station, scores
from preprocessing.features import BLOCKS, POLLUTANTS, TEST_START, build, load, split

MODEL_DIR = ML_DIR / "models" / "random_forest"
RESULTS = ML_DIR / "evaluation" / "results"
CANDIDATES = [{"max_depth": 20, "min_samples_leaf": 5},
              {"max_depth": 16, "min_samples_leaf": 10},
              {"max_depth": 14, "min_samples_leaf": 25}]
# Validation periods, both inside the training data (winter and monsoon)
FOLDS = [("2026-01-01", "2026-04-01"), ("2026-07-01", "2026-10-01")]


def make_model(settings):
    return RandomForestRegressor(n_estimators=100, max_features=0.33, max_samples=0.5,
                                 n_jobs=-1, random_state=42, **settings)


def baseline(X, target):
    """Latest known reading at the same hour of day, else the last 24-hour mean."""
    return X[f"{target}_same_hour"].fillna(X[f"{target}_mean24"])


def tune(data):
    """Choose settings once, on PM2.5 day 1, using only data before the test period."""
    X, y, times = build(data, "pm25", 1)
    results = []
    for settings in CANDIDATES:
        errors = []
        for start, end in FOLDS:
            start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
            train, later = split(times, start)
            valid = later & (times["target_time"] < end)
            model = make_model(settings).fit(X[train], y[train])
            errors.append(scores(y[valid], model.predict(X[valid]))["rmse"])
        results.append(sum(errors) / len(errors))
        print(f"  {settings}: validation RMSE {results[-1]:.2f}")
    return CANDIDATES[results.index(min(results))]


def main():
    data = load()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS / "predictions").mkdir(parents=True, exist_ok=True)

    settings_path = MODEL_DIR / "settings.json"
    if settings_path.exists():
        settings = json.loads(settings_path.read_text())
    else:
        print("Choosing settings...")
        settings = tune(data)
        settings_path.write_text(json.dumps(settings))
    print("Using", settings)

    rows = []
    for target in POLLUTANTS:
        for day in BLOCKS:
            X, y, times = build(data, target, day)
            train, test = split(times, TEST_START)
            path = MODEL_DIR / f"{target}_day{day}.joblib"
            if path.exists():
                saved = joblib.load(path)
            else:
                start = time.time()
                model = make_model(settings).fit(X[train], y[train])
                saved = {"model": model, "features": list(X.columns),
                         "train_seconds": round(time.time() - start, 1)}
                joblib.dump(saved, path, compress=3)
            predictions = {
                "baseline": baseline(X[test], target),
                "random_forest": saved["model"].predict(X[test][saved["features"]])}
            out = times[test].assign(location_id=X.loc[test, "location_id"],
                                     actual=y[test], **predictions)
            out.to_csv(RESULTS / "predictions" / f"rf_{target}_day{day}.csv", index=False)
            for name, pred in predictions.items():
                seconds = saved["train_seconds"] if name == "random_forest" else 0
                rows += [{"model": name, "pollutant": target, "day": day, **r,
                          "train_seconds": seconds}
                         for r in by_station(y[test], pred, X.loc[test, "location_id"])]
                s = scores(y[test], pred)
                print(f"{target} day {day} {name:13s} MAE {s['mae']:.1f} "
                      f"RMSE {s['rmse']:.1f} R2 {s['r2']:.2f}")
            pd.DataFrame(rows).to_csv(RESULTS / "random_forest_metrics.csv", index=False)
    print(f"Saved {RESULTS / 'random_forest_metrics.csv'}")


if __name__ == "__main__":
    main()
