"""Train the production XGBoost models on the same rows and test period as Random Forest."""
import json
import time

import pandas as pd
import xgboost as xgb

from data_collection.check_openaq import ML_DIR
from evaluation.metrics import by_station, scores
from preprocessing.features import BLOCKS, POLLUTANTS, TEST_START, build, load, split
from training.train_random_forest import FOLDS, RESULTS

MODEL_DIR = ML_DIR / "models" / "xgboost"
VERSION = "xgb-1.0"
COMMON = {"subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5,
          "n_jobs": -1, "random_state": 42}
CANDIDATES = [
    {"objective": "reg:squarederror", "n_estimators": 400, "learning_rate": 0.03,
     "max_depth": 6, "min_child_weight": 10},
    {"objective": "reg:squarederror", "n_estimators": 600, "learning_rate": 0.02,
     "max_depth": 4, "min_child_weight": 10},
    {"objective": "reg:squarederror", "n_estimators": 300, "learning_rate": 0.03,
     "max_depth": 8, "min_child_weight": 30},
    # less sensitive to extreme spikes
    {"objective": "reg:absoluteerror", "n_estimators": 500, "learning_rate": 0.05,
     "max_depth": 6, "min_child_weight": 10},
]


def make_model(settings):
    return xgb.XGBRegressor(**COMMON, **settings)


def tune(data):
    """Same data and validation periods as used for Random Forest."""
    X, y, times = build(data, "pm25", 1)
    results = []
    for settings in CANDIDATES:
        folds = []
        for start, end in FOLDS:
            start, end = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
            train, later = split(times, start)
            valid = later & (times["target_time"] < end)
            model = make_model(settings).fit(X[train], y[train])
            folds.append(scores(y[valid], model.predict(X[valid])))
        rmse = sum(f["rmse"] for f in folds) / len(folds)
        mae = sum(f["mae"] for f in folds) / len(folds)
        results.append(rmse)
        print(f"  {settings['objective']} depth {settings['max_depth']}: "
              f"validation RMSE {rmse:.2f}, MAE {mae:.2f}")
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
        settings_path.write_text(json.dumps(settings, indent=2))
    print("Using", settings)

    rows = []
    for target in POLLUTANTS:
        for day in BLOCKS:
            X, y, times = build(data, target, day)
            train, test = split(times, TEST_START)
            path = MODEL_DIR / f"{target}_day{day}.json"
            meta_path = MODEL_DIR / f"{target}_day{day}.meta.json"
            if path.exists() and meta_path.exists():
                meta = json.loads(meta_path.read_text())
                model = xgb.XGBRegressor()
                model.load_model(path)
            else:
                start = time.time()
                model = make_model(settings).fit(X[train], y[train])
                meta = {"version": VERSION, "pollutant": target, "day": day,
                        "features": list(X.columns), "settings": settings,
                        "train_rows": int(train.sum()),
                        "train_end": str(times[train]["target_time"].max()),
                        "train_seconds": round(time.time() - start, 1),
                        "xgboost_version": xgb.__version__}
                model.save_model(path)
            # pollutant concentrations cannot be negative
            predicted = model.predict(X[test][meta["features"]]).clip(min=0)
            stations = X.loc[test, "location_id"]
            s = scores(y[test], predicted)
            meta["test_scores"] = s
            meta_path.write_text(json.dumps(meta, indent=2))
            out = times[test].assign(location_id=stations, actual=y[test], xgboost=predicted)
            out.to_csv(RESULTS / "predictions" / f"xgb_{target}_day{day}.csv", index=False)
            rows += [{"model": "xgboost", "pollutant": target, "day": day, **r,
                      "train_seconds": meta["train_seconds"]}
                     for r in by_station(y[test], predicted, stations)]
            pd.DataFrame(rows).to_csv(RESULTS / "xgboost_metrics.csv", index=False)
            print(f"{target} day {day} MAE {s['mae']:.1f} RMSE {s['rmse']:.1f} R2 {s['r2']:.2f}")
    print(f"Saved {RESULTS / 'xgboost_metrics.csv'}")


if __name__ == "__main__":
    main()
