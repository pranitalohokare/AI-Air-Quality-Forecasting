"""Metrics used for every model, so that comparisons are like for like."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def scores(y_true, y_pred):
    return {"n": len(y_true),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else np.nan}


def by_station(y_true, y_pred, stations):
    """Scores for all stations together, then for each station."""
    y_true, y_pred, stations = map(np.asarray, (y_true, y_pred, stations))
    rows = [{"location_id": "ALL", **scores(y_true, y_pred)}]
    for s in np.unique(stations):
        m = stations == s
        rows.append({"location_id": str(int(s)), **scores(y_true[m], y_pred[m])})
    return rows
