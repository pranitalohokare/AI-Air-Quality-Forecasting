"""Turn the hourly table into model inputs (X), targets and times, without future readings."""
import numpy as np
import pandas as pd

from data_collection.check_openaq import ML_DIR

DATA = ML_DIR / "data" / "processed" / "hourly.csv"
POLLUTANTS = ["pm25", "pm10", "no2", "so2", "co", "o3"]
DELAY = 3                      # hours: newest reading we assume has arrived at forecast time
LAGS = [3, 4, 6, 12, 24, 48, 168]          # hours before forecast time
WINDOWS = [6, 24, 72]
BLOCKS = {1: (1, 24), 2: (25, 48), 3: (49, 72)}   # forecast day: lead hours
WEATHER = ["temperature_2m", "relative_humidity_2m", "precipitation",
           "surface_pressure", "wind_speed_10m"]
TEST_START = pd.Timestamp("2026-10-01", tz="UTC")


def station_features(g, target, block, rng):
    """One row per forecast time, each with a randomly chosen lead hour inside the block."""
    g = g.set_index("datetime_utc").sort_index()
    g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="h"))
    n = len(g)
    lead = rng.integers(BLOCKS[block][0], BLOCKS[block][1] + 1, size=n)
    pos = np.arange(n)
    target_pos = pos + lead
    when = g.index + pd.to_timedelta(lead, unit="h")
    y_all = g[target] if target in g else pd.Series(np.nan, index=g.index)

    def at(series, positions):
        """Values at the given row numbers; empty when outside the data."""
        values = series.to_numpy(dtype=float)
        inside = (positions >= 0) & (positions < len(values))
        out = np.full(len(positions), np.nan)
        out[inside] = values[positions[inside]]
        return out

    X = {"location_id": np.full(n, g["location_id"].dropna().iloc[0]), "lead_hours": lead}
    for lag in LAGS:
        X[f"{target}_lag{lag}"] = y_all.shift(lag).to_numpy()
    known = y_all.shift(DELAY)                     # nothing newer than this is used
    for w in WINDOWS:
        X[f"{target}_mean{w}"] = known.rolling(w, min_periods=w // 2).mean().to_numpy()
    # latest already-known reading at the same hour of day as the hour being predicted
    days_back = np.ceil((lead + DELAY) / 24).astype(int)
    X[f"{target}_same_hour"] = at(y_all, target_pos - 24 * days_back)
    for p in POLLUTANTS:
        if p != target:
            other = (g[p] if p in g else pd.Series(np.nan, index=g.index)).shift(DELAY)
            X[f"{p}_last"] = other.to_numpy()
            X[f"{p}_mean24"] = other.rolling(24, min_periods=12).mean().to_numpy()
    # weather as it was forecast `block` days before the hour being predicted
    for name in WEATHER:
        X[name] = at(g[f"{name}_previous_day{block}"], target_pos)
    angle = np.deg2rad(at(g[f"wind_direction_10m_previous_day{block}"], target_pos))
    X["wind_sin"], X["wind_cos"] = np.sin(angle), np.cos(angle)
    local = when.tz_convert("Asia/Kolkata")
    X["hour"] = local.hour
    X["day_of_week"] = local.day_of_week
    X["month"] = local.month
    # 0 winter, 1 summer, 2 monsoon, 3 post-monsoon
    X["season"] = local.month.map({12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1,
                                   6: 2, 7: 2, 8: 2, 9: 2, 10: 3, 11: 3})
    X = pd.DataFrame(X)
    y = pd.Series(at(y_all, target_pos), name="target")
    times = pd.DataFrame({"issue_time": g.index, "target_time": when})
    return X, y, times


def build(data, target, block, seed=42):
    """Rows for all stations, keeping only those with a real target and some recent history."""
    rng = np.random.default_rng(seed)
    parts = [station_features(g, target, block, rng) for _, g in data.groupby("location_id")]
    X, y, times = (pd.concat(p, ignore_index=True) for p in zip(*parts))
    keep = y.notna() & X[f"{target}_mean24"].notna()
    return (X[keep].reset_index(drop=True), y[keep].reset_index(drop=True),
            times[keep].reset_index(drop=True))


def split(times, cutoff=TEST_START):
    """Boolean masks. Training targets all happen before testing forecasts are made."""
    return times["target_time"] < cutoff, times["issue_time"] >= cutoff


def load():
    data = pd.read_csv(DATA)
    data["datetime_utc"] = pd.to_datetime(data["datetime_utc"], utc=True)
    return data


def main():
    data = load()
    for target in POLLUTANTS:
        for block in BLOCKS:
            X, y, times = build(data, target, block)
            train, test = split(times)
            print(f"{target:5s} day {block}: {X.shape[1]} features, "
                  f"train {train.sum()}, test {test.sum()}")


if __name__ == "__main__":
    main()
