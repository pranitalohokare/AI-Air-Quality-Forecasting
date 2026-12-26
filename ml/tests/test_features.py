"""All values here are randomly generated for testing only; they are not real readings."""
import unittest

import numpy as np
import pandas as pd

from preprocessing.features import POLLUTANTS, WEATHER, build, split


def fake_data(hours=600):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"datetime_utc": pd.date_range("2025-02-01", periods=hours, freq="h", tz="UTC"),
                       "location_id": 1})
    for p in POLLUTANTS:
        df[p] = rng.uniform(1, 100, hours)
    for name in WEATHER + ["wind_direction_10m"]:
        for day in (1, 2, 3):
            df[f"{name}_previous_day{day}"] = rng.uniform(0, 50, hours)
    return df


class FeatureTest(unittest.TestCase):
    def test_future_readings_do_not_change_inputs(self):
        data = fake_data()
        issue = data["datetime_utc"][400]
        changed = data.copy()
        changed.loc[changed["datetime_utc"] > issue - pd.Timedelta(hours=3), POLLUTANTS] += 1000
        for block in (1, 2, 3):
            a, _, times = build(data, "pm25", block)
            b, _, _ = build(changed, "pm25", block)
            row = times["issue_time"] == issue
            pd.testing.assert_frame_equal(a[row], b[row])

    def test_target_is_reading_at_target_time(self):
        data = fake_data()
        _, y, times = build(data, "pm25", 2)
        truth = data.set_index("datetime_utc")["pm25"]
        np.testing.assert_allclose(y, truth.loc[times["target_time"]])

    def test_split_has_no_overlap(self):
        _, _, times = build(fake_data(), "pm25", 3)
        cutoff = pd.Timestamp("2025-02-15", tz="UTC")
        train, test = split(times, cutoff)
        self.assertLess(times[train]["target_time"].max(), times[test]["issue_time"].min())


if __name__ == "__main__":
    unittest.main()
