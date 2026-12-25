"""All values here are made up for testing only; they are not real readings."""
import unittest

import pandas as pd

from preprocessing.clean_merge import clean, to_hourly


class CleanTest(unittest.TestCase):
    def test_hour_label_never_precedes_end_of_reading(self):
        df = pd.DataFrame({"datetime_utc": ["2025-02-01T00:30:00Z", "2025-02-01T03:00:00Z"],
                           "value": [1.0, 2.0]})
        self.assertEqual([t.hour for t in to_hourly(df).index], [2, 4])

    def test_invalid_and_stuck_values_become_empty(self):
        index = pd.date_range("2025-02-01", periods=10, freq="h", tz="UTC")
        raw = pd.Series([-1.0, 0.0, 1500.0, 40.0, 7, 7, 7, 7, 7, 7], index=index)
        cleaned, counts = clean(raw, "pm25")
        self.assertEqual(int(cleaned.notna().sum()), 1)
        self.assertEqual(counts, {"negative": 1, "zero_pm": 1, "above_ceiling": 1, "stuck": 6})


if __name__ == "__main__":
    unittest.main()
