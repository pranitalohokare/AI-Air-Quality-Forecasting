"""All values here are made up for testing only; they are not real readings."""
import unittest

import pandas as pd

from data_collection.download_openaq import completeness, select_sensors


class DownloadTest(unittest.TestCase):
    def test_completeness_ignores_negative_values(self):
        df = pd.DataFrame({"datetime_utc": ["2025-02-01T00:00:00Z", "2025-02-01T01:00:00Z"],
                           "value": [10.0, -999.0]})
        self.assertEqual(completeness(df, "2025-02-01T00:00:00Z", "2025-02-01T04:00:00Z"), 25.0)

    def test_select_sensors(self):
        df = pd.DataFrame({"location_id": [1, 1, 2], "pollutant": ["pm25", "no2", "pm25"],
                           "first": ["2025-02", "2025-02", "2020-11"],
                           "last": ["2026-12"] * 3, "months_missing": [0, 0, 30]})
        self.assertEqual(list(select_sensors(df)["location_id"]), [1, 1])


if __name__ == "__main__":
    unittest.main()
