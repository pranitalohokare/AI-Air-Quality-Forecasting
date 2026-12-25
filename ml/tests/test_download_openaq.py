"""All values here are made up for testing only; they are not real readings."""
import unittest

import pandas as pd

from data_collection.download_openaq import completeness, month_windows, select_sensors


class DownloadTest(unittest.TestCase):
    def test_completeness_ignores_negative_values(self):
        df = pd.DataFrame({"datetime_utc": ["2025-02-01T00:00:00Z", "2025-02-01T01:00:00Z"],
                           "value": [10.0, -999.0]})
        self.assertEqual(completeness(df, "2025-02-01T00:00:00Z", "2025-02-01T04:00:00Z"), 25.0)

    def test_select_sensors_keeps_every_current_station(self):
        df = pd.DataFrame({"location_id": [1, 1, 2, 3], "pollutant": ["pm25", "no2", "pm25", "pm25"],
                           "last": ["2026-12", "2026-12", "2026-12", "2022-07"]})
        self.assertEqual(list(select_sensors(df)["location_id"]), [1, 1, 2])

    def test_month_windows(self):
        windows = month_windows("2025-02-01T00:00:00Z", "2025-03-10T00:00:00Z")
        self.assertEqual(windows, [("2025-02-01T00:00:00Z", "2025-03-01T00:00:00Z"),
                                   ("2025-03-01T00:00:00Z", "2025-03-10T00:00:00Z")])


if __name__ == "__main__":
    unittest.main()
