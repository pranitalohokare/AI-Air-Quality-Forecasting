"""Tests date splitting and column names only; no weather data is used."""
import unittest

from data_collection.download_weather import COLUMNS, date_chunks


class WeatherTest(unittest.TestCase):
    def test_chunks_have_no_gap_or_overlap(self):
        self.assertEqual(date_chunks("2025-01-01", "2025-01-05", days=2),
                         [("2025-01-01", "2025-01-02"), ("2025-01-03", "2025-01-04"),
                          ("2025-01-05", "2025-01-05")])

    def test_forecast_columns(self):
        self.assertEqual(len(COLUMNS), 24)
        self.assertIn("wind_speed_10m_previous_day3", COLUMNS)


if __name__ == "__main__":
    unittest.main()
