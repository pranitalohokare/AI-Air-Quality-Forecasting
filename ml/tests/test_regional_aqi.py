"""All values here are made up for testing only; they are not real air quality data."""
import unittest

import pandas as pd

from data_collection.regional_aqi import VARIABLES, build_forecast, regional_aqi


def fake_hourly(hours=168):
    times = pd.date_range("2026-01-01", periods=hours, freq="h")
    block = {"time": list(times.strftime("%Y-%m-%dT%H:%M"))}
    for name in VARIABLES.values():
        block[name] = [20.0] * hours
    block["pm2_5"] = [90.0] * hours
    return block


class RegionalTest(unittest.TestCase):
    now = pd.Timestamp("2026-01-03T10:30:00Z")

    def test_72_future_hours_with_cpcb_aqi(self):
        forecast = build_forecast(fake_hourly(), self.now)
        self.assertEqual(len(forecast), 72)
        self.assertEqual(forecast[0]["time"], "2026-01-03T11:00:00Z")
        self.assertEqual((forecast[0]["aqi"], forecast[0]["main_pollutant"]), (200, "pm25"))

    def test_missing_values_give_no_aqi(self):
        hourly = fake_hourly()
        for name in VARIABLES.values():
            hourly[name] = [None] * len(hourly["time"])
        self.assertIsNone(build_forecast(hourly, self.now)[0]["aqi"])

    def test_bad_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            regional_aqi(200, 73.8)


if __name__ == "__main__":
    unittest.main()
