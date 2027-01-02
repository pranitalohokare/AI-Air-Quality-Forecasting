"""All readings, weather and models here are made up for testing only."""
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import xgboost as xgb

import predict
from predict import WEATHER_NAMES, make_forecast, nearest_station
from preprocessing.features import BLOCKS, POLLUTANTS, build
from tests.test_features import fake_data

NOW = pd.Timestamp("2026-03-10T12:20:00Z")
STATION = {"location_id": 1, "name": "FAKE", "latitude": 18.5, "longitude": 73.8}


def fake_models():
    models = {}
    for p in POLLUTANTS:
        X, y, _ = build(fake_data(), p, 1)
        model = xgb.XGBRegressor(n_estimators=2).fit(X, y)
        models.update({(p, d): (model, list(X.columns)) for d in BLOCKS})
    return models


def fake_readings(end):
    times = pd.date_range(end=end, periods=200, freq="h")
    rng = np.random.default_rng(0)
    return {p: [{"datetime_utc": t.isoformat(), "value": float(rng.uniform(1, 90))}
                for t in times] for p in POLLUTANTS}


class PredictTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = fake_models()
        index = pd.date_range("2026-03-09", periods=120, freq="h", tz="UTC")
        cls.weather = pd.DataFrame(20.0, index=index, columns=WEATHER_NAMES)

    def setUp(self):
        # tests must not call the live data.gov.in service
        patcher = mock.patch.object(predict, "latest_reading", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_with(self, last_reading):
        return make_forecast(STATION, fake_readings(last_reading), self.weather, NOW, self.models)

    def test_72_hours_with_explanations(self):
        result = self.run_with("2026-03-10T09:00:00Z")
        self.assertEqual((result["status"], len(result["forecast"])), ("ok", 72))
        self.assertTrue(all(e["aqi"] is not None for e in result["forecast"]))
        self.assertIsNotNone(result["forecast"][0]["explanation"])
        self.assertIsNone(result["forecast"][1]["explanation"])

    def test_delayed_data_still_gives_only_future_hours(self):
        result = self.run_with("2026-03-09T19:00:00Z")          # about 16 hours old
        self.assertEqual((result["status"], result["data_age_hours"]), ("data_delayed", 16))
        self.assertEqual(result["forecast"][0]["time"], "2026-03-10T13:00:00Z")
        self.assertEqual(len(result["forecast"]), 59)
        self.assertIsNotNone(result["forecast"][0]["aqi"])
        self.assertIsNotNone(result["forecast"][0]["explanation"])
        self.assertEqual(result["latest_observed"]["time"], "2026-03-09T20:00:00Z")

    def test_very_old_data_gives_no_station_forecast(self):
        self.assertEqual(self.run_with("2026-03-08T10:00:00Z")["status"], "insufficient_data")

    def test_no_readings_gives_no_invented_forecast(self):
        result = make_forecast(STATION, {}, self.weather, NOW, self.models)
        self.assertEqual(result["status"], "insufficient_data")
        self.assertIsNone(result["forecast"][0]["pollutants"]["pm25"])

    def test_regional_fallback_when_station_data_is_unavailable(self):
        stale = {"status": "insufficient_data", "last_data_at": "x"}
        with mock.patch.object(predict, "load_stations", return_value=[STATION]), \
             mock.patch.object(predict, "station_forecast", return_value=stale), \
             mock.patch.object(predict, "regional_aqi",
                               return_value={"source": "regional_estimate"}):
            result = predict.get_forecast(18.5, 73.8)
        self.assertEqual((result["source"], result["status"]),
                         ("regional_estimate", "station_data_unavailable"))

    def test_network_failure_in_fallback_does_not_crash(self):
        stale = {"status": "insufficient_data", "last_data_at": None}
        with mock.patch.object(predict, "load_stations", return_value=[STATION]), \
             mock.patch.object(predict, "station_forecast", return_value=stale), \
             mock.patch.object(predict, "regional_aqi",
                               side_effect=predict.requests.ConnectionError):
            result = predict.get_forecast(18.5, 73.8)
        self.assertEqual(result["regional_error"], "ConnectionError")

    def test_gap_before_newest_readings_uses_last_complete_hour(self):
        readings = fake_readings("2026-03-09T10:00:00Z")          # then 14 hours missing
        for p, rows in fake_readings("2026-03-10T10:00:00Z").items():
            readings[p] = readings[p] + rows[-10:]             # 10 new hours after a gap
        result = make_forecast(STATION, readings, self.weather, NOW, self.models)
        self.assertEqual(result["last_data_at"], "2026-03-09T11:00:00Z")
        self.assertEqual(result["status"], "data_delayed")
        self.assertIsNotNone(result["forecast"][0]["aqi"])

    def test_first_hour_with_aqi_is_explained(self):
        real = predict.forecast_average

        def first_two_empty(*args):
            averages = real(*args).copy()
            averages[:2] = np.nan
            return averages

        with mock.patch.object(predict, "forecast_average", side_effect=first_two_empty):
            forecast = self.run_with("2026-03-10T09:00:00Z")["forecast"]
        self.assertIsNone(forecast[0]["aqi"])
        self.assertIsNone(forecast[0]["explanation"])
        self.assertIsNotNone(forecast[2]["explanation"])
        self.assertIsNone(forecast[3]["explanation"])

    def test_nearest_station(self):
        other = {**STATION, "name": "FAR", "latitude": 19.5}
        self.assertEqual(nearest_station(18.51, 73.8, [other, STATION])[0]["name"], "FAKE")


if __name__ == "__main__":
    unittest.main()
