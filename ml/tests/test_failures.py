"""Failure cases. All values are made up for testing only."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import xgboost as xgb

import predict
from evaluation import evaluate_aqi
from explainability.shap_explain import explain_forecast
from preprocessing.clean_merge import to_hourly
from tests.test_predict import NOW, STATION, WEATHER_NAMES, fake_models, fake_readings


class FailureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = fake_models()
        index = pd.date_range("2026-03-09", periods=120, freq="h", tz="UTC")
        cls.weather = pd.DataFrame(20.0, index=index, columns=WEATHER_NAMES)
        cls.readings = fake_readings("2026-03-10T09:00:00Z")

    def run_forecast(self, readings=None, weather=None, models=None):
        return predict.make_forecast(
            STATION, self.readings if readings is None else readings,
            self.weather if weather is None else weather, NOW, models or self.models)

    def test_model_file_missing_or_damaged(self):
        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(evaluate_aqi, "MODEL_DIR", Path(folder)):
                with self.assertRaises((xgb.core.XGBoostError, OSError, ValueError)):
                    evaluate_aqi.load_model("pm25", 1)
                (Path(folder) / "pm25_day1.json").write_text("not a model")
                with self.assertRaises((xgb.core.XGBoostError, OSError, ValueError)):
                    evaluate_aqi.load_model("pm25", 1)

    def test_missing_model_feature_is_an_error(self):
        models = {k: (m, f + ["unknown_input"]) for k, (m, f) in self.models.items()}
        with self.assertRaises(KeyError):
            self.run_forecast(models=models)

    def test_missing_weather(self):
        with self.assertRaises(KeyError):
            self.run_forecast(weather=self.weather.drop(columns="temperature_2m"))
        result = self.run_forecast(weather=self.weather * np.nan)
        self.assertEqual(result["status"], "insufficient_data")

    def test_invalid_coordinates(self):
        with mock.patch.object(predict, "load_stations", return_value=[STATION]):
            for latitude in (200, float("nan")):
                with self.assertRaises(ValueError):
                    predict.get_forecast(latitude, 73.8)

    def test_missing_timestamp_is_dropped(self):
        df = pd.DataFrame({"datetime_utc": [None, "2026-03-10T01:00:00Z"], "value": [5.0, 7.0]})
        self.assertEqual(list(to_hourly(df)), [7.0])

    def test_too_few_pollutants_gives_no_aqi(self):
        result = self.run_forecast(readings={"pm25": self.readings["pm25"]})
        self.assertEqual(result["status"], "insufficient_data")
        three = {p: self.readings[p] for p in ("pm25", "pm10", "no2")}
        self.assertEqual(self.run_forecast(readings=three)["status"], "ok")

    def test_invalid_readings_are_not_used(self):
        bad = {p: [{**r, "value": -999.0} for r in rows] for p, rows in self.readings.items()}
        self.assertEqual(self.run_forecast(readings=bad)["status"], "insufficient_data")

    def test_values_outside_training_range_stay_on_the_scale(self):
        rng = np.random.default_rng(1)
        high = {p: [{**r, "value": float(rng.uniform(800, 990))} for r in rows]
                for p, rows in self.readings.items()}
        for entry in self.run_forecast(readings=high)["forecast"]:
            self.assertTrue(0 <= entry["aqi"] <= 500)

    def test_explanation_failure_keeps_the_forecast(self):
        with mock.patch.object(predict, "explain_row", side_effect=RuntimeError("boom")):
            with self.assertLogs(level="WARNING"):
                result = self.run_forecast()
        self.assertEqual(result["status"], "ok")
        self.assertIsNone(result["forecast"][0]["explanation"])

    def test_invalid_explanation_requests(self):
        data = pd.DataFrame({"location_id": [1]})
        with self.assertRaises(ValueError):
            explain_forecast(data, 1, "2026-03-10T00:00:00Z", 0, "pm25")
        with self.assertRaises(ValueError):
            explain_forecast(data, 999, "2026-03-10T00:00:00Z", 5, "pm25")


if __name__ == "__main__":
    unittest.main()
