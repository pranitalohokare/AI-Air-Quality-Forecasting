"""All values here are random, for testing only."""
import unittest

import numpy as np
import pandas as pd
import xgboost as xgb

from explainability.shap_explain import describe, explain_row
from preprocessing.features import POLLUTANTS, build
from tests.test_features import fake_data


class ShapTest(unittest.TestCase):
    def test_base_plus_contributions_equals_prediction(self):
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.uniform(0, 50, (200, 3)),
                         columns=["wind_speed_10m", "pm25_lag3", "hour"])
        model = xgb.XGBRegressor(n_estimators=10).fit(X, 100 + X["pm25_lag3"] - X["wind_speed_10m"])
        result = explain_row(model, X.iloc[[0]], "pm25", top=3)
        total = result["base_value"] + sum(
            i["contribution"] for i in result["increasing"] + result["decreasing"])
        self.assertAlmostEqual(total, float(model.predict(X.iloc[[0]])[0]), delta=0.05)
        self.assertTrue(all("lowered" in i["text"] for i in result["decreasing"]))

    def test_every_model_input_has_a_readable_name(self):
        for pollutant in POLLUTANTS:
            X = build(fake_data(), pollutant, 1)[0]
            for feature in X.columns:
                self.assertTrue(describe(feature)[0])


if __name__ == "__main__":
    unittest.main()
