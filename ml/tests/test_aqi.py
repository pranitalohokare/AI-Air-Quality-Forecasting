"""Values here are made up to test the formulas; they are not real readings."""
import unittest

from preprocessing.aqi import aqi_from, category, forecast_average, sub_index


class AqiTest(unittest.TestCase):
    def test_breakpoints_and_co_units(self):
        self.assertEqual(sub_index("pm25", 60), 100)
        self.assertEqual(sub_index("pm10", 250), 200)
        self.assertEqual(sub_index("co", 2000), 100)
        self.assertEqual(sub_index("pm25", 5000), 500)
        self.assertEqual((category(100), category(101), category(201)),
                         ("Satisfactory", "Moderate", "Poor"))

    def test_overall_aqi_needs_three_pollutants_and_particulates(self):
        self.assertIsNone(aqi_from({"pm25": 50, "no2": 20}))
        self.assertIsNone(aqi_from({"co": 500, "no2": 20, "o3": 20}))
        result = aqi_from({"pm25": 90, "no2": 20, "o3": 20})
        self.assertEqual((result["aqi"], result["main_pollutant"]), (200, "pm25"))

    def test_forecast_average_mixes_observed_and_predicted(self):
        observed = [10.0] * 21 + [float("nan")] * 3
        averages = forecast_average(observed, [32.0] * 72, "pm25")
        self.assertEqual(len(averages), 72)
        self.assertAlmostEqual(averages[0], (20 * 10 + 32) / 21)
        self.assertEqual(averages[-1], 32)
        self.assertAlmostEqual(forecast_average(observed, [35.0] * 72, "o3")[0], 15)


if __name__ == "__main__":
    unittest.main()
