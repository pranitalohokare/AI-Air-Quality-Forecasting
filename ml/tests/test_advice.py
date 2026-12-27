import unittest

from preprocessing.advice import advice_for
from preprocessing.aqi import CATEGORIES


class AdviceTest(unittest.TestCase):
    def test_every_category_has_advice(self):
        for category in CATEGORIES:
            result = advice_for(category)
            self.assertTrue(result["health"] and result["protect_yourself"])

    def test_no_aqi_means_no_advice(self):
        self.assertIsNone(advice_for(None))


if __name__ == "__main__":
    unittest.main()
