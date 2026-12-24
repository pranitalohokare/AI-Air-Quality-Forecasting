"""Uses made-up month labels for testing only; no real air quality data."""
import unittest

from data_collection.check_openaq import summarise_months


class SummariseMonthsTest(unittest.TestCase):
    def test_counts_gap_across_years(self):
        result = summarise_months(["2024-02", "2023-11", "2023-11"])
        self.assertEqual(result["first"], "2023-11")
        self.assertEqual(result["months_present"], 2)
        self.assertEqual(result["months_missing"], 2)

    def test_empty(self):
        self.assertEqual(summarise_months([])["months_present"], 0)


if __name__ == "__main__":
    unittest.main()
