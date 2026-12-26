"""Values here are made up for testing only."""
import unittest

from evaluation.metrics import by_station


class MetricsTest(unittest.TestCase):
    def test_overall_and_per_station(self):
        rows = by_station([1, 3, 5, 7], [1, 3, 6, 8], [10, 10, 20, 20])
        self.assertEqual([r["location_id"] for r in rows], ["ALL", "10", "20"])
        self.assertEqual(rows[0]["mae"], 0.5)
        self.assertEqual(rows[2]["rmse"], 1.0)


if __name__ == "__main__":
    unittest.main()
