"""Timestamps are made up for testing only."""
import unittest

from data_collection.check_latest import age_hours


class AgeTest(unittest.TestCase):
    def test_age_hours(self):
        self.assertEqual(age_hours("2026-01-01T00:00:00Z", "2026-01-01T06:30:00Z"), 6.5)


if __name__ == "__main__":
    unittest.main()
