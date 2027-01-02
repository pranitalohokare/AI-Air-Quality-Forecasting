"""All values here are made up for testing only; they are not real readings."""
import unittest

from data_collection.official_reading import latest_reading, station_reading

NOW = "2026-01-01T07:00:00Z"


def row(pollutant, value, lat="18.5"):
    return {"latitude": lat, "longitude": "73.8", "pollutant_id": pollutant,
            "avg_value": value, "last_update": "01-01-2026 11:00:00"}


GOOD = [row("PM2.5", "120"), row("PM10", "90"), row("OZONE", "20"), row("SO2", "NA")]


class OfficialReadingTest(unittest.TestCase):
    def test_highest_sub_index_and_ist_to_utc(self):
        result = station_reading(GOOD, 18.5, 73.8, NOW)
        self.assertEqual((result["aqi"], result["category"], result["main_pollutant"]),
                         (120, "Moderate", "pm25"))
        self.assertEqual(result["time"], "2026-01-01T05:30:00Z")

    def test_incomplete_old_or_distant_is_rejected(self):
        self.assertIsNone(station_reading(GOOD[:2], 18.5, 73.8, NOW))
        self.assertIsNone(station_reading(GOOD, 18.5, 73.8, "2026-01-02T00:00:00Z"))
        self.assertIsNone(station_reading(GOOD, 19.0, 73.8, NOW))

    def test_openaq_is_the_fallback(self):
        observed = {"time": NOW, "aqi": 80}
        result = latest_reading({}, observed, as_of=NOW)
        self.assertEqual((result["source"], result["aqi"]), ("openaq", 80))
        self.assertIsNone(latest_reading({}, None, as_of=NOW))


if __name__ == "__main__":
    unittest.main()
