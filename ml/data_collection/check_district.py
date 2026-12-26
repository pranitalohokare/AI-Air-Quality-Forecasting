import os
import requests
from dotenv import load_dotenv
from data_collection.check_openaq import ML_DIR, get

load_dotenv(ML_DIR / ".env")
session = requests.Session()
session.headers["X-API-Key"] = os.getenv("OPENAQ_API_KEY")

# rough rectangle around Pune district: west, south, east, north
stations = get(session, "/locations", {"bbox": "73.3,17.9,75.2,19.4", "limit": 1000})
for s in stations:
    last = (s.get("datetimeLast") or {}).get("utc", "never")
    c = s["coordinates"]
    print(f"{last[:10]}  {c['latitude']:.3f}, {c['longitude']:.3f}  {s['name']}")
print(len(stations), "locations")