# ML module testing

Run from `ml/`: `python -m unittest -v`. The tests use made-up data only, so they check behaviour, not accuracy.

| Case | Behaviour |
|---|---|
| Model file missing or damaged | Loading raises an error |
| Model input missing | `KeyError` |
| Weather column missing | `KeyError` |
| Weather values all empty | status `insufficient_data` |
| Invalid coordinates | `ValueError` |
| Reading without a timestamp | Dropped |
| Fewer than three pollutants | No AQI |
| Negative readings (-999) | Not used |
| Very high readings, outside the usual range | AQI stays within 0-500 (accuracy not tested) |
| SHAP explanation fails | Forecast returned, explanation `null`, warning logged |
| Unknown station or invalid lead hour | `ValueError` |
| Very old or patchy station data | Regional estimate |
| Regional service unreachable during fallback | Empty station result with `regional_error` |

The backend must catch errors: an OpenAQ or weather failure in a station forecast is raised, not replaced by the regional estimate.

## Performance by location and time

Per-station scores are in `evaluation/results/random_forest_metrics.csv` and `xgboost_metrics.csv`. Scores by forecast day are in `aqi_metrics.csv`. A month-by-month or season-by-season breakdown has not been done.

## Not tested yet

- Running on the backend member's machine
- Real service outages and rate limits
- Live forecast accuracy, especially with delayed data
