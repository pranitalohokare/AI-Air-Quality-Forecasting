# Model comparison

Test period: forecasts made from 1 October 2026. Lower MAE and RMSE are better.

## MAE

| pollutant | day | baseline | random_forest | xgboost |
|---|---|---|---|---|
| co | 1 | 495.9 | 435.84 | 425.97 |
| co | 2 | 528.46 | 468.66 | 455.88 |
| co | 3 | 555.01 | 488.6 | 478.99 |
| no2 | 1 | 13.81 | 13.1 | 13.01 |
| no2 | 2 | 15.79 | 14.9 | 14.58 |
| no2 | 3 | 16.27 | 15.54 | 15.39 |
| o3 | 1 | 10.12 | 9.96 | 9.84 |
| o3 | 2 | 11.16 | 10.93 | 10.86 |
| o3 | 3 | 11.82 | 11.41 | 11.28 |
| pm10 | 1 | 41.25 | 35.64 | 35.2 |
| pm10 | 2 | 47.2 | 40.67 | 40.65 |
| pm10 | 3 | 49.56 | 43.15 | 42.54 |
| pm25 | 1 | 22.64 | 19.42 | 19.04 |
| pm25 | 2 | 26.17 | 22.68 | 22.36 |
| pm25 | 3 | 27.63 | 23.79 | 23.26 |
| so2 | 1 | 1.87 | 2.02 | 2.36 |
| so2 | 2 | 2.07 | 2.32 | 2.44 |
| so2 | 3 | 2.07 | 2.2 | 2.18 |

## RMSE

| pollutant | day | baseline | random_forest | xgboost |
|---|---|---|---|---|
| co | 1 | 896.09 | 738.14 | 734.5 |
| co | 2 | 943.75 | 770.64 | 765.39 |
| co | 3 | 952.4 | 794.25 | 787.15 |
| no2 | 1 | 23.0 | 20.82 | 20.79 |
| no2 | 2 | 25.46 | 22.97 | 22.52 |
| no2 | 3 | 25.98 | 23.76 | 23.36 |
| o3 | 1 | 16.67 | 14.35 | 14.24 |
| o3 | 2 | 18.0 | 15.37 | 15.22 |
| o3 | 3 | 18.85 | 15.97 | 15.98 |
| pm10 | 1 | 75.07 | 61.44 | 60.82 |
| pm10 | 2 | 82.32 | 67.87 | 67.33 |
| pm10 | 3 | 86.35 | 70.59 | 69.77 |
| pm25 | 1 | 53.22 | 42.6 | 41.68 |
| pm25 | 2 | 59.19 | 47.87 | 46.9 |
| pm25 | 3 | 62.01 | 49.86 | 48.51 |
| so2 | 1 | 6.74 | 5.68 | 5.96 |
| so2 | 2 | 7.0 | 6.06 | 6.26 |
| so2 | 3 | 6.51 | 5.19 | 5.25 |

## R2

| pollutant | day | baseline | random_forest | xgboost |
|---|---|---|---|---|
| co | 1 | 0.07 | 0.37 | 0.37 |
| co | 2 | -0.03 | 0.31 | 0.32 |
| co | 3 | -0.04 | 0.28 | 0.29 |
| no2 | 1 | 0.56 | 0.64 | 0.64 |
| no2 | 2 | 0.46 | 0.56 | 0.58 |
| no2 | 3 | 0.44 | 0.53 | 0.55 |
| o3 | 1 | 0.61 | 0.71 | 0.72 |
| o3 | 2 | 0.54 | 0.66 | 0.67 |
| o3 | 3 | 0.5 | 0.64 | 0.64 |
| pm10 | 1 | 0.2 | 0.46 | 0.47 |
| pm10 | 2 | 0.07 | 0.37 | 0.38 |
| pm10 | 3 | -0.04 | 0.31 | 0.32 |
| pm25 | 1 | -0.03 | 0.34 | 0.37 |
| pm25 | 2 | -0.17 | 0.24 | 0.27 |
| pm25 | 3 | -0.28 | 0.17 | 0.22 |
| so2 | 1 | 0.13 | 0.38 | 0.32 |
| so2 | 2 | 0.11 | 0.34 | 0.29 |
| so2 | 3 | 0.08 | 0.41 | 0.4 |

- XGBoost has lower MAE than Random Forest in 16 of 18 cases, and lower than the baseline in 15 of 18.
- XGBoost has lower RMSE than Random Forest in 14 of 18 cases, and lower than the baseline in 18 of 18.
- Median training time: Random Forest 12.1 s, XGBoost 5.2 s (measured on one laptop).

## Limitations

- The test period does not cover a full year.
- Settings were chosen on PM2.5 day 1 only: 3 candidates for Random Forest, 4 for XGBoost.
- Weather inputs are modelled forecasts, not station measurements.
- Each forecast time is scored at one randomly chosen lead hour per forecast day.
