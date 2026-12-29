# A small next-hour ridership model

Forecasts next hour's riders at each of the 426 station complexes. It follows on from the team's DSTGCN in this repo and from the 2,497-parameter model in `small_model.py`. Trained on 2023-24, tuned on 2025, tested once on 2026 (January 1 to December 16).

## Result on 2026

| Forecast | MAE | Riders per station-hour | Share of ridership | MAE, weekdays 7-8 am | MAE, closures and holidays |
|---|---|---|---|---|---|
| Same hour last week | 0.0351 | 54.6 | 15.4% | 0.089 | 0.059 |
| Original small model, trained on 2023 | 0.0217 | 33.9 | 9.6% | 0.053 | 0.029 |
| Original small model, trained on 2023-24 | 0.0208 | 32.2 | 9.1% | 0.049 | 0.028 |
| **New model** | **0.0165** | **24.3** | **6.9%** | **0.029** | **0.017** |

MAE is in the original project's units: rides divided by the station's 2023 min-to-max range. The new model's error is 24% lower than the original small model's (95% interval 22-26%, resampling whole weeks), or 21% lower when both train on 2023-24. It is lower in every month.

## The model

A network with layers of 256 and 128 units (58,625 parameters), averaged over three seeds. Its inputs, all known by the end of the previous hour or on a calendar:

- the station's last 24 hours, and the same hour 1 to 4 weeks ago with the hours around it
- its neighbours' last 3 hours, and the citywide level now, yesterday and last week
- the average of the last 3 days of the same kind (school day, school closure, summer weekday, federal holiday, Saturday, Sunday)
- hour, weekday, the school and holiday calendar, and how long the station has had no riders

Rides are scaled by each station's median over its last 28 open days, so growth and long closures don't throw it off.

## What helped (2025, one seed each)

| Each adds to the one above | MAE |
|---|---|
| Original small model, trained on 2023 | 0.0208 |
| Recent-level scaling, trained on 2023-24 | 0.0201 |
| More past weeks, citywide level | 0.0182 |
| Typical day of the same kind | 0.0173 |
| Calendar inputs | 0.0173 |
| Time since the last rider | 0.0171 |
| Layers of 128 and 64 | 0.0163 |
| Layers of 256 and 128 | 0.0161 |
| Twice the training (chosen) | 0.0159 |

The subway graph adds almost nothing: 0.0161 without it, 0.0160 with it. Station identity adds little, and a network three times larger does no better. All runs are in `results_2025_tuning.json`.

## Weather: tried, not used

Compared on 2025 only, since 2026 was already used. Averages of two seeds, three for the chosen model.

| Added to the chosen model | MAE | Error against no weather | MAE in heavy rain (57 daytime hours) |
|---|---|---|---|
| Nothing (chosen) | 0.0158 | | 0.0246 |
| Rain and snow only, 6 inputs | 0.0159 | 0.2% higher | 0.0234 |
| 40 weather inputs, half dropped at a time | 0.0159 | 0.3% higher | 0.0236 |
| No weather, 10% hidden dropout | 0.0160 | 1.2% higher | 0.0251 |
| 40 weather inputs, three stations | 0.0161 | 1.5% higher | 0.0233 |
| 40 weather inputs, JFK only | 0.0161 | 1.7% higher | 0.0236 |
| 40 weather inputs, three stations, 10% hidden dropout | 0.0163 | 2.7% higher | 0.0233 |

The three stations are JFK, Central Park and LaGuardia, weighted for each subway station by one over distance squared. With all 40 inputs the network fits 2023-24 better and 2025 worse. Knowing the current hour's weather too, as a perfect forecast would, doesn't change this. `download_weather.py` fetches the data.

The weather files in `../data` are stamped in UTC and ridership is in New York time, so the original project paired them 4 to 5 hours apart.

## Limits

- It needs the last hour's riders. The MTA publishes this data about a week late, so this measures forecasting skill and can't run live on public data.
- It knows nothing about events or planned service changes, and weather only through the last hours' riders.
- 2026 has now been used. Further changes need newer data for a clean test.
- School closures before September 2025 were checked against student fares, not an official calendar.

## Running it

    python download_ridership.py 2023-01 2026-12
    python ridership_model.py tune wider_long 0
    python test_2026.py wider_long 0,1,2

Needs numpy, pandas, pyarrow, networkx and torch. The data goes in `data/`, which git ignores. The tested weights are in `weights/`; the test reads them from `data/runs/`. Full scores are in `results_2026.json`.
