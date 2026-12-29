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

## A week ahead

`week_ahead.py` forecasts every hour of the next 7 days from what the MTA has published. The data runs about 7 days behind, so the newest rides it sees are 8 to 14 days old. Trained on 2023-24, tuned on 2025, tested once on 2026 (January 1 to December 16), averaged over the 7 days:

| Forecast | MAE | Riders per station-hour | Share of ridership | Within 5 / 10 / 25% | Riders, game hours |
|---|---|---|---|---|---|
| Same hour 2 weeks ago | 0.0385 | 60.3 | 17.0% | 21 / 38 / 67 | 941 |
| Typical day of its kind | 0.0315 | 50.8 | 14.4% | 22 / 40 / 72 | 884 |
| Week-ahead model, no games | 0.0251 | 38.8 | 11.0% | 27 / 47 / 77 | 812 |
| **Week-ahead model with games** | **0.0250** | **38.2** | **10.8%** | **27 / 47 / 77** | **486** |

It misses 25% fewer riders than a typical day of the same kind (95% interval 21-28%). Tomorrow is about as hard as a week out (0.0250 both). It is a network of 256 and 128 units with 10% dropout, averaged over two seeds. Its inputs are the same weekday 2 to 6 weeks ago, typical days of the same kind, the matching day last year, each station's published level, and the calendar. The day's actual weather didn't improve it on 2025. The next-hour model had already been scored on 2026, but nothing here was chosen using it.

## Games

`events.py` adds crowds at Citi Field, Yankee Stadium, Barclays Center and the US Open to either model, from the median crowd at the last 15 similar events and a small network that adjusts it. About 100 other stations get a small learned bump where 2023-24 shows a clear effect. On 2025:

| | Next hour, before | after | Week ahead, before | after |
|---|---|---|---|---|
| Riders per station-hour, game hours at the venues | 689 | 381 | 807 | 447 |
| Riders per station-hour, everywhere | 23.0 | 22.7 | 35.9 | 35.4 |

The next-hour result on 2026 at the top is without games. Madison Square Garden made both models worse at Penn Station, so it is left out. Concerts aren't included; many of the remaining surges at Barclays look like them. The week-ahead model treats postponed games as on and leaves out playoffs.

## Surprises that spread between stations

`wave.py` adds one step to the next-hour model. A surprise is how far a station ran from its forecast, in units of its usual miss. From every station's last two surprises, a ridge regression learns which stations' surprises tend to show up where an hour later, with separate adjustments for five parts of the day, and nudges each forecast. Settings were chosen on July to December 2024, then it was refitted on 2023-24. On 2025, on top of games:

| | Before | With surprises |
|---|---|---|
| MAE | 0.0157 | 0.0153 |
| Riders per station-hour | 22.7 | 21.8 |
| Share of ridership | 6.6% | 6.3% |
| Citywide total, riders missed per hour | 2,994 | 2,563 |

That is 3.9% fewer missed riders (95% interval 3.4-4.4%), and all but one of the 426 stations improve. Changing the current hour or anything later doesn't change a forecast, and surprises a week old give no gain. The first version was also scored on 2025 (2.8%) before the settings were widened and closed stations were left alone. It hasn't been scored on 2026, which was already used, so it needs newer data for a clean test. It doesn't apply a week ahead, when there are no recent surprises to see.

## The same job with a graph network

`graph.py` replaces the wave with a small recurrent graph network. Every station keeps a short memory of recent surprises and, each hour, passes it to stations 1 to 3 stops away, along a learned set of links between any stations, and into a citywide average. All stations share the same rules. On 2025, on top of the same forecasts:

| | Numbers | MAE | Riders per station-hour | Fewer missed riders (95% interval) |
|---|---|---|---|---|
| No surprises | - | 0.0157 | 22.7 | - |
| `wave.py` | 2,177,712 | 0.0153 | 21.8 | 3.9% (3.4-4.4) |
| Graph network, small | 11,025 | 0.0152 | 21.8 | 3.7% (3.2-4.3) |
| Graph network, large | 29,729 | 0.0151 | 21.7 | 4.3% (3.7-5.0) |

Sizes were compared on July to December 2024, where subway links and learned links each helped and both together did best. All 426 stations improve with either size. Changing the current hour or later doesn't change a forecast, and week-old surprises make it worse. Like the wave, it learns from surprises on 2023-24, which the main model was trained on, so those run smaller than on new data. One seed each. The large one is scored on 2026 below.

## A smaller version, tested on 2026

One main network with 63 inputs and layers of 128 and 64, instead of three with 99 inputs and layers of 256 and 128. Left out: riders 4 to 23 hours ago, the weekday, the citywide typical day, and the neighbours, which `graph.py` covers. Games and the large graph network were refitted on top. Everything was chosen on 2024 and 2025, then scored on January 1 to December 16, 2026:

| Next hour, 2026 | Numbers | MAE | Riders per station-hour | Share of ridership | Within 5 / 10 / 25% |
|---|---|---|---|---|---|
| Original small model (2023) | 2,497 | 0.0217 | 33.9 | 9.6% | - |
| Full-size main network alone | 175,875 | 0.0165 | 24.3 | 6.9% | 35 / 57 / 84 |
| Full size, games and graph network | 217,511 | 0.0159 | 23.1 | 6.5% | 35 / 58 / 85 |
| **Smaller, games and graph network** | **58,149** | **0.0163** | **23.8** | **6.7%** | **35 / 57 / 84** |

The smaller version misses 3.2% more riders than the full-size one (95% interval 2.8-3.6%). On 2026 the graph network cuts missed riders by 5.0% on the smaller version (4.2-5.8%) and 4.1% on the full size (3.4-4.8%). The full-size main network had been scored on 2026 once before; nothing was tuned on that score.

## Fresh training surprises for the graph network

The graph network trains on the main network's misses in 2023-24, years the main network has already seen, so those misses are smaller and less shared between stations than real ones. `crossfit.py` makes fresh ones: four main networks, each trained without one half-year, forecast the half-year they missed. Refitting on them (`python graph.py large slim fresh`) was slightly worse on 2025, in both of two runs:

| Training surprises | Riders missed, run 1 / run 2 | Cut from the graph network |
|---|---|---|
| As before | 22.37 / 22.39 | 5.3% / 5.3% |
| Fresh | 22.45 / 22.48 | 5.0% / 4.9% |

So the saved weights stay as they were.

## Clock changes

The night clocks go back, the MTA's 1 am row holds two hours of riders; the night they go forward there is no 2 am. `clock_changes` in `ridership_model.py` treats the first as an ordinary 1 am plus an ordinary 2 am, and forecasts zero for the missing hour. Every later input, the games and the graph network's surprises see ordinary hours. With the same trained weights, on the six clock-change nights of 2023-25:

| Riders missed, midnight to 6 am | Cut by |
|---|---|
| Next hour (smaller, with games and graph network) | 31% |
| Week ahead (4 days out, with games) | 18% |

Over a whole year it changes almost nothing (2025: 22.37 to 22.36 riders per station-hour next hour, 35.35 a week ahead either way). 2023 and 2024 are years the models were trained on. This was prompted by a bad night in 2026, so 2026 isn't a test of it, and all the scores above are from before it. `wave.py` doesn't use it in its own surprises.

## Big days and holidays

`big_days.py` adds the usual extra (or missing) riders on Halloween, marathon day, Pride and New Year's Eve, from 6 am to 6 am. It averages the misses at the other years' occurrences, station by station and hour by hour, keeps only those that agree every time, and shrinks them. Riders missed per station-hour on those days, each year scored from the other two:

| | Next hour, before to after | Week ahead, before to after |
|---|---|---|
| Halloween 2023 / 2024 / 2025 | 28.4 / 34.4 / 42.4 to 24.9 / 30.1 / 38.7 | 38.6 / 47.4 / 67.0 to 32.0 / 38.0 / 58.5 |
| Marathon | 25.1 / 30.0 / 33.8 to 20.9 / 25.4 / 28.9 | 60.7 / 62.4 / 70.7 to 46.9 / 43.9 / 53.4 |
| Pride | 21.6 / 21.9 / 22.3 to 20.5 / 21.1 / 21.0 | 41.0 / 40.7 / 43.0 to 34.9 / 37.4 / 37.0 |
| New Year's Eve | 29.4 / 34.6 / 35.3 to 25.6 / 30.4 / 32.5 | 57.3 / 59.8 / 99.9 to 55.1 / 47.4 / 91.1 |

Using only 2023-24, 2025 as a whole goes from 22.36 to 22.32 riders next hour and 35.35 to 35.24 a week ahead. The same recipe on ordinary dates makes them about 1 to 2% worse, so the gains aren't an artifact. The models were trained on 2023-24, so 2025 is the fairest year. New Year's Eve 2025 stops at midnight, where the data scored ends. `forecast.py` returns the finished forecast for each model with all the pieces in it, and `weights/big_days_*.npz` holds the effects from all three years, for forecasts of 2026 on. The full-size next-hour model gains the same way: 21.67 to 21.64 on 2025. The 2026 scores above don't include big days or the clock changes.

Tried and left out:

- St. Patrick's Day: no clear gain.
- Matching a holiday to the same one last year, or to holidays that are equally quiet, instead of the last three of any kind: the week-ahead model got worse in 2024 (35.1 to 41.7 and 42.4 riders on holidays), and next hour was mixed.
- Treating a holiday that falls on a weekend as a holiday: the scored part of 2023-25 has only one, Veterans Day 2023, and it was mixed. There is no weekend July 4 to test on. Every July 4 in 2023-25 ran like a Sunday, not a Saturday, so the idea is sensible but unproven.

## Concerts

Concerts go into the same crowd network as the games, for the four places where the crowd shows at the station: Barclays Center, Citi Field, Forest Hills Stadium and the Governors Ball at Flushing Meadows. Only that network and the big-day effects were refitted. `download_concerts.py` reads the dates from Wikipedia's tour pages. They are accurate (every Barclays, Citi Field and Forest Hills concert found in 2023-25 came with a big late crowd) but incomplete: they explain 79 of Barclays' 214 big late crowds with no game on.

Riders missed per concert night in 2025, 5 pm to 3 am at the venue's station, before to after:

| | Nights | Next hour (smaller) | Next hour (full size) | Week ahead (gap 11) |
|---|---|---|---|---|
| Forest Hills Stadium | 12 | 3,553 to 1,730 | 3,644 to 1,686 | 3,970 to 1,944 |
| Governors Ball | 3 | 13,639 to 4,887 | 12,462 to 4,950 | 14,689 to 8,737 |
| Citi Field | 6 | 10,815 to 8,810 | 10,999 to 8,417 | 12,906 to 10,480 |
| Barclays Center | 32 | 4,724 to 4,018 | 4,634 to 3,914 | 5,015 to 4,474 |

Over all of 2025 that is 0.15%, 0.17% and 0.12% fewer missed riders (95% ranges all above zero). Game hours stayed level or improved, except next hour at Citi Field, up by about 1%. With big days too, 2025 now stands at 22.30, 21.60 and 35.20 riders per station-hour. The first hour of the exit is still too low at Barclays, because shows end at different times and there are no start times in the data. The venues were picked on 2023-25 crowds, 2025 included, so 2025 isn't a fully clean test of concerts.

Tried and left out: Madison Square Garden (concerts get lost in Penn Station's traffic; 1 to 2% better in a first trial), Radio City, Brooklyn Paramount and Kings Theatre (no clear gain on few dates), and Yankee Stadium (two concerts in 2023, none in 2025).

The games table above, the graph network's cuts and the 2026 scores are from before concerts.

## Limits

- The next-hour model needs the last hour's riders. The MTA publishes this data about a week late, so it can't run live on public data; the week-ahead model could.
- It knows nothing about concerts or planned service changes, and weather only through the last hours' riders.
- 2026 has now been used. Further changes need newer data for a clean test.
- School closures before September 2025 were checked against student fares, not an official calendar.

## Running it

    python download_ridership.py 2023-01 2026-12
    python ridership_model.py tune wider_long 0
    python test_2026.py wider_long 0,1,2

    python download_events.py
    python download_concerts.py
    python week_ahead.py week_drop 0
    python events.py week
    python test_week_2026.py run
    python events.py hour
    python wave.py
    python graph.py large

    python ridership_model.py tune slim_no_graph_long 0
    python events.py slim
    python graph.py large slim
    python test_small_2026.py run

    python forecast.py hour|slim|week    big days; `forecast()` in it gives the finished forecasts

Needs numpy, pandas, pyarrow, networkx and torch. The data goes in `data/`, which git ignores. The tested weights are in `weights/`; the test reads them from `data/runs/`. Full scores are in `results_2026.json`.
