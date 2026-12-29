"""
The finished forecasts, every piece included: main network, games, graph network
(next hour only) and big days.

    from forecast import forecast
    rides = forecast(data, hours, "slim")            # next hour, smaller model
    rides = forecast(data, hours, "week", gap=11)    # gap: days past the newest data

`data` is Data(last_month, Crowds), or WeekData(last_month, Crowds) for "week",
and `hours` are consecutive. Clock changes are handled in the data itself.

    python forecast.py hour|slim|week

scores big days on 2025 with effects from 2023-24 only, then saves the effects
of 2023-25, for forecasts of 2026 on, to weights/big_days_<model>.npz.
"""
import json
import os
import sys

import numpy as np
import torch

import big_days
from events import HERE, MAIN, RUNS, CrowdModel, Crowds, add, add_hubs, base_model, table
from graph import SIZES, WARM, GraphWave, predict, prepare, subway_rings
from ridership_model import Data, hours_of, score
from wave import forecasts
from week_ahead import WeekData

GRAPH = {"hour": "graph_large", "slim": "graph_large_slim"}


def next_hour(data, hours, main):
    lead = min(WARM + 24, hours[0] - data.first - 672)  # run-up for the graph network's memories
    assert lead >= WARM, "too close to the start of the data"
    every = np.r_[np.arange(hours[0] - lead, hours[0]), hours]
    saved = torch.load(f"{RUNS}/{GRAPH[main]}.pt", weights_only=True)
    net = GraphWave(subway_rings(), *SIZES["large"])
    net.load_state_dict(saved["net"])
    d = prepare(data.V.numpy()[every], forecasts(data, every, main=main), data.ix[every],
                saved["a"].numpy(), saved["b"].numpy(), data.clock[every])
    return predict(net, d, np.arange(lead, len(every)))


def week_ahead(data, hours, gap):
    base = np.mean([base_model(data, True, s)(hours, gap) for s in MAIN["week"][1]], 0)
    saved = torch.load(f"{RUNS}/events_week.pt", weights_only=True)
    t = table(data, data.crowds.rows(14, True), base, hours, True)
    models = []
    for state in saved["crowd"]:
        m = CrowdModel(t["x"].shape[1])
        m.load_state_dict(state)
        models.append(m.eval())
    return add_hubs(add(base, t, models), data, hours, {v: e.numpy() for v, e in saved["hubs"].items()}, True)


def forecast(data, hours, main, gap=11, effects=None):
    """effects: from big_days.fit; the saved ones by default, {} for none."""
    assert (np.diff(hours) == 1).all(), "hours must be consecutive"
    assert isinstance(data, WeekData) == (main == "week"), "WeekData is for week, Data for hour and slim"
    rides = week_ahead(data, hours, gap) if main == "week" else next_hour(data, hours, main)
    return big_days.add(rides, data.ix[hours], load(main) if effects is None else effects)


def load(main):
    with np.load(f"{HERE}/weights/big_days_{main}.npz") as z:
        return dict(z)


def main(name):
    data = (WeekData if name == "week" else Data)("2025-12", Crowds)
    hours = hours_of(data, 2023, 2024, 2025)
    hours = hours[hours >= data.start] if name == "week" else hours[WARM:]
    ix, V = data.ix[hours], data.V.numpy()[hours]
    plain = forecast(data, hours, name, effects={})
    after = big_days.add(plain, ix, big_days.fit(V, plain, ix, before="2025-01-01"))
    test = ix.year == 2025
    days = {f"{n} {d.year}": [float(np.abs(p[t] - V[t]).mean()) for p in (plain, after)]
            for n, d, t, _ in big_days.windows(ix) if d.year == 2025}
    result = {"before": score(data, hours[test], plain[test]), "after": score(data, hours[test], after[test]), "mae_rides_on_the_days": days}
    json.dump(result, open(f"{HERE}/results_2025_big_days_{name}.json", "w"), indent=1)
    effects = {n: e.astype(np.float32) for n, e in big_days.fit(V, plain, ix).items()}
    np.savez_compressed(f"{HERE}/weights/big_days_{name}.npz", **effects)
    print(name, json.dumps(result), {n: int((e != 0).sum()) for n, e in effects.items()})


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    main(sys.argv[1])
