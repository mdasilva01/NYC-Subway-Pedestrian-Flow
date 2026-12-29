"""
The smaller next-hour model on 2026 (January 1 to December 16), next to the full-size one.

    python test_small_2026.py dry    the same code on 2025, to check it
    python test_small_2026.py run    2026, once: refuses if results_small_2026.json exists

Every choice was made on 2024 and 2025. An earlier next-hour model was scored on
2026 before this one was built (results_2026.json); nothing was tuned on that score.
"""
import json
import os
import sys

import numpy as np
import torch

from events import HERE, MAIN, RUNS, Crowds, base_model
from graph import SIZES, WARM, GraphWave, predict, prepare, subway_rings
from ridership_model import Data, hours_of, score
from wave import forecasts

OUT = f"{HERE}/results_small_2026.json"
GRAPH = {"hour": "graph_large", "slim": "graph_large_slim"}
LABEL = {"hour": "full size", "slim": "smaller"}


def main(dry):
    if not dry and os.path.exists(OUT):
        sys.exit(f"{OUT} exists: 2026 has already been used for this model.")
    year, last = (2025, "2025-12") if dry else (2026, "2026-12")
    data = Data(last, Crowds)
    if not dry:
        old = Data("2025-12", Crowds)
        for k in ("V", "past", "typ", "level", "quiet", "nbz", "cz"):  # 2026 must not change anything before it
            x, y = getattr(old, k), getattr(data, k)
            assert torch.equal(x, y[:len(x)]), k
        data.lo, data.span = old.lo, old.span
    V = data.V.numpy()
    hours = hours_of(data, year)
    hours = hours[hours <= np.flatnonzero(V.sum(1) > 0)[-1]]
    lead = WARM + 24  # run-up for the memories, and a day to see closures
    all_hours = np.r_[np.arange(hours[0] - lead, hours[0]), hours]
    i, y = np.arange(lead, len(all_hours)), V[hours]
    out = {}
    for main_name in ("hour", "slim"):
        config, seeds = MAIN[main_name]
        out[f"{LABEL[main_name]}, main network"] = np.mean([base_model(data, False, s, config)(hours) for s in seeds], 0)
        F = forecasts(data, all_hours, main=main_name)
        out[f"{LABEL[main_name]}, + games"] = F[i]
        saved = torch.load(f"{RUNS}/{GRAPH[main_name]}.pt", weights_only=True)
        net = GraphWave(subway_rings(), *SIZES["large"])
        net.load_state_dict(saved["net"])
        out[f"{LABEL[main_name]}, + games + graph"] = predict(net, prepare(V[all_hours], F, data.ix[all_hours], saved["a"].numpy(), saved["b"].numpy(), data.clock[all_hours]), i)
        print(main_name, "done", flush=True)
    week = (hours - hours[0]) // 168
    weekly = {k: np.array([np.abs(p - y)[week == w].sum(dtype=float) for w in np.unique(week)]) for k, p in out.items()}
    pick = np.random.default_rng(0).integers(0, len(np.unique(week)), (5000, len(np.unique(week))))
    cut = lambda a, b: [float(1 - weekly[a].sum() / weekly[b].sum()), *np.percentile(1 - weekly[a][pick].sum(1) / weekly[b][pick].sum(1), [2.5, 97.5]).tolist()]
    game = np.zeros(y.shape, bool)
    at = {h: k for k, h in enumerate(hours)}
    for (h, s), r in data.crowds.rows(1, False).items():
        if h in at and r["size"] >= 50:
            game[at[h], s] = True
    result = {"hours": [str(data.ix[hours[0]]), str(data.ix[hours[-1]])], "scores": {}}
    for k, p in out.items():
        err = np.abs(p - y)
        result["scores"][k] = {**score(data, hours, p), "mae_rides_game_hours": float(err[game].mean()),
                               "citywide_miss_per_hour": float(np.abs(p.sum(1) - y.sum(1)).mean()),
                               "within_5_10_25": [float((np.abs(np.rint(p) - y) <= c * y).mean()) for c in (0.05, 0.1, 0.25)]}
    f, s = "full size, + games + graph", "smaller, + games + graph"
    result["missed_riders_cut"] = {"smaller vs full size": cut(s, f), "smaller vs full-size main network alone": cut(s, "full size, main network"),
                                   "graph, on the smaller": cut(s, "smaller, + games"), "graph, on full size": cut(f, "full size, + games")}
    if not dry:
        json.dump(result, open(OUT, "w"), indent=1)
    for k, v in result["scores"].items():
        print(f"{k:32} mae {v['mae']:.5f} rides {v['mae_rides']:.2f} wape {100 * v['wape']:.2f}% game {v['mae_rides_game_hours']:.0f} city {v['citywide_miss_per_hour']:.0f} W", [round(100 * x) for x in v["within_5_10_25"]])
    print({k: [round(100 * x, 1) for x in v] for k, v in result["missed_riders_cut"].items()}, result["hours"])


if __name__ == "__main__":
    torch.set_num_threads(6)
    main(sys.argv[1] != "run")
