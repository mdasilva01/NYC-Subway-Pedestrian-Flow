"""
The one test on 2026 (January 1 to December 16). Run after tuning is finished:

    python test_2026.py <config> <seeds, e.g. 0,1,2>

Scores the chosen config (the average of its seeds) next to the original small
model and "same hour last week". Refuses to run if results_2026.json exists.
"""
import json
import os
import sys

import numpy as np
import torch

from ridership_model import HERE, RUNS, Data, Net, CONFIGS, hours_of, score

OUT = f"{HERE}/results_2026.json"


def load(data, config, seed):
    net = Net(data, *CONFIGS[config])
    net.load_state_dict(torch.load(f"{RUNS}/{config}_{seed}.pt", weights_only=True))
    return net


def main():
    if os.path.exists(OUT):
        sys.exit(f"{OUT} exists: 2026 has already been used.")
    config, seeds = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]
    torch.set_num_threads(6)
    old_years = Data("2025-12")
    data = Data("2026-12")
    # Adding 2026 must not have changed anything the models saw before it.
    n = old_years.T
    for a in ("V", "level", "typ", "quiet"):
        assert torch.equal(getattr(old_years, a), getattr(data, a)[:n]), a
    data.lo, data.span = old_years.lo, old_years.span
    last = np.flatnonzero(data.V.numpy().sum(1) > 0)[-1]
    hours = hours_of(data, 2026)
    hours = hours[hours <= last]

    V = data.V.numpy()
    each = [load(data, config, s).rides(hours) for s in seeds]
    forecasts = {
        "same hour last week": V[hours - 168],
        "original small model (2023)": load(data, "original", 0).rides(hours),
        "original small model (2023-24)": load(data, "original_2yr", 0).rides(hours),
        config: np.mean(each, 0),
    }
    result = {"hours": [str(data.ix[hours[0]]), str(data.ix[hours[-1]])], "chosen": config, "seeds": seeds,
              "scores": {k: score(data, hours, p) for k, p in forecasts.items()},
              "single_seed_mae": [score(data, hours, p)["mae"] for p in each]}

    # How sure the gain is: resample whole weeks, which keeps neighbouring hours together.
    daily = {k: (np.abs(p - V[hours]) / data.span).mean(1) for k, p in forecasts.items()}
    week = (hours - hours[0]) // 168
    rng = np.random.default_rng(0)
    weekly = lambda k: np.array([daily[k][week == w].sum() for w in np.unique(week)])
    a, b = weekly("original small model (2023)"), weekly(config)
    pick = rng.integers(0, len(a), (5000, len(a)))
    result["error_cut_vs_original"] = {"mean": float(1 - b.sum() / a.sum()),
                                      "ci95": np.percentile(1 - b[pick].sum(1) / a[pick].sum(1), [2.5, 97.5]).tolist()}
    ix, best = data.ix[hours], daily[config]
    old = daily["original small model (2023)"]
    result["by_month"] = {int(m): [float(old[ix.month == m].mean()), float(best[ix.month == m].mean())] for m in range(1, 13)}
    days = ix.normalize()
    by_day = sorted(((float(best[days == d].mean()), float(old[days == d].mean()), str(d)[:10]) for d in days.unique()), reverse=True)
    result["worst_days"] = [{"day": d, "new": n, "original": o} for n, o, d in by_day[:10]]
    station = (np.abs(forecasts[config] - V[hours]) / data.span).mean(0)
    result["worst_stations"] = [[data.names[i], data.ids[i], float(station[i])] for i in np.argsort(-station)[:10]]
    json.dump(result, open(OUT, "w"), indent=1)
    np.save(f"{RUNS}/{config}_2026.npy", forecasts[config].astype(np.float32))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
