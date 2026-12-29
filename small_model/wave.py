"""
Station-to-station surprises for the next-hour model.

    python wave.py    tunes on late 2024, fits on 2023-24, scores 2025

A surprise is how far a station's last hour ran from its forecast, in units of
its usual noise. When some stations run high, others tend to follow an hour
later. A ridge regression learns those links, any station to any station, from
the last few hours' surprises, and nudges each forecast.
"""
import json
import os

import numpy as np
import torch

from events import MAIN, CrowdModel, Crowds, add, add_hubs, base_model, table
from ridership_model import HERE, RUNS, Data, hours_of, score

BLOCKS = ((0, 6), (6, 10), (10, 15), (15, 20), (20, 24))  # night, morning rush, midday, evening rush, late


def forecasts(data, hours, seeds=None, main="hour"):
    """The next-hour model with games and hubs."""
    config, all_seeds = MAIN[main]
    base = np.mean([base_model(data, False, s, config)(hours) for s in seeds or all_seeds], 0)
    saved = torch.load(f"{RUNS}/events_{main}.pt", weights_only=True)
    t = table(data, data.crowds.rows(1, False), base, hours, False)
    models = []
    for state in saved["crowd"]:
        m = CrowdModel(t["x"].shape[1])
        m.load_state_dict(state)
        models.append(m.eval())
    return add_hubs(add(base, t, models), data, hours, {v: e.numpy() for v, e in saved["hubs"].items()}, False)


class Wave:
    def __init__(self, lags=2, ridge=100, noise=True, blocks=False):
        self.lags, self.ridge, self.noise, self.blocks = lags, ridge, noise, blocks

    def unit(self, forecast):
        """The usual size of a miss, given the forecast: a + b * forecast^0.75, per station."""
        return self.a + self.b * np.maximum(forecast, 0) ** 0.75 if self.noise else self.a

    def surprise(self, actual, forecast):
        return np.clip((actual - forecast) / self.unit(forecast), -4, 4)

    def inputs(self, z, i):
        return np.concatenate([z[i - k] for k in range(1, self.lags + 1)], 1)

    def fit(self, actual, forecast, hour, i):
        """i: rows to fit on. Rows are hours in order, with none missing."""
        miss = np.abs(actual - forecast)[i]
        if self.noise:
            q = np.maximum(forecast[i], 0) ** 0.75
            self.b = np.maximum(((q - q.mean(0)) * (miss - miss.mean(0))).mean(0) / q.var(0), 0)
            self.a = np.maximum(miss.mean(0) - self.b * q.mean(0), 1)
        else:
            self.a = miss.mean(0)
        z = self.surprise(actual, forecast)
        x, y = self.inputs(z, i), z[i]
        eye = np.eye(x.shape[1])
        self.W = np.linalg.solve(x.T @ x + self.ridge * eye, x.T @ y)
        if self.blocks:  # each part of the day may lean away from the all-day links
            left, h = y - x @ self.W, hour[i]
            self.B = []
            for a, b in BLOCKS:
                k = (h >= a) & (h < b)
                self.B.append(np.linalg.solve(x[k].T @ x[k] + self.blocks * eye, x[k].T @ left[k]))
        return self

    def add(self, actual, forecast, hour, i):
        x = self.inputs(self.surprise(actual, forecast), i)
        nudge = x @ self.W
        if self.blocks:
            for (a, b), W in zip(BLOCKS, self.B):
                k = (hour[i] >= a) & (hour[i] < b)
                nudge[k] += x[k] @ W
        total = np.concatenate([np.zeros((1, actual.shape[1])), np.cumsum(actual, 0)])
        nudge[total[i] - total[np.maximum(i - 24, 0)] == 0] = 0  # no riders for a day: closed, leave it alone
        return np.maximum(forecast[i] + nudge * self.unit(forecast[i]), 0)


def main():
    data = Data("2025-12", Crowds)
    hours = hours_of(data, 2023, 2024, 2025)
    assert (np.diff(hours) == 1).all()
    F = forecasts(data, hours).astype(np.float64)
    V = data.V.numpy()[hours].astype(np.float64)
    ix = data.ix[hours]
    hour, rows = ix.hour.values, np.arange(len(hours))
    early, late = rows[(ix < "2024-07-01") & (rows >= 6)], rows[(ix >= "2024-07-01") & (ix < "2025-01-01")]
    both, judge = rows[(ix < "2025-01-01") & (rows >= 6)], rows[ix >= "2025-01-01"]
    norm = lambda p, i: np.abs(p - V[i]) / data.span

    tried = []
    for lags in (1, 2, 3):
        for noise in (False, True):
            for ridge in (3000, 10000, 30000, 100000):
                for blocks in (False, 30000, 100000) if lags < 3 and noise and ridge >= 10000 else (False,):
                    w = Wave(lags, ridge, noise, blocks).fit(V, F, hour, early)
                    gain = 1 - norm(w.add(V, F, hour, late), late).mean() / norm(F[late], late).mean()
                    tried.append((float(gain), dict(lags=lags, ridge=ridge, noise=noise, blocks=blocks)))
    tried.sort(key=lambda t: -t[0])
    for g, c in tried[:6] + tried[-1:]:
        print(f"late 2024: {100 * g:+.2f}% {c}", flush=True)

    best = tried[0][1]
    wave = Wave(**best).fit(V, F, hour, both)
    out = wave.add(V, F, hour, judge)
    before, after = score(data, hours[judge], F[judge]), score(data, hours[judge], out)
    print("2025 before", json.dumps(before), "\n2025 after ", json.dumps(after))
    cut = lambda p, q, keep=slice(None): 100 * (1 - np.abs(q - V[judge])[keep].sum() / np.abs(p - V[judge])[keep].sum())
    week, x, y = (judge - judge[0]) // 168, np.abs(F[judge] - V[judge]).sum(1), np.abs(out - V[judge]).sum(1)
    x, y = (np.array([a[week == w].sum() for w in np.unique(week)]) for a in (x, y))
    pick = np.random.default_rng(0).integers(0, len(x), (5000, len(x)))
    ci = np.percentile(100 * (1 - y[pick].sum(1) / x[pick].sum(1)), [2.5, 97.5]).round(2).tolist()
    by_block = {f"{a}-{b}h": round(cut(F[judge], out, (hour[judge] >= a) & (hour[judge] < b)), 2) for a, b in BLOCKS}
    city = [float(np.abs(p.sum(1) - V[judge].sum(1)).mean()) for p in (F[judge], out)]
    better = float((np.abs(out - V[judge]).mean(0) < np.abs(F[judge] - V[judge]).mean(0)).mean())
    result = {"chosen": best, "before": before, "after": after, "missed_riders_cut_%": [round(cut(F[judge], out), 2), *ci],
              "by_time_of_day_%": by_block, "citywide_miss_per_hour": city, "stations_improved": better}
    print(json.dumps({k: v for k, v in result.items() if k not in ("before", "after")}))
    json.dump(result, open(f"{HERE}/results_2025_wave.json", "w"), indent=1)
    np.savez_compressed(f"{RUNS}/wave.npz", W=wave.W.astype(np.float32), a=wave.a, b=wave.b if wave.noise else 0,
                        **({"B": np.array(wave.B, np.float32)} if wave.blocks else {}))


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 6)))
    main()
