"""
A small recurrent graph network that spreads surprises between stations.

    python graph.py small|large [slim]    fits on 2023-24, scores 2025

`slim` puts it on the smaller main network. `python graph.py large slim fresh [seed]`
learns from surprises in months the main network hadn't seen (crossfit.py).

It does the job of wave.py with far fewer numbers. Every station keeps a small
memory. Each hour it updates from the station's own surprise (how far it ran
from its forecast), the memories of stations 1, 2 and 3 stops away, a learned
set of links between any stations, and the city as a whole. The rules are shared
by all stations; only the learned links differ. The memory then nudges the
next forecast. Settings were chosen on July to December 2024.
"""
import json
import os
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch import nn

from events import Crowds
from ridership_model import HERE, RUNS, Data, hours_of, score
from wave import Wave, forecasts

SIZES = {"small": (16, 8), "large": (32, 16)}  # memory per station, learned link patterns
WARM, STEP, BATCH, EPOCHS = 28, 8, 8, 14  # hours of run-up, hours scored per window


class GraphWave(nn.Module):
    def __init__(self, rings, memory, patterns):
        super().__init__()
        n = rings.shape[1]
        self.register_buffer("rings", rings)
        self.enter = nn.Linear(7, memory)
        self.dst = nn.Parameter(torch.randn(n, patterns) * 0.3)
        self.src = nn.Parameter(torch.randn(n, patterns) * 0.3)
        self.mix = nn.Linear(memory * 5, memory)
        self.gru = nn.GRUCell(2 * memory, memory)
        self.out = nn.Sequential(nn.Linear(memory + 6, memory), nn.ReLU(), nn.Linear(memory, 1))
        nn.init.zeros_(self.out[2].weight)
        nn.init.zeros_(self.out[2].bias)

    def forward(self, d, i):
        """i: (batch, steps) hours to forecast. Hour t sees surprises up to t-1."""
        B, L = i.shape
        N = self.dst.shape[0]
        h, out = torch.zeros(B, N, self.gru.hidden_size), []
        wide = lambda a: a[:, None].expand(B, N, 5)
        for q in range(L):
            now, was = i[:, q], i[:, q] - 1
            x = torch.relu(self.enter(torch.cat([d["z"][was][..., None], d["size"][was][..., None], wide(d["clock"][was])], 2)))
            v = h + x
            heard = [v.mean(1, keepdim=True).expand_as(v), self.dst @ (self.src.T @ v) / N ** 0.5] + [r @ v for r in self.rings]
            x = torch.cat([x, torch.relu(self.mix(torch.cat(heard, 2)))], 2)
            h = self.gru(x.reshape(B * N, -1), h.reshape(B * N, -1)).reshape(B, N, -1)
            out.append(self.out(torch.cat([h, d["size"][now][..., None], wide(d["clock"][now])], 2))[..., 0])
        return torch.stack(out, 1)


def subway_rings():
    g = pd.read_pickle(f"{HERE}/../data/subway_network.pkl")
    far, nodes = dict(nx.all_pairs_shortest_path_length(g)), list(g.nodes)
    H = np.array([[far[a].get(b, 99) for b in nodes] for a in nodes])
    return torch.tensor(np.stack([(H == k) / np.maximum((H == k).sum(1, keepdims=True), 1) for k in (1, 2, 3)]), dtype=torch.float32)


def prepare(V, F, ix, a, b, clock=None):
    """V, F: actual and forecast rides, (hours, stations), hours in order. a, b: the usual miss, from Wave.
    clock: how many ordinary hours each row holds, from Data, for the clock changes."""
    clock = np.ones(len(V), np.float32) if clock is None else clock
    actual, V, F = V, V.copy(), F.copy()
    for t in np.flatnonzero(clock != 1):  # a missing hour carries no surprise
        V[t], F[t] = (V[t] / clock[t], F[t] / clock[t]) if clock[t] else (F[t - 1], F[t - 1])
    f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32)
    hour = ix.hour.values * 2 * np.pi / 24
    unit = a + b * np.maximum(F, 0) ** 0.75
    total = np.concatenate([np.zeros((1, V.shape[1])), np.cumsum(V, 0, dtype=np.float64)])
    t = np.arange(len(V))
    return dict(V=f(actual), F=f(F), hours_in=f(clock)[:, None], unit=f(unit), z=f(np.clip((V - F) / unit, -4, 4)), size=f(np.log1p(np.maximum(F, 0)) / 5),
                clock=f(np.stack([np.sin(hour), np.cos(hour), np.sin(2 * hour), np.cos(2 * hour), ix.dayofweek.values >= 5], 1)),
                closed=torch.tensor(total[t] - total[np.maximum(t - 24, 0)] == 0))


def nudged(net, d, i, skip):
    j = i[:, skip:]
    return (d["F"][j] + net(d, i)[:, skip:].masked_fill(d["closed"][j], 0) * d["unit"][j]) * d["hours_in"][j]


@torch.no_grad()
def predict(net, d, hours):
    """Forecasts for consecutive hours, each with at least WARM hours of run-up."""
    net.eval()
    starts = np.arange(hours[0], hours[-1] + 1, 48)
    out = []
    for s in np.array_split(starts, max(1, len(starts) // 12)):
        i = (torch.tensor(s)[:, None] - WARM + torch.arange(WARM + 48)).clamp(max=int(hours[-1]))
        out.append(nudged(net, d, i, WARM).reshape(-1, d["V"].shape[1]))
    return torch.cat(out)[:len(hours)].clamp(min=0).numpy()


def fit(d, span, first, last, size, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GraphWave(subway_rings(), *SIZES[size])
    links = [net.dst, net.src]
    rest = [p for n, p in net.named_parameters() if n not in ("dst", "src")]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": 1e-3}, {"params": links, "weight_decay": 0.1}], 3e-3)
    count = -(-len(np.arange(first + WARM + 1, last - WARM - STEP, STEP)) // BATCH) + 1
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=EPOCHS * count, pct_start=0.2)
    t0 = time.time()
    for epoch in range(EPOCHS):
        s = rng.permutation(np.arange(first + 1 + rng.integers(0, STEP), last - WARM - STEP, STEP))
        for k in range(0, min(len(s), count * BATCH), BATCH):
            i = torch.tensor(s[k:k + BATCH])[:, None] + torch.arange(WARM + STEP)
            loss = ((nudged(net, d, i, WARM) - d["V"][i[:, WARM:]]).abs() / span).mean() * 60
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
        print(f"{size} epoch {epoch + 1} ({time.time() - t0:.0f}s)", flush=True)
    return net


def load(main="hour"):
    data = Data("2025-12", Crowds)
    hours = hours_of(data, 2023, 2024, 2025)
    F, V, ix = forecasts(data, hours, main=main), data.V.numpy()[hours], data.ix[hours]
    rows = np.arange(len(hours))
    both, judge = rows[(ix < "2025-01-01") & (rows >= 24)], rows[ix >= "2025-01-01"]
    w = Wave(1, 1e5).fit(V.astype(float), F.astype(float), ix.hour.values, both)
    return data, hours, V, F, ix, w.a, w.b, both, judge


def main(size, base="hour", surprises="seen", seed=0):
    data, hours, V, F, ix, a, b, both, judge = load(base)
    name = "_".join([size] + [base] * (base != "hour") + [surprises] * (surprises != "seen") + [str(seed)] * (int(seed) > 0))
    if surprises == "fresh":
        F = F.copy()
        for k in range(4):
            z = np.load(f"{RUNS}/crossfit_{base}_{k}.npz")
            F[np.searchsorted(hours, z["hours"])] = z["rides"]
        w = Wave(1, 1e5).fit(V.astype(float), F.astype(float), ix.hour.values, both)
        a, b = w.a, w.b
    d = prepare(V, F, ix, a, b, data.clock[hours])
    net = fit(d, torch.tensor(data.span), both[0], both[-1], size, int(seed))
    torch.save({"net": net.state_dict(), "a": torch.tensor(a), "b": torch.tensor(b)}, f"{RUNS}/graph_{name}.pt")
    p = predict(net, d, judge)
    y = V[judge]
    week = (judge - judge[0]) // 168
    x0, x1 = (np.array([np.abs(q - y)[week == w].sum(dtype=float) for w in np.unique(week)]) for q in (F[judge], p))
    pick = np.random.default_rng(0).integers(0, len(x0), (5000, len(x0)))
    ci = np.percentile(100 * (1 - x1[pick].sum(1) / x0[pick].sum(1)), [2.5, 97.5])
    within = lambda q, k: [float((np.abs(np.rint(q) - y) <= c * y)[k].mean()) for c in (0.05, 0.1, 0.25)]
    result = {"size": size, "params": sum(q.numel() for q in net.parameters()),
              "before": score(data, hours[judge], F[judge]), "after": score(data, hours[judge], p),
              "missed_riders_cut_%": [100 * (1 - x1.sum() / x0.sum()), *ci.tolist()],
              "citywide_miss_per_hour": [float(np.abs(q.sum(1) - y.sum(1)).mean()) for q in (F[judge], p)],
              "stations_improved": float((np.abs(p - y).mean(0) < np.abs(F[judge] - y).mean(0)).mean()),
              "within_5_10_25": within(p, y >= 0)}
    json.dump(result, open(f"{HERE}/results_2025_graph_{name}.json", "w"), indent=1)
    print(json.dumps(result))


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    main(*sys.argv[1:])
