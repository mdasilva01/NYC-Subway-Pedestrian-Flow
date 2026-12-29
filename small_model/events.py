"""
Game and concert crowds at the subway stations by the venues, added to either model.

    python events.py hour|week|slim    trains on 2023-24 and scores 2025

`slim` is the next-hour model with the smaller main network.

The main models keep their weights. Past game hours are taken out of what they
see, so last week's game doesn't echo into this week, and a small network adds
the crowd when a game is scheduled. It starts from the median crowd at the last
15 games of that sport and place, hour by hour from the start time.

Fans also enter all over the city on the way there. Hubs are the stations and
hours where 2023-24 shows a clear effect (5 standard errors), from 12 hours
before the start to 11 after; they get that average added. Giving every station
the signal made 2025 worse.
"""
import json
import os

import numpy as np
import pandas as pd
import torch

from ridership_model import CONFIGS, HERE, RUNS, Data, Net, hours_of, score
from week_ahead import CONFIGS as WEEK_CONFIGS
from week_ahead import WeekData, WeekNet

# Madison Square Garden was tried and left out: its crowds are small beside Penn Station's
# usual traffic, and adding them made both models worse there.
STATIONS = {"Citi Field": ["Mets-Willets"], "US Open": ["Mets-Willets"], "Yankee Stadium": ["161 St-Yankee"],
            "Barclays Center": ["Atlantic Av-Barclays"],
            "Forest Hills Stadium": ["Forest Hills-71"], "Governors Ball": ["Mets-Willets"]}  # concerts only
SPORTS = ("baseball", "basketball", "hockey", "soccer", "tennis", "fan week", "concert", "festival")
CONCERTS = ("concert", "festival")  # from concerts.csv; these don't add to the hubs
HUB_VENUES = ("Citi Field", "US Open", "Yankee Stadium", "Barclays Center")
BEFORE, AFTER = 3, 8  # hours around the start; tennis runs from 10 am to 1 am
LAST = 15


class Crowds:
    """Built on (hours, stations) rides. `usual(back)` may use events at least `back` days old."""

    def __init__(self, V, ix, graph):
        self.V, self.ix = V, ix
        T, N = V.shape
        D = T // 24
        name = [graph.nodes[n]["station_complex"] for n in graph.nodes]
        self.at = {v: [i for i, x in enumerate(name) if any(k in x for k in keys)] for v, keys in STATIONS.items()}
        e = pd.concat([pd.read_csv(f"{HERE}/{name}.csv", parse_dates=["start"]) for name in ("events", "concerts")]).sort_values("start", kind="stable")
        e = e[e.venue.isin(STATIONS)]
        e["hour"] = (e.start.dt.round("h") - ix[0]) // pd.Timedelta(hours=1)
        self.events = e[(e.hour >= 24) & (e.hour < T)].reset_index(drop=True)

        # An ordinary day: the median of the last 5 of its weekday group with nothing on.
        weekday = ix[::24].dayofweek.values
        group = np.where(weekday < 4, 0, weekday)
        self.quiet, self.usual_day = V.copy(), {}
        for i in sorted({i for s in self.at.values() for i in s}):
            busy = np.zeros(T, bool)
            for ev in self.events[self.events.played].itertuples():
                if i in self.at[ev.venue]:
                    busy[self.window(ev)] = True
            free = ~busy.reshape(D, 24).any(1)
            rides, ordinary = V[:, i].reshape(D, 24), np.zeros((D, 24), np.float32)
            for d in range(D):
                past = [p for p in range(d - 1, max(d - 90, -1), -1) if free[p] and group[p] == group[d]][:5]
                ordinary[d] = np.median(rides[past], 0) if past else rides[d]
            self.usual_day[i] = ordinary.reshape(T)
            self.quiet[busy, i] = self.usual_day[i][busy]

    def window(self, ev):
        a, b = (1, 14) if ev.venue == "US Open" else (BEFORE, AFTER)
        return np.arange(max(ev.hour - a, 0), min(ev.hour + b + 1, len(self.ix)))

    def rows(self, back, week):
        """One row per event, station and hour: what is known about the crowd beforehand."""
        e = self.events[~self.events.playoff] if week else self.events[self.events.played]  # rainouts aren't known a week ahead
        extra = {i: self.V[:, i] - u for i, u in self.usual_day.items()}
        out = {}
        history = {}
        for ev in self.events[self.events.played].itertuples():
            history.setdefault((ev.venue, ev.sport), []).append(ev)
        for ev in e.itertuples():
            hours = self.window(ev)
            day = ev.hour // 24
            # Past events whose whole window is known: late games run past midnight.
            known = (day - back + 1) * 24 if week else hours[0]
            past = [p for p in history.get((ev.venue, ev.sport), []) if self.window(p)[-1] < known]
            if ev.venue == "US Open":  # this year's days so far, else the same days last year
                this = [p for p in past if p.start.year == ev.start.year]
                nth = (ev.start.normalize() - e[(e.sport == ev.sport) & (e.start.dt.year == ev.start.year)].start.min().normalize()).days
                last = [p for p in past if p.start.year == ev.start.year - 1]
                past = this[-5:] if len(this) >= 3 else last[max(nth - 1, 0):nth + 2]
            past = [p for p in past[-LAST:] if len(self.window(p)) == len(hours)]
            for i in self.at[ev.venue]:
                usual = np.maximum(np.median([extra[i][self.window(p)] for p in past], 0), 0) if past else np.zeros(len(hours))
                for k, (h, u) in enumerate(zip(hours, usual)):
                    pad = np.pad(usual, 2)
                    row = out.setdefault((h, i), {"usual": 0.0, "near": np.zeros(5), "size": 0.0, "start": -1, "seen": 0})
                    row["usual"] += u
                    row["near"] += pad[k:k + 5]
                    row["size"] = max(row["size"], usual.max())
                    if ev.hour > row["start"]:
                        row.update(start=ev.hour, sport=ev.sport, venue=ev.venue, seen=len(past), minute=(ev.start - ev.start.round("h")).total_seconds() / 3600)
        return out


class CrowdModel(torch.nn.Module):
    """Extra riders, as a share of the biggest usual hour. Also sees the last hours' extra riders, if published."""

    def __init__(self, n):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Linear(n, 64), torch.nn.ReLU(), torch.nn.Dropout(0.1),
                                       torch.nn.Linear(64, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))

    def forward(self, x):
        usual = x[:, 0]  # begins at the usual crowd and learns to adjust it
        return (usual * torch.exp(self.net(x)[:, 0].clamp(-4, 2)))


def table(data, rows, base, hours, week):
    """Inputs, sizes and targets for event rows within `hours`."""
    c, where = data.crowds, {h: k for k, h in enumerate(hours)}
    x, size, h_, i_ = [], [], [], []
    for (h, i), r in sorted(rows.items()):
        if h not in where or r["size"] < 50:
            continue
        s, t = r["size"], c.ix[h]
        now = [] if week else [np.clip((c.V[h - k, i] - c.usual_day[i][h - k]) / s, -1, 3) for k in (1, 2, 3, 4)]
        x.append(np.r_[r["usual"] / s, r["near"] / s, now, (h - r["start"]) / 5, r["minute"], [r["sport"] == q for q in SPORTS],
                       [r["venue"] == q for q in STATIONS], t.dayofweek >= 5, t.dayofweek == 4, (c.ix[r["start"]].hour - 16) / 5,
                       np.sin(2 * np.pi * t.dayofyear / 365), np.cos(2 * np.pi * t.dayofyear / 365), min(r["seen"], 15) / 15])
        size.append(s), h_.append(h), i_.append(i)
    h_, i_ = np.array(h_), np.array(i_)
    f = lambda a: torch.tensor(np.array(a), dtype=torch.float32)
    rowpos = np.array([where[h] for h in h_])
    return dict(x=f(x), size=f(size), base=f(base[rowpos, i_]), y=f(c.V[h_, i_] * data.clock[h_]), clock=f(data.clock[h_]), span=f(data.span[i_]), row=rowpos, station=i_, hour=h_)


def fit(t, seed, epochs=60):
    torch.manual_seed(seed)
    model = CrowdModel(t["x"].shape[1])
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-3)
    n = len(t["y"])
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * -(-n // 256))
    for _ in range(epochs):
        for j in torch.randperm(n).split(256):
            loss = ((t["base"][j] + model(t["x"][j]) * t["size"][j] * t["clock"][j] - t["y"][j]).abs() / t["span"][j]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
    return model.eval()


@torch.no_grad()
def add(base, t, models=None):
    """Base forecasts plus the crowd; without models, plus the usual crowd as it is."""
    out = base.copy()
    crowd = t["x"][:, 0] if models is None else torch.stack([m(t["x"]) for m in models]).mean(0)
    out[t["row"], t["station"]] += (crowd * t["size"] * t["clock"]).numpy()
    return out


def hours_from_start(data, venue, week):
    """For each hour, 0 to 23 for 12 hours before a start to 11 after, or -1."""
    e = data.crowds.events
    e = e[(~e.playoff if week else e.played) & (e.venue == venue) & ~e.sport.isin(CONCERTS)]
    mark = np.full(data.T, -1)
    for start in e.hour:
        for k in range(24):
            if 0 <= start + k - 12 < data.T:
                mark[start + k - 12] = k
    return mark


def find_hubs(data, forecast, hours, week, clear=5):
    """{venue: (24, stations)} extra riders, as a share of the station's 2023 range, zero where unclear."""
    miss = (data.V.numpy()[hours] - forecast) / data.span
    marks = {v: hours_from_start(data, v, week)[hours] for v in HUB_VENUES}
    event = np.any([m >= 0 for m in marks.values()], 0)
    ix = data.ix[hours]  # compared with event-free hours of the same time, day type and season
    cell = ix.hour.values + 24 * (ix.dayofweek.values >= 5) + 48 * ((ix.month.values - 1) // 3)
    for c in np.unique(cell):
        here = cell == c
        plain = here & ~event
        miss[here] -= miss[plain if plain.sum() > 20 else here].mean(0)
    stadiums = sorted({i for v in HUB_VENUES for i in data.crowds.at[v]})
    hubs = {}
    for v, m in marks.items():
        effect = np.zeros((24, data.N), np.float32)
        for k in range(24):
            x = np.clip(miss[m == k], -0.3, 0.3)
            if len(x) > 5:
                mean, error = x.mean(0), x.std(0) / np.sqrt(len(x))
                effect[k] = np.where(np.abs(mean) > clear * error, mean, 0)
        effect[:, stadiums] = 0
        hubs[v] = effect
    return hubs


def add_hubs(forecast, data, hours, hubs, week):
    out = forecast.copy()
    for v, effect in hubs.items():
        k = hours_from_start(data, v, week)[hours]
        out[k >= 0] += effect[k[k >= 0]] * data.span * data.clock[hours][k >= 0, None]
    return np.maximum(out, 0)


MAIN = {"hour": ("wider_long", (0, 1, 2)), "week": ("week_drop", (0, 1)), "slim": ("slim_no_graph_long", (0,))}  # main network, seeds


def base_model(data, week, seed, name=None):
    name = name or MAIN["week" if week else "hour"][0]
    if week:
        net = WeekNet(data, *WEEK_CONFIGS[name])
    else:
        net = Net(data, *CONFIGS[name])
    net.load_state_dict(torch.load(f"{RUNS}/{name}_{seed}.pt", weights_only=True))
    return (lambda hours, gap=11: net.rides(hours, gap)) if week else net.rides


def main(name):
    week = name == "week"
    config, seeds = MAIN[name]
    kind = WeekData if week else Data
    plain, data = kind("2025-12"), kind("2025-12", Crowds)
    train_h, test_h = hours_of(data, 2023, 2024), hours_of(data, 2025)
    if week:
        train_h = train_h[train_h >= data.start]
    rows = data.crowds.rows(14 if week else 1, week)
    near = np.isin(train_h, [h for h, _ in rows])
    mean = lambda d, h: np.mean([base_model(d, week, s, config)(h) for s in seeds], 0)
    without, on_train, on_test = mean(plain, test_h), mean(data, train_h), mean(data, test_h)
    hubs = find_hubs(data, on_train, train_h, week)
    a, b = table(data, rows, on_train[near], train_h[near], week), table(data, rows, on_test, test_h, week)
    models = [fit(a, s) for s in range(3)]
    torch.save({"crowd": [m.state_dict() for m in models], "hubs": {v: torch.tensor(e) for v, e in hubs.items()}}, f"{RUNS}/events_{name}.pt")
    used = np.any([e != 0 for e in hubs.values()], 0)
    print("hub stations", int(used.any(0).sum()), "station-hours", int(sum((e != 0).sum() for e in hubs.values())))

    actual = data.V.numpy()[test_h]
    game = np.zeros(actual.shape, bool)
    game[b["row"], b["station"]] = True
    result = {}
    for label, p in {"without events": without, "usual crowd added": add(on_test, b), "crowd model": add(on_test, b, models),
                     "crowd model and hubs": add_hubs(add(on_test, b, models), data, test_h, hubs, week)}.items():
        err = np.abs(p - actual)
        at = {v: {"all": float(err[:, i[0]].mean()), "game hours": float(err[game[:, i[0]], i[0]].mean())}
              for v, i in data.crowds.at.items() if v not in ("US Open", "Governors Ball")}
        s = score(data, test_h, p)
        result[label] = {**{k: s[k] for k in ("mae", "mae_rides", "wape")}, "mae_rides_game_hours": float(err[game].mean()), "stations": at}
        print(label, json.dumps(result[label]), flush=True)
    json.dump(result, open(f"{HERE}/results_2025_events_{name}.json", "w"), indent=1)
    weeks = (test_h - test_h[0]) // 168
    total = lambda p: np.array([np.abs(p - actual)[weeks == w].sum() for w in np.unique(weeks)])
    x, y = total(without), total(p)  # p is the last one above, with everything
    pick = np.random.default_rng(0).integers(0, len(x), (5000, len(x)))
    print("missed riders cut", round(100 * (1 - y.sum() / x.sum()), 2), "%, 95%", np.percentile(100 * (1 - y[pick].sum(1) / x[pick].sum(1)), [2.5, 97.5]).round(2))


if __name__ == "__main__":
    import sys
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    main(sys.argv[1])
