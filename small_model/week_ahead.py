"""
Hourly ridership for the next 7 days, from what the MTA has published by then.

    python week_ahead.py <config> [seed]    trains on 2023-24, scores 2025

The public data runs about a week behind, so tomorrow is 8 days past the newest
data and a week from now is 14. A forecast for day T made `gap` days past the
data (8 to 14) uses rides up to the end of day T - gap, and calendars.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from nyc_calendar import CLOSED_DAY, HOLIDAY
from ridership_model import RUNS, Data, hours_of, score

GAPS = range(8, 15)
WEEKS = (14, 21, 28, 35, 42)  # the same weekday; 7 days ago is never published yet
CONFIGS = {
    "week_small": ((), (64, 32)),
    "week_base": ((), (256, 128)),
    "week_drop": (("drop",), (256, 128)),  # 10% dropout; drop2 is 20%
    "week_drop2": (("drop2",), (256, 128)),
    "week_drop_long": (("drop",), (256, 128)),
    "week_drop_no_year": (("drop", "no_year"), (256, 128)),
    "week_drop_weather": (("drop", "weather"), (256, 128)),
    "week_no_year": (("no_year",), (256, 128)),  # without last year's inputs
    "week_station": (("station",), (256, 128)),
    "week_weather": (("weather",), (256, 128)),  # the day's true weather: the most a perfect forecast could add
}


def year_ago(day):
    """The matching day last year: the same date around fixed holidays, else the same weekday."""
    fixed = (day.month, day.day) in {(6, 19), (7, 3), (7, 4), (7, 5), (11, 11)} or \
        (day.month == 12 and day.day >= 20) or (day.month == 1 and day.day <= 3)
    return day - pd.DateOffset(years=1) if fixed else day - pd.Timedelta(days=364)


class WeekData(Data):
    def __init__(self, last_month, crowds=None):
        super().__init__(last_month, crowds)
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        D, N, first = self.T // 24, self.N, self.first // 24
        days, kind = self.ix[::24], self.kind[::24]
        level = self.level.numpy()[::24]  # going into each day
        total = self.past.numpy().reshape(D, 24, N).sum(1)
        Z = self.Z.numpy().reshape(D, 24, N)
        is_open = (total > 2.4 * level) & (np.arange(D) >= first)[:, None]
        Zo = np.where(is_open[:, None], Z, np.nan)

        # Typical days of the same kind, at least 14 days back so every gap may use them.
        key = [(k, None if k in (CLOSED_DAY, HOLIDAY) else d.dayofweek) for k, d in zip(kind, days)]
        typical = {3: np.zeros_like(Z), 8: np.zeros_like(Z)}
        for d in range(first + 14, D):
            past = [p for p in range(d - 14, first - 1, -1) if key[p] == key[d]][:8]
            if not past:  # the first of its kind falls back on the last Sunday or the same weekday
                back = d - 14 if kind[d] not in (CLOSED_DAY, HOLIDAY) else next(p for p in range(d - 14, -1, -1) if days[p].dayofweek == 6)
                past = [max(back, 0)]
            for k, out in typical.items():
                p = Zo[past[:k]]
                n = np.isfinite(p).sum(0)
                out[d] = np.where(n > 0, np.nansum(p, 0) / np.maximum(n, 1), Z[d - 14])
        self.typ3, self.typ8 = (f(typical[k].reshape(self.T, N)) for k in (3, 8))

        # The matching day last year, and how rides moved over the same stretch then.
        ago = np.array([(year_ago(d) - days[0]).days for d in days])
        has = ago >= first + 7
        self.ago, self.has_year = torch.tensor(np.where(has, ago, 0)), f(has)
        smooth = pd.DataFrame(total).rolling(7, center=True, min_periods=1).mean().values
        self.smooth, self.smooth_city = f(smooth), f(smooth.mean(1))
        week = pd.DataFrame(total).rolling(7, min_periods=1).mean().values  # the 7 days up to each day
        self.week, self.week_city = f(week), f(week.mean(1))
        self.dlevel, self.dlevel_city = f(level), f(level.mean(1))
        self.dquiet = self.quiet.reshape(D, 24, N)[:, 23]
        angle = 2 * np.pi * days.dayofyear.values / 365.25
        self.season = f(np.stack([np.sin(angle), np.cos(angle)], 1))
        self.start = (first + max(WEEKS) + 7) * 24

    def inputs(self, h, s, gap, parts):
        day, hour = h // 24, h % 24
        cut = day - gap  # the last published day
        base = self.dlevel[cut + 1, s]
        at = lambda k, shift=0: self.past[h - 24 * k + shift, s] / base
        ratio = lambda a, b: torch.log((a + 1) / (b + 1)).clamp(-2, 2)
        x = [at(k) for k in WEEKS] + [at(k, j) for k in (14, 21) for j in (-1, 1)]
        x += [self.typ3[h, s], self.typ8[h, s], self.typ3[h - 1, s], self.typ3[(h + 1).clamp(max=self.T - 1), s]]
        x += [ratio(self.week[cut, s], 24 * base), ratio(self.week_city[cut], 24 * self.dlevel_city[cut + 1]),
              self.dquiet[cut, s], torch.log1p(base) / 8, (gap - 11) / 3]
        if "no_year" not in parts:
            then, has = self.ago[day], self.has_year[day]
            old_cut = (then - gap).clamp(min=0)
            y = then * 24 + hour
            x += [has, self.Z[y, s].clamp(max=30) * has, ratio(self.smooth[then, s], self.smooth[old_cut, s]) * has,
                  ratio(self.smooth_city[then], self.smooth_city[old_cut]) * has]
        x = [torch.stack(x, 1), self.cal[h][:, :8], self.season[day], self.hod[h], self.dow[h]]
        if "weather" in parts:
            x.append((self.weathers[h] * self.mix[s]).sum(1)[:, [0, 4, 5, 6, 7]])  # temperature, snow, rain over 1, 6 and 24 hours
        return torch.cat(x, 1)


class WeekNet(torch.nn.Module):
    def __init__(self, data, parts, hidden):
        super().__init__()
        self.data, self.parts = data, parts
        one = torch.tensor([data.start])
        n = data.inputs(one, torch.tensor([0]), torch.tensor([14]), parts).shape[1]
        self.station = torch.nn.Embedding(data.N, 8) if "station" in parts else None
        n += 8 if self.station else 0
        drop = 0.1 if "drop" in parts else 0.2 if "drop2" in parts else 0
        layers = []
        for w in hidden:
            layers += [torch.nn.Linear(n, w), torch.nn.ReLU()] + ([torch.nn.Dropout(drop)] if drop else [])
            n = w
        self.net = torch.nn.Sequential(*layers, torch.nn.Linear(n, 1), torch.nn.Softplus())

    def forward(self, h, s, gap):
        """Rides as a multiple of the station's published level."""
        x = self.data.inputs(h, s, gap, self.parts)
        if self.station:
            x = torch.cat([x, self.station(s)], 1)
        return self.net(x)[:, 0]

    def loss(self, h, s, gap):
        self.train()
        d = self.data
        base = d.dlevel[h // 24 - gap + 1, s]
        return ((self(h, s, gap) * base - d.hourly[h, s]).abs() / torch.tensor(d.span)[s]).mean()

    @torch.no_grad()
    def rides(self, hours, gap):
        self.eval()
        d, out = self.data, []
        for c in np.array_split(hours, max(1, len(hours) // 100)):
            h, s = torch.tensor(np.repeat(c, d.N)), torch.arange(d.N).repeat(len(c))
            g = torch.full_like(h, gap)
            out.append((self(h, s, g) * d.dlevel[h // 24 - gap + 1, s]).reshape(len(c), d.N) * torch.tensor(d.clock[c])[:, None])
        return torch.cat(out).numpy()


def baselines(data, hours, gap):
    V, day = data.V.numpy(), hours // 24
    level = data.dlevel.numpy()[day - gap + 1]
    return {"same hour 2 weeks ago": V[hours - 14 * 24], "typical day of its kind": data.typ3.numpy()[hours] * level}


def average(scores):
    return {k: float(np.mean([s[k] for s in scores])) for k in scores[0]}


def train(data, config, seed, batch=8192):
    epochs = 12 if config.endswith("long") else 6
    parts, hidden = CONFIGS[config]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = WeekNet(data, parts, hidden)
    years = data.ix.year.values
    hours = np.arange(data.start, data.T)
    hours = hours[np.isin(years[hours], (2023, 2024))]
    stop = hours_of(data, 2025)[::7]
    total, hours_t = len(hours) * data.N, torch.tensor(hours)
    opt = torch.optim.Adam(net.parameters(), 2e-3, eps=1e-7)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * -(-total // batch), pct_start=0.1)
    best, t0 = (9, None), time.time()
    for epoch in range(epochs):
        order = torch.tensor(rng.permutation(total))
        gaps = torch.tensor(rng.integers(GAPS[0], GAPS[-1] + 1, total))
        for i in range(0, total, batch):
            j = order[i:i + batch]
            loss = net.loss(hours_t[j // data.N], j % data.N, gaps[i:i + batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
        v = score(data, stop, net.rides(stop, 11))["mae"]
        print(f"{config} seed {seed} epoch {epoch} stop-set mae {v:.5f} ({time.time() - t0:.0f}s)", flush=True)
        if v < best[0]:
            best = (v, {k: x.clone() for k, x in net.state_dict().items()})
    net.load_state_dict(best[1])
    return net


def main(config, seed):
    data = WeekData("2025-12")
    net = train(data, config, seed)
    hours = hours_of(data, 2025)
    by_gap = {g: score(data, hours, net.rides(hours, g)) for g in GAPS}
    r = {"config": config, "seed": seed, "params": sum(x.numel() for x in net.parameters()), **average(list(by_gap.values())),
         "mae_by_gap": {g: x["mae"] for g, x in by_gap.items()}}
    os.makedirs(RUNS, exist_ok=True)
    torch.save(net.state_dict(), f"{RUNS}/{config}_{seed}.pt")
    json.dump(r, open(f"{RUNS}/{config}_{seed}_week2025.json", "w"), indent=1)
    print(json.dumps(r), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0)
