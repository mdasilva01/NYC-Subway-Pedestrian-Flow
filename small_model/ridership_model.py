"""
Next-hour ridership for 426 stations: train on 2023-24, tune on 2025, test on 2026.

    python ridership_model.py tune <config> [seed]    trains, scores 2025
    python test_2026.py <config> <seeds>              scores 2026, once

Tuning never loads a 2026 file, and the test refuses to run twice. Everything a
forecast for hour t uses is known by the end of hour t-1, or is on a calendar.

Errors are in three units: `mae`, each station's rides divided by its 2023
min-to-max range (the units of the original project); `mae_rides`, rides per
station per hour; and `wape`, total error over total rides.
"""
import glob
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

from nyc_calendar import CLOSED_DAY, HOLIDAY, day_types

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = f"{HERE}/data/runs"
WEATHER_AT = {"weather": (40.6386, -73.7622), "weather_central_park": (40.7790, -73.9693), "weather_laguardia": (40.7795, -73.8803)}
LAGS = (168, 336)
MORE_LAGS = (504, 672, 167, 169, 170, 337)
# What each config adds to the original 60 inputs, and its hidden layers.
FULL = ("level", "lags", "typical", "calendar", "dark")
CONFIGS = {
    "original": ((), (32, 16)),            # the 2,497-parameter model and its recipe, trained on 2023 only
    "original_2yr": ((), (32, 16)),        # the same model, trained on 2023-24
    "level": (("level",), (32, 16)),
    "lags": (("level", "lags"), (32, 16)),
    "typical": (("level", "lags", "typical"), (32, 16)),
    "calendar": (("level", "lags", "typical", "calendar"), (32, 16)),
    "dark": (FULL, (32, 16)),
    "wide": (FULL, (128, 64)),
    "wide_station": (FULL + ("station",), (128, 64)),
    "wider": (FULL, (256, 128)),
    "wider_station": (FULL + ("station",), (256, 128)),
    "wider_no_graph": (FULL + ("no_graph",), (256, 128)),
    "wider_long": (FULL, (256, 128)),
    "big": (FULL, (512, 256)),
    "slim_long": (FULL + ("slim",), (128, 64)),  # 68 inputs: without own hours 4-23 ago, weekday, citywide typical day
    "slim_no_graph_long": (FULL + ("slim", "no_graph"), (128, 64)),  # 63: neighbours left to graph.py
    "weather_long": (FULL + ("weather",), (256, 128)),  # observed up to the last hour
    "weather_now_long": (FULL + ("weather", "weather_now"), (256, 128)),  # and this hour's, as a perfect forecast would give
    "weather_local_long": (FULL + ("weather", "local"), (256, 128)),  # three weather stations, mixed by distance
    "rain_long": (FULL + ("rain",), (256, 128)),  # only rain and snow, mixed by distance
    "rain_now_long": (FULL + ("rain", "rain_now"), (256, 128)),
    "drop_long": (FULL + ("drop",), (256, 128)),  # 10% dropout in the hidden layers
    "weather_drop_long": (FULL + ("weather", "local", "drop"), (256, 128)),
    "weather_indrop_long": (FULL + ("weather", "local", "indrop"), (256, 128)),  # half the weather inputs dropped at a time
    "weather_now_local_long": (FULL + ("weather", "weather_now", "local"), (256, 128)),
}


def clock_changes(V, ix):
    """Rides as if every day had 24 ordinary hours, and how many ordinary hours each row really holds.

    The night clocks go back, the 1 am row holds two hours: an ordinary 1 am and
    one that runs like an ordinary 2 am. Its rides are divided by 1 + (2 am / 1 am),
    citywide over the Sundays 2 to 5 weeks before. The night they go forward there
    is no 2 am, so the inputs get the mean 2 am of those Sundays and the forecast is 0.
    """
    hourly, hours_in = V.copy(), np.ones(len(ix), np.float32)
    for year in ix.year.unique():
        for month, nth, hour in ((3, 2, 2), (11, 1, 1)):
            day = pd.date_range(f"{year}-{month:02d}-01", periods=14)
            t = (day[day.dayofweek == 6][nth - 1] - ix[0]) // pd.Timedelta(hours=1)
            if not 35 * 24 <= t < len(ix):
                continue
            before = np.stack([V[t - 168 * k + np.array([1, 2])] for k in (2, 3, 4, 5)])  # (Sundays, 1 and 2 am, stations)
            if month == 3:
                hours_in[t + hour], hourly[t + hour] = 0, before[:, 1].mean(0)
            else:
                hours_in[t + hour] = 1 + before[:, 1].sum() / before[:, 0].sum()
                hourly[t + hour] = V[t + hour] / hours_in[t + hour]
    return hourly, hours_in


class Data:
    def __init__(self, last_month, crowds=None):
        """crowds: events.Crowds, to take past game-day crowds out of the inputs."""
        files = [f for f in sorted(glob.glob(f"{HERE}/data/months/*.parquet")) if os.path.basename(f)[:7] <= last_month]
        t = pd.concat([pd.read_parquet(f, columns=["station_complex_id", "transit_timestamp", "ridership"]) for f in files])
        graph = pd.read_pickle(f"{HERE}/../data/subway_network.pkl")
        self.ids = [int(n) for n in graph.nodes]
        self.names = [graph.nodes[n]["station_name"] for n in graph.nodes]
        Y = t.pivot(index="transit_timestamp", columns="station_complex_id", values="ridership").reindex(columns=self.ids)
        ix = pd.date_range(Y.index.min().normalize(), Y.index.max().normalize() + pd.Timedelta(hours=23), freq="h")
        V = Y.reindex(ix).fillna(0).values.astype(np.float32)
        T, N = V.shape
        A = np.zeros((N, N), np.float32)
        at = {n: i for i, n in enumerate(graph.nodes)}
        for n in graph.nodes:
            for m in graph.neighbors(n):
                A[at[n], at[m]] = 1
        A /= np.maximum(A.sum(1, keepdims=True), 1)
        days = ix[::24]
        D, day = len(days), np.arange(T) // 24
        actual = V
        V, self.clock = clock_changes(actual, ix)
        hourly = V
        self.crowds = crowds(V, ix, graph) if crowds else None
        V = self.crowds.quiet if crowds else V  # game hours swapped for an ordinary day's
        by_day = V.reshape(D, 24, N)
        self.dark = (actual.reshape(D, 24, N)[:, 9:21].sum(1) == 0)[day]  # no riders 9 am to 9 pm: used only to split the scores

        # Each station's 2023 range, the fixed yardstick for scores.
        v23 = actual[ix.year == 2023]
        self.lo, self.span = v23.min(0), v23.max(0) - v23.min(0)

        # A station's level going into each day: median of its last 28 open days.
        # Closed stations often log a few riders, so a day counts as open only
        # above a tenth of that level (holidays and storms stay well above it).
        total = by_day.sum(1)
        level, is_open = np.full((D, N), np.nan, np.float32), np.zeros((D, N), bool)
        recent = [[] for _ in range(N)]
        for d in range(D):
            for n in range(N):
                r = recent[n]
                if len(r) >= 7:
                    level[d, n] = np.median(r) / 24
                is_open[d, n] = total[d, n] > (2.4 * level[d, n] if len(r) >= 7 else 0)
                if is_open[d, n]:
                    r.append(total[d, n])
                    del r[:-28]
        self.first = int(np.where(np.isfinite(level).all(1))[0][0]) * 24
        known = np.arange(D) >= self.first // 24
        level = np.maximum(np.nan_to_num(level, nan=1.0), 0.5)
        Z = by_day / level[:, None]  # rides as a multiple of the station's average hour
        Z[~known] = 0  # no level yet in the first days, so no scaled values either

        # Typical: the mean of the last 3 days of the same kind, hour by hour.
        # Ordinary weekdays match on weekday too, closures and holidays don't.
        kind = np.array(day_types(days))
        key = [(k, None if k in (CLOSED_DAY, HOLIDAY) else d.dayofweek) for k, d in zip(kind, days)]
        seen, typical = {}, np.full_like(Z, np.nan)
        Zo = np.where((is_open & known[:, None])[:, None], Z, np.nan)
        for d in range(D):
            past = seen.setdefault(key[d], [])
            # The first of its kind falls back on the last Sunday or same weekday.
            use = past[-3:] or [d - 7 if kind[d] not in (CLOSED_DAY, HOLIDAY) else max(d - days[d].dayofweek - 1, 0)]
            if use[0] >= 0:
                p = Zo[use]
                n = np.isfinite(p).sum(0)
                typical[d] = np.where(n > 0, np.nansum(p, 0) / np.maximum(n, 1), np.nan)
            past.append(d)
        prev = np.concatenate([np.zeros_like(Z[:7]), Z[:-7]])
        typical = np.where(np.isfinite(typical), typical, prev).reshape(T, N)
        Z = Z.reshape(T, N)

        quiet = np.zeros((T, N), np.float32)  # hours in a row with no riders, up to and including this one
        for h in range(1, T):
            quiet[h] = np.where(hourly[h] > 0, 0, quiet[h - 1] + 1)
        off = (kind != 0).astype(np.float32)
        next_kind = np.array(day_types(days + pd.Timedelta(days=1)))
        same = np.stack([np.concatenate([np.zeros(k), kind[k:] == kind[:-k]]) for k in (1, 7, 14, 21, 28)], 1)
        cal = np.concatenate([np.eye(6)[kind], (next_kind != 0)[:, None], np.r_[0, off[:-1]][:, None], same], 1)

        f = lambda a: torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))
        self.T, self.N, self.ix, self.kind = T, N, ix, kind[day]
        self.V, self.V23 = f(actual), f((actual - self.lo) / self.span)
        self.past, self.hourly = f(V), f(hourly)  # what the inputs see, and what the network learns to forecast
        self.level, self.Z, self.typ = f(level[day]), f(Z), f(typical)
        self.nb23, self.nbz, self.nbt = f(self.V23.numpy() @ A.T), f(Z @ A.T), f(typical @ A.T)
        self.cz, self.ct = f(Z.mean(1)), f(typical.mean(1))
        self.quiet, self.cal = f(np.log1p(quiet) / 5), f(cal[day])
        paths = [f"{HERE}/data/{n}.parquet" for n in WEATHER_AT]
        if all(os.path.exists(p) for p in paths):
            each = []
            for p in paths:
                w = pd.read_parquet(p).reindex(ix).ffill().bfill()
                rain = lambda hours: np.log1p(w.precipitation.rolling(hours, min_periods=1).sum())
                each.append(np.stack([w.temp / 20, w.dew_point / 20, w.wind / 10, w.visibility / 16, w.snow, rain(1), rain(6), rain(24)], 1))
            self.weather, self.weathers = f(each[0]), f(np.stack(each, 1))  # JFK alone, and (hours, places, numbers)
            # Each subway station's mix of the three, by one over distance squared.
            # Central Park's wind gauge sits among trees and is often blank, so its wind and visibility are left out.
            at = np.array([(graph.nodes[n]["latitude"], graph.nodes[n]["longitude"]) for n in graph.nodes])
            km = np.stack([np.hypot((at[:, 0] - la) * 111, (at[:, 1] - lo) * 84.2) for la, lo in WEATHER_AT.values()], 1)
            mix = np.repeat((1 / np.maximum(km, 1) ** 2)[:, :, None], 8, 2)
            mix[:, 1, 2:4] = 0
            self.mix = f(mix / mix.sum(1, keepdims=True))
        self.hod, self.dow = torch.eye(24)[ix.hour.values.copy()], torch.eye(7)[ix.dayofweek.values.copy()]
        self.weight = f(level[day] / self.span)  # turns an error in station levels into one in 2023 ranges

    def inputs(self, h, s, parts):
        back = lambda a, ks: torch.stack([a[h - k, s] for k in ks], 1)
        lags = LAGS + (MORE_LAGS if "lags" in parts else ())
        if "level" in parts:
            hours = (24, 3, 2, 1) if "slim" in parts else tuple(range(24, 0, -1))
            own = back(self.past, hours + lags) / self.level[h, s][:, None]
            x = [own] if "no_graph" in parts else [own, back(self.nbz, (3, 2, 1))]
        else:
            x = [back(self.V23, tuple(range(24, 0, -1)) + lags), back(self.nb23, (3, 2, 1))]
        x += [self.hod[h]] if "slim" in parts else [self.hod[h], self.dow[h]]
        if "lags" in parts:
            x.append(torch.stack([self.cz[h - k] for k in (1, 2, 3, 24, 168, 169, 170)], 1))
        if "typical" in parts:
            x.append(back(self.typ, (0, 1, 2, 3)))
            if "slim" not in parts:
                x.append(torch.stack([self.ct[h - k] for k in (0, 1, 2, 3)], 1))
            if "no_graph" not in parts:
                x.append(back(self.nbt, (0, 1)))
        if "calendar" in parts:
            x.append(self.cal[h])
        if "dark" in parts:
            x.append(back(self.quiet, (1, 25, 169)))
        if "weather" in parts:
            ago = ((0,) if "weather_now" in parts else ()) + (1, 2, 3, 24, 168)
            if "local" in parts:
                x += [(self.weathers[h - k] * self.mix[s]).sum(1) for k in ago]
            else:
                x += [self.weather[h - k] for k in ago]
        if "rain" in parts:
            # Snow, and rain over 1 and 6 hours: last hour, and the same hour last week.
            x += [(self.weathers[h - k][:, :, 4:7] * self.mix[s][:, :, 4:7]).sum(1) for k in ((0,) if "rain_now" in parts else ()) + (1, 168)]
        return torch.cat(x, 1)


class Net(torch.nn.Module):
    def __init__(self, data, parts, hidden):
        super().__init__()
        self.data, self.parts = data, parts
        n = data.inputs(torch.tensor([data.first + 700]), torch.tensor([0]), parts).shape[1]
        self.station = torch.nn.Embedding(data.N, 8) if "station" in parts else None
        n += 8 if self.station else 0
        layers = []
        for w in hidden:
            layers += [torch.nn.Linear(n, w), torch.nn.ReLU()] + ([torch.nn.Dropout(0.1)] if "drop" in parts else [])
            n = w
        self.net = torch.nn.Sequential(*layers, torch.nn.Linear(n, 1), torch.nn.Softplus())

    def forward(self, h, s):
        x = self.data.inputs(h, s, self.parts)
        if "indrop" in self.parts:  # the 40 weather numbers come last
            x = torch.cat([x[:, :-40], torch.nn.functional.dropout(x[:, -40:], 0.5, self.training)], 1)
        if self.station:
            x = torch.cat([x, self.station(s)], 1)
        return self.net(x)[:, 0]

    def loss(self, h, s):
        d = self.data
        self.train()
        if "level" in self.parts:
            return ((self(h, s) - d.hourly[h, s] / d.level[h, s]).abs() * d.weight[h, s]).mean()
        return (self(h, s) - d.V23[h, s]).abs().mean()

    @torch.no_grad()
    def rides(self, hours):
        """Forecast rides, (len(hours), N)."""
        self.eval()
        d, out = self.data, []
        for c in np.array_split(hours, max(1, len(hours) // 100)):
            h, s = torch.tensor(np.repeat(c, d.N)), torch.arange(d.N).repeat(len(c))
            p = self(h, s)
            p = p * d.level[h, s] if "level" in self.parts else p * torch.tensor(d.span)[s] + torch.tensor(d.lo)[s]
            out.append(p.reshape(len(c), d.N) * torch.tensor(d.clock[c])[:, None])
        return torch.cat(out).numpy()


def hours_of(data, *years):
    h = np.arange(data.T)
    return h[np.isin(data.ix.year, years) & (h >= data.first + 672)]


def score(data, hours, rides):
    actual = data.V.numpy()[hours]
    err = np.abs(rides - actual)
    norm = err / data.span
    ix, kind, open_ = data.ix[hours], data.kind[hours], ~data.dark[hours]
    rush = np.isin(ix.hour, (7, 8)) & (ix.dayofweek < 5)
    special = np.isin(kind, (CLOSED_DAY, HOLIDAY))
    return {
        "mae": float(norm.mean()), "mae_rides": float(err.mean()), "wape": float(err.sum() / actual.sum()),
        "mae_open": float(norm[open_].mean()), "mae_dark": float(norm[~open_].mean()), "dark_share": float((~open_).mean()),
        "mae_weekday_7_8am": float(norm[rush].mean()), "mae_closed_or_holiday": float(norm[special].mean()),
        "bias_rides": float((rides - actual).mean()),
    }


def train(data, config, seed, log=print, leave_out=()):
    """leave_out: hours not to train on, for crossfit.py."""
    parts, hidden = CONFIGS[config]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net(data, parts, hidden)
    old = not parts
    if config == "original":  # its own split: January-November 2023, stop on December
        h = hours_of(data, 2023)
        dec = data.ix.month[h] == 12
        hours, stop = h[~dec], h[dec]
    else:
        hours, stop = hours_of(data, 2023, 2024), hours_of(data, 2025)[::7]
        hours = hours[~np.isin(hours, leave_out)]
    epochs, batch = (12, 4096) if old else (12 if config.endswith("long") else 6, 8192)
    total = len(hours) * data.N
    hours_t = torch.tensor(hours)
    opt = torch.optim.Adam(net.parameters(), 1e-3 if old else 2e-3, eps=1e-7)
    plan = None if old else torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * -(-total // batch), pct_start=0.1)
    best, bad, t0 = (9, None), 0, time.time()
    for epoch in range(epochs):
        order = torch.tensor(rng.permutation(total))
        for i in range(0, total, batch):
            j = order[i:i + batch]
            loss = net.loss(hours_t[j // data.N], j % data.N)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if plan:
                plan.step()
        v = score(data, stop, net.rides(stop))["mae"]
        log(f"{config} seed {seed} epoch {epoch} stop-set mae {v:.5f} ({time.time() - t0:.0f}s)")
        if v < best[0]:
            best, bad = (v, {k: x.clone() for k, x in net.state_dict().items()}), 0
        else:
            bad += 1
            if old and bad >= 2:
                break
    net.load_state_dict(best[1])
    return net


def tune(config, seed):
    data = Data("2025-12")
    log = lambda m: print(m, flush=True)
    net = train(data, config, seed, log)
    hours = hours_of(data, 2025)
    p = net.rides(hours)
    r = {"config": config, "seed": seed, "params": sum(x.numel() for x in net.parameters()), **score(data, hours, p)}
    os.makedirs(RUNS, exist_ok=True)
    torch.save(net.state_dict(), f"{RUNS}/{config}_{seed}.pt")
    np.save(f"{RUNS}/{config}_{seed}_2025.npy", p.astype(np.float32))
    json.dump(r, open(f"{RUNS}/{config}_{seed}_2025.json", "w"), indent=1)
    log(json.dumps(r))


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 2)))
    if sys.argv[1] == "tune":
        tune(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0)
    else:
        sys.exit(__doc__)
