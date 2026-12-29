"""
Big days that aren't days off: Halloween, the marathon, Pride and New Year's Eve.

Each comes once a year, so there are only a few past ones to learn from. The
effect is the average miss at past ones, in units of the usual spread
(sqrt(forecast + 25)), kept only where every past one missed the same way by at
least NEED units, and shrunk by n / (n + SHRINK). It runs from 6 am to 6 am, so
it stays clear of the clock change on marathon morning. St. Patrick's Day was
tried and left out: it didn't help clearly.

    effects = fit(V, forecast, ix, before="2025-01-01")
    forecast = add(forecast, ix, effects)
"""
import numpy as np
import pandas as pd

HOURS = 24
NEED, SHRINK = 2, 2


def big_day(d):
    """The big day on this date, or None. All follow rules known years ahead."""
    if (d.month, d.day) == (10, 31):
        return "Halloween"
    if (d.month, d.day) == (12, 31):
        return "New Year's Eve"
    if d.dayofweek == 6 and d.month == 11 and d.day <= 7:
        return "Marathon"  # the first Sunday of November
    if d.dayofweek == 6 and d.month == 6 and d.day > 23:
        return "Pride"  # the last Sunday of June
    return None


def windows(ix):
    """(name, date, positions, hours since 6 am) for each big day that `ix` touches."""
    at = pd.Series(np.arange(len(ix)), ix)
    for d in pd.date_range(ix[0].normalize() - pd.Timedelta(days=1), ix[-1].normalize()):
        if big_day(d):
            t = at.reindex(pd.date_range(d + pd.Timedelta(hours=6), periods=HOURS, freq="h"))
            k = np.flatnonzero(t.notna())
            if len(k):
                yield big_day(d), d, t.values[k].astype(int), k


def fit(V, forecast, ix, before=None, without=None):
    """{name: (24 hours, stations)}. Uses big days whose window ends by `before`, except the date `without`."""
    seen = {}
    for name, d, t, k in windows(ix):
        end = d + pd.Timedelta(hours=6 + HOURS)
        if (before is None or end <= pd.Timestamp(before)) and (without is None or d != pd.Timestamp(without)):
            x = np.full((HOURS, V.shape[1]), np.nan)
            x[k] = (V[t] - forecast[t]) / np.sqrt(forecast[t] + 25)
            seen.setdefault(name, []).append(x)
    out = {}
    for name, xs in seen.items():
        x = np.array(xs)
        n = np.isfinite(x).sum(0)
        mean = np.where(n > 0, np.nansum(x, 0) / np.maximum(n, 1), 0)
        weakest = np.where(n > 0, np.where(np.isnan(x), np.inf, x * np.sign(mean)).min(0), 0)
        out[name] = np.where(weakest > NEED, mean * n / (n + SHRINK), 0)
    return out


def add(forecast, ix, effects):
    out = forecast.copy()
    for name, _, t, k in windows(ix):
        if name in effects:
            out[t] = np.maximum(forecast[t] + effects[name][k] * np.sqrt(forecast[t] + 25), 0)
    return out
