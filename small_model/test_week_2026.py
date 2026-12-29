"""
The one test of the week-ahead model on 2026 (January 1 to December 16).

    python test_week_2026.py dry    the same code on 2025, one gap, to check it
    python test_week_2026.py run    2026, once: refuses if results_week_2026.json exists
"""
import json
import os
import sys

import numpy as np
import torch

from events import HERE, RUNS, CrowdModel, Crowds, add, add_hubs, base_model, table
from ridership_model import hours_of, score
from week_ahead import GAPS, WeekData, average, baselines

OUT = f"{HERE}/results_week_2026.json"
SEEDS = (0, 1)


def within(p, y, keep):
    p, y = np.rint(p)[keep], y[keep]
    return [float((np.abs(p - y) <= q * y).mean()) for q in (0.05, 0.1, 0.25)]


def main(dry):
    if not dry and os.path.exists(OUT):
        sys.exit(f"{OUT} exists: 2026 has already been used.")
    year, last = (2025, "2025-12") if dry else (2026, "2026-12")
    plain, data = WeekData(last), WeekData(last, Crowds)
    if not dry:
        old = WeekData("2025-12", Crowds)
        for a in ("V", "past", "typ3", "typ8", "dlevel", "week"):  # 2026 must not change anything before it
            x, y = getattr(old, a), getattr(data, a)
            assert torch.equal(x, y[:len(x)]), a
        for d in (plain, data):
            d.lo, d.span = old.lo, old.span
    V = data.V.numpy()
    hours = hours_of(data, year)
    hours = hours[hours <= np.flatnonzero(V.sum(1) > 0)[-1]]
    actual = V[hours]
    saved = torch.load(f"{RUNS}/events_week.pt", weights_only=True)
    hubs = {v: e.numpy() for v, e in saved["hubs"].items()}
    rows = data.crowds.rows(14, True)
    before, after = [base_model(plain, True, s) for s in SEEDS], [base_model(data, True, s) for s in SEEDS]

    scores, shares, weekly, months = {}, {}, {}, {}
    game = np.zeros(actual.shape, bool)
    week, month = (hours - hours[0]) // 168, data.ix.month[hours]
    for gap in (11,) if dry else GAPS:
        base = np.mean([f(hours, gap) for f in after], 0)
        t = table(data, rows, base, hours, True)
        models = []
        for state in saved["crowd"]:
            m = CrowdModel(t["x"].shape[1])
            m.load_state_dict(state)
            models.append(m.eval())
        game[t["row"], t["station"]] = True
        crowd = add(base, t, models)
        forecasts = {**baselines(plain, hours, gap), "week-ahead, no games": np.mean([f(hours, gap) for f in before], 0),
                     "week-ahead, stadiums": crowd, "week-ahead, stadiums and hubs": add_hubs(crowd, data, hours, hubs, True)}
        for k, p in forecasts.items():
            err = np.abs(p - actual)
            scores.setdefault(k, {})[gap] = {**score(data, hours, p), "mae_rides_game_hours": float(err[game].mean())}
            shares.setdefault(k, []).append([within(p, actual, actual >= 0), within(p, actual, actual >= 100)])
            weekly[k] = weekly.get(k, 0) + np.array([err[week == w].sum() for w in np.unique(week)])
            months[k] = months.get(k, 0) + np.array([(err / data.span)[month == m].mean() for m in range(1, 13)])
        print("gap", gap, {k: round(v[gap]["mae"], 5) for k, v in scores.items()}, flush=True)
    final = "week-ahead, stadiums and hubs"
    pick = np.random.default_rng(0).integers(0, len(weekly[final]), (5000, len(weekly[final])))
    cut = lambda k: [float(1 - weekly[final].sum() / weekly[k].sum()),
                     *np.percentile(1 - weekly[final][pick].sum(1) / weekly[k][pick].sum(1), [2.5, 97.5]).tolist()]
    result = {
        "hours": [str(data.ix[hours[0]]), str(data.ix[hours[-1]])], "days_ahead": "1 to 7, averaged (8 to 14 days past the data)",
        "scores": {k: average(list(v.values())) for k, v in scores.items()},
        "mae_by_gap": {g: x["mae"] for g, x in scores[final].items()},
        "within_5_10_25": {k: {"all": np.mean([x[0] for x in v], 0).tolist(), "100+ riders": np.mean([x[1] for x in v], 0).tolist()} for k, v in shares.items()},
        "missed_riders_cut": {k: cut(k) for k in weekly if k != final},
        "mae_by_month": {k: (v / len(scores[k])).tolist() for k, v in months.items()},
    }
    if not dry:
        json.dump(result, open(OUT, "w"), indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    torch.set_num_threads(6)
    main(sys.argv[1] != "run")
