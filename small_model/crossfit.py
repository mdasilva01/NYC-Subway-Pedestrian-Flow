"""
Forecasts of 2023-24 by networks that never saw the months they forecast.

    python crossfit.py 0|1|2|3    leaves out one half-year, trains on the other three

The graph network learns from the main network's misses. Misses on months it was
trained on run smaller than on new ones, so graph.py `fresh` uses these instead.
"""
import os
import sys

import numpy as np
import torch

from events import MAIN, RUNS, Crowds, add, add_hubs, find_hubs, fit, table
from ridership_model import Data, hours_of, train

HALVES = (("2023-01-01", "2023-07-01"), ("2023-07-01", "2024-01-01"), ("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"))


def main(k, name="slim"):
    config, _ = MAIN[name]
    plain, data = Data("2025-12"), Data("2025-12", Crowds)
    hours = hours_of(data, 2023, 2024)
    ix = data.ix[hours]
    out = np.asarray((ix >= HALVES[k][0]) & (ix < HALVES[k][1]))
    net = train(plain, config, 0, lambda m: print(m, flush=True), leave_out=hours[out])
    net.data = data
    seen, unseen = hours[~out], hours[out]
    a, b = net.rides(seen), net.rides(unseen)
    rows = data.crowds.rows(1, False)
    near = np.isin(seen, [h for h, _ in rows])
    t = table(data, rows, a[near], seen[near], False)
    models = [fit(t, s) for s in range(3)]
    hubs = find_hubs(data, a, seen, False)
    rides = add_hubs(add(b, table(data, rows, b, unseen, False), models), data, unseen, hubs, False)
    V = data.V.numpy()
    print("fold", k, "miss on seen", np.abs(a - V[seen]).mean(), "unseen", np.abs(b - V[unseen]).mean(), "with games", np.abs(rides - V[unseen]).mean())
    np.savez_compressed(f"{RUNS}/crossfit_{name}_{k}.npz", hours=unseen, rides=rides.astype(np.float32))


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("THREADS", 4)))
    main(int(sys.argv[1]))
