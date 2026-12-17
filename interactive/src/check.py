"""Independent verification of the offline demo against interval counts."""
import csv
from collections import defaultdict

import numpy as np

from build import DATASETS, ROOT, TARGETS, fit, load_data
from janet import intervals, kth, quantile, standardize


def check():
    rows = defaultdict(list)
    with (ROOT / "metrics.csv").open() as source:
        for r in csv.DictReader(source):
            key = (r["dataset"], r["model"], int(r["target_pct"]))
            assert int(r["K"]) == len(rows[key]) + 1
            rows[key].append([float(r[f]) for f in ("coverage", "joint", "point", "width")])
    count = 0
    for name in DATASETS:
        _, n, ids, y, pred, scales = fit(load_data(name), name, 0)
        h = y.shape[1]
        for model, scale in scales.items():
            z = standardize(y, pred, scale)
            for k in range(1, h + 1):
                scores = kth(z, k)
                cal, test = scores[:n], scores[n:]
                tail = n - np.searchsorted(np.sort(cal), test, side="left")
                for target in TARGETS:
                    risk = 100 - target
                    q = quantile(cal, risk / 100)
                    lo, hi = intervals(pred[n:], scale[n:], q)
                    outside = (y[n:] < lo) | (y[n:] > hi)
                    m = outside.sum(axis=1)
                    np.testing.assert_array_equal(m < k, test <= q)
                    np.testing.assert_array_equal(m < k, (1 + tail) * 100 > risk * (1 + n))
                    width = np.exp(np.log(hi - lo).mean(1)).mean()
                    actual = [(m < k).mean(), (m == 0).mean(), 1 - outside.mean(), width]
                    np.testing.assert_allclose(actual, rows[name, model, target][k-1],
                                               atol=1e-8, rtol=1e-7)
                    count += len(ids)
        print(name, "OK")
    print("Trajectory / configuration pairs checked:", count)


if __name__ == "__main__":
    check()
