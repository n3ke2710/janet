"""Verify the stored demo independently from the fitting libraries (NumPy only)."""
import base64
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from janet import quantile, standardize

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ("coverage", "joint", "point", "width", "baseline_coverage", "baseline_width")


def matrix(encoded, cols):
    return np.frombuffer(base64.b64decode(encoded), dtype="<f8").reshape(-1, cols)


def key(r):
    return r["dataset"], r["predictor"], r["model"], int(r["target_pct"])


def check():
    html = (ROOT / "demo.html").read_text(encoding="utf-8")
    payload = json.loads(html.split("const raw = ", 1)[1].split(";</script>", 1)[0])
    rows = defaultdict(list)
    with (ROOT / "metrics.csv").open() as source:
        for r in csv.DictReader(source):
            assert int(r["K"]) == len(rows[key(r)]) + 1
            rows[key(r)].append([[float(r[f + suffix]) for f in FIELDS]
                                 for suffix in ("", "_mean10", "_sd10")])
    splits = defaultdict(list)
    with (ROOT / "splits.csv").open() as source:
        for r in csv.DictReader(source):
            splits[key(r), int(r["K"])].append([float(r[f]) for f in FIELDS])
    assert len(rows) == 4 * 6 * 2 * 4 and len(splits) == 2 * len(rows)
    for (group, k), repeats in splits.items():
        assert len(repeats) == 10
        expected = [repeats[0], np.mean(repeats, 0), np.std(repeats, 0, ddof=1)]
        np.testing.assert_allclose(rows[group][k - 1], expected, atol=1e-12)

    count = 0
    for name, dataset in payload.items():
        h, n, t = dataset["h"], dataset["n"], dataset["t"]
        y = matrix(dataset["series"], t + h)[:, t:]
        assert len(dataset["predictors"]) == 6
        for predictor, entry in dataset["predictors"].items():
            f = matrix(entry["forecast"], h)
            np.testing.assert_allclose(abs(y-f).mean(), entry["mae"][0])
            for method, model in entry["models"].items():
                s = np.broadcast_to(matrix(model["scale"], h), f.shape)
                z = standardize(y, f, s)
                ordered = np.sort(z, axis=1)[:, ::-1]
                calibration = matrix(model["cal"], n)
                assert np.all(np.diff(calibration, axis=1) >= 0)
                for target, curves in model["curves"].items():
                    risk = 100 - int(target)
                    values = np.asarray(rows[name, predictor, method, int(target)])
                    np.testing.assert_allclose(curves, values[:, :2].transpose(1, 0, 2))
                    q = quantile(calibration.T, risk/100)
                    for i in range(h):
                        m = (z > q[i]).sum(1)
                        test = ordered[:, i]
                        tail = n - np.searchsorted(calibration[i], test, side="left")
                        np.testing.assert_array_equal(m <= i, test <= q[i])
                        np.testing.assert_array_equal(m <= i, (1+tail)*100 > risk*(1+n))
                        width = np.exp(np.log(2 * q[i] * s).mean(1)).mean()
                        metrics = [(m <= i).mean(), (m == 0).mean(), 1-m.mean()/h, width]
                        np.testing.assert_allclose(metrics, values[i, 0, :4], atol=1e-10)
                        count += len(y)
        print(name, "OK")
    print("Trajectory / configuration pairs checked:", count)


if __name__ == "__main__":
    check()
