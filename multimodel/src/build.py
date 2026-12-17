"""Build the offline JANET dashboard and numerical results from UCR files."""
import time
import base64
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key] = "1"
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from forecasters import NAMES, forecast
from janet import fit_scales, rank, standardize

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATASETS = ("Chinatown", "ItalyPowerDemand", "TwoLeadECG", "FreezerSmallTrain")
TARGETS = (70, 80, 90, 95)
REPEATS = 10


def load_data(name):
    rows = []
    for part in ("TRAIN", "TEST"):
        path = ROOT / "data" / f"{name}_{part}.ts"
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        for row in lines[lines.index("@data") + 1:]:
            if row.strip():
                rows.append([float(v) for v in row.split(":")[0].split(",")])
    data = np.asarray(rows)
    assert np.isfinite(data).all()
    return data


def fit(data, name, repeat, predictor):
    # Reuse the original Chinatown split. The other sets use approximate thirds.
    if name == "Chinatown":
        seed, train, n = [20250623, 2, repeat], 120, 119
    else:
        seed, train, n = repeat, len(data) // 3, len(data) // 3
    ids = np.random.default_rng(seed).permutation(len(data))
    h = data.shape[1] // 2
    x, y = data[ids, :-h], data[ids, -h:]
    pred = forecast(predictor, x, y[:train], repeat)
    scales = fit_scales(x[:train], y[:train] - pred[:train], x[train:])
    return train, n, ids[train + n:], y[train:], pred[train:], scales


def encode(a):
    """Preserve float64 precision, including values at interval boundaries."""
    assert np.isfinite(a).all()
    return base64.b64encode(np.asarray(a, dtype="<f8").tobytes()).decode("ascii")


def evaluate(y, pred, scale, n):
    z = standardize(y, pred, scale)
    # Column k-1 contains the k-th largest error of each calibration trajectory.
    cal = np.sort(np.sort(z[:n], axis=1)[:, ::-1], axis=0)
    test = z[n:]
    ordered = np.sort(test, axis=1)[:, ::-1]
    pool = np.sort(test.ravel())
    width_unit = 2 * np.exp(np.log(scale[n:]).mean(axis=1)).mean()
    results = {}
    for target in TARGETS:
        j = rank(n, (100 - target) / 100)
        q = cal[j - 1]
        assert (np.diff(q) <= 0).all() and (q > 0).all()
        success = (ordered <= q).mean(0)
        joint = (ordered[:, :1] <= q).mean(0)
        point = np.searchsorted(pool, q, side="right") / pool.size
        assert np.all(joint <= success) and np.all(joint <= point)
        results[target] = np.column_stack((success, joint, point, q * width_unit))
    return cal, results


def pointwise(y, pred, n):
    """Baseline with a separate calibration quantile for each step."""
    errors = abs(y - pred)
    q = np.sort(errors[:n], axis=0)
    grid = np.arange(1, y.shape[1]+1)
    result = {}
    for target in TARGETS:
        threshold = q[rank(n, (100-target)/100)-1]
        misses = (errors[n:] > threshold).sum(1)
        result[target] = (np.searchsorted(np.sort(misses), grid)/len(misses),
                          np.exp(np.mean(np.log(2 * threshold))))
    return result


def experiment(name, writer, details):
    data = load_data(name)
    dataset = None
    for predictor in NAMES:
        start = time.monotonic()
        runs, errors = {}, []
        for repeat in range(REPEATS):
            train, n, ids, y, pred, scales = fit(data, name, repeat, predictor)
            h = y.shape[1]
            mae = float(np.mean(abs(y[n:]-pred[n:])))
            errors.append(mae)
            baseline = pointwise(y, pred, n)
            if dataset is None:
                dataset = dict(h=h, t=data.shape[1]-h, train=train, n=n,
                               ids=ids.tolist(), series=encode(data[ids]), predictors={})
            if repeat == 0:
                assert ids.tolist() == dataset["ids"]
                entry = dict(forecast=encode(pred[n:]), models={})
                dataset["predictors"][predictor] = entry
            for model, scale in scales.items():
                cal, metrics = evaluate(y, pred, scale, n)
                if repeat == 0:
                    entry["models"][model] = dict(
                        cal=encode(cal.T), scale=encode(scale[n:] if model == "JANET" else scale[0]),
                        curves={})
                for target, values in metrics.items():
                    base, width = baseline[target]
                    result = np.column_stack((values, base, np.full(h, width)))
                    runs.setdefault((model, target), []).append(result)
                    for k in (1, 3):
                        details.writerow([name, predictor, model, repeat, target, k, h,
                                          mae, *result[k-1]])
        entry["mae"] = [errors[0], float(np.mean(errors))]
        for (model, target), samples in runs.items():
            first, avg = samples[0], np.mean(samples, axis=0)
            std = np.std(samples, axis=0, ddof=1)
            entry["models"][model]["curves"][target] = [first.tolist(), avg.tolist()]
            for i in range(h):
                writer.writerow([name, predictor, model, target, i + 1, h, *entry["mae"],
                                 *first[i], *avg[i], *std[i]])
        print(f"{name:20} {predictor:12} {time.monotonic()-start:6.2f}s", flush=True)
    return dataset


def build():
    start = time.monotonic()
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, file = line.split()
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Data checksum mismatch: {file}")
    with (ROOT / "metrics.csv").open("w", newline="") as output, \
         (ROOT / "splits.csv").open("w", newline="") as splits:
        writer, details = csv.writer(output), csv.writer(splits)
        fields = ["coverage", "joint", "point", "width", "baseline_coverage", "baseline_width"]
        writer.writerow(["dataset", "predictor", "model", "target_pct", "K", "H",
                         "mae", "mae_mean10", *fields, *[key + "_mean10" for key in fields],
                         *[key + "_sd10" for key in fields]])
        details.writerow(["dataset", "predictor", "model", "split", "target_pct",
                          "K", "H", "mae", *fields])
        datasets = {name: experiment(name, writer, details) for name in DATASETS}
    page = (SRC / "index.html").read_text(encoding="utf-8")
    page = page.replace("/*STYLE*/", (SRC / "style.css").read_text(encoding="utf-8"))
    page = page.replace("/*APP*/", (SRC / "app.js").read_text(encoding="utf-8"))
    payload = json.dumps(datasets, separators=(",", ":"), allow_nan=False)
    (ROOT / "demo.html").write_text(page.replace("/*DATA*/", payload), encoding="utf-8")
    print(f"Completed in {time.monotonic()-start:.2f}s")


if __name__ == "__main__":
    build()
