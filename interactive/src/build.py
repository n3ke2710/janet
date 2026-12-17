"""Build the offline JANET dashboard and numerical results from UCR files."""
import base64
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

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


def fit(data, name, repeat):
    # Reuse the original Chinatown split. The other sets use approximate thirds.
    if name == "Chinatown":
        seed, train, n = [20250623, 2, repeat], 120, 119
    else:
        seed, train, n = repeat, len(data) // 3, len(data) // 3
    ids = np.random.default_rng(seed).permutation(len(data))
    h = data.shape[1] // 2
    x, y = data[ids, :-h], data[ids, -h:]
    xs = (x - x[:train].mean(0)) / np.maximum(x[:train].std(0), 1e-8)
    center = y[:train].mean(0)
    design = xs[:train]
    weights = np.linalg.solve(design.T @ design + 10 * np.eye(x.shape[1]),
                              design.T @ (y[:train] - center))
    pred = center + xs @ weights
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


def experiment(name, writer):
    data = load_data(name)
    runs = {}
    for repeat in range(REPEATS):
        train, n, ids, y, pred, scales = fit(data, name, repeat)
        h = y.shape[1]
        if repeat == 0:
            dataset = dict(h=h, t=data.shape[1] - h, train=train, n=n,
                           ids=ids.tolist(), series=encode(data[ids]),
                           forecast=encode(pred[n:]), models={})
        for model, scale in scales.items():
            cal, metrics = evaluate(y, pred, scale, n)
            if repeat == 0:
                dataset["models"][model] = dict(
                    cal=encode(cal.T), scale=encode(scale[n:] if model == "JANET" else scale[0]),
                    curves={})
            for target, values in metrics.items():
                runs.setdefault((model, target), []).append(values)
    for (model, target), samples in runs.items():
        first, avg = samples[0], np.mean(samples, axis=0)
        dataset["models"][model]["curves"][target] = [first.tolist(), avg.tolist()]
        for i in range(h):
            writer.writerow([name, model, target, i + 1, h, *first[i], *avg[i]])
    print(name, "train", train, "calibration", n, "test", len(ids), "horizon", h)
    return dataset


def build():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        expected, file = line.split()
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Data checksum mismatch: {file}")
    with (ROOT / "metrics.csv").open("w", newline="") as output:
        writer = csv.writer(output)
        fields = ["coverage", "joint", "point", "width"]
        writer.writerow(["dataset", "model", "target_pct", "K", "H", *fields,
                         *[key + "_mean10" for key in fields]])
        datasets = {name: experiment(name, writer) for name in DATASETS}
    page = (SRC / "index.html").read_text(encoding="utf-8")
    page = page.replace("/*STYLE*/", (SRC / "style.css").read_text(encoding="utf-8"))
    page = page.replace("/*APP*/", (SRC / "app.js").read_text(encoding="utf-8"))
    payload = json.dumps(datasets, separators=(",", ":"), allow_nan=False)
    (ROOT / "demo.html").write_text(page.replace("/*DATA*/", payload), encoding="utf-8")


if __name__ == "__main__":
    build()
