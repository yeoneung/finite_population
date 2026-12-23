"""Reproduce the paired Euler statistics in Tables 4 and 5 and Fig. 1.

Run with Python 3 and NumPy 2.5.2. The optional first argument is the number
of worker processes. Only local files are used. All inputs are synthetic.
"""

import csv
import hashlib
import json
import sys
import statistics
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
N, STEPS, HOLDS = 8192, 1024, 8
U, RHO = 1.5, 0.79
NAMES = ("alternating", "delayed", "switching", "persistent")
RULES = ("pointwise", "one_step", "recursive", "scheduled")
TRIALS = [
    (demand, rule)
    for demand in NAMES
    for rule in RULES
    if demand == "persistent" or rule != "scheduled"
]


def schedule(v):
    weights = RHO ** np.arange(7, -1, -1)
    left, right = 0.0, 20.0
    for _ in range(56):
        mid = (left + right) / 2
        if weights @ np.minimum(U, mid * weights) < v * weights.sum():
            left = mid
        else:
            right = mid
    p = np.minimum(U, left * weights)
    assert abs((p - v) @ weights) < 1e-13
    assert (np.cumsum(weights * (p - v)) < 1e-13).all()
    return p


def simulate(g, dw, db):
    v, sigma, sigma0 = [(1.21, 0.511436, 0.024768), (0.81, 0.513189, 0.209030)][g]
    p = schedule(v)
    h = 1 / len(db)
    x = np.zeros((len(TRIALS), N))
    mean, q, record, energy, running = np.zeros((5, len(TRIALS)))
    commands = []
    point = np.array([rule == "pointwise" for _, rule in TRIALS])
    short = np.array([rule == "one_step" for _, rule in TRIALS])
    for step, common in enumerate(db):
        if step % (len(db) // HOLDS) == 0:
            j = len(commands)
            request = np.array(
                [U * (j % 2)] * 3
                + [U * (j >= 4)] * 3
                + [0.18 if j == 0 or mean[i] > 0.21 else 1.4 for i in (6, 7, 8)]
                + [U] * 4
            )
            measured = mean - 0.002
            limit = v - 0.4 * measured
            issued = np.minimum(request, np.clip(limit + record, 0, U))
            issued[-1] = min(issued[-1], max(0.0, p[j] - 0.4 * measured[-1]))
            commands.append(issued)
            record[short] = 0.0
            record = RHO * np.maximum(0.0, record + limit - issued)
            record[point] = 0.0
            applied = issued + 0.01
        z = x - mean[:, None]
        t = np.tanh(x)
        drift = (
            (applied + 0.05 + 0.15 * q)[:, None] - 0.8 * x - 0.4 * z - t * (0.5 + 0.2 * t * t)
        )
        x += h * drift + (sigma * dw[step] + sigma0 * common)
        mean = x.mean(axis=1)
        q = (np.tanh(x - mean[:, None]) ** 2).mean(axis=1)
        running += h * q
        energy += h * applied**2
    terminal = (mean - 0.75) ** 2
    loss = terminal + 0.08 * energy + 0.05 * running
    commands = np.stack(commands)
    assert np.max(np.abs(commands[:, 9:11] - commands[:, 11:12])) < 1e-12
    return np.vstack((commands.mean(axis=0), terminal, energy, loss, mean, commands))


def one_path(key):
    g, i = key
    rng = np.random.Generator(np.random.PCG64([15122026, g, i]))
    dw = rng.standard_normal((STEPS, N)) / 32.0
    db = rng.standard_normal(STEPS) / 32.0
    digest = hashlib.sha256(dw.tobytes())
    digest.update(db.tobytes())
    return (
        digest.hexdigest(),
        simulate(g, dw, db),
        simulate(g, dw[::2] + dw[1::2], db[::2] + db[1::2]),
    )


def report(paths):
    labels = [
        "group",
        "steps",
        "demand",
        "rule",
        "delivery",
        "terminal_squared_error",
        "energy",
        "loss",
        "terminal_mean",
    ] + ["command_" + str(j) for j in range(8)]
    rows = []
    results = {}
    for g, group in enumerate("AB"):
        group_paths = paths[g * 64 : (g + 1) * 64]
        for index, n in enumerate((1024, 512), 1):
            data = np.stack([row[index] for row in group_paths])
            means = data.mean(axis=0)
            for col, (demand, rule) in enumerate(TRIALS):
                rows.append([group, n, demand, rule, *means[:, col].tolist()])
            for j, demand in enumerate(NAMES):
                other = 3 * j + (1 if j < 3 else 0)
                full = 3 * j + (2 if j < 3 else 3)
                loss_delta = data[:, 3, full] - data[:, 3, other]
                key = f"{group}_{n}_{demand}"
                results[key] = {
                    "comparison": RULES[full % 3] + " vs one step"
                    if j < 3
                    else "scheduled vs greedy",
                    "delta_delivery_sd": statistics.stdev(data[:, 0, full] - data[:, 0, other]),
                    "delta_loss_sd": statistics.stdev(loss_delta),
                    "lower_loss": int((loss_delta < -1e-12).sum()),
                    "higher_loss": int((loss_delta > 1e-12).sum()),
                    "identical_commands": int(
                        (
                            np.max(abs(data[:, 5:, full] - data[:, 5:, other]), axis=1) < 1e-12
                        ).sum()
                    ),
                    "percent_change": {
                        labels[4 + k]: 100 * (means[k, full] / means[k, other] - 1)
                        for k in (0, 2, 3)
                    },
                }
    with (HERE / "simulation.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerows([labels] + rows)
    metadata = dict(
        numpy=np.__version__, noise_sha256=[row[0] for row in paths], comparisons=results
    )
    (HERE / "simulation.json").write_bytes((json.dumps(metadata, indent=2) + "\n").encode())
    print("128 independent input labels, 13 policies and demand combinations, two meshes.")
    print(json.dumps(results["B_1024_delayed"], indent=2))


if __name__ == "__main__":
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with ProcessPoolExecutor(max_workers=workers) as pool:
        report(list(pool.map(one_path, [(g, i) for g in (0, 1) for i in range(64)])))
