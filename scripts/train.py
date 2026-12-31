"""Fit the model. Run scripts/get_data.sh first. About six minutes for both fits on two cores, no GPU.

1. Fit on the train part, then set the heat and the two limits on the tune part.
2. Fit again on both, and save. The test part is never read here.
"""
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from data import jobs, part, rows, titles

from jobcode.model import Model
from jobcode.words import BITS, SEEN, numbers, seen_number, words

SIZE, ROUNDS, RATE, EXTRA, DROP, BATCH = 96, 6, 0.1, 0.3, 0.2, 256
HERE = Path(__file__).resolve().parents[1] / "src/jobcode"
JOBS = jobs()
INDEX = {code: i for i, (code, _, _) in enumerate(JOBS)}


def fit(known: dict[str, set[str]], seed: int = 0) -> dict:
    """A small two-layer softmax model with Adagrad. Occupation names, descriptions and tasks count for less than titles."""
    rng = np.random.default_rng(seed)
    x = [np.array(numbers(t)) for t in known]
    y = [[INDEX[c] for c in sorted(cs)] for cs in known.values()]
    weight = [1.0] * len(x)
    for text, i in [(n, i) for i, (_, n, _) in enumerate(JOBS)] + [(r["Task"], INDEX[r["O*NET-SOC Code"]]) for r in rows("task_statements")] + [(d, i) for i, (_, _, d) in enumerate(JOBS)]:
        x.append(np.array(numbers(text)))
        y.append([i])
        weight.append(EXTRA)
    weight = np.array(weight, "f4")
    pieces = rng.normal(size=(1 << BITS, SIZE)).astype("f4") * 0.1
    job, bias = np.zeros((len(JOBS), SIZE), "f4"), np.zeros(len(JOBS), "f4")
    sums = [np.full_like(a, 1e-6) for a in (pieces, job, bias)]
    steps, k, used = ROUNDS * (len(x) // BATCH + 1), 0, np.zeros(1 << BITS, bool)
    for turn in range(ROUNDS):
        start, order = time.time(), rng.permutation(len(x))
        for i in range(0, len(x), BATCH):
            rows_ = order[i:i + BATCH]
            batch = [x[q][m] if (m := rng.random(len(x[q])) > DROP).any() else x[q] for q in rows_]
            index, n = np.concatenate(batch), np.array([len(b) for b in batch], "f4")
            row = np.repeat(np.arange(len(batch)), n.astype(int))
            v = np.add.reduceat(pieces[index], np.r_[0, np.cumsum(n[:-1])].astype(int), 0) / np.sqrt(n)[:, None]
            s = v @ job.T + bias
            p = np.exp(s - s.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            for a, q in enumerate(rows_):
                p[a, y[q]] -= 1 / len(y[q])
            p = (p * weight[rows_][:, None]).astype("f4")
            rate, k = RATE * (1 - k / steps), k + 1
            back, gj, gb = p @ job, p.T @ v, p.sum(0)
            sums[1] += gj * gj
            job -= rate * gj / np.sqrt(sums[1])
            sums[2] += gb * gb
            bias -= rate * gb / np.sqrt(sums[2])
            u, inv = np.unique(index, return_inverse=True)
            o = np.argsort(inv, kind="stable")
            gp = np.add.reduceat((back / np.sqrt(n)[:, None])[row[o]], np.r_[0, np.flatnonzero(np.diff(inv[o])) + 1], 0)
            sums[0][u] += gp * gp
            pieces[u] -= rate * gp / np.sqrt(sums[0][u])
            used[u] = True
        print(f"  round {turn + 1} of {ROUNDS}, {time.time() - start:.0f} s", flush=True)
    pieces[~used] = 0
    scale = np.abs(pieces).max(1) / 7
    four = (np.clip(np.round(pieces / np.maximum(scale, 1e-9)[:, None]), -7, 7) + 8).astype(np.uint8)
    seen = np.zeros(SEEN, bool)
    seen[[seen_number(w) for t in known for w in words(t)]] = True
    job_scale = np.abs(job).max() / 127
    return {"pieces": four[:, ::2] | four[:, 1::2] << 4, "piece_scale": scale.astype("f2"), "jobs": np.round(job / job_scale).astype("i1"), "job_scale": np.float32(job_scale), "bias": bias.astype("f2"),
            "seen": np.packbits(seen), "heat": np.float32(1), "sure": np.float32(1), "look": np.float32(0)}


def right(scores, answers):
    order = np.argsort(-scores, 1, kind="stable")[:, :5]
    return np.array([[JOBS[i][0] in a for i in o] for o, a in zip(order, answers)]), order


known = titles()
train, tune = ({t: c for t, c in known.items() if part(t) == p} for p in ("train", "tune"))
print(len(train), "titles to train,", len(tune), "to tune")
raw = fit(train)
model = Model(raw)
s = model.scores(list(tune))
hit, order = right(s, tune.values())
print(f"tune part: first {hit[:, 0].mean():.3f}, top five {hit.any(1).mean():.3f}")


def chances(heat):
    p = np.exp(heat * (s - s.max(1, keepdims=True)))
    return p / p.sum(1, keepdims=True)


def gap(heat):  # how far the chances of the top five are from what happens, in ten equal groups
    q = np.take_along_axis(chances(heat), order, 1).sum(1)
    o = np.argsort(q)
    return sum(abs(q[g].mean() - hit.any(1)[g].mean()) for g in np.array_split(o, 10))


heat = min(np.arange(0.3, 1.51, 0.05), key=gap)
p = np.take_along_axis(chances(heat), order, 1)
by = np.argsort(-p[:, 0])
good = np.cumsum(hit[by, 0]) / np.arange(1, len(by) + 1)
sure = float(p[by[np.flatnonzero(good >= 0.85)[-1]], 0])  # 85% of the "sure" ones are right first
by = np.argsort(p.sum(1))
good = np.cumsum(hit.any(1)[by]) / np.arange(1, len(by) + 1)
look = float(p.sum(1)[by[np.flatnonzero(good <= 0.5)[-1]]])  # in the weakest group the top five holds the job half the time or less
print(f"heat {heat:.2f}, sure from {sure:.3f} ({(p[:, 0] >= sure).mean():.1%}), look below {look:.3f} ({(p.sum(1) < look).mean():.1%})")
if "--tune-only" in sys.argv:
    sys.exit()
raw = fit({**train, **tune})
raw.update(heat=np.float32(heat), sure=np.float32(sure), look=np.float32(look))
np.savez_compressed(HERE / "model.npz", **raw)
with open(HERE / "occupations.csv", "w", newline="", encoding="utf-8") as f:
    csv.writer(f, lineterminator="\n").writerows([("code", "name"), *((c, n) for c, n, _ in JOBS)])
print("saved", (HERE / "model.npz").stat().st_size, "bytes")
