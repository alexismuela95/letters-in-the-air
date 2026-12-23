"""Measure the network with recordings that it did not see. Each recording is tested once in every repetition.

Usage: python experiments/evaluate.py      (about 30 seconds; writes experiments/results.json)
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from network import LETTERS, predict, read, train

FOLDS, REPEATS = 5, 20


def folds(y, rng):
    """Five groups with the same number of examples of each letter."""
    group = np.empty(len(y), int)
    for k in range(len(LETTERS)):
        places = rng.permutation(np.flatnonzero(y == k))
        group[places] = np.arange(len(places)) % FOLDS
    return group


def nearest(X, y, new):
    """Without a network: the letter of the most similar recording."""
    return y[((new[:, None] - X[None]) ** 2).sum(2).argmin(1)]


def by_blocks(seed):
    """A harder test: each group contains four consecutive recordings of each letter."""
    X, y = read()
    rng, group = np.random.default_rng(2000 + seed), np.arange(len(y)) % 20 // 4
    right = {"copies": 0, "one_scale": 0, "nearest": 0}
    for fold in range(FOLDS):
        learn, test = group != fold, group == fold
        right["copies"] += int((predict(train(X[learn], y[learn], rng), X[test]).argmax(1) == y[test]).sum())
        right["one_scale"] += int((predict(train(X[learn], y[learn], rng, one_scale=True), X[test]).argmax(1) == y[test]).sum())
        right["nearest"] += int((nearest(X[learn], y[learn], X[test]) == y[test]).sum())
    return right


def repetition(seed):
    X, y = read()
    rng = np.random.default_rng(1000 + seed)
    group = folds(y, rng)
    answers = {name: np.empty(len(y), int) for name in ("copies", "plain", "one_scale", "nearest", "4", "8", "12")}
    sure = np.empty(len(y))
    for fold in range(FOLDS):
        learn, test = np.flatnonzero(group != fold), np.flatnonzero(group == fold)
        probability = predict(train(X[learn], y[learn], rng), X[test])
        answers["copies"][test], sure[test] = probability.argmax(1), probability.max(1)
        answers["plain"][test] = predict(train(X[learn], y[learn], rng, copies=0), X[test]).argmax(1)
        answers["one_scale"][test] = predict(train(X[learn], y[learn], rng, one_scale=True), X[test]).argmax(1)
        answers["nearest"][test] = nearest(X[learn], y[learn], X[test])
        for size in (4, 8, 12):
            some = np.concatenate([rng.permutation(learn[y[learn] == k])[:size] for k in range(len(LETTERS))])
            answers[str(size)][test] = predict(train(X[some], y[some], rng), X[test]).argmax(1)
    confusion = [[int(((y == a) & (answers["copies"] == b)).sum()) for b in range(len(LETTERS))] for a in range(len(LETTERS))]
    return {"right": {name: int((found == y).sum()) for name, found in answers.items()}, "confusion": confusion,
            "wrong_per_recording": (answers["copies"] != y).astype(int).tolist(),
            "sure": [[float(s), bool(a == b)] for s, a, b in zip(sure, answers["copies"], y)]}


def main():
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 2))) as pool:
        runs = list(pool.map(repetition, range(REPEATS)))
        blocks = list(pool.map(by_blocks, range(REPEATS)))
    percent = {name: [100 * run["right"][name] / 80 for run in runs] for name in runs[0]["right"]}
    sure = [item for run in runs for item in run["sure"]]
    high = [ok for s, ok in sure if s >= 0.9]
    result = {"recordings": 80, "folds": FOLDS, "repeats": REPEATS,
              "percent": {name: {"mean": round(float(np.mean(v)), 1), "low": round(min(v), 1), "high": round(max(v), 1)} for name, v in percent.items()},
              "better_with_copies": sum(a > b for a, b in zip(percent["copies"], percent["plain"])),
              "better_with_one_scale": sum(a > b for a, b in zip(percent["one_scale"], percent["copies"])),
              "better_than_nearest": sum(a > b for a, b in zip(percent["one_scale"], percent["nearest"])),
              "blocks": {name: round(float(np.mean([100 * b[name] / 80 for b in blocks])), 1) for name in blocks[0]},
              "confusion": np.sum([run["confusion"] for run in runs], axis=0).tolist(),
              "wrong_per_recording": np.sum([run["wrong_per_recording"] for run in runs], axis=0).tolist(),
              "answers_with_90_percent": len(high), "right_with_90_percent": sum(high), "answers": len(sure)}
    (ROOT / "experiments" / "results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k != "wrong_per_recording"}))


if __name__ == "__main__":
    main()
