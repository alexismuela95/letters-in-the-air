"""Learn with one session and recognize the other one, with and without cleaning the recordings.

Usage: python experiments/cleaning.py      (less than a minute; writes experiments/cleaning.json)
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np

from clean import clean_with_network, damage, letter_only, train_cleaner, upright
from evaluate import nearest
from live import read_live
from network import predict, read, train

REPEATS = 20
each = lambda function, X: np.array([function(movement) for movement in X])
STEPS = {"original": lambda X: X, "letter_only": lambda X: each(letter_only, X), "upright": lambda X: each(upright, X),
         "both": lambda X: each(letter_only, each(upright, X))}


def right_answers(job):
    learn, y, new, asked, seed = job  # learn and new: one table for each kind of cleaning
    result = {}
    for name in STEPS:
        A, B = learn[name], new[name]
        result[name] = int((predict(train(A, y, np.random.default_rng(seed), one_scale=True), B).argmax(1) == asked).sum())
        result[name + "_nearest"] = int((nearest(A, y, B) == asked).sum())
    rng = np.random.default_rng(seed)
    straight, goal = learn["upright"], learn["both"]
    cleaner = train_cleaner(goal, rng)
    copies = np.concatenate([straight] + [np.array([damage(movement, rng) for movement in goal]) for _ in range(5)])
    model = train(clean_with_network(cleaner, copies), np.tile(y, 6), rng, copies=0, one_scale=True)
    cleaned = clean_with_network(cleaner, new["upright"])
    result["network"] = int((predict(model, cleaned).argmax(1) == asked).sum())
    result["network_nearest"] = int((nearest(clean_with_network(cleaner, straight), y, cleaned) == asked).sum())
    return result


def main():
    X, y = read()
    new, asked, _ = read_live()
    result = {"repeats": REPEATS}
    first, second = ({name: step(table) for name, step in STEPS.items()} for table in (X, new))
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 2))) as pool:
        for name, job in (("first_to_second", (first, y, second, asked)), ("second_to_first", (second, asked, first, y))):
            runs = list(pool.map(right_answers, [(*job, seed) for seed in range(REPEATS)]))
            result[name] = {"letters": len(job[3]), "right": {k: {"mean": round(float(np.mean([r[k] for r in runs])), 1),
                            "low": min(r[k] for r in runs), "high": max(r[k] for r in runs)} for k in runs[0]}}
    (ROOT / "experiments" / "cleaning.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name in ("first_to_second", "second_to_first"):
        n = result[name]["letters"]
        for k, v in result[name]["right"].items():
            print(f"{name} {k:20s} {100 * v['mean'] / n:5.1f}%  ({v['low']}-{v['high']} of {n})")


if __name__ == "__main__":
    main()
