"""Learn with some sessions and recognize another one. Also check the calculated tilt against the measured one.

Sessions: 1, 80 recordings of the first day; 2, the live test (40); 3, 80 recordings of the same evening as 2.
Usage: python experiments/sessions.py      (less than a minute; writes experiments/sessions.json)
"""
import csv
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np

from clean import STEPS, gravity, letter_only, rotations
from evaluate import nearest
from live import read_live
from network import predict, read, train

REPEATS = 20
CASES = {"1 to 2": ((1,), 2), "3 to 2": ((3,), 2), "1 and 3 to 2": ((1, 3), 2), "1 to 3": ((1,), 3), "1 and 2 to 3": ((1, 2), 3),
         "3 to 1": ((3,), 1), "2 and 3 to 1": ((2, 3), 1)}


def answers(job):
    X, y, new, seed = job
    return predict(train(X.astype(np.float32), y, np.random.default_rng(seed), one_scale=True), new).argmax(1)


def tilt_error():
    """Degrees between the calculated gravity, which does not use the measurement, and the measured one."""
    movements, _ = read(ROOT / "data" / "second_recordings.csv")
    with open(ROOT / "data" / "second_start.csv", encoding="utf-8", newline="") as file:
        measured = np.array(list(csv.reader(file))[1:], dtype=float)
    error = []
    for movement, real in zip(movements, measured, strict=True):
        signals = movement.reshape(STEPS, 6).astype(float)
        found, _ = gravity(signals[:, :3], rotations(signals[:, 3:] * 100), trust=0)
        error.append(np.degrees(np.arccos(np.clip(found @ real / np.linalg.norm(real), -1, 1))))
    return {"median": round(float(np.median(error)), 1), "nine_of_ten_below": round(float(np.percentile(error, 90)), 1)}


def main():
    live, asked, _ = read_live()
    sessions = {1: read(), 2: (live, asked), 3: read(ROOT / "data" / "second_recordings.csv")}
    result = {"repeats": REPEATS, "tilt_error_degrees": tilt_error(), "percent": {}}
    with ProcessPoolExecutor(max(1, min(6, (os.cpu_count() or 2) - 2))) as pool:
        for name, (learn, test) in CASES.items():
            result["percent"][name] = {"letters": len(sessions[test][1])}
            for cleaning, step in (("original", lambda X: X), ("letter_only", lambda X: np.array([letter_only(m) for m in X]))):
                X, y = np.concatenate([step(sessions[s][0]) for s in learn]), np.concatenate([sessions[s][1] for s in learn])
                new, real = step(sessions[test][0]), sessions[test][1]
                right = [100 * (found == real).mean() for found in pool.map(answers, [(X, y, new, seed) for seed in range(REPEATS)])]
                result["percent"][name][cleaning] = {"network": round(float(np.mean(right)), 1), "low": round(float(min(right)), 1),
                                                     "high": round(float(max(right)), 1), "nearest": round(float(100 * (nearest(X, y, new) == real).mean()), 1)}
    (ROOT / "experiments" / "sessions.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(result["tilt_error_degrees"])
    for name, row in result["percent"].items():
        print(name, row)


if __name__ == "__main__":
    main()
