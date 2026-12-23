"""Compare the methods with the live test: 40 letters written three days after the recordings used to learn.

Usage: python experiments/live.py      (a few seconds; writes experiments/live.json)
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np

from evaluate import nearest
from network import LETTERS, SEED, predict, read, split, train

REPEATS = 10


def read_live(path=ROOT / "data" / "live_test.csv"):
    """Movements, requested letters and answers of the board."""
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))[1:]
    code = lambda column: np.array([LETTERS.index(row[column]) for row in rows])
    return np.array([row[2:] for row in rows], dtype=np.float32), code(0), code(1)


def board_model():
    """The network that the board had in the live test. It learned with 60 letters of the first day."""
    rng = np.random.default_rng(SEED)
    X, y = read()
    learn, _ = split(X, y, rng)
    return train(X[learn], y[learn], rng)


def main():
    X, y = read()
    new, asked, answered = read_live()
    average = lambda **options: float(np.mean([(predict(train(X, y, np.random.default_rng(seed), **options), new).argmax(1) == asked).sum()
                                               for seed in range(REPEATS)]))
    result = {"letters": len(asked), "board": int((answered == asked).sum()),
              "same_answer_in_python": int((predict(board_model(), new).argmax(1) == answered).sum()),
              "nearest": int((nearest(X, y, new) == asked).sum()), "one_scale": round(average(one_scale=True), 1), "copies": round(average(), 1),
              "confusion": [[int(((asked == a) & (answered == b)).sum()) for b in range(len(LETTERS))] for a in range(len(LETTERS))]}
    (ROOT / "experiments" / "live.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
