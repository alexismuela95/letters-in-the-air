"""Prepare the browser demo: the network of the board, the 40 letters of the live test and a network for drawn letters.

A drawing does not have acceleration or rotation, so the board network cannot read it. The second network uses only
the shape: 20 points. It learns with the shapes of the recordings and with letters made by the computer.

Usage: python experiments/export_demo.py      (writes demo/data.js)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np

from live import board_model, read_live
from network import LETTERS, predict, read, train

CORNERS = {"L": [(0, 1), (0, 0), (0.7, 0)], "V": [(0, 1), (0.45, 0), (0.9, 1)], "Z": [(0, 1), (0.9, 1), (0, 0), (0.9, 0)]}


def along(path, points):
    """Points at equal distances along the path."""
    distance = np.r_[0, np.cumsum(np.hypot(*np.diff(path, axis=0).T))]
    places = np.linspace(0, distance[-1], points)
    return np.stack([np.interp(places, distance, path[:, k]) for k in (0, 1)], axis=1)


def shape(path):
    """20 points, centered, with the largest side equal to 2."""
    points = along(np.asarray(path, float), 20)
    points -= (points.max(0) + points.min(0)) / 2
    return (points / max(np.ptp(points, axis=0).max(), 1e-9) * 2).ravel()


def trace(movement):
    """The path that the rotation of the sensor draws."""
    return np.cumsum(np.vstack([np.zeros(6), movement.reshape(20, 6)])[:, [5, 4]], axis=0)


def computer_letter(k, rng):
    if LETTERS[k] == "O":
        angle = rng.uniform(0, 2) * np.pi + np.linspace(0, 2 * np.pi * rng.uniform(0.85, 1.1), 40) * rng.choice([1, -1])
        path = np.stack([0.4 * np.cos(angle) * rng.uniform(0.7, 1.2), 0.5 * np.sin(angle)], axis=1)
    else:
        path = np.array(CORNERS[LETTERS[k]], float) + rng.normal(size=(len(CORNERS[LETTERS[k]]), 2)) * 0.08
    if rng.random() < 0.25:
        path = path[::-1]  # some people write the letter from the end to the start
    path = along(path * rng.uniform(0.7, 1.3, 2), 40)
    a = rng.normal() * 0.2
    return path @ np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) + np.cumsum(rng.normal(size=path.shape) * 0.008, axis=0)


def drawing_model():
    rng = np.random.default_rng(0)
    live, asked, _ = read_live()
    sessions = (read(), (live, asked), read(ROOT / "data" / "second_recordings.csv"))
    names = np.tile(np.arange(len(LETTERS)), 100)
    X = [shape(trace(m)) for movements, _ in sessions for m in movements] + [shape(computer_letter(k, rng)) for k in names]
    model = train(np.array(X), np.concatenate([y for _, y in sessions] + [names]), rng, copies=0, one_scale=True)
    test = np.array([shape(computer_letter(k, rng)) for k in names])
    return model, int((predict(model, test).argmax(1) == names).sum()), len(names)


def numbers(model):
    return {name: np.round(np.asarray(value, float), 5).tolist() for name, value in model.items()}


def main():
    live, asked, answered = read_live()
    model, right, total = drawing_model()
    data = {"letters": LETTERS, "board": numbers(board_model()), "drawing": numbers(model),
            "live": [{"asked": LETTERS[a], "answer": LETTERS[b], "movement": np.round(m, 3).astype(float).tolist()} for m, a, b in zip(live, asked, answered)]}
    (ROOT / "demo" / "data.js").write_text("const DATA = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
    print(f"Drawn letters: {right} of {total} new letters made by the computer")


if __name__ == "__main__":
    main()
