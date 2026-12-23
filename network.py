"""A small neural network written only with NumPy: 120 inputs, 32 neurons and one output per letter.

Usage: python network.py      (trains with the three sessions and writes firmware/letters/model.h)
"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
LETTERS = "OLVZ"
STEPS, SIGNALS = 20, 6  # 20 steps of 0.1 s; 3 accelerations and 3 rotations in each step
NEURONS, SEED = 32, 7


def read(path=ROOT / "data" / "recordings.csv"):
    with open(path, encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))[1:]
    return np.array([row[1:] for row in rows], dtype=np.float32), np.array([LETTERS.index(row[0]) for row in rows])


def read_all():
    """The 200 letters of the three sessions."""
    X, y = [], []
    for name in ("recordings", "live_test", "second_recordings"):
        with open(ROOT / "data" / f"{name}.csv", encoding="utf-8", newline="") as file:
            for row in list(csv.reader(file))[1:]:
                X.append(row[-STEPS * SIGNALS:])  # the live test also has the answer of the board
                y.append(LETTERS.index(row[0]))
    return np.array(X, dtype=np.float32), np.array(y)


def final_model():
    """The network of the board. One scale for all the numbers was better between sessions."""
    X, y = read_all()
    return train(X, y, np.random.default_rng(SEED), one_scale=True)


def split(X, y, rng):
    """Keep one of every four examples of each letter for the test. The network never trains with them."""
    test = np.zeros(len(y), bool)
    for k in range(len(LETTERS)):
        places = np.flatnonzero(y == k)
        rng.shuffle(places)
        test[places[:max(1, len(places) // 4)]] = True
    return ~test, test


def augment(X, y, rng, copies=5):
    """Add copies that are displaced up to 0.2 s and have between 80 and 120 % of the size."""
    all_X, all_y = [X], [y]
    for _ in range(copies):
        movement = X.reshape(-1, STEPS, SIGNALS).copy()
        for i in range(len(movement)):
            movement[i] = np.roll(movement[i], rng.integers(-2, 3), axis=0) * rng.uniform(0.8, 1.2)
        all_X.append(movement.reshape(len(movement), -1))
        all_y.append(y)
    return np.concatenate(all_X), np.concatenate(all_y)


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def forward(p, X):
    hidden = np.maximum(0, X @ p["W1"].T + p["B1"])
    return hidden, softmax(hidden @ p["W2"].T + p["B2"])


def gradients(p, X, target, decay):
    """Backpropagation: the error of each output is distributed among the weights that produced it."""
    hidden, probability = forward(p, X)
    d2 = (probability - target) / len(X)
    d1 = (d2 @ p["W2"]) * (hidden > 0)
    return {"W1": d1.T @ X + decay * p["W1"], "B1": d1.sum(0), "W2": d2.T @ hidden + decay * p["W2"], "B2": d2.sum(0)}


def train(X, y, rng, copies=5, one_scale=False, rounds=400, rate=0.5, decay=1e-3, watch=None):
    X, y = augment(X, y, rng, copies)
    mean, spread = X.mean(0), X.std(0) + 1e-3
    if one_scale:
        mean, spread = np.zeros(X.shape[1]), np.full(X.shape[1], max(X.std(), 1e-3))
    X = (X - mean) / spread
    p = {"W1": rng.normal(0, np.sqrt(2 / X.shape[1]), (NEURONS, X.shape[1])), "B1": np.zeros(NEURONS),
         "W2": rng.normal(0, np.sqrt(2 / NEURONS), (len(LETTERS), NEURONS)), "B2": np.zeros(len(LETTERS))}
    target = np.eye(len(LETTERS))[y]
    for n in range(rounds):
        if watch:
            watch(n, {**p, "mean": mean, "spread": spread})
        change = gradients(p, X, target, decay)
        for name in p:
            p[name] -= rate * change[name]
    return {**p, "mean": mean, "spread": spread}


def predict(model, X):
    return forward(model, (X - model["mean"]) / model["spread"])[1]


def write_header(model, path, note):
    # float() keeps the decimal point: C++ accepts 0.0f but not 0f
    row = lambda v: ", ".join(f"{float(f'{x:.6g}')}f" for x in np.ravel(v))
    table = lambda m: "{\n" + ",\n".join("  {" + row(r) + "}" for r in m) + "\n}"
    inputs = STEPS * SIGNALS
    Path(path).write_text(
        f"// Written by network.py. Do not edit.\n// {note}\n#pragma once\n#define MODEL_READY 1\n"
        f'static const char LETTERS[] = "{LETTERS}";\n'
        f"static const int INPUTS = {inputs}, NEURONS = {NEURONS}, OUTPUTS = {len(LETTERS)};\n"
        f"static const float MEAN[{inputs}] = {{{row(model['mean'])}}};\n"
        f"static const float SPREAD[{inputs}] = {{{row(model['spread'])}}};\n"
        f"static const float W_HIDDEN[{NEURONS}][{inputs}] = {table(model['W1'])};\n"
        f"static const float B_HIDDEN[{NEURONS}] = {{{row(model['B1'])}}};\n"
        f"static const float W_OUTPUT[{len(LETTERS)}][{NEURONS}] = {table(model['W2'])};\n"
        f"static const float B_OUTPUT[{len(LETTERS)}] = {{{row(model['B2'])}}};\n", encoding="utf-8", newline="\n")


def main():
    rng = np.random.default_rng(SEED)
    X, y = read()
    learn, test = split(X, y, rng)
    model = train(X[learn], y[learn], rng)
    right = int((predict(model, X[test]).argmax(1) == y[test]).sum())
    print(f"First day: {learn.sum()} recordings to learn, {right} of {test.sum()} correct in the test")
    write_header(final_model(), ROOT / "firmware" / "letters" / "model.h", "Trained with the 200 recordings of three sessions.")
    print("model.h: network trained with the 200 recordings of three sessions")


if __name__ == "__main__":
    main()
