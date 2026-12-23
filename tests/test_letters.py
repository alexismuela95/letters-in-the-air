import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from clean import MOUNT, STEPS, gravity, letter_only, rotations, turn, upright
from evaluate import folds, nearest
from export_demo import shape
from export_cascabel import calculate, program, to_inputs, whole_numbers
from sessions import tilt_error
from live import board_model, read_live
from network import LETTERS, SEED, augment, forward, gradients, predict, final_model, read, read_all, split, train, write_header
from record import HEADER, convert


def every_letter():
    return np.concatenate([read_all()[0], read_live(ROOT / "data" / "short_test.csv")[0]])


def test_recordings_are_complete():
    X, y = read()
    assert X.shape == (80, 120) and np.isfinite(X).all()
    assert np.bincount(y).tolist() == [20, 20, 20, 20]
    assert len(np.unique(X, axis=0)) == 80


def test_backpropagation_matches_the_numerical_derivative():
    rng = np.random.default_rng(0)
    X, target = rng.normal(size=(7, 5)), np.eye(4)[rng.integers(0, 4, 7)]
    p = {"W1": rng.normal(size=(6, 5)), "B1": rng.normal(size=6), "W2": rng.normal(size=(4, 6)), "B2": rng.normal(size=4)}
    decay = 0.01
    loss = lambda: -np.log((forward(p, X)[1] * target).sum(1)).mean() + decay / 2 * ((p["W1"] ** 2).sum() + (p["W2"] ** 2).sum())
    found, step = gradients(p, X, target, decay), 1e-6
    for name in p:
        for place in np.ndindex(p[name].shape):
            old = p[name][place]
            p[name][place] = old + step
            up = loss()
            p[name][place] = old - step
            down = loss()
            p[name][place] = old
            assert abs((up - down) / (2 * step) - found[name][place]) < 1e-6


def test_the_published_model_can_be_trained_again(tmp_path):
    rng = np.random.default_rng(SEED)
    X, y = read()
    learn, test = split(X, y, rng)
    assert not (learn & test).any() and (learn | test).all() and test.sum() == 20
    model = train(X[learn], y[learn], rng)
    write_header(final_model(), tmp_path / "model.h", "test")
    numbers = lambda path: np.array([float(n) for n in re.findall(r"(-?[\d.]+(?:e-?\d+)?)f", path.read_text(encoding="utf-8"))])
    again, published = numbers(tmp_path / "model.h"), numbers(ROOT / "firmware" / "letters" / "model.h")
    header = (ROOT / "firmware" / "letters" / "model.h").read_text(encoding="utf-8")
    assert not re.search(r"(?<![\d.e-])-?\d+f", header), "a number without decimal point does not compile"
    assert len(published) == 4244 and np.allclose(again, published, rtol=1e-3, atol=1e-4)
    assert (predict(model, X[test]).argmax(1) == y[test]).sum() == 15


def test_groups_and_copies():
    X, y = read()
    group = folds(y, np.random.default_rng(1))
    assert all(np.bincount(y[group == fold]).tolist() == [4, 4, 4, 4] for fold in range(5))
    more, labels = augment(X, y, np.random.default_rng(1), copies=2)
    assert len(more) == len(labels) == 240 and np.array_equal(more[:80], X)
    assert (nearest(X, y, X) == y).all()


def test_conversion_of_the_text_from_the_board():
    line = lambda letter: f"M,{letter}," + ",".join(["0.100"] * 120)
    rows = convert("\n".join(["# start", line("O"), line("L"), "DELETE", "M,O,1,2", line("Z")]))
    assert [row[0] for row in rows] == ["O", "Z"] and all(len(row) == len(HEADER) for row in rows)


def test_the_results_correspond_to_the_recordings():
    result = json.loads((ROOT / "experiments" / "results.json").read_text(encoding="utf-8"))
    assert np.sum(result["confusion"]) == result["answers"] == 80 * result["repeats"]
    assert abs(100 * np.trace(result["confusion"]) / result["answers"] - result["percent"]["copies"]["mean"]) < 0.06


@pytest.mark.skipif(not shutil.which("g++"), reason="needs g++")
def test_the_two_networks_of_the_board_give_the_same_answers_in_cpp(tmp_path):
    (tmp_path / "main.cpp").write_text(
        '#include <cstdio>\n#include "network.h"\n#include "whole.h"\nint main() { float x[INPUTS], p[OUTPUTS], q[OUTPUTS]; for (;;) {\n'
        '  for (int i = 0; i < INPUTS; i++) if (scanf("%f", &x[i]) != 1) return 0;\n'
        '  int k = guess(x, p), w = guess_cascabel(x, q); printf("%d %d", k, w);\n'
        '  for (float v : p) printf(" %.6f", v);\n  for (float v : q) printf(" %.3f", v);\n  puts(""); } }\n')
    program = tmp_path / "main.exe"
    subprocess.run(["g++", "-std=c++17", "-O2", "-I", str(ROOT / "firmware" / "letters"), str(tmp_path / "main.cpp"), "-o", str(program)], check=True)
    rng = np.random.default_rng(0)
    X = np.concatenate([every_letter(), rng.uniform(-9, 9, (300, 120)).astype(np.float32)])  # also out of the limits
    text = subprocess.run([str(program)], input="\n".join(" ".join(map(str, row)) for row in X), capture_output=True, text=True, check=True).stdout
    board = np.array([list(map(float, line.split())) for line in text.splitlines()])
    expected, model = predict(final_model(), X), final_model()
    assert np.array_equal(board[:, 0].astype(int), expected.argmax(1)) and np.allclose(board[:, 2:6], expected, atol=1e-3)
    letter, thousandths = calculate(whole_numbers(model), to_inputs(X))
    assert np.array_equal(board[:, 1].astype(int), letter) and np.array_equal(np.round(board[:, 6:] * 1000), thousandths)


def test_python_repeats_the_answers_that_the_board_gave_live():
    new, asked, answered = read_live()
    assert new.shape == (40, 120) and np.bincount(asked).tolist() == [10, 10, 10, 10]
    assert (predict(board_model(), new).argmax(1) == answered).all()
    assert (answered == asked).sum() == 21


def test_gravity_is_recovered_from_an_invented_tilt():
    rng = np.random.default_rng(3)
    for movement in read()[0][::4]:
        R = rotations(movement.reshape(STEPS, 6)[:, 3:].astype(float) * 100)
        real = turn(rng.normal(size=3) * 0.3) @ MOUNT
        found, error = gravity(R.transpose(0, 2, 1) @ real - real, R, trust=0)
        assert found @ real > 0.9999 and error < 1e-3


def test_a_flat_board_does_not_change_the_tilt():
    signals = np.zeros((STEPS, 6))
    signals[5:12, 3] = 0.8  # rotation around the vertical: gravity does not move
    assert np.allclose(upright(signals.ravel()), signals.ravel(), atol=1e-9)


def test_taking_and_releasing_the_sensor_is_removed():
    signals = np.zeros((STEPS, 6))
    signals[6:12, 4], signals[0:1, 5], signals[18:, 5] = 1, 0.5, 0.6
    cleaned = letter_only(signals.ravel()).reshape(STEPS, 6)
    assert np.abs(cleaned[:, 5]).max() == 0 and cleaned[:, 4].max() == 1


def test_a_recording_without_movement_does_not_fail():
    empty = np.zeros(STEPS * 6)
    assert np.allclose(letter_only(empty), 0) and np.allclose(upright(empty), 0)
    assert np.allclose(gravity(np.zeros((STEPS, 3)), rotations(np.zeros((STEPS, 3))), trust=0)[0], MOUNT)


def test_a_restart_removes_the_previous_recordings():
    line = "M,O" + ",0.1" * 120
    assert len(convert(f"{line}\nSTART,-1,0,0\n{line}\nRESTART\n{line}")) == 1


def test_the_third_session_is_complete_and_confirms_the_calculated_tilt():
    X, y = read(ROOT / "data" / "second_recordings.csv")
    assert X.shape == (80, 120) and np.bincount(y).tolist() == [20, 20, 20, 20]
    assert tilt_error()["median"] < 10


def test_the_demo_uses_the_network_and_the_answers_of_the_board():
    data = json.loads((ROOT / "demo" / "data.js").read_text(encoding="utf-8").removeprefix("const DATA = ").rstrip(";\n"))
    model = {name: np.array(value) for name, value in data["board"].items()}
    answers = predict(model, np.array([item["movement"] for item in data["live"]])).argmax(1)
    assert "".join(LETTERS[k] for k in answers) == "".join(item["answer"] for item in data["live"])


def test_the_new_network_repeats_the_answers_of_the_short_test():
    new, asked, answered = read_live(ROOT / "data" / "short_test.csv")
    assert (predict(final_model(), new).argmax(1) == answered).all() and (asked == answered).sum() == 7


def test_the_cascabel_program_belongs_to_the_network_of_the_board():
    q, code = whole_numbers(final_model()), (ROOT / "firmware" / "letters" / "network_whole.h").read_text(encoding="utf-8")
    assert (ROOT / "cascabel" / "letters.cas").read_text(encoding="utf-8") == program(q)
    for name, values in (("HIDDEN_WEIGHTS", q["W1"]), ("HIDDEN_BIAS", q["B1"]), ("OUTPUT_WEIGHTS", q["W2"]), ("OUTPUT_BIAS", q["B2"]), ("EXP_VALUES", q["EXP"])):
        table = re.search(rf"> {name} = (.*);", code).group(1)
        assert [int(v) for v in re.findall(r"-?\d+", table)] == values.ravel().tolist()


def test_whole_numbers_give_the_same_letters_as_decimals():
    model, X = final_model(), every_letter()
    assert len(X) == 212
    letter, thousandths = calculate(whole_numbers(model), to_inputs(X))
    decimal = predict(model, X)
    assert (letter == decimal.argmax(1)).all() and abs(thousandths / 1000 - decimal).max() < 0.02


def test_damaged_lines_are_not_recordings():
    good = ["0.1"] * 119
    assert convert("\n".join(",".join(["M", letter, *good, last]) for letter, last in (("X", "1"), ("", "1"), ("O", "nan"), ("O", "1.2.3")))) == []


def test_data_without_movement_does_not_produce_invalid_numbers():
    zeros, (X, _) = np.zeros((STEPS, 3)), read()
    assert np.allclose(gravity(zeros, rotations(X[0].reshape(20, 6)[:, 3:] * 100), trust=0)[0], MOUNT)
    around_z = rotations(np.outer(np.full(STEPS, 90.0), [0, 0, 1]))
    assert np.allclose(gravity(zeros + [0, 0, 0.5], around_z, trust=0)[0], MOUNT)
    model = train(np.zeros((8, 120)), np.arange(8) % 4, np.random.default_rng(0), one_scale=True)
    assert all(np.isfinite(value).all() for value in model.values())


def test_the_demo_recognizes_an_o_from_any_starting_point():
    data = json.loads((ROOT / "demo" / "data.js").read_text(encoding="utf-8").removeprefix("const DATA = ").rstrip(";\n"))
    model = {name: np.array(value) for name, value in data["drawing"].items()}
    circles = [s + d * np.linspace(0, 2 * np.pi, 40) for s in np.linspace(0, 2 * np.pi, 16, endpoint=False) for d in (1, -1)]
    drawn = np.array([shape(np.stack([np.cos(a), 1.2 * np.sin(a)], axis=1)) for a in circles])
    assert (predict(model, drawn).argmax(1) == LETTERS.index("O")).all()
