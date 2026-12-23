import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

from compare_board import movements, summarize
from export_cascabel import calculate, to_inputs, whole_numbers
from fast_network import (
    calculate8,
    check_bounds8,
    dot_grouped,
    fast8_numbers,
    to_inputs8,
    write_fast8,
)
from network import final_model, predict


def test_grouped_dot_s16_matches_numpy_random_and_extreme():
    rng = np.random.default_rng(123)
    for cols, group_size in ((120, 8), (32, 8)):
        a_rand = rng.integers(-32768, 32768, size=(32, cols), dtype=np.int64)
        b_rand = rng.integers(-32768, 32768, size=(50, cols), dtype=np.int64)
        assert np.array_equal(dot_grouped(a_rand, b_rand, group_size), b_rand @ a_rand.T)

        extreme_rows = np.array(
            [
                np.full(cols, 32767, dtype=np.int64),
                np.full(cols, -32768, dtype=np.int64),
                np.array([32767 if i % 2 == 0 else -32768 for i in range(cols)], dtype=np.int64),
                np.zeros(cols, dtype=np.int64),
            ]
        )
        assert np.array_equal(dot_grouped(extreme_rows, extreme_rows, group_size), extreme_rows @ extreme_rows.T)


def test_grouped_dot_s8_matches_numpy_random_and_extreme():
    rng = np.random.default_rng(456)
    for cols, group_size in ((128, 16), (32, 16)):
        a_rand = rng.integers(-128, 128, size=(32, cols), dtype=np.int64)
        b_rand = rng.integers(-128, 128, size=(50, cols), dtype=np.int64)
        assert np.array_equal(dot_grouped(a_rand, b_rand, group_size), b_rand @ a_rand.T)

        extreme_rows = np.array(
            [
                np.full(cols, 127, dtype=np.int64),
                np.full(cols, -128, dtype=np.int64),
                np.array([127 if i % 2 == 0 else -128 for i in range(cols)], dtype=np.int64),
                np.zeros(cols, dtype=np.int64),
            ]
        )
        assert np.array_equal(dot_grouped(extreme_rows, extreme_rows, group_size), extreme_rows @ extreme_rows.T)


def test_fast8_worst_case_bounds_fit_in_32_bits():
    bounds = check_bounds8(fast8_numbers(final_model()))
    assert bounds["top1"] < 2**31
    assert bounds["max_below"] < 2**31


def test_fast8_matches_decimal_on_212_recordings():
    model = final_model()
    X = movements()
    dec = predict(model, X)
    letter, th = calculate8(fast8_numbers(model), to_inputs8(X))
    assert (letter == dec.argmax(1)).sum() == 212
    assert abs(th / 1000 - dec).max() < 0.06


def test_compare_board_summarize_parses_new_format():
    model = final_model()
    X = movements()
    dec = predict(model, X)
    dec_l = dec.argmax(1)
    w_l, w_th = calculate(whole_numbers(model), to_inputs(X))
    f8_l, f8_th = calculate8(fast8_numbers(model), to_inputs8(X))

    rows = []
    for n in range(len(X)):
        rows.append(
            [n, dec_l[n], w_l[n], w_l[n], f8_l[n], 140.0, 180.0, 40.0, 25.0]
            + dec[n].tolist()
            + w_th[n].tolist()
            + w_th[n].tolist()
            + f8_th[n].tolist()
        )
    summary = summarize(rows, [16976, 8788, 8788, 5076], model, X)
    assert summary["whole_identical_to_python"] == 212
    assert summary["fast_identical_to_python"] == 212
    assert summary["fast8_identical_to_python"] == 212
    assert summary["bytes"]["fast8"] == 5076


@pytest.mark.skipif(not shutil.which("g++"), reason="needs g++")
def test_fast_and_fast8_cpp_match_python(tmp_path):
    (tmp_path / "main.cpp").write_text(
        '#include <cstdio>\n#include "whole.h"\n#include "fast.h"\n#include "fast8.h"\n'
        "int main() {\n"
        "  float x[120], pw[4], pf[4], pf8[4];\n"
        "  for (;;) {\n"
        '    for (int i = 0; i < 120; i++) if (scanf("%f", &x[i]) != 1) return 0;\n'
        "    int w = guess_cascabel(x, pw), f = guess_fast(x, pf), f8 = guess_fast8(x, pf8);\n"
        '    printf("%d %d %d", w, f, f8);\n'
        '    for (float v : pw) printf(" %.3f", v);\n'
        '    for (float v : pf) printf(" %.3f", v);\n'
        '    for (float v : pf8) printf(" %.3f", v);\n'
        '    puts("");\n'
        "  }\n"
        "}\n"
    )
    write_fast8(fast8_numbers(final_model()), tmp_path / "fast8.h")
    program = tmp_path / "main.exe"
    subprocess.run(
        ["g++", "-std=c++17", "-O2", "-I", str(ROOT / "firmware" / "letters"), "-I", str(tmp_path), str(tmp_path / "main.cpp"), "-o", str(program)],
        check=True,
    )
    X = np.concatenate([movements(), np.random.default_rng(0).uniform(-9, 9, (300, 120)).astype(np.float32)])
    text = subprocess.run(
        [str(program)],
        input="\n".join(" ".join(map(str, row)) for row in X),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    board = np.array([list(map(float, line.split())) for line in text.splitlines()])
    assert np.array_equal(board[:, 0], board[:, 1])
    assert np.array_equal(board[:, 3:7], board[:, 7:11])
    f8_l, f8_th = calculate8(fast8_numbers(final_model()), to_inputs8(X))
    assert np.array_equal(board[:, 2].astype(int), f8_l)
    assert np.array_equal(np.round(board[:, 11:15] * 1000).astype(int), f8_th)
