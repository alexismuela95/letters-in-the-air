"""Prepare the comparison of the four networks on the board, and read its result.

Usage: python experiments/compare_board.py prepare        (writes the files that firmware/compare needs)
       python experiments/compare_board.py read COM3 Os   (writes experiments/compare_board.json; needs pyserial)

Os is the normal optimization of Arduino. To measure the maximum one, compile firmware/compare with
--build-property "compiler.optimization_flags=-O3" and write O3 here.
"""
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np

from export_cascabel import calculate, to_inputs, whole_numbers
from fast_network import calculate8, fast8_numbers, to_inputs8, write_fast8
from live import read_live
from network import final_model, predict, read_all


def movements():
    return np.concatenate([read_all()[0], read_live(ROOT / "data" / "short_test.csv")[0]])


def prepare():
    folder = ROOT / "firmware" / "compare"
    for name in ("model.h", "network.h", "network_whole.h", "whole.h", "fast.h"):
        shutil.copyfile(ROOT / "firmware" / "letters" / name, folder / name)
    write_fast8(fast8_numbers(final_model()), folder / "fast8.h")
    rows = ",\n".join("{" + ",".join(f"{v:.3f}f" for v in row) + "}" for row in movements())
    text = f"#pragma once\nstatic const int MOVEMENTS = {len(movements())};\nstatic const float MOVEMENT[][120] = {{\n{rows}\n}};\n"
    (folder / "movements.h").write_text(text, encoding="utf-8", newline="\n")


def summarize(rows, sizes, model, X):
    rows = np.asarray(rows, dtype=np.float64)
    whole_letter, whole_th = calculate(whole_numbers(model), to_inputs(X))
    fast8_letter, fast8_th = calculate8(fast8_numbers(model), to_inputs8(X))
    return {
        "letters": len(rows),
        "same_letter_as_decimal": {
            "whole": int((rows[:, 1] == rows[:, 2]).sum()),
            "fast": int((rows[:, 1] == rows[:, 3]).sum()),
            "fast8": int((rows[:, 1] == rows[:, 4]).sum()),
        },
        "largest_difference_of_probability": {
            "whole": round(float(abs(rows[:, 13:17] / 1000 - rows[:, 9:13]).max()), 4),
            "fast": round(float(abs(rows[:, 17:21] / 1000 - rows[:, 9:13]).max()), 4),
            "fast8": round(float(abs(rows[:, 21:25] / 1000 - rows[:, 9:13]).max()), 4),
        },
        "decimal_equal_to_python": int((abs(rows[:, 9:13] - predict(model, X)).max(1) < 1e-3).sum()),
        "whole_identical_to_python": int(((rows[:, 2] == whole_letter) & (rows[:, 13:17] == whole_th).all(1)).sum()),
        "fast_identical_to_python": int(((rows[:, 3] == whole_letter) & (rows[:, 17:21] == whole_th).all(1)).sum()),
        "fast8_identical_to_python": int(((rows[:, 4] == fast8_letter) & (rows[:, 21:25] == fast8_th).all(1)).sum()),
        "microseconds": {
            "decimal": round(float(np.median(rows[:, 5])), 1),
            "whole": round(float(np.median(rows[:, 6])), 1),
            "fast": round(float(np.median(rows[:, 7])), 1),
            "fast8": round(float(np.median(rows[:, 8])), 1),
        },
        "bytes": {
            "decimal": sizes[0],
            "whole": sizes[1],
            "fast": sizes[2],
            "fast8": sizes[3],
        },
    }


def read_board(port, optimization):
    import serial

    with serial.Serial(port, 115200, timeout=5) as board:
        time.sleep(3)
        board.reset_input_buffer()
        board.write(b"c")
        rows, sizes = [], None
        while sizes is None:
            line = board.readline().decode(errors="ignore").strip().split(",")
            if line == [""]:
                raise SystemExit("The board does not answer")
            if line[0] == "NET":
                rows.append([float(v) for v in line[1:]])
            elif line[0] == "SIZE":
                sizes = [int(v) for v in line[1:]]
    result = summarize(rows, sizes, final_model(), movements())
    path = ROOT / "experiments" / "compare_board.json"
    result = {**json.loads(path.read_text(encoding="utf-8")), optimization: result}
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else read_board(*sys.argv[2:4])
