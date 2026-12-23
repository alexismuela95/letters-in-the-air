"""Prepare the comparison of the two networks on the board, and read its result.

Usage: python experiments/compare_board.py prepare        (writes the files that firmware/compare needs)
       python experiments/compare_board.py read COM3      (writes experiments/compare_board.json; needs pyserial)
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
from live import read_live
from network import final_model, predict, read_all


def movements():
    return np.concatenate([read_all()[0], read_live(ROOT / "data" / "short_test.csv")[0]])


def prepare():
    folder = ROOT / "firmware" / "compare"
    for name in ("model.h", "network.h", "network_whole.h", "whole.h"):
        shutil.copyfile(ROOT / "firmware" / "letters" / name, folder / name)
    rows = ",\n".join("{" + ",".join(f"{v:.3f}f" for v in row) + "}" for row in movements())
    text = f"#pragma once\nstatic const int MOVEMENTS = {len(movements())};\nstatic const float MOVEMENT[][120] = {{\n{rows}\n}};\n"
    (folder / "movements.h").write_text(text, encoding="utf-8", newline="\n")


def read_board(port):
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
    rows = np.array(rows)
    model, X = final_model(), movements()
    letter, thousandths = calculate(whole_numbers(model), to_inputs(X))
    result = {"letters": len(rows), "same_letter_in_both_networks": int((rows[:, 1] == rows[:, 2]).sum()),
              "largest_difference_of_probability": round(float(abs(rows[:, 9:] / 1000 - rows[:, 5:9]).max()), 4),
              "decimal_equal_to_python": int((abs(rows[:, 5:9] - predict(model, X)).max(1) < 1e-3).sum()),
              "whole_identical_to_python": int(((rows[:, 2] == letter) & (rows[:, 9:] == thousandths).all(1)).sum()),
              "microseconds": {"decimal": round(float(np.median(rows[:, 3])), 1), "whole": round(float(np.median(rows[:, 4])), 1)},
              "bytes": {"decimal": sizes[0], "whole": sizes[1]}}
    (ROOT / "experiments" / "compare_board.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    prepare() if sys.argv[1] == "prepare" else read_board(sys.argv[2])
