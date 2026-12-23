"""Convert the text that the board sends in the RECORD and TEST modes into the table used for training.

Usage: python record.py serial.txt data/my_recordings.csv
"""
import csv
import math
import sys
from pathlib import Path

HEADER = ["letter"] + [f"{signal}_{step:02}" for step in range(20) for signal in ("ax", "ay", "az", "gx", "gy", "gz")]


def is_recording(parts):
    """A line can arrive incomplete or damaged through USB."""
    try:
        return parts[0] == "M" and len(parts) == 122 and parts[1] in tuple("OLVZ") and all(math.isfinite(float(v)) for v in parts[2:])
    except ValueError:
        return False


def convert(text):
    rows = []
    for line in text.splitlines():
        parts = line.strip().split(",")
        if parts[0] == "DELETE" and rows:
            rows.pop()
        elif parts[0] == "RESTART":
            rows.clear()
        elif is_recording(parts):
            rows.append(parts[1:])
    return rows


def main():
    source, target = map(Path, sys.argv[1:3])
    if target.exists():
        raise SystemExit(f"{target} already exists")
    rows = convert(source.read_text(encoding="utf-8", errors="replace"))
    with open(target, "w", encoding="utf-8", newline="") as file:
        csv.writer(file, lineterminator="\n").writerows([HEADER, *rows])
    print(f"{len(rows)} recordings")


if __name__ == "__main__":
    main()
