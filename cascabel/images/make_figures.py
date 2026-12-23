"""Draw the figures of the README. The answers are the ones that Cascabel gives now.

    python images/make_figures.py      (needs matplotlib)
"""

import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cascabel.parser import parse_source
from cascabel.typechecker import TypeChecker
from cascabel.verifier import verify_program

INK, GREY, PALE, BLUE, RED = "#262626", "#737373", "#D9D9D9", "#174A7E", "#B3402A"
plt.rcParams["font.family"] = ["Century Gothic", "DejaVu Sans"]
WRONG = """fn average(readings: [i32(0..=4095); 4])
        -> i32(0..=4095)
{
    let mut sum: i32(0..=16380) = 0;
    for i in 0..5 {
        sum = sum + readings[i];
    }
    return sum / 4;
}"""


def canvas(width, height):
    fig = plt.figure(figsize=(width / 100, height / 100))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def heading(ax, title, text):
    ax.text(30, 36, title, fontsize=17, weight="bold", color=INK, va="center")
    ax.text(30, 68, text, fontsize=12, color=GREY, va="center")


def save(fig, name):
    fig.savefig(ROOT / "images" / f"{name}.png", dpi=180, facecolor="white")
    plt.close(fig)


def code(ax, text, x, y, marked, colour):
    for n, line in enumerate(text.splitlines()):
        special = marked in line
        ax.text(x, y + n * 25, line, family="DejaVu Sans Mono", fontsize=10.5, va="center",
                color=colour if special else INK, weight="bold" if special else "normal")


def error():
    report = verify_program(TypeChecker(parse_source(WRONG)).check())
    failure = next(f for f in report.all_failures() if f.kind == "bounds")
    correct = WRONG.replace("0..5", "0..4")
    proof = verify_program(TypeChecker(parse_source(correct)).check())
    assert proof.passed
    fig, ax = canvas(1100, 440)
    heading(ax, "Cascabel finds the reading that does not exist", "The list has 4 readings, from 0 to 3. The loop asks for a fifth one.")
    code(ax, WRONG, 30, 128, "0..5", RED)
    code(ax, correct, 640, 128, "0..4", BLUE)
    ax.plot([590, 590], [112, 400], color=PALE, lw=1)
    ax.text(30, 372, "Rejected", fontsize=14, weight="bold", color=RED, va="center")
    ax.text(30, 402, f"{re.sub(r' .0..3.', '', failure.message)}: it happens when i = {failure.counterexample['i']}", fontsize=12, color=INK, va="center")
    ax.text(640, 372, "Accepted", fontsize=14, weight="bold", color=BLUE, va="center")
    ax.text(640, 402, f"{sum(f.vcs_checked for f in proof.functions)} checks, for all the possible readings", fontsize=12, color=INK, va="center")
    save(fig, "error")


def path():
    fig, ax = canvas(1100, 300)
    heading(ax, "The program is proved before it reaches the board", "If a check cannot be proved, no C++ is written.")
    steps = ((110, "program.cas", "types with limits\nand contracts"), (400, "Cascabel", "writes each possible\nerror as a question"),
             (690, "Z3", "looks for a value\nthat causes the error"), (980, "C++", "for the board or for\nanother program"))
    for n, (x, title, text) in enumerate(steps):
        ax.text(x, 138, title, fontsize=15, weight="bold", color=BLUE if title == "Z3" else INK, ha="center", va="center")
        ax.text(x, 182, text, fontsize=11.5, color=GREY, ha="center", va="center", linespacing=1.5)
        if n < 3:
            ax.annotate("", (x + 205, 138), (x + 85, 138), arrowprops=dict(arrowstyle="-|>", color=BLUE if n == 2 else GREY, lw=1.6))
    ax.text(835, 112, "it does not exist", fontsize=11, color=BLUE, ha="center", va="center")
    ax.annotate("", (690, 252), (690, 212), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.6))
    ax.text(690, 270, "it exists: the program is rejected, with that value", fontsize=11.5, color=RED, ha="center", va="center")
    save(fig, "path")


if __name__ == "__main__":
    error()
    path()
