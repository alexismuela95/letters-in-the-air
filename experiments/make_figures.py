"""Draw the figures of the README from the recordings and from experiments/results.json.

Usage: python experiments/make_figures.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch

from live import board_model, read_live
from network import LETTERS, SEED, forward, predict, read, split, train

INK, GREY, PALE, BLUE, RED = "#262626", "#737373", "#D9D9D9", "#174A7E", "#B3402A"
plt.rcParams["font.family"] = ["Century Gothic", "DejaVu Sans"]
RESULT = json.loads((ROOT / "experiments" / "results.json").read_text(encoding="utf-8"))


def canvas(width, height):
    """The coordinates are pixels of the final page, from the top left corner."""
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


def drawing(movement, x, y, size):
    """Add the rotation of each step: the result is the path that the sensor pointed at."""
    path = np.cumsum(np.vstack([np.zeros(6), movement.reshape(20, 6)])[:, [5, 4]], axis=0)
    path = (path - (path.max(0) + path.min(0)) / 2) / np.ptp(path, axis=0).max() * size
    return x + path[:, 0], y - path[:, 1]


def letters():
    X, _ = read()
    wrong = np.array(RESULT["wrong_per_recording"]) > RESULT["repeats"] / 2
    fig, ax = canvas(1100, 470)
    heading(ax, "80 letters written in the air, as the sensor felt them",
            f"Each drawing is a recording of 2 seconds. In red, the {wrong.sum()} that the network usually fails.")
    for n, movement in enumerate(X):
        px, py = drawing(movement, 112 + n % 20 * 50, 140 + n // 20 * 88, 38)
        ax.plot(px, py, color=RED if wrong[n] else BLUE, lw=1.9, solid_joinstyle="round", solid_capstyle="round")
    for k, letter in enumerate(LETTERS):
        ax.text(44, 140 + k * 88, letter, fontsize=25, weight="bold", color=INK, ha="center", va="center")
    save(fig, "letters")


def how_it_works():
    X, y = read()
    rng = np.random.default_rng(SEED)
    learn, test = split(X, y, rng)
    model = train(X[learn], y[learn], rng)
    probability = predict(model, X)
    n = 73
    assert test[n] and probability[n].argmax() == y[n]
    hidden = forward(model, (X[n:n + 1] - model["mean"]) / model["spread"])[0][0]
    fig, ax = canvas(1100, 360)
    heading(ax, "A movement becomes 120 numbers, and the network returns a letter", "A real recording of the test, which the network had not seen")
    for x, name in ((95, "1. Movement"), (395, "2. 120 numbers"), (700, "3. 32 neurons"), (950, "4. Answer")):
        ax.text(x, 120, name, fontsize=13, weight="bold", color=BLUE, ha="center", va="center")
    ax.plot(*drawing(X[n], 95, 235, 105), color=INK, lw=4, solid_joinstyle="round", solid_capstyle="round")
    table = X[n].reshape(20, 6).T
    limit = np.abs(table).max()
    for i, row in enumerate(table):
        ax.text(264, 172 + i * 25, ("acceleration", "", "", "rotation", "", "")[i], fontsize=9.5, color=GREY, ha="right", va="center")
        for j, value in enumerate(row):
            strength = abs(value) / limit
            colour = np.array(matplotlib.colors.to_rgb(BLUE if value > 0 else RED)) * strength + (1 - strength) * 0.96
            ax.add_patch(plt.Rectangle((272 + j * 12.5, 160 + i * 25), 11.5, 24, color=colour, lw=0))
    ax.text(397, 332, "20 steps of 0.1 s", fontsize=11, color=GREY, ha="center", va="center")
    for i, value in enumerate(hidden):
        strength = value / hidden.max()
        ax.scatter(643 + i % 8 * 16.5, 190 + i // 8 * 30, s=95, color=np.array(matplotlib.colors.to_rgb(BLUE)) * strength + (1 - strength) * 0.92, lw=0)
    ax.text(700, 332, "darker: more active", fontsize=11, color=GREY, ha="center", va="center")
    for k, value in enumerate(probability[n]):
        best = k == probability[n].argmax()
        ax.text(862, 178 + k * 36, LETTERS[k], fontsize=15, weight="bold", color=BLUE if best else GREY, ha="center", va="center")
        ax.add_patch(plt.Rectangle((884, 168 + k * 36), max(2, 120 * value), 20, color=BLUE if best else PALE, lw=0))
        ax.text(1012, 178 + k * 36, f"{100 * value:.0f}%", fontsize=12, weight="bold" if best else "normal", color=BLUE if best else GREY, va="center")
    for a, b in ((156, 184), (545, 605), (785, 838)):
        ax.add_patch(FancyArrowPatch((a, 235), (b, 235), arrowstyle="-|>", mutation_scale=14, lw=1.6, color=GREY, shrinkA=0, shrinkB=0))
    save(fig, "how-it-works")


def learning():
    X, y = read()
    rng = np.random.default_rng(SEED)
    learn, test = split(X, y, rng)
    rounds, error, right = [], {"learn": [], "test": []}, []
    seen = {0: None, 10: None, 50: None, 400: None}
    n = 73  # the same letter of how_it_works
    assert test[n]

    def watch(i, model):
        probability = predict(model, X)
        rounds.append(i)
        for name, chosen in (("learn", learn), ("test", test)):
            error[name].append(-np.log(probability[chosen, y[chosen]] + 1e-12).mean())
        right.append(int((probability[test].argmax(1) == y[test]).sum()))
        if i in seen:
            seen[i] = probability[n]

    watch(400, model := train(X[learn], y[learn], rng, watch=watch))
    assert np.allclose(model["W1"], board_model()["W1"], atol=1e-4)
    fig, ax = canvas(1100, 470)
    heading(ax, f"The network learned from its own errors: from {right[0]} to {right[-1]} of 20 letters",
            "In each round it compares its answer with the correct letter and changes its 4,004 numbers a little.")
    place = lambda i: 90 + np.sqrt(i / 400) * 400
    top = max(error["learn"][0], error["test"][0])
    height = lambda e: 390 - np.asarray(e) / top * 240
    ax.plot([90, 490], [390, 390], color=PALE, lw=1.2)
    for name, colour, label in (("learn", GREY, "60 letters to learn"), ("test", BLUE, "20 letters of the test")):
        ax.plot(place(np.array(rounds)), height(error[name]), color=colour, lw=2.8, solid_capstyle="round")
        ax.text(500, height(error[name][-1]) + (4 if name == "learn" else -2), label, fontsize=11, color=colour, va="center")
    ax.text(90, 122, "Error", fontsize=12, weight="bold", color=INK, va="center")
    for i in seen:
        ax.text(place(i), 412, str(i), fontsize=11, color=GREY, ha="center", va="center")
    ax.text(290, 440, "round (the first ones have more space)", fontsize=11, color=GREY, ha="center", va="center")
    ax.text(700, 122, f"One letter of the test, a {LETTERS[y[n]]}", fontsize=12, weight="bold", color=INK, va="center")
    for c, (i, probability) in enumerate(seen.items()):
        x = 712 + c * 96
        for k, p in enumerate(probability):
            colour = BLUE if k == y[n] else "#BDBDBD"
            ax.add_patch(plt.Rectangle((x, 172 + k * 54), max(2, 62 * p), 22, color=colour, lw=0))
            ax.text(x, 162 + k * 54, f"{100 * p:.0f}%", fontsize=10, color=BLUE if k == y[n] else GREY, va="center")
            if c == 0:
                ax.text(690, 183 + k * 54, LETTERS[k], fontsize=15, weight="bold", color=colour if k == y[n] else GREY, ha="center", va="center")
        ax.text(x, 412, f"round {i}", fontsize=11, color=GREY, va="center")
    save(fig, "learning")


def screens():
    movements, asked, answered = read_live()
    probability = predict(board_model(), movements)
    assert (probability.argmax(1) == answered).all()
    fig, ax = canvas(1100, 560)
    heading(ax, f"The 40 letters of the live test: the board recognized {(asked == answered).sum()}",
            "Each screen shows the movement and the answer of the network. In red, the wrong answers.")
    for k, letter in enumerate(LETTERS):
        y = 158 + k * 108
        ax.text(44, y, letter, fontsize=25, weight="bold", color=INK, ha="center", va="center")
        for c, n in enumerate(np.flatnonzero(asked == k)):
            x, right = 82 + c * 100, asked[n] == answered[n]
            ax.add_patch(plt.Rectangle((x, y - 38), 90, 60, facecolor="#07111A", lw=0))
            px, py = drawing(movements[n], x + 28, y - 8, 42)
            ax.plot(px, py, color="#9BE8F2", lw=1.5, solid_joinstyle="round", solid_capstyle="round")
            ax.text(x + 69, y - 8, LETTERS[answered[n]], fontsize=17, weight="bold", color="#9BE8F2", ha="center", va="center")
            ax.text(x + 45, y + 36, f"{LETTERS[answered[n]]}  {100 * probability[n].max():.0f}%", fontsize=11, color=BLUE if right else RED,
                    weight="normal" if right else "bold", ha="center", va="center")
    save(fig, "screens")


def short_test():
    movements, asked, answered = read_live(ROOT / "data" / "short_test.csv")
    fig, ax = canvas(1100, 460)
    heading(ax, "Two L look like a Z, because the hand was already moving before the letter",
            f"Short test with the network of 200 letters: {(asked == answered).sum()} of {len(asked)} correct. In red, the wrong answers.")
    for n, movement in enumerate(movements):
        x, y, right = 110 + n % 6 * 176, 158 + n // 6 * 172, asked[n] == answered[n]
        px, py = drawing(movement, x, y, 88)
        ax.plot(px, py, color=BLUE if right else RED, lw=2.4, solid_joinstyle="round", solid_capstyle="round")
        ax.text(x, y + 70, f"{LETTERS[asked[n]]}" if right else f"{LETTERS[asked[n]]}, read as {LETTERS[answered[n]]}", fontsize=12,
                weight="bold", color=BLUE if right else RED, ha="center", va="center")
    save(fig, "short-test")


def methods():
    fig, ax = canvas(1100, 440)
    heading(ax, "With recordings of the same day, the simplest method wins",
            f"Correct answers with recordings that were not used to learn. Average and range of {RESULT['repeats']} repetitions.")
    place = lambda value: 430 + (value - 20) * 7.5
    for value in (25, 50, 75, 100):
        ax.plot([place(value)] * 2, [118, 372], color="#EDEDED", lw=1.2, zorder=0)
        ax.text(place(value), 392, f"{value}%", fontsize=11, color=GREY, ha="center", va="center")
    ax.text(place(25), 414, "by chance", fontsize=10.5, color=GREY, ha="center", va="center")
    rows = (("nearest", "Most similar recording", "without a network", BLUE), ("one_scale", "Network, one scale", "for the 120 numbers", INK),
            ("copies", "Network with copies", "the model of the board", INK), ("plain", "Network", "with the original recordings", INK))
    for i, (name, title, text, colour) in enumerate(rows):
        y, value = 148 + i * 62, RESULT["percent"][name]
        ax.text(30, y - 9, title, fontsize=13, weight="bold", color=colour, va="center")
        ax.text(30, y + 12, text, fontsize=11, color=GREY, va="center")
        ax.plot([place(value["low"]), place(value["high"])], [y, y], color=colour, lw=7, alpha=0.25, solid_capstyle="round")
        ax.scatter(place(value["mean"]), y, s=130, color=colour, zorder=3)
        ax.text(place(value["low"]) - 16, y, f"{value['mean']:.0f}%", fontsize=15, weight="bold", color=colour, ha="right", va="center")
    save(fig, "methods")


def examples():
    fig, ax = canvas(1100, 420)
    heading(ax, "The network still improves with more examples", "Correct answers according to the number of recordings of each letter used to learn")
    sizes, values = (4, 8, 12, 16), [RESULT["percent"][name]["mean"] for name in ("4", "8", "12", "copies")]
    x, y = [150 + (s - 4) * 55 for s in sizes], [345 - (v - 50) * 5.6 for v in values]
    ax.plot([110, 850], [345, 345], color=PALE, lw=1.2)
    ax.plot(x, y, color=BLUE, lw=3, marker="o", ms=10)
    for px, py, size, value in zip(x, y, sizes, values):
        ax.text(px, py - 26, f"{value:.0f}%", fontsize=15, weight="bold", color=BLUE, ha="center", va="center")
        ax.text(px, 366, size, fontsize=12, color=GREY, ha="center", va="center")
    ax.text(480, 394, "recordings of each letter", fontsize=11.5, color=GREY, ha="center", va="center")
    near = 345 - (RESULT["percent"]["nearest"]["mean"] - 50) * 5.6
    ax.plot([110, 850], [near, near], color=INK, lw=1.4, ls=(0, (5, 4)))
    ax.text(868, near, f"Most similar\\nrecording, 16: {RESULT['percent']['nearest']['mean']:.0f}%".replace("\\n", "\n"), fontsize=11.5, color=INK, va="center", linespacing=1.4)
    save(fig, "examples")


def live():
    X, y = read()
    new, asked, answered = read_live()
    result = json.loads((ROOT / "experiments" / "live.json").read_text(encoding="utf-8"))
    fig, ax = canvas(1100, 450)
    heading(ax, f"Three days later, the board recognized {result['board']} of {result['letters']} letters",
            "The network learned from the first day. The live test had a different way of writing, and the results decreased.")
    place = lambda value: 385 - (value - 20) * 3.3
    left, right = 210, 400
    for x, text in ((left, "same day"), (right, "live test")):
        ax.plot([x, x], [118, 385], color=PALE, lw=1.2, zorder=0)
        ax.text(x, 412, text, fontsize=12, color=GREY, ha="center", va="center")
    rows = (("nearest", "Most similar", 100 * result["nearest"] / result["letters"], GREY, 0),
            ("copies", "Network of the board", 100 * result["board"] / result["letters"], BLUE, 0))
    for name, title, after, colour, shift in rows:
        before = RESULT["percent"][name]["mean"]
        ax.plot([left, right], [place(before), place(after)], color=colour, lw=3, marker="o", ms=9)
        ax.text(left - 18, place(before) + shift, f"{before:.0f}%", fontsize=14, weight="bold", color=colour, ha="right", va="center")
        ax.text(right + 18, place(after), f"{after:g}%", fontsize=14, weight="bold", color=colour, va="center")
        ax.text(right + 92, place(after), title, fontsize=11, color=colour, va="center")
    for row, (letter, text) in enumerate((("V", "V"), ("Z", "Z"))):
        k = LETTERS.index(letter)
        for column, (movements, letters_, name) in enumerate(((X, y, "first day"), (new, asked, "live test"))):
            x0 = 725 + column * 200
            if row == 0:
                ax.text(x0 + 45, 122, name, fontsize=12, color=GREY, ha="center", va="center")
            for n, movement in enumerate(movements[letters_ == k][-3:]):
                ax.plot(*drawing(movement, x0 - 10 + n * 55, 195 + row * 120, 44), color=INK if column == 0 else BLUE, lw=2, solid_joinstyle="round", solid_capstyle="round")
        ax.text(668, 195 + row * 120, text, fontsize=22, weight="bold", color=INK, ha="center", va="center")
    ax.text(870, 412, "last three V and Z of each day", fontsize=12, color=GREY, ha="center", va="center")
    save(fig, "live")



def cleaning():
    result = json.loads((ROOT / "experiments" / "cleaning.json").read_text(encoding="utf-8"))
    ways = [result["first_to_second"], result["second_to_first"]]
    letters = sum(way["letters"] for way in ways)
    percent = lambda name: 100 * sum(way["right"][name]["mean"] for way in ways) / letters
    fig, ax = canvas(1100, 470)
    heading(ax, "In the first two sessions, only one way of cleaning seemed to help",
            "Correct answers in a session of another day: learn with one, recognize the other, and the inverse (120 letters)")
    place = lambda value: 420 + (value - 20) * 11
    for value in (25, 40, 55, 70):
        ax.plot([place(value)] * 2, [128, 400], color="#EDEDED", lw=1.2, zorder=0)
        ax.text(place(value), 420, f"{value}%", fontsize=11, color=GREY, ha="center", va="center")
    ax.text(place(25), 442, "by chance", fontsize=10.5, color=GREY, ha="center", va="center")
    rows = (("original", "Without cleaning", "as the board saved it"), ("letter_only", "Only the letter", "without start and end"),
            ("upright", "Tilt corrected", "with the recovered gravity"), ("both", "Both corrections", ""), ("network", "Cleaning network", "trained with spoiled letters"))
    for i, (name, title, text) in enumerate(rows):
        y, best = 152 + i * 54, name == "letter_only"
        ax.text(30, y - (9 if text else 0), title, fontsize=13, weight="bold", color=BLUE if best else INK, va="center")
        ax.text(30, y + 11, text, fontsize=11, color=GREY, va="center")
        a, b = percent(name), percent(name + "_nearest")
        ax.plot([place(a), place(b)], [y, y], color=PALE, lw=3, zorder=1)
        ax.scatter(place(a), y, s=95, facecolor="white", edgecolor=BLUE if best else GREY, lw=2, zorder=3)
        ax.scatter(place(b), y, s=110, color=BLUE if best else GREY, zorder=3)
        for value, other in ((a, b), (b, a)):
            side = 1 if value >= other else -1
            if round(a) != round(b) or value == b:
                ax.text(place(value) + side * 14, y, f"{value:.0f}%", fontsize=12.5, weight="bold" if best else "normal", color=BLUE if best else GREY,
                        ha="left" if side > 0 else "right", va="center")
    ax.scatter(822, 110, s=70, color=GREY)
    ax.text(836, 110, "most similar", fontsize=11, color=GREY, va="center")
    ax.scatter(958, 110, s=70, facecolor="white", edgecolor=GREY, lw=2)
    ax.text(972, 110, "network", fontsize=11, color=GREY, va="center")
    save(fig, "cleaning")


def faster():
    """Time and memory of the same network, measured on the board."""
    board = json.loads((ROOT / "experiments" / "compare_board.json").read_text(encoding="utf-8"))["Os"]
    names = (("decimal", "Normal: decimals"), ("whole", "Whole numbers"), ("fast", "Whole numbers, 8 at a time"))
    ratio = board["microseconds"]["decimal"] / board["microseconds"]["fast"]
    fig, ax = canvas(1100, 330)
    heading(ax, f"The same network and the same board: {ratio:.1f} times faster, in half the memory",
            f"All of them give the same letter in the {board['letters']} recordings. Median time of each answer, measured on the board.")
    for x, title, group, unit in ((290, "Time", "microseconds", "µs"), (720, "Memory for its numbers", "bytes", "bytes")):
        ax.text(x, 118, title, fontsize=12.5, weight="bold", color=INK, va="center")
        largest = max(board[group][key] for key, _ in names)
        for n, (key, _) in enumerate(names):
            value, y = board[group][key], 160 + n * 50
            colour = BLUE if key == "fast" else PALE
            ax.barh(y, value / largest * 250, left=x, height=30, color=colour)
            ax.text(x + value / largest * 250 + 10, y, f"{value:,.0f} {unit}", fontsize=12.5, va="center",
                    weight="bold" if key == "fast" else "normal", color=BLUE if key == "fast" else GREY)
    for n, (key, name) in enumerate(names):
        ax.text(275, 160 + n * 50, name, fontsize=12.5, ha="right", va="center", color=BLUE if key == "fast" else INK,
                weight="bold" if key == "fast" else "normal")
    save(fig, "faster")


def eight_at_a_time():
    fig, ax = canvas(1100, 350)
    heading(ax, "One instruction of the processor does 8 products at once",
            "A neuron multiplies 120 inputs by 120 weights and adds the results. Loading the numbers takes two more instructions.")
    side, gap = 34, 6
    for y, title, together in ((150, "Normal", 1), (265, "Vector", 8)):
        colour = BLUE if together == 8 else GREY
        ax.text(30, y - 10, title, fontsize=14, weight="bold", color=colour, va="center")
        ax.text(30, y + 14, "8 products at a time" if together == 8 else "1 product at a time", fontsize=11, color=GREY, va="center")
        for i in range(16):
            x = 240 + i * (side + gap)
            done = i < together
            ax.add_patch(plt.Rectangle((x, y - side / 2), side, side, facecolor=colour if done else "white", edgecolor=colour if done else PALE, lw=1.2))
        ax.text(240 + 16 * (side + gap) + 4, y, "...", fontsize=14, color=GREY, va="center")
        ax.text(925, y - 10, f"{120 // together} steps", fontsize=16, weight="bold", color=colour, va="center")
        ax.text(925, y + 14, "for each neuron", fontsize=11, color=GREY, va="center")
    ax.text(240, 205, "In dark, what one step calculates", fontsize=11, color=GREY, va="center")
    save(fig, "eight-at-a-time")


def overflow():
    data = json.loads((ROOT / "experiments" / "overflow.json").read_text(encoding="utf-8"))
    changed, total = data["letters_changed_with_16_bit_sums"], data["letters"]
    fig, ax = canvas(1100, 430)
    heading(ax, f"If the sums do not fit, {changed} of {total} letters change without any warning",
            "The sum of one neuron with a real recording. The network was designed for 32 bits. In 16, the sum starts again from the other end.")
    chart = fig.add_axes((0.085, 0.13, 0.62, 0.62))
    chart.plot(np.array(data["sum"]) / 1000, color=BLUE, lw=2.2)
    chart.plot(np.array(data["sum_in_16_bits"]) / 1000, color=RED, lw=1.4)
    chart.spines[["top", "right"]].set_visible(False)
    chart.spines[["left", "bottom"]].set_color(PALE)
    chart.tick_params(colors=GREY, labelsize=10.5, length=0)
    chart.set_xlabel("Inputs already added, of 120", fontsize=11, color=GREY)
    chart.set_ylabel("Sum, in thousands", fontsize=11, color=GREY)
    chart.set_xlim(0, 120)
    chart.text(121, data["sum"][-1] / 1000, "Correct sum", fontsize=12, weight="bold", color=BLUE, va="center", clip_on=False)
    chart.text(121, data["sum_in_16_bits"][-1] / 1000, "Sum in 16 bits", fontsize=12, weight="bold", color=RED, va="center", clip_on=False)
    ax.text(930, 205, f"{changed / total:.0%}", fontsize=34, weight="bold", color=RED, va="center")
    ax.text(930, 250, "of the letters\nwould be different", fontsize=12, color=GREY, va="center", linespacing=1.4)
    save(fig, "overflow")



def three_ways():
    board = json.loads((ROOT / "experiments" / "compare_board.json").read_text(encoding="utf-8"))["Os"]
    normal, fast = ((board["microseconds"][key], board["bytes"][key]) for key in ("decimal", "fast"))
    fig, ax = canvas(1100, 390)
    heading(ax, "Cascabel does not make the network faster: it checks the fast version",
            "Three ways to put the same network on the board.")
    for x, text in ((330, "Time"), (480, "Memory"), (660, "Can a sum overflow without notice?")):
        ax.text(x, 122, text, fontsize=12, color=GREY, va="center")
    rows = (("Leave it normal", "Decimals", normal, "Not a risk here: decimals have a very high limit", INK, INK),
            ("Only make it fast", "Whole numbers, 8 at a time", fast, "Yes, if a limit is calculated wrong", INK, RED),
            ("Fast, with Cascabel", "The same, with its sums checked", fast, "No. The program is rejected before loading it", BLUE, BLUE))
    for n, (name, detail, (time, size), answer, colour, last) in enumerate(rows):
        y = 175 + n * 72
        ax.plot([30, 1070], [y - 36, y - 36], color=PALE, lw=1)
        weight = "bold" if n == 2 else "normal"
        ax.text(30, y - 10, name, fontsize=14, weight="bold", color=colour, va="center")
        ax.text(30, y + 13, detail, fontsize=11, color=GREY, va="center")
        ax.text(330, y, f"{time:.0f} µs", fontsize=14, weight=weight, color=colour, va="center")
        ax.text(480, y, f"{size:,} bytes", fontsize=14, weight=weight, color=colour, va="center")
        ax.text(660, y, answer, fontsize=12, weight=weight, color=last, va="center")
    save(fig, "three-ways")


if __name__ == "__main__":
    (ROOT / "images").mkdir(exist_ok=True)
    letters()
    how_it_works()
    learning()
    screens()
    short_test()
    methods()
    examples()
    live()
    cleaning()
    faster()
    eight_at_a_time()
    overflow()
    three_ways()
