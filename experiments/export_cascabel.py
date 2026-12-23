"""Write the network with whole numbers, as a program in Cascabel, and compare it with the decimal network.

The weights use 8 bits of precision (-127 to 127). The scales are chosen so that no sum needs more than 32 bits.

Usage: python experiments/export_cascabel.py        (writes cascabel/letters.cas and experiments/overflow.json)
       cascabel header cascabel/letters.cas -o firmware/letters/network_whole.h
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np

from live import read_live
from network import LETTERS, NEURONS, SIGNALS, STEPS, final_model, predict, read_all

INPUTS, TOP = STEPS * SIGNALS, 127
UNIT, LIMIT = 1024, 8192  # 1 g or 100 degrees per second = 1024; the limit is 8 units
SHRINK, HIGH = 512, 32767  # the sum of a neuron is divided by 512 and limited to 32767
TABLE = 177  # values of exp(-x) from 0 to 11, in steps of 1/16


def whole_numbers(model):
    s1, s2 = TOP / abs(model["W1"]).max(), TOP / abs(model["W2"]).max()
    first = model["spread"][0] * UNIT * s1  # value of 1.0 in the sum of a neuron
    output = first / SHRINK * s2  # value of 1.0 in the sum of an output
    step = round(output / 16)
    near = lambda v: np.round(v).astype(np.int64)
    return {"W1": near(model["W1"] * s1), "B1": near(model["B1"] * first), "W2": near(model["W2"] * s2), "B2": near(model["B2"] * output),
            "EXP": near(HIGH * np.exp(-np.arange(TABLE) * step / output)), "STEP": step}


def to_inputs(movements):
    """The same rounding as lroundf() on the board: halves go away from zero."""
    x = np.asarray(movements, dtype=np.float32) * UNIT
    return np.clip(np.sign(x) * np.floor(np.abs(x) + 0.5), -LIMIT, LIMIT).astype(np.int64)


def calculate(q, x):
    """The operations of letters.cas. Returns the letter and the probabilities in thousandths."""
    hidden = np.minimum(np.maximum(x @ q["W1"].T + q["B1"], 0) // SHRINK, HIGH)
    output = hidden @ q["W2"].T + q["B2"]
    letter = output.argmax(1)
    below = np.minimum(output.max(1, keepdims=True) - output, (TABLE - 1) * q["STEP"] - 1)
    place, part = below // q["STEP"], below % q["STEP"]
    high, low = q["EXP"][place], q["EXP"][place + 1]
    size = high - (high - low) * part // q["STEP"]
    return letter, size * 1000 // size.sum(1, keepdims=True)


def program(q):
    row = lambda v: "[" + ", ".join(map(str, v)) + "]"
    table = lambda m: "[\n  " + ",\n  ".join(row(r) for r in m) + "\n]"
    b1, b2 = int(abs(q["B1"]).max()), int(abs(q["B2"]).max())
    step1, step2 = TOP * LIMIT, TOP * HIGH
    top1, top2 = b1 + INPUTS * step1, b2 + NEURONS * step2
    assert max(top1, 2 * top2) < 2**31
    last = (TABLE - 1) * q["STEP"] - 1
    n = len(LETTERS)
    return f"""// The network of Letters in the Air with whole numbers, in Cascabel.
// Written by experiments/export_cascabel.py. Do not edit.
//
// Cascabel proves, for every possible movement and not only for the recorded ones, that no sum
// overflows, that no index leaves its table and that nothing is divided by zero.
struct Answer {{
    letter: u8(0..={n - 1}),
    thousandths: [i32(0..=1000); {n}],
}}

const HIDDEN_WEIGHTS: [[i16(-{TOP}..={TOP}); {INPUTS}]; {NEURONS}] = {table(q["W1"])};
const HIDDEN_BIAS: [i32(-{b1}..={b1}); {NEURONS}] = {row(q["B1"])};
const OUTPUT_WEIGHTS: [[i16(-{TOP}..={TOP}); {NEURONS}]; {n}] = {table(q["W2"])};
const OUTPUT_BIAS: [i32(-{b2}..={b2}); {n}] = {row(q["B2"])};
const EXP_VALUES: [i32(0..={HIGH}); {TABLE}] = {row(q["EXP"])};

// One product. Its limits are what permits to prove the sums below.
fn product(w: i16(-{TOP}..={TOP}), x: i32(-{HIGH}..={HIGH}), limit: i32(1..={HIGH})) -> i32
    requires {{ x >= -limit && x <= limit }}
    ensures {{ result >= -{TOP} * limit && result <= {TOP} * limit }}
{{
    return w * x;
}}

fn neuron(w: [i16(-{TOP}..={TOP}); {INPUTS}], bias: i32(-{b1}..={b1}), x: [i16(-{LIMIT}..={LIMIT}); {INPUTS}]) -> i16(0..={HIGH})
{{
    let mut sum: i32(-{top1}..={top1}) = bias;
    for i in 0..{INPUTS}
        invariant {{ sum >= -{b1} - i * {step1} && sum <= {b1} + i * {step1} }}
    {{
        sum = sum + product(w[i], x[i], {LIMIT});
    }}
    return i32_min(i32_max(sum, 0) / {SHRINK}, {HIGH}) as i16(0..={HIGH});
}}

fn output(w: [i16(-{TOP}..={TOP}); {NEURONS}], bias: i32(-{b2}..={b2}), h: [i16(0..={HIGH}); {NEURONS}]) -> i32(-{top2}..={top2})
{{
    let mut sum: i32(-{top2}..={top2}) = bias;
    for j in 0..{NEURONS}
        invariant {{ sum >= -{b2} - j * {step2} && sum <= {b2} + j * {step2} }}
    {{
        sum = sum + product(w[j], h[j], {HIGH});
    }}
    return sum;
}}

// {HIGH} * exp(-below), with a straight line between two values of the table.
fn exp_table(below: i32(0..={2 * top2})) -> i32(0..={HIGH})
{{
    let limited: i32(0..={last}) = i32_min(below, {last});
    let place: i32(0..={TABLE - 2}) = limited / {q["STEP"]};
    let part: i32(0..={q["STEP"] - 1}) = limited % {q["STEP"]};
    let high: i32(0..={HIGH}) = EXP_VALUES[place];
    let low: i32(0..={HIGH}) = EXP_VALUES[place + 1];
    return i32_clamp(high - ((high - low) * part) / {q["STEP"]}, 0, {HIGH});
}}

fn share(size: i32(0..={HIGH}), total: i32(1..={n * HIGH})) -> i32(0..=1000)
    requires {{ size <= total }}
{{
    return i32_min((size * 1000) / total, 1000);
}}

fn guess_whole(x: [i16(-{LIMIT}..={LIMIT}); {INPUTS}]) -> Answer
{{
    let mut h: [i16(0..={HIGH}); {NEURONS}] = [0; {NEURONS}];
    for j in 0..{NEURONS} {{
        h[j] = neuron(HIDDEN_WEIGHTS[j], HIDDEN_BIAS[j], x);
    }}
    let mut sums: [i32(-{top2}..={top2}); {n}] = [0; {n}];
    for k in 0..{n} {{
        sums[k] = output(OUTPUT_WEIGHTS[k], OUTPUT_BIAS[k], h);
    }}
    let mut best: u8(0..={n - 1}) = 0;
    let mut most: i32(-{top2}..={top2}) = sums[0];
    for k in 0..{n} {{
        let better: bool = sums[k] > most;
        most = select_i32(better, sums[k], most);
        best = select_u8(better, k as u8(0..={n - 1}), best);
    }}
    let mut sizes: [i32(0..={HIGH}); {n}] = [0; {n}];
    let mut total: i32(0..={n * HIGH}) = 0;
    for k in 0..{n} {{
        sizes[k] = exp_table(most - sums[k]);
        total = total + sizes[k];
    }}
    let safe: i32(1..={n * HIGH}) = i32_max(total, 1);
    let mut result_parts: [i32(0..=1000); {n}] = [0; {n}];
    for k in 0..{n} {{
        result_parts[k] = share(sizes[k], safe);
    }}
    return Answer {{ letter: best, thousandths: result_parts }};
}}
"""


def fit(value, bits):
    """What remains of a number when it is kept in fewer bits: it starts again from the other end."""
    half = 2 ** (bits - 1)
    return (value + half) % (2 * half) - half


def overflow(q, x, letter):
    """Repeat the network with sums of 16 bits, and save the sum that goes farthest outside them."""
    first = x @ q["W1"].T + q["B1"]
    hidden = np.minimum(np.maximum(fit(first, 16), 0) // SHRINK, HIGH)
    changed = int((fit(hidden @ q["W2"].T + q["B2"], 16).argmax(1) != letter).sum())
    n, j = np.unravel_index(first.argmax(), first.shape)
    steps = np.cumsum(np.concatenate([q["B1"][j:j + 1], x[n] * q["W1"][j]]))
    return {"letters": len(x), "letters_changed_with_16_bit_sums": changed, "sum": steps.tolist(), "sum_in_16_bits": fit(steps, 16).tolist()}


def main():
    model = final_model()
    q = whole_numbers(model)
    (ROOT / "cascabel" / "letters.cas").write_text(program(q), encoding="utf-8", newline="\n")
    X = np.concatenate([read_all()[0], read_live(ROOT / "data" / "short_test.csv")[0]])
    decimal = predict(model, X)
    letter, thousandths = calculate(q, to_inputs(X))
    result = overflow(q, to_inputs(X), letter)
    (ROOT / "experiments" / "overflow.json").write_text(json.dumps(result) + "\n", encoding="utf-8", newline="\n")
    print(f"With sums of 16 bits, {result['letters_changed_with_16_bit_sums']} letters change.")
    print(f"Same letter: {(letter == decimal.argmax(1)).sum()} of {len(X)}. Largest difference of probability: {abs(thousandths / 1000 - decimal).max():.4f}")


if __name__ == "__main__":
    main()
