"""8-bit quantized network (guess_fast8) and comparison against decimal and int16 networks.

Usage: python experiments/fast_network.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]

import numpy as np

from export_cascabel import calculate, to_inputs, whole_numbers
from live import read_live
from network import LETTERS, NEURONS, SIGNALS, STEPS, final_model, predict, read_all

INPUTS = STEPS * SIGNALS  # 120
PADDED_INPUTS = 128       # 8 groups of 16 int8 elements for ee.vmulas.s8.accx
TOP = 127
HIGH = 32767
TABLE = 177
DEFAULT_UNIT_X = 32
DEFAULT_SHRINK1 = 256


def dot_grouped(a, b, group_size):
    """Simulate 128-bit grouped dot products (8 x int16 or 16 x int8 per instruction)."""
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    assert a.shape[-1] == b.shape[-1] and a.shape[-1] % group_size == 0
    groups = a.shape[-1] // group_size
    if a.ndim == 1 and b.ndim == 1:
        acc = np.int64(0)
        for g in range(groups):
            s = slice(g * group_size, (g + 1) * group_size)
            acc += np.sum(a[s] * b[s])
        return acc
    # Batched: b is (N, D), a is (M, D) -> returns (N, M)
    acc = np.zeros((b.shape[0], a.shape[0]), dtype=np.int64)
    for g in range(groups):
        s = slice(g * group_size, (g + 1) * group_size)
        acc += b[:, s] @ a[:, s].T
    return acc


def fast8_numbers(model, unit_x=DEFAULT_UNIT_X, shrink1=DEFAULT_SHRINK1):
    """Quantize weights, biases, and exp table for the 8-bit SIMD network."""
    s1 = TOP / abs(model["W1"]).max()
    s2 = TOP / abs(model["W2"]).max()
    first = model["spread"][0] * unit_x * s1
    output_s = first / shrink1 * s2
    step = max(1, round(output_s / 16))
    near = lambda v: np.round(v).astype(np.int64)

    w1 = near(model["W1"] * s1)
    w1_pad = np.zeros((NEURONS, PADDED_INPUTS), dtype=np.int64)
    w1_pad[:, :INPUTS] = w1

    return {
        "W1": w1,
        "W1_PAD": w1_pad,
        "B1": near(model["B1"] * first),
        "W2": near(model["W2"] * s2),
        "B2": near(model["B2"] * output_s),
        "EXP": near(HIGH * np.exp(-np.arange(TABLE) * step / output_s)),
        "STEP": int(step),
        "UNIT_X": int(unit_x),
        "SHRINK1": int(shrink1),
    }


def to_inputs8(movements, unit_x=DEFAULT_UNIT_X):
    """Convert float movements to int8 [-127, 127] with round-half-away-from-zero."""
    x = np.asarray(movements, dtype=np.float32) * unit_x
    return np.clip(np.sign(x) * np.floor(np.abs(x) + 0.5), -TOP, TOP).astype(np.int64)


def pad_inputs8(x8):
    """Pad (N, 120) int8 inputs with 8 trailing zeros to (N, 128)."""
    out = np.zeros((x8.shape[0], PADDED_INPUTS), dtype=np.int64)
    out[:, :INPUTS] = x8
    return out


def calculate8(q8, x8):
    """Run the 8-bit network in Python, matching guess_fast8 in C++."""
    x_pad = pad_inputs8(x8)
    hidden = np.minimum(np.maximum(dot_grouped(q8["W1_PAD"], x_pad, 16) + q8["B1"], 0) // q8["SHRINK1"], TOP)
    output = dot_grouped(q8["W2"], hidden, 16) + q8["B2"]
    letter = output.argmax(1)
    below = np.minimum(output.max(1, keepdims=True) - output, (TABLE - 1) * q8["STEP"] - 1)
    place, part = below // q8["STEP"], below % q8["STEP"]
    high, low = q8["EXP"][place], q8["EXP"][place + 1]
    size = high - (high - low) * part // q8["STEP"]
    return letter, size * 1000 // size.sum(1, keepdims=True)


def check_bounds8(q8):
    """Prove worst-case bounds for every sum in guess_fast8 fit in signed 32-bit."""
    b1 = int(abs(q8["B1"]).max())
    b2 = int(abs(q8["B2"]).max())
    max_prod = TOP * TOP  # 127 * 127 = 16129
    top1 = b1 + INPUTS * max_prod
    top2 = b2 + NEURONS * max_prod
    max_below = 2 * top2
    assert max(top1, max_below) < 2**31
    return {"b1": b1, "b2": b2, "top1": top1, "top2": top2, "max_below": max_below}


def main():
    model = final_model()
    X_train, _ = read_all()
    X_short, _, _ = read_live(ROOT / "data" / "short_test.csv")
    X_all = np.concatenate([X_train, X_short])

    dec_all = predict(model, X_all)
    q16 = whole_numbers(model)
    l16, th16 = calculate(q16, to_inputs(X_all))

    rng = np.random.default_rng(42)
    idx = rng.integers(0, len(X_all), size=10000)
    X_noisy_05 = X_all[idx] + rng.normal(0, 0.05, size=(10000, INPUTS)).astype(np.float32)
    X_noisy_10 = X_all[idx] + rng.normal(0, 0.10, size=(10000, INPUTS)).astype(np.float32)
    dec_n05 = predict(model, X_noisy_05)
    dec_n10 = predict(model, X_noisy_10)
    l16_n05, _ = calculate(q16, to_inputs(X_noisy_05))
    l16_n10, _ = calculate(q16, to_inputs(X_noisy_10))

    print(f"Training data (200): max(|X|) = {np.abs(X_train).max():.4f}")
    print(f"int16: 212={(l16 == dec_all.argmax(1)).sum()}/212, max_diff={abs(th16 / 1000 - dec_all).max():.4f}, "
          f"noisy(0.05)={(l16_n05 == dec_n05.argmax(1)).sum()}/10000, "
          f"noisy(0.10)={(l16_n10 == dec_n10.argmax(1)).sum()}/10000")

    print("\nScale exploration (chosen on training data):")
    for unit_x in (16, 24, 28, 32, 48, 64):
        for shrink1 in (64, 128, 256, 355, 512):
            q8 = fast8_numbers(model, unit_x=unit_x, shrink1=shrink1)
            l8, th8 = calculate8(q8, to_inputs8(X_all, unit_x=unit_x))
            l8_n05, _ = calculate8(q8, to_inputs8(X_noisy_05, unit_x=unit_x))
            l8_n10, _ = calculate8(q8, to_inputs8(X_noisy_10, unit_x=unit_x))
            same_212 = int((l8 == dec_all.argmax(1)).sum())
            diff_212 = float(abs(th8 / 1000 - dec_all).max())
            same_05 = int((l8_n05 == dec_n05.argmax(1)).sum())
            same_10 = int((l8_n10 == dec_n10.argmax(1)).sum())
            print(f"  unit_x={unit_x:2d}, shrink1={shrink1:3d}, step={q8['STEP']:3d}: "
                  f"212={same_212}/212, max_diff={diff_212:.4f}, "
                  f"noisy(0.05)={same_05}/10000, noisy(0.10)={same_10}/10000")

    q8 = fast8_numbers(model)
    bounds = check_bounds8(q8)
    print("\nChosen 8-bit config (unit_x=32, shrink1=256):")
    print("  Bounds:", bounds)
    if len(sys.argv) == 2 and sys.argv[1] == "--write":
        write_fast8(q8, ROOT / "firmware" / "compare" / "fast8.h")
        print("Wrote firmware/compare/fast8.h")


def write_fast8(q8, path):
    """Write the 8-bit network for the board."""
    row = lambda v: ", ".join(map(str, v))
    table = lambda m: "{\n" + ",\n".join("  {" + row(r) + "}" for r in m) + "\n}"
    text = f"""// The network with 8-bit numbers: 16 products at a time. Written by experiments/fast_network.py. Do not edit.
#pragma once
#include "fast.h"

static const int32_t FAST8_UNIT_X = {q8["UNIT_X"]};
static const int32_t FAST8_SHRINK1 = {q8["SHRINK1"]};
static const int32_t FAST8_STEP = {q8["STEP"]};

alignas(16) static const int8_t FAST8_HIDDEN_WEIGHTS[32][128] = {table(q8["W1_PAD"])};
static const int32_t FAST8_HIDDEN_BIAS[32] = {{{row(q8["B1"])}}};
alignas(16) static const int8_t FAST8_OUTPUT_WEIGHTS[4][32] = {table(q8["W2"])};
static const int32_t FAST8_OUTPUT_BIAS[4] = {{{row(q8["B2"])}}};
static const int32_t FAST8_EXP_VALUES[177] = {{{row(q8["EXP"])}}};

static inline int8_t to_whole8(float value) {{
  float v = value * FAST8_UNIT_X;
  if (v > 127) v = 127;
  if (!(v >= -127)) v = -127;
  return (int8_t)(v < 0 ? v - 0.5f : v + 0.5f);
}}

template <int GROUPS>
static inline int32_t dot_s8(const int8_t *a, const int8_t *b) {{
  int32_t sum;
#if defined(__XTENSA__)
  asm volatile(
    "ee.zero.accx\\n"
    ".rept %c[n]\\n"
    "ee.vld.128.ip q0, %[a], 16\\n"
    "ee.vld.128.ip q1, %[b], 16\\n"
    "ee.vmulas.s8.accx q0, q1\\n"
    ".endr\\n"
    "rur.accx_0 %[s]\\n"
    : [a] "+r"(a), [b] "+r"(b), [s] "=r"(sum)
    : [n] "i"(GROUPS)
    : "memory");
#else
  sum = 0;
  for (int i = 0; i < GROUPS * 16; i++) sum += (int32_t)a[i] * (int32_t)b[i];
#endif
  return sum;
}}

static inline int32_t exp_table8(int32_t below) {{
  int32_t limited = i32_min(below, 176 * FAST8_STEP - 1);
  int32_t place = limited / FAST8_STEP;
  int32_t part = limited % FAST8_STEP;
  int32_t high = FAST8_EXP_VALUES[place];
  int32_t low = FAST8_EXP_VALUES[place + 1];
  return i32_clamp(high - ((high - low) * part) / FAST8_STEP, 0, 32767);
}}

static int guess_fast8(const float *movement, float *probability) {{
  alignas(16) int8_t x[128];
  for (int i = 0; i < 120; i++) x[i] = to_whole8(movement[i]);
  for (int i = 120; i < 128; i++) x[i] = 0;

  alignas(16) int8_t h[32];
  for (int j = 0; j < 32; j++) {{
    int32_t sum = FAST8_HIDDEN_BIAS[j] + dot_s8<8>(FAST8_HIDDEN_WEIGHTS[j], x);
    h[j] = static_cast<int8_t>(i32_min(i32_max(sum, 0) / FAST8_SHRINK1, 127));
  }}

  int32_t sums[4];
  for (int k = 0; k < 4; k++) {{
    sums[k] = FAST8_OUTPUT_BIAS[k] + dot_s8<2>(FAST8_OUTPUT_WEIGHTS[k], h);
  }}

  uint8_t best = 0;
  int32_t most = sums[0];
  for (int k = 1; k < 4; k++) {{
    if (sums[k] > most) {{
      most = sums[k];
      best = static_cast<uint8_t>(k);
    }}
  }}

  int32_t sizes[4];
  int32_t total = 0;
  for (int k = 0; k < 4; k++) {{
    sizes[k] = exp_table8(most - sums[k]);
    total += sizes[k];
  }}

  int32_t safe = i32_max(total, 1);
  for (int k = 0; k < 4; k++) {{
    probability[k] = share(sizes[k], safe) / 1000.0f;
  }}
  return best;
}}
"""
    Path(path).write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
