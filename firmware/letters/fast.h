// The same network as guess_whole(), with the vector instructions of the ESP32-S3: 8 products at a time.
//
// Cascabel verified that these sums fit in 32 bits. It does not see the instructions below:
// experiments/compare_board.py checks that they give exactly the same numbers on the board.
#pragma once
#include "whole.h"

static_assert(sizeof(HIDDEN_WEIGHTS[0]) == 15 * 16 && sizeof(OUTPUT_WEIGHTS[0]) == 4 * 16, "each row must have complete groups of 8");

// The vector instructions ignore the last 4 bits of the address, so the tables must start at a multiple of 16.
template <int GROUPS>
static inline int32_t dot_s16(const int16_t *a, const int16_t *b) {
  int32_t sum;
#if defined(__XTENSA__)
  asm volatile(
    "ee.zero.accx\n"
    ".rept %c[n]\n"
    "ee.vld.128.ip q0, %[a], 16\n"
    "ee.vld.128.ip q1, %[b], 16\n"
    "ee.vmulas.s16.accx q0, q1\n"
    ".endr\n"
    "rur.accx_0 %[s]\n"
    : [a] "+r"(a), [b] "+r"(b), [s] "=r"(sum)
    : [n] "i"(GROUPS)
    : "memory");
#else
  sum = 0;
  for (int i = 0; i < GROUPS * 8; i++) sum += (int32_t)a[i] * (int32_t)b[i];
#endif
  return sum;
}

static int guess_fast(const float *movement, float *probability) {
  alignas(16) int16_t x[120];
  for (int i = 0; i < 120; i++) x[i] = to_whole(movement[i]);

  alignas(16) int16_t h[32];
  for (int j = 0; j < 32; j++) {
    int32_t sum = HIDDEN_BIAS[j] + dot_s16<15>(HIDDEN_WEIGHTS[j].data, x);
    h[j] = static_cast<int16_t>(i32_min(i32_max(sum, 0) / 512, 32767));
  }

  int32_t sums[4];
  for (int k = 0; k < 4; k++) {
    sums[k] = OUTPUT_BIAS[k] + dot_s16<4>(OUTPUT_WEIGHTS[k].data, h);
  }

  uint8_t best = 0;
  int32_t most = sums[0];
  for (int k = 1; k < 4; k++) {
    if (sums[k] > most) {
      most = sums[k];
      best = static_cast<uint8_t>(k);
    }
  }

  int32_t sizes[4];
  int32_t total = 0;
  for (int k = 0; k < 4; k++) {
    sizes[k] = exp_table(most - sums[k]);
    total += sizes[k];
  }

  int32_t safe = i32_max(total, 1);
  for (int k = 0; k < 4; k++) {
    probability[k] = share(sizes[k], safe) / 1000.0f;
  }
  return best;
}
