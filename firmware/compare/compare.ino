// Compares the decimal, whole (int16), fast (int16 SIMD), and fast8 (int8 SIMD) networks on the same board.
//
// Send "c" through USB. For each saved letter it answers:
// "NET,<letter>,<dec letter>,<whole letter>,<fast letter>,<fast8 letter>,<dec us>,<whole us>,<fast us>,<fast8 us>,
//  <4 dec probs>,<4 whole thousandths>,<4 fast thousandths>,<4 fast8 thousandths>"
// Then: "SIZE,<dec bytes>,<whole bytes>,<fast bytes>,<fast8 bytes>"
//
// experiments/compare_board.py prepares movements.h, copies the networks here, and reads the answers.
#include "network.h"
#include "whole.h"
#include "fast.h"
#include "fast8.h"
#include "movements.h"

static const int REPEATS = 20;

void compare() {
  volatile int sink_letter = 0;
  volatile float sink_prob = 0.0f;

  for (int n = 0; n < MOVEMENTS; n++) {
    float probability[OUTPUTS];
    int decimal = 0;
    uint32_t begin = micros();
    for (int r = 0; r < REPEATS; r++) {
      decimal = guess(MOVEMENT[n], probability);
      sink_letter = decimal;
      sink_prob = probability[0];
    }
    uint32_t decimal_time = micros() - begin;

    float whole_probability[OUTPUTS];
    int whole = 0;
    begin = micros();
    for (int r = 0; r < REPEATS; r++) {
      whole = guess_cascabel(MOVEMENT[n], whole_probability);
      sink_letter = whole;
      sink_prob = whole_probability[0];
    }
    uint32_t whole_time = micros() - begin;

    float fast_probability[OUTPUTS];
    int fast = 0;
    begin = micros();
    for (int r = 0; r < REPEATS; r++) {
      fast = guess_fast(MOVEMENT[n], fast_probability);
      sink_letter = fast;
      sink_prob = fast_probability[0];
    }
    uint32_t fast_time = micros() - begin;

    float fast8_probability[OUTPUTS];
    int fast8 = 0;
    begin = micros();
    for (int r = 0; r < REPEATS; r++) {
      fast8 = guess_fast8(MOVEMENT[n], fast8_probability);
      sink_letter = fast8;
      sink_prob = fast8_probability[0];
    }
    uint32_t fast8_time = micros() - begin;

    Serial.printf("NET,%d,%d,%d,%d,%d,%.2f,%.2f,%.2f,%.2f",
                  n, decimal, whole, fast, fast8,
                  decimal_time / (float)REPEATS, whole_time / (float)REPEATS,
                  fast_time / (float)REPEATS, fast8_time / (float)REPEATS);
    for (int k = 0; k < OUTPUTS; k++) Serial.printf(",%.5f", probability[k]);
    for (int k = 0; k < OUTPUTS; k++) Serial.printf(",%ld", lroundf(whole_probability[k] * 1000));
    for (int k = 0; k < OUTPUTS; k++) Serial.printf(",%ld", lroundf(fast_probability[k] * 1000));
    for (int k = 0; k < OUTPUTS; k++) Serial.printf(",%ld", lroundf(fast8_probability[k] * 1000));
    Serial.println();
  }
  unsigned dec_bytes = (unsigned)(sizeof(MEAN) + sizeof(SPREAD) + sizeof(W_HIDDEN) + sizeof(B_HIDDEN) + sizeof(W_OUTPUT) + sizeof(B_OUTPUT));
  unsigned whole_bytes = (unsigned)(sizeof(HIDDEN_WEIGHTS) + sizeof(HIDDEN_BIAS) + sizeof(OUTPUT_WEIGHTS) + sizeof(OUTPUT_BIAS) + sizeof(EXP_VALUES));
  unsigned fast_bytes = (unsigned)(sizeof(HIDDEN_WEIGHTS) + sizeof(HIDDEN_BIAS) + sizeof(OUTPUT_WEIGHTS) + sizeof(OUTPUT_BIAS) + sizeof(EXP_VALUES));
  unsigned fast8_bytes = (unsigned)(sizeof(FAST8_HIDDEN_WEIGHTS) + sizeof(FAST8_HIDDEN_BIAS) + sizeof(FAST8_OUTPUT_WEIGHTS) + sizeof(FAST8_OUTPUT_BIAS) + sizeof(FAST8_EXP_VALUES));
  Serial.printf("ALIGNED,%d\n", ((uintptr_t)&HIDDEN_WEIGHTS % 16 == 0) && ((uintptr_t)&OUTPUT_WEIGHTS % 16 == 0));
  Serial.printf("SIZE,%u,%u,%u,%u\n", dec_bytes, whole_bytes, fast_bytes, fast8_bytes);
}

void setup() {
  Serial.begin(115200);
}

void loop() {
  if (Serial.available() && Serial.read() == 'c') compare();
}
