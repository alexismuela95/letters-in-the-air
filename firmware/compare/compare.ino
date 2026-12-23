// Compares the decimal network with the one written in Cascabel, on the same board and with the same letters.
//
// Send "c" through USB. It answers "NET,<letter>,<decimal letter>,<whole letter>,<decimal microseconds>,
// <whole microseconds>,<4 decimal probabilities>,<4 whole probabilities>" for each saved letter.
//
// experiments/compare_board.py prepares movements.h, copies the two networks here and reads the answers.
#include "network.h"
#include "whole.h"
#include "movements.h"

static const int REPEATS = 20;

void compare() {
  for (int n = 0; n < MOVEMENTS; n++) {
    float probability[OUTPUTS];
    int decimal = 0;
    uint32_t begin = micros();
    for (int r = 0; r < REPEATS; r++) decimal = guess(MOVEMENT[n], probability);
    uint32_t decimal_time = micros() - begin;

    float whole_probability[OUTPUTS];
    int whole = 0;
    begin = micros();
    for (int r = 0; r < REPEATS; r++) whole = guess_cascabel(MOVEMENT[n], whole_probability);
    uint32_t whole_time = micros() - begin;

    Serial.printf("NET,%d,%d,%d,%.2f,%.2f", n, decimal, whole, decimal_time / (float)REPEATS, whole_time / (float)REPEATS);
    for (int k = 0; k < OUTPUTS; k++) Serial.printf(",%.5f", probability[k]);
    for (int k = 0; k < OUTPUTS; k++) Serial.printf(",%ld", lroundf(whole_probability[k] * 1000));
    Serial.println();
  }
  Serial.printf("SIZE,%u,%u\n", (unsigned)(sizeof(MEAN) + sizeof(SPREAD) + sizeof(W_HIDDEN) + sizeof(B_HIDDEN) + sizeof(W_OUTPUT) + sizeof(B_OUTPUT)),
                (unsigned)(sizeof(HIDDEN_WEIGHTS) + sizeof(HIDDEN_BIAS) + sizeof(OUTPUT_WEIGHTS) + sizeof(OUTPUT_BIAS) + sizeof(EXP_VALUES)));
}

void setup() { Serial.begin(115200); }

void loop() {
  if (Serial.available() && Serial.read() == 'c') compare();
}
