// The network that runs on the board: 120 inputs -> 32 neurons (ReLU) -> one probability per letter.
#pragma once
#include <math.h>
#include "model.h"

// Returns the position of the most probable letter in LETTERS.
static int guess(const float movement[INPUTS], float probability[OUTPUTS]) {
  float x[INPUTS], hidden[NEURONS];
  for (int i = 0; i < INPUTS; i++) x[i] = (movement[i] - MEAN[i]) / SPREAD[i];
  for (int j = 0; j < NEURONS; j++) {
    float sum = B_HIDDEN[j];
    for (int i = 0; i < INPUTS; i++) sum += W_HIDDEN[j][i] * x[i];
    hidden[j] = sum > 0 ? sum : 0;
  }
  float highest = -1e30f, total = 0;
  for (int k = 0; k < OUTPUTS; k++) {
    float sum = B_OUTPUT[k];
    for (int j = 0; j < NEURONS; j++) sum += W_OUTPUT[k][j] * hidden[j];
    probability[k] = sum;
    if (sum > highest) highest = sum;
  }
  int best = 0;
  for (int k = 0; k < OUTPUTS; k++) {
    probability[k] = expf(probability[k] - highest);
    total += probability[k];
  }
  for (int k = 0; k < OUTPUTS; k++) {
    probability[k] /= total;
    if (probability[k] > probability[best]) best = k;
  }
  return best;
}
