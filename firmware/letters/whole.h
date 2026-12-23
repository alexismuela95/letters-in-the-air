// Connects the board with the network written in Cascabel, which works with whole numbers.
#pragma once
#include "network_whole.h"

// 1 g or 100 degrees per second = 1024. Rounds to the nearest number; lroundf() was much slower on this board.
// The result is always between -8192 and 8192, as letters.cas requires, also if the value is not a number.
static inline int16_t to_whole(float value) {
  float v = value * 1024;
  if (v > 8192) v = 8192;
  if (!(v >= -8192)) v = -8192;
  return (int16_t)(v < 0 ? v - 0.5f : v + 0.5f);
}

// Same use as guess() in network.h.
static int guess_cascabel(const float *movement, float *probability) {
  CascabelArray<int16_t, 120> x;
  for (int i = 0; i < 120; i++) x[i] = to_whole(movement[i]);
  Answer answer = guess_whole(x);
  for (int k = 0; k < 4; k++) probability[k] = answer.thousandths[k] / 1000.0f;
  return answer.letter;
}
