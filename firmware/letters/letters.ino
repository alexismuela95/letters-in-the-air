// Letters in the air: write a letter with the board in the hand, and a neural network guesses it.
//
// Board: Heltec WiFi LoRa 32 V3 (ESP32-S3). Sensor: GY-521 (accelerometer and gyroscope).
// Wiring: SDA to GPIO 2, SCL to GPIO 4, VCC to 3V3, GND to GND.
//
// One click records two seconds, 100 readings per second. The readings are averaged in 20 steps
// of 0.1 s. With 6 signals in each step, a movement becomes 120 numbers.
//
// GUESS:  the network guesses the letter and sends "GUESS,<letter>,<probability>,<microseconds>".
// TEST:   asks for 40 letters in a mixed order, counts the correct answers and sends
//         "TEST,<asked>,<answer>,<probability>,<microseconds>" and the movement.
// RECORD: asks for each letter 20 times. The progress survives a restart of the board.
//
// TEST and RECORD send "START,<ax>,<ay>,<az>", the acceleration in g before the movement, which shows how
// the board was held, and then "M,<letter>,<120 numbers>". Two clicks delete the last one.
// Send "r" through USB to start again from the first letter.
#define GUESS 0
#define TEST 1
#define RECORD 2
#define MODE GUESS

// 1: the whole numbers that Cascabel verified, calculated 8 at a time (fast.h). 0: the decimal network.
#define CASCABEL 1

#include <heltec_unofficial.h>
#include <Wire.h>
#if MODE != GUESS
#include <Preferences.h>
#endif
#if MODE != RECORD
#include "network.h"
#include "whole.h"
#include "fast.h"
float probability[OUTPUTS];
bool has_answer = false;
#endif

uint8_t SENSOR = 0x69;  // 0x69 with AD0 to 3V3, 0x68 with AD0 to GND or not connected
static const int SDA_PIN = 2, SCL_PIN = 4;
static const int STEPS = 20, READINGS = 10, SIGNALS = 6, NUMBERS = STEPS * SIGNALS;

float drift[3] = {0, 0, 0};  // what the gyroscope shows when it does not move
float movement[NUMBERS];
bool sensor_ready = false;
#if MODE == RECORD
static const char ORDER[] = "OOOOOOOOOOOOOOOOOOOOLLLLLLLLLLLLLLLLLLLLVVVVVVVVVVVVVVVVVVVVZZZZZZZZZZZZZZZZZZZZ";
#elif MODE == TEST
static const char ORDER[] = "OLVZVOZLZVLOLZOVOVLZZLOVLOZVVZOLOZVLVLZO";
#endif
#if MODE != GUESS
static const int TOTAL = sizeof(ORDER) - 1;
int recorded = 0;
uint8_t right[TOTAL];  // TEST: 1 if the answer was correct
Preferences progress;

void save_progress() {
  progress.putInt("recorded", recorded);
  progress.putBytes("right", right, TOTAL);
}

int count_right() {
  int n = 0;
  for (int i = 0; i < recorded; i++) n += right[i];
  return n;
}
#endif
float start[3];  // acceleration before the movement

bool read_register(uint8_t address, uint8_t *data, uint8_t size) {
  Wire1.beginTransmission(SENSOR);
  Wire1.write(address);
  if (Wire1.endTransmission(false) != 0) return false;
  if (Wire1.requestFrom(SENSOR, size) != size) return false;
  for (uint8_t i = 0; i < size; i++) data[i] = Wire1.read();
  return true;
}

void write_register(uint8_t address, uint8_t value) {
  Wire1.beginTransmission(SENSOR);
  Wire1.write(address);
  Wire1.write(value);
  Wire1.endTransmission();
}

bool start_sensor() {
  Wire1.begin(SDA_PIN, SCL_PIN, 100000);  // 400 kHz produced failed readings with breadboard cables
  delay(50);
  uint8_t name = 0;
  if (!read_register(0x75, &name, 1)) {
    SENSOR ^= 1;  // the AD0 cable changes the address: try the other one
    if (!read_register(0x75, &name, 1)) return false;
  }
  write_register(0x6B, 0x00);  // wake up
  delay(10);
  write_register(0x1B, 0x08);  // gyroscope: 500 degrees per second
  write_register(0x1C, 0x08);  // accelerometer: 4 g
  write_register(0x1A, 0x02);  // internal filter: about 92 Hz
  return true;
}

// Acceleration in g and rotation in degrees per second.
bool read_sensor(float a[3], float g[3]) {
  uint8_t b[14];
  if (!read_register(0x3B, b, 14)) return false;
  for (int i = 0; i < 3; i++) {
    a[i] = (int16_t)((b[2 * i] << 8) | b[2 * i + 1]) / 8192.0f;
    g[i] = (int16_t)((b[8 + 2 * i] << 8) | b[9 + 2 * i]) / 65.5f - drift[i];
  }
  return true;
}

void show(const String &top, const String &large, const String &below, const String &bottom) {
  display.clear();
  display.setFont(ArialMT_Plain_10);
  display.drawString(0, 0, top);
  display.setFont(ArialMT_Plain_24);
  display.drawString(0, 12, large);
  display.setFont(ArialMT_Plain_10);
  display.drawString(0, 40, below);
  display.drawString(0, 52, bottom);
  display.display();
}

// Measures the drift of the gyroscope. If the board moves, the measurement is repeated.
bool calibrate() {
  int n = 0;
  for (int attempt = 1; attempt <= 20; attempt++) {
    show("Calibration", "Wait...", "Do not move the board", attempt > 1 ? "It moved: again" : "");
    float sum[3] = {0, 0, 0}, low[3] = {1e9, 1e9, 1e9}, high[3] = {-1e9, -1e9, -1e9}, a[3], g[3];
    drift[0] = drift[1] = drift[2] = 0;
    n = 0;
    for (int i = 0; i < 200; i++) {
      if (read_sensor(a, g)) {
        for (int k = 0; k < 3; k++) {
          sum[k] += g[k];
          low[k] = min(low[k], g[k]);
          high[k] = max(high[k], g[k]);
        }
        n++;
      }
      delay(5);
    }
    float range = max(high[0] - low[0], max(high[1] - low[1], high[2] - low[2]));
    if (n > 150 && range < 8.0f) {
      for (int k = 0; k < 3; k++) drift[k] = sum[k] / n;
      return true;
    }
  }
  if (n > 150) show("Calibration", "It moved", "Leave the board still", "");
  else show("GY-521", "No readings", "SDA 2, SCL 4", "Check the cables");
  delay(2000);
  return false;
}

// The initial acceleration is subtracted, so that the position of the hand matters less.
// The rotation is divided by 100, to have a size similar to the acceleration.
bool record_movement() {
  float a[3], g[3];
  if (!read_sensor(start, g)) return false;
  for (int s = 0; s < STEPS; s++) {
    float sum[SIGNALS] = {0, 0, 0, 0, 0, 0};
    for (int r = 0; r < READINGS; r++) {
      uint32_t begin = millis();
      if (!read_sensor(a, g)) return false;
      for (int k = 0; k < 3; k++) {
        sum[k] += a[k] - start[k];
        sum[3 + k] += g[k] / 100.0f;
      }
      while (millis() - begin < 10) {}
    }
    for (int k = 0; k < SIGNALS; k++) movement[s * SIGNALS + k] = sum[k] / READINGS;
    display.fillRect(0, 62, (s + 1) * 128 / STEPS, 2);
    display.display();
  }
  return true;
}

#if MODE != RECORD
// Left: the path that the rotation draws. Right: the probability of each letter.
void show_answer() {
  float x[STEPS + 1] = {0}, y[STEPS + 1] = {0}, low_x = 0, high_x = 0, low_y = 0, high_y = 0;
  for (int s = 0; s < STEPS; s++) {
    x[s + 1] = x[s] + movement[s * SIGNALS + 5];
    y[s + 1] = y[s] - movement[s * SIGNALS + 4];  // the rows of the screen grow downwards
    low_x = min(low_x, x[s + 1]);
    high_x = max(high_x, x[s + 1]);
    low_y = min(low_y, y[s + 1]);
    high_y = max(high_y, y[s + 1]);
  }
  float scale = 56 / max(max(high_x - low_x, high_y - low_y), 0.001f);
  int px[STEPS + 1], py[STEPS + 1];
  for (int s = 0; s <= STEPS; s++) {
    px[s] = lroundf(30 + (x[s] - (low_x + high_x) / 2) * scale);
    py[s] = lroundf(31 + (y[s] - (low_y + high_y) / 2) * scale);
  }
  display.clear();
  for (int s = 0; s < STEPS; s++) {
    display.drawLine(px[s], py[s], px[s + 1], py[s + 1]);
    display.drawLine(px[s] + 1, py[s], px[s + 1] + 1, py[s + 1]);
  }
  display.setFont(ArialMT_Plain_10);
  for (int k = 0; k < OUTPUTS; k++) {
    display.setTextAlignment(TEXT_ALIGN_LEFT);
    display.drawString(66, 1 + 16 * k, String(LETTERS[k]));
    display.fillRect(77, 4 + 16 * k, 1 + lroundf(21 * probability[k]), 8);
    display.setTextAlignment(TEXT_ALIGN_RIGHT);
    display.drawString(127, 1 + 16 * k, String((int)lroundf(probability[k] * 100)) + "%");
  }
  display.setTextAlignment(TEXT_ALIGN_LEFT);
  display.display();
}
#endif

void show_state() {
  if (!sensor_ready) {
    show("GY-521", "No sensor", "SDA 2, SCL 4", "Check the cables");
    return;
  }
#if MODE == RECORD
  if (recorded >= TOTAL) show("Recording", "Ready", "All the examples", "");
  else show("Recording " + String(recorded + 1) + " of " + String(TOTAL), String("Write ") + ORDER[recorded],
            "1 click: start (2 s)", "2 clicks: delete the last");
#elif MODE == TEST
  String score = String(count_right()) + " of " + String(recorded);
  if (recorded >= TOTAL) show("Test ready. Correct:", score, "", "");
  else show("Test " + String(recorded + 1) + " of " + String(TOTAL) + "   Right " + String(count_right()),
            String("Write ") + ORDER[recorded], "1 click: start (2 s)", "2 clicks: delete the last");
#else
  if (has_answer) show_answer();
  else show("Letters in the air", LETTERS, "Write one of them", "1 click: start (2 s)");
#endif
}

void setup() {
  heltec_ve(true);
  delay(50);
  heltec_setup();
#if MODE != GUESS
  progress.begin(MODE == TEST ? "test" : "recording");
  recorded = min((int)progress.getInt("recorded", 0), TOTAL);
  progress.getBytes("right", right, TOTAL);
#endif
  sensor_ready = start_sensor() && calibrate();
  show_state();
}

void loop() {
  heltec_loop();
#if MODE != GUESS
  if (Serial.available() && Serial.read() == 'r') {
    recorded = 0;
    save_progress();
    Serial.println("RESTART");
    show_state();
  }
#endif
  if (!sensor_ready) {
    delay(1000);
    sensor_ready = start_sensor() && calibrate();
    show_state();
    return;
  }
  if (button.isSingleClick()) {
#if MODE != GUESS
    if (recorded >= TOTAL) return;
    show("", String("Write ") + ORDER[recorded], "", "");
#else
    show("", "Write!", "", "");
#endif
    if (!record_movement()) {
      sensor_ready = false;
      show_state();
      return;
    }
#if MODE != RECORD
    uint32_t begin = micros();
    int k = CASCABEL ? guess_fast(movement, probability) : guess(movement, probability);
    uint32_t duration = micros() - begin;
    has_answer = true;
#endif
#if MODE == GUESS
    Serial.printf("GUESS,%c,%.3f,%lu\n", LETTERS[k], probability[k], (unsigned long)duration);
#else
#if MODE == TEST
    right[recorded] = LETTERS[k] == ORDER[recorded];
    Serial.printf("TEST,%c,%c,%.3f,%lu\n", ORDER[recorded], LETTERS[k], probability[k], (unsigned long)duration);
#endif
    Serial.printf("START,%.3f,%.3f,%.3f\n", start[0], start[1], start[2]);
    Serial.printf("M,%c", ORDER[recorded]);
    for (int i = 0; i < NUMBERS; i++) Serial.printf(",%.3f", movement[i]);
    Serial.println();
    recorded++;
    save_progress();
#if MODE == TEST
    show_answer();
    delay(2500);
#endif
#endif
    show_state();
  }
#if MODE != GUESS
  if (button.isDoubleClick() && recorded > 0) {
    recorded--;
    save_progress();
    Serial.println("DELETE");
    show_state();
  }
#endif
}
