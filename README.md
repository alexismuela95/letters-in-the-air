# Letters in the Air

I write a letter in the air with a small board in the hand, and a neural network inside the board guesses which one it is. It does not need internet or a computer. A second version of the network answers 3.5 times faster on the same board and keeps its numbers in half the memory.

![The board on the breadboard, with the motion sensor on the right. The screen shows a moment of the live test: it asks for an L, and the previous answer was V with 99%](images/board.jpg)

*The board during the live test, on letter 36 of 40. The motion sensor is on the right.*

I built the complete path: the circuit, the recordings, the network and its training, and the program of the board. The network uses only NumPy, without a machine learning library, so each calculation can be read in [`network.py`](network.py).

## Try the network

[![The demo: a letter is drawn, the small screen shows the percentage of each letter, and the neurons change](images/demo.gif)](https://alexismuela95.github.io/letters-in-the-air/demo/)

**[Open the demo](https://alexismuela95.github.io/letters-in-the-air/demo/)** on a computer or a phone. It also works without internet: download the repository and open [`demo/index.html`](demo/index.html).

- **Draw a letter** with the mouse or a finger. The small screen repeats the drawing and shows the percentage of O, L, V and Z.
- **See the 40 tests of the board,** with the real movements and the network that the board had that day.

A drawing has no acceleration or rotation, so the first option uses another network, which learned only shapes. Its result does not measure the board.

## How the network works

![A movement becomes 120 numbers, then 32 neurons, then the probability of each letter](images/how-it-works.png)

1. **The movement becomes 120 numbers.** The sensor measures three accelerations and three rotations during two seconds. They are averaged in 20 steps.
2. **Each neuron combines the 120 numbers.** It multiplies each one by a weight and adds them. If the result is negative, the neuron stays at zero.
3. **The four outputs combine the 32 neurons** in the same way. The last step converts them into percentages that add up to 100.

The network has 4,004 numbers in total. Before learning, almost all of them are random.

## How it learns

![The error decreases in 400 rounds: from 0 to 15 correct letters of 20. A Z goes from 23 to 100%](images/learning.png)

In each round, the network compares its answers with the correct letters. Backpropagation calculates how much each number contributed to the error, and each one changes a little in the direction that reduces it.

The two lines show the main problem of this project. The error with the letters used to learn is almost zero, but the error with new letters stops decreasing. **The network memorized part of my recordings, and it needs more variety.**

## A faster version for the same board

The board has a small processor, and I wanted to know how much more it could do. Three versions of the same network were measured on the board with 212 recorded letters.

![Time and memory of the three versions. Normal with decimals: 149 microseconds and 16,976 bytes. Whole numbers: 193 and 8,788. Whole numbers, 8 at a time: 43 and 8,788](images/faster.png)

1. **Decimals.** This is the normal version.
2. **Whole numbers.** The inputs and the weights were converted to whole numbers. They need half the memory, but the calculation was slower.
3. **Whole numbers, 8 at a time.** The processor of this board, the ESP32-S3, has instructions that multiply 8 pairs of whole numbers at once. The normal program does not use them.

![A neuron has 120 products. The normal way does 1 at a time, in 120 steps. The vector way does 8 at a time, in 15 steps](images/eight-at-a-time.png)

The three versions gave the same letter in the 212 recordings. The program of the board uses the third one. All the measurements are in [Experiments](docs/experiments.md#three-versions-of-the-network).

### The problem of whole numbers

A whole number has a maximum. When a sum exceeds it, the processor does not show an error and continues with a wrong number. This network needs sums of 32 bits. The figure shows the result of keeping them in 16 bits.

![The correct sum of a neuron reaches 1.4 million. In 16 bits it stays between -32,768 and 32,767. 164 of 212 letters change](images/overflow.png)

To avoid this, I made [Cascabel](cascabel/README.md), a small language that checks the calculation before the program is loaded on the board. It verifies that every sum fits, for any value of the sensor and not only for my recordings. The version of 16 bits is rejected.

### When it is useful

![Three ways to use the same network. Normal: 149 microseconds, without this risk. Only fast: 43 microseconds, but a sum can overflow without notice. Fast with Cascabel: 43 microseconds, with the sums checked](images/three-ways.png)

For four letters, the normal version is enough: a letter takes two seconds to write, and the difference is 0.1 milliseconds. The fast version with Cascabel makes more sense in two cases:

- **A larger network,** with more letters or more neurons, on the same board.
- **A sensor that works alone in the field.** Nobody is there to notice a wrong number, so it is better to find the error before the installation.

These two cases have not been tested yet.

## Tests

![The 40 letters of the live test as small screens, with the answer and its percentage. 21 are correct](images/screens.png)

The first network learned with recordings of one day. Three days later, the board asked for 40 letters, without repeating any attempt.

| Test | Correct |
|---|--:|
| 20 letters of the same day, not used to learn | 15 of 20 |
| **Live test on the board, three days later** | **21 of 40** |
| By chance | 10 of 40 |
| New network with 200 letters, short test on the board | 7 of 12 |

- **Another day is much more difficult.** I wrote shorter letters, and the network had not seen them.
- **More days help.** With 80 more recordings from the same evening, a new network recognized 68 % of the live test on the computer. A network that learned only from another day recognizes between 50 and 58 %.
- **I also tested ideas that did not work,** such as to correct the tilt of the hand or to clean the movement with a second network. They are in [Experiments](docs/experiments.md), with the limitations.

After these tests I trained the network that is now in the program with the 200 letters of the three sessions. I planned another 40 letters and stopped at 12, on the same evening as part of its examples. It is a very small test, and it does not show an improvement by itself.

![Twelve letters of the short test: 7 correct. Two L look like a Z, with the previous movement of the hand](images/short-test.png)

**The drawings show the next thing to correct.** Two L were read as Z. The board also recorded how the hand moved to the start of the letter, and that is the probable cause. The recording should start with the letter and not with the button.

## Hardware

- **The limits are in the measurement:** loose breadboard cables, a sensor that drifts, and a hand that never holds the board in the same way.
- **The screen of the board draws the movement** and shows the four percentages, like the demo.

## Build it

| Part | Detail |
|---|---|
| Board | Heltec WiFi LoRa 32 V3 (ESP32-S3) |
| Sensor | GY-521: SDA to GPIO 2, SCL to GPIO 4, VCC to 3V3, GND to GND. AD0 can go to 3V3 or stay free |
| Library | [heltec_esp32_lora_v3](https://github.com/ropg/heltec_esp32_lora_v3) |
| Program | [`firmware/letters`](firmware/letters/letters.ino) |

The LoRa radio is not used. Connect the antenna anyway before supplying power to the board.

The program has three modes, `GUESS`, `TEST` and `RECORD`. To record your own letters, change `MODE` to `RECORD`, save the text that arrives through USB, and convert it:

```bash
python record.py serial.txt data/my_recordings.csv
```

## Repeat the results

It needs Python 3.10 or later.

```bash
pip install -r requirements.txt
python network.py                      # trains the network and writes model.h
python experiments/evaluate.py         # compares the methods, about 30 seconds
python experiments/live.py             # repeats the live test with the 40 saved letters
python experiments/cleaning.py         # compares the cleaning methods, about one minute
python experiments/sessions.py         # compares the three sessions, less than a minute
python experiments/export_cascabel.py  # writes the network in Cascabel and compares its answers
python experiments/fast_network.py     # compares the networks of 16 and 8 bits, less than a minute
python experiments/export_demo.py      # prepares the networks of the demo
python -m pytest
```

Author: [Alexis Muela](https://github.com/alexismuela95). Code under the [MIT License](LICENSE). The folder [`cascabel`](cascabel) uses the [Apache License 2.0](cascabel/LICENSE).
