# Letters in the Air

I write a letter in the air with a small board in the hand, and a neural network inside the board guesses which one it is. It does not need internet or a computer.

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

- **The network runs in less than 0.2 milliseconds** on an ESP32-S3. A letter takes two seconds to write, so the network is not the slow part.
- **The limits are in the measurement:** loose breadboard cables, a sensor that drifts, and a hand that never holds the board in the same way.
- **The screen of the board draws the movement** and shows the four percentages, like the demo.

## The network in Cascabel

Cascabel is a language that I am developing for this board, inspired by [Rattle](https://github.com/anthropics/rattle). Before a program is loaded, it proves with [Z3](https://github.com/Z3Prover/z3) that certain errors cannot occur. I wrote the network again in this language, with whole numbers instead of decimals: [`letters.cas`](cascabel/letters.cas).

| On the same board, with 212 letters | Decimal network | Cascabel |
|---|--:|--:|
| Letter answered | reference | **the same in 212 of 212** |
| Largest difference of probability | reference | 0.6 percentage points |
| Memory of the numbers | 16,976 bytes | **8,788 bytes** |
| Time of the calculation | **0.14 ms** | 0.18 ms |

- **The same answer is not guaranteed.** With my recordings and invented noise, 4 of 10,000 letters changed. They were almost ties between two letters. With random movements the difference can be larger.
- **It is safer, not faster.** Cascabel proved, for every possible movement, that no sum overflows, no index leaves its table and nothing is divided by zero. The ESP32-S3 has a decimal unit, so whole numbers did not save time.
- **The checks work.** I introduced five errors on purpose, and Cascabel rejected the five with an example of the failure.
- **The proof has a limit.** It covers the program in Cascabel, not the C++ compiler or the sensor. It also does not say if the letter is correct.
- **Next improvement:** the weights only need 8 bits, but Cascabel does not have that type yet. A manual test on the board used 4,820 bytes, with the same answers and without losing speed.

The program of the board uses this version. Cascabel is not published yet, so the generated code is included in [`network_whole.h`](firmware/letters/network_whole.h).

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

```bash
pip install -r requirements.txt
python network.py                      # trains the network and writes model.h
python experiments/evaluate.py         # compares the methods, about 30 seconds
python experiments/live.py             # repeats the live test with the 40 saved letters
python experiments/cleaning.py         # compares the cleaning methods, about one minute
python experiments/sessions.py         # compares the three sessions, less than a minute
python experiments/export_cascabel.py  # writes the network in Cascabel and compares its answers
python experiments/export_demo.py      # prepares the networks of the demo
python -m pytest
```

Author: [Alexis Muela](https://github.com/alexismuela95). Code under the [MIT License](LICENSE).
