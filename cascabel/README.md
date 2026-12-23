# Cascabel

Cascabel is a small language for microcontrollers. It checks that every number fits in its type and that every index is inside its list. If the check passes, it writes the C++ for the board.

![Two versions of a function that averages four readings. The first asks for a fifth reading and is rejected, with the value that causes the error. The second is accepted](images/error.png)

A test tries some values. Cascabel asks a solver, [Z3](https://github.com/Z3Prover/z3), whether **any** possible value causes an error. If there is one, it shows it.

I made it for the Heltec WiFi LoRa 32 V3, the board of [Letters in the Air](../README.md). When a sum exceeds its maximum there, the board does not show an error and continues with a wrong number.

## How it works

![The program goes to Cascabel, then to Z3, which looks for a value that causes the error. If it does not exist, the C++ is written. If it exists, the program is rejected](images/path.png)

Each type carries its limits: `i32(0..=4095)` is a whole number from 0 to 4,095, like the reading of a sensor. With them, Cascabel checks that:

- each result fits in its type,
- each index is inside its list,
- nothing is divided by zero,
- the contracts are true: `requires` at the start of a function, `ensures` at the end.

It also knows the board. It rejects a pin that the radio or the screen already uses, and a radio message that is too long or takes too much time in the air:

```text
[hw] FAIL [hw-4b] at 1:1: GPIO 12 is reserved (SX1262 LoRa RST) and cannot be used by use_gpio led
     | suggestion: Use a free safe GPIO such as GPIO 34
```

## Try it

It needs Python 3.12 or later. The board is not necessary to check a program.

```bash
git clone https://github.com/alexismuela95/letters-in-the-air
cd letters-in-the-air/cascabel
pip install -e .
cascabel check examples/average.cas
```

```text
Cascabel check: average.cas
  [z3] average: VERIFIED (24 VCs, 36.2 ms)
  [hw] Hardware contracts: OK
```

A VC is a verification condition: one question for Z3. Change `0..4` to `0..5` in the example to see an error.

| Command | Result |
|---|---|
| `cascabel check program.cas` | Verifies the program |
| `cascabel header program.cas` | Also writes a C++ header, for any project |
| `cascabel build program.cas` | Also compiles it for the Heltec |
| `cascabel flash program.cas --port COM3` | Also loads it on the board |

The last two need [`arduino-cli`](https://arduino.github.io/arduino-cli/), the `esp32` core and the library `Heltec_ESP32_LoRa_v3`.

## When to use it

- **It helps** with calculations in whole numbers, when memory is limited, or when the board works alone and nobody would notice a wrong number.
- **It is not necessary** in a small program that has enough memory and time. In that case, normal Arduino is simpler.

Cascabel does not make a program faster. In [Letters in the Air](../README.md#when-it-is-useful) it was used to check the fast version of the network.

## Examples

| Program | What is proved |
|---|---|
| [`letters.cas`](letters.cas): the neural network of this project | No movement of the sensor can cause an overflow |
| [`blink.cas`](examples/blink.cas): an LED | The state always changes, and the pin is free |
| [`radio_packet.cas`](examples/radio_packet.cas): a radio message | The two readings and the checksum fit in 7 bytes, and the longest message allowed takes 312 of the 400 ms available |

The [guide of the language](docs/language.md) explains the types, the contracts and the rules of the board.

## Tests

Cascabel was tested with 77 programs that contain an error. The first version accepted 26 of them. The causes were corrected, and the programs are now part of the automatic tests. The other checks are described in [Tests of Cascabel](docs/tests.md).

## What it does not prove

- **The code of Arduino.** The part between `sketch_glue <<<` and `>>>` is copied without verification. The proof is valid if that code respects the types and the `requires`. The option `--runtime-checks` also checks them on the board.
- **That the program does what you want.** It proves what the contracts say, and nothing more.
- **That a neural network is right.** It proves that its calculation has no overflow, not that it recognizes the letter.
- **Z3, the C++ compiler, the libraries and the circuit.** Cascabel trusts them.
- **Real time.** `#[fixed_ops]` fixes the number of operations, not the microseconds.

If Z3 cannot answer in the available time, the program is rejected. The language is small: it has no `while`, no recursion and no dynamic memory. It is a personal project, not a certified tool.

## Origin

The idea comes from [Rattle](https://github.com/anthropics/rattle), a verified language by Anthropic. Cascabel does not use its code: it is a separate program in Python, for one board. *Cascabel* is the Spanish word for the rattle of a snake.

Made by Alexis Muela. License: [Apache 2.0](LICENSE).
