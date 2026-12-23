# The language

A program is a file `.cas`. The syntax is similar to Rust.

## Types

| Type | Values |
|---|---|
| `u8`, `u16`, `u32` | Whole numbers from 0 |
| `i16`, `i32` | Whole numbers with sign |
| `i32(0..=4095)` | The same type with narrower limits. Both ends are included |
| `q15`, `q15(0.0..=1.0)` | A decimal between -1 and 1, kept in 16 bits |
| `bool` | `true` or `false` |
| `[u8; 32]` | A list with a fixed size |
| `struct`, `enum` | Your own types |

Numbers are not converted in silence. `x as u8` is accepted only if the value of `x` always fits.

## Functions and contracts

```rust
fn share(part: i32(0..=1000), total: i32(0..=1000)) -> i32(0..=100)
    requires { total > 0 && part <= total }
    ensures { result * total <= part * 100 }
{
    return part * 100 / total;
}
```

- `requires` is what the function needs. Each call has to prove it.
- `ensures` is what the function promises. `result` is the value that it returns.
- `prove! { ... };` checks a statement in the middle of a function.
- `==>` means "implies". `forall i in 0..4 => list[i] > 0` and `exists` speak about a range.

## Variables and loops

```rust
let mut sum: u16(0..=1530) = 0;
for i in 0..6 invariant { sum <= i * 255 } {
    sum = sum + (bytes[i] as u16(0..=255));
}
```

Lists and structs are compared one value at a time: `==` works with numbers, `bool` and `enum`. A sum of written numbers, such as `3000000000 + 1`, is calculated as `i32`.

`let` creates a variable, and `mut` lets it change. The same name cannot be used again inside its scope. The words of C++ and the common macros of Arduino, such as `HIGH`, are reserved.

A loop with constant limits is normally followed step by step. An `invariant` is a statement that is true before each step. It replaces those steps, so only what it says is known after the loop.

There is no `while`, recursion or dynamic memory, and no `return` inside a `for`. All loops end.

`#[fixed_ops]` before a function requires the same number of operations in every call. The two branches of an `if` need the same number, and `&&` or an early `return` are not accepted, because they can skip a part. Assignments are not counted.

## Built-in functions

| Function | Use |
|---|---|
| `i32_min`, `i32_max`, `i32_clamp(x, low, high)` | Limits |
| `select_i32(c, a, b)`, `select_u8(c, a, b)` | `a` if `c` is true, `b` if not |
| `q15_mul`, `q15_clamp01`, `q15_relu`, `q15_div01`... | Calculations in q15 |
| `gpio_mode(pin, is_output)`, `gpio_write(pin, on)` | Pins |
| `delay_ms(ms)` | Wait |
| `lora_tx_len(size)` | Proves that a message of this size is within `max_payload` |

## The board

```rust
board heltec_wifi_lora_32_V3;
pin_config "pin_config.h";
use_gpio led = STD_DIG_PIN;
use_i2c imu at 0x68 who_am_i 0x75 expect [0x68, 0x70..=0x73];
lora_config sf 9 bw 125 cr 7 max_payload 32 airtime_budget_ms 400;
```

| Rule | It rejects |
|---|---|
| 4a | The same pin for two uses. A pin of `pin_config.h` is used by its name, not by its number |
| 4b | A pin of the radio, the screen, the USB, the start of the board, its LED or its power control |
| 4c | Two sensors declared with `use_i2c` at the same address, unless each one is identified |
| 4d | A radio message of more than 255 bytes |
| 4e | A message that takes more time in the air than `airtime_budget_ms` |
| 4f | A memory card on the pins of the radio |

Pins 1, 15, 16, 26 and 37 also have a use inside the board. Cascabel does not suggest them, but it does not reject them.

These rules only see what is declared in the program and in `pin_config.h`. They do not read the Arduino code. In `pin_config.h`, a pin is a number or the name of another macro; a calculation such as `(30 + 4)` is not understood.

## Arduino code

```text
sketch_glue <<<
void setup() { heltec_setup(); }
void loop() { heltec_loop(); }
>>>
```

This part is copied as it is, without verification.
