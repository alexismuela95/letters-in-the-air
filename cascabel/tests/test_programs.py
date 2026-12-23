"""The examples are accepted, and the generated C++ does what the program says."""

import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from cascabel.cli import main, run_check
from cascabel.codegen import generate_cbmc_c, generate_cpp, generate_header

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = [ROOT / "letters.cas", *sorted((ROOT / "examples").glob("*.cas"))]
PET = ROOT / "tests" / "programs" / "pet.cas"
COMPILER = shutil.which("g++") or shutil.which("clang++")
needs_compiler = pytest.mark.skipif(not COMPILER, reason="needs g++ or clang++")


def run(tmp_path, checked, main_code, data=""):
    (tmp_path / "program.h").write_text(generate_header(checked), encoding="utf-8")
    (tmp_path / "main.cpp").write_text('#include <cstdio>\n#include "program.h"\n' + main_code, encoding="utf-8")
    subprocess.run([COMPILER, "-std=c++17", "-O2", "-Wall", "-Wno-unused-function", "-Werror",
                    str(tmp_path / "main.cpp"), "-o", str(tmp_path / "main")], check=True)
    return subprocess.run([str(tmp_path / "main")], input=data, capture_output=True, text=True, check=True).stdout


def compile_c(path):
    subprocess.run([COMPILER, "-x", "c", "-std=c99", "-fsyntax-only", str(path)], check=True)


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda path: path.stem)
def test_the_examples_are_accepted(path):
    checked, verification, hardware = run_check(path, timeout_ms=60000)
    assert verification.passed, [f.format() for f in verification.all_failures()]
    assert hardware.passed, [issue.format() for issue in hardware.issues]
    assert "heltec_unofficial.h" in generate_cpp(checked)
    assert "cascabel_assert(" in generate_cpp(checked, runtime_checks=True)
    assert "__CPROVER_assert" in generate_cbmc_c(checked)


@needs_compiler
def test_average(tmp_path):
    checked, _, _ = run_check(ROOT / "examples" / "average.cas")
    code = 'int main() { printf("%d", (int)average({{4095, 4095, 4095, 4094}})); }'
    assert run(tmp_path, checked, code) == "4094"


@needs_compiler
def test_the_network_in_q15_is_close_to_the_decimal_one(tmp_path):
    checked, verification, _ = run_check(PET, timeout_ms=60000)
    assert verification.passed
    assert {f.name: f.fixed_ops for f in verification.functions}["infer"] == 404

    text = PET.read_text(encoding="utf-8")
    def table(name):
        return [float(v) for v in re.findall(r"-?\d+\.\d+", re.search(name + r":.*?= (.*?);", text, re.S)[1])]
    w1, b1, w2, b2 = table("NN_W1"), table("NN_B1"), table("NN_W2"), table("NN_B2")

    # A grid with 6 values of each input: 1,296 cases
    grid = [[a / 5, b / 5, c / 5, d / 5] for a in range(6) for b in range(6) for c in range(6) for d in range(6)]
    data = "\n".join(" ".join(str(min(32767, round(v * 32768))) for v in x) for x in grid)
    code = ("int main() { int a, b, c, d; while (scanf(\"%d %d %d %d\", &a, &b, &c, &d) == 4) {\n"
            "InferOut r = infer({{(int16_t)a, (int16_t)b, (int16_t)c, (int16_t)d}}); printf(\"%d %d\\n\", (int)r.state, r.conf); } }")
    answers = [tuple(map(int, line.split())) for line in run(tmp_path, checked, code, data).splitlines()]
    same = 0
    for x, (state, confidence) in zip(grid, answers, strict=True):
        hidden = [max(0, b1[j] + sum(w1[4 * j + i] * x[i] for i in range(4))) for j in range(8)]
        out = [b2[k] + sum(w2[8 * k + j] * hidden[j] for j in range(8)) for k in range(4)]
        sizes = [math.exp(256 * (v - max(out))) for v in out]  # the weights are divided by 32 and by 8
        same += out.index(max(out)) == state
        assert abs(max(sizes) / sum(sizes) - confidence / 32768) < 0.005
    assert same >= 0.99 * len(grid)


def test_header_and_sketch_from_the_command_line(tmp_path, capsys):
    header = tmp_path / "average.h"
    assert main(["header", str(ROOT / "examples" / "average.cas"), "-o", str(header)]) == 0
    assert "average(" in header.read_text() and "digitalWrite" not in header.read_text()
    assert main(["header", str(ROOT / "examples" / "blink.cas"), "-o", str(tmp_path / "blink.h")]) == 1
    assert main(["build", str(ROOT / "examples" / "blink.cas"), "--no-compile", "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "blink" / "pin_config.h").is_file()
    assert "gpio_write(2," in (tmp_path / "blink" / "blink.ino").read_text()


def test_a_function_that_uses_the_board_through_another_is_not_sent_to_cbmc(tmp_path):
    path = tmp_path / "p.cas"
    path.write_text("use_gpio led = 2; fn a() -> i32 { gpio_write(led, true); return 0; }\n"
                    "fn b() -> i32 { return a(); }\nfn c() -> i32 { return 1; }", encoding="utf-8")
    code = generate_cbmc_c(run_check(path)[0])
    assert "int32_t c(void)" in code and "int32_t b(void)" not in code


@needs_compiler
def test_contracts_with_forall_are_valid_c(tmp_path):
    path = tmp_path / "p.cas"
    path.write_text("fn f(x: [i32(0..=9); 3]) -> i32 requires { forall i in 0..3 => i > 0 ==> x[i] >= i32_min(i, 1) }\n"
                    "{ prove! { exists i in 0..3 => !(x[i] > 9) }; return x[1]; }", encoding="utf-8")
    checked, verification, _ = run_check(path)
    assert verification.passed
    (tmp_path / "p.c").write_text(generate_cbmc_c(checked), encoding="utf-8")
    compile_c(tmp_path / "p.c")


TYPES = """struct Outer { inner: Inner, all: [Inner; 2] }
struct Inner { x: i32(0..=5), row: [u8; 3] }
enum State { off, on }
fn nothing() {}
fn f(o: Outer, s: State) -> i32(0..=5) { let a: [Inner; 2] = o.all; return a[1].x; }
"""


@needs_compiler
def test_types_in_any_order_compile(tmp_path):
    path = tmp_path / "p.cas"
    path.write_text(TYPES, encoding="utf-8")
    checked, verification, _ = run_check(path)
    assert verification.passed
    run(tmp_path, checked, "int main() { nothing(); }")
    (tmp_path / "p.c").write_text(generate_cbmc_c(checked), encoding="utf-8")
    compile_c(tmp_path / "p.c")


@pytest.mark.parametrize("text", [
    "fn main() -> i32 { return 1; }", "const HIGH: i32 = 1;", "enum State { LOW, on }", "struct S { int: i32 }",
    "fn f(NULL: i32) -> i32 { return 1; }", "struct class { x: i32 }",
])
def test_reserved_names_are_rejected(tmp_path, capsys, text):
    path = tmp_path / "p.cas"
    path.write_text(text, encoding="utf-8")
    assert main(["check", str(path)]) == 1
    assert "reserved name" in capsys.readouterr().err


@pytest.mark.parametrize("radio", ["sf 4 bw 125 cr 7", "sf 13 bw 125 cr 7", "sf 9 bw 0 cr 7", "sf 9 bw 999 cr 7", "sf 9 bw 125 cr 9"])
def test_impossible_radio_settings_are_rejected(tmp_path, capsys, radio):
    path = tmp_path / "p.cas"
    path.write_text(f"lora_config {radio} max_payload 32 airtime_budget_ms 9999;", encoding="utf-8")
    assert main(["check", str(path)]) == 1
    assert "[hw-4e]" in capsys.readouterr().out


def test_unknown_board_and_wrong_folder_give_a_message(tmp_path, capsys):
    path = tmp_path / "p.cas"
    path.write_text("board arduino_uno;", encoding="utf-8")
    assert main(["check", str(path)]) == 1
    assert "Unknown board" in capsys.readouterr().out
    assert main(["header", str(ROOT / "examples" / "average.cas"), "-o", str(tmp_path / "no" / "a.h")]) == 1
    assert "Error:" in capsys.readouterr().err


@pytest.mark.parametrize("line", ["34 /* LED */", "(34)", "LED", "34 // LED"])
def test_a_pin_is_read_as_c_does(tmp_path, line):
    (tmp_path / "pin_config.h").write_text(f"#define LED 34\n#define STD_DIG_PIN {line}\n#define STD_SD_CS 34\n", encoding="utf-8")
    path = tmp_path / "p.cas"
    path.write_text('pin_config "pin_config.h"; use_gpio led = STD_DIG_PIN;', encoding="utf-8")
    hardware = run_check(path)[2]
    assert any("GPIO 34 conflict" in issue.message for issue in hardware.issues)


def test_the_network_with_sums_of_16_bits_is_rejected(tmp_path):
    text, changes = re.subn(r"let mut sum: i32\(.*?\) = bias;", "let mut sum: i16 = bias as i16;", (ROOT / "letters.cas").read_text(encoding="utf-8"))
    path = tmp_path / "narrow.cas"
    path.write_text(text, encoding="utf-8")
    failures = [f.format() for f in run_check(path)[1].all_failures()]
    assert changes == 2 and any("fn neuron" in f and "assignment to 'sum'" in f for f in failures)
