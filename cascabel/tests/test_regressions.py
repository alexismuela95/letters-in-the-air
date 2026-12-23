"""Programs that must fail, pins of the board, unreachable branches and counterexamples."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

from cascabel.cli import main as cascabel_main, run_check
from cascabel.codegen import generate_cpp
from cascabel.parser import parse_source
from cascabel.typechecker import TypeChecker
from cascabel.verifier import verify_program

PIN_CONFIG = Path(__file__).resolve().parent / "programs" / "pin_config.h"


def _verify_src(src: str, timeout_ms: int = 15000):
    checked = TypeChecker(parse_source(src)).check()
    return verify_program(checked, timeout_ms=timeout_ms)


def _build_trap_cases() -> list[tuple[str, str, tuple[str, ...], tuple[str, ...], str | None]]:
    pin_cfg = PIN_CONFIG.as_posix()
    return [
        (
            "01_u8_overflow",
            "fn f() -> u8 { let a: u8 = 255; return a + 1; }",
            ("overflow",),
            (),
            None,
        ),
        (
            "02_ensures_strictly_greater",
            "fn f(a: u8(0..=10)) -> u8(0..=10) ensures { result > a } { return a; }",
            ("contract",),
            (),
            None,
        ),
        (
            "03_array_index_oob",
            "fn f(arr: [u8; 4]) -> u8 { return arr[4]; }",
            ("bounds",),
            (),
            None,
        ),
        (
            "04_div_by_zero",
            "fn f(a: u8(0..=10), b: u8(0..=3)) -> u8 { return a / b; }",
            ("overflow",),
            (),
            "zero",
        ),
        (
            "05_i32_mul_unbounded",
            "fn f(a: i32, b: i32) -> i32 { return a * b; }",
            ("overflow",),
            (),
            None,
        ),
        (
            "06_callee_requires_violation",
            (
                "fn need_small(x: u8) -> u8 requires { x < 10 } { return x; }\n"
                "fn f(v: u8(0..=20)) -> u8 { return need_small(v); }"
            ),
            ("contract",),
            (),
            "precondition",
        ),
        (
            "07_u16_to_u8_cast_overflow",
            "fn f(x: u16(0..=1000)) -> u8 { return x as u8; }",
            ("overflow",),
            (),
            None,
        ),
        (
            "08_q15_sum_overflow",
            "fn f(a: q15(0.0..=1.0), b: q15(0.0..=1.0)) -> q15(0.0..=1.0) { return a + b; }",
            ("overflow",),
            (),
            None,
        ),
        (
            "09_gpio_write_reserved_9",
            (
                "board heltec_wifi_lora_32_V3;\n"
                f'pin_config "{pin_cfg}";\n'
                "fn f() -> u8 { gpio_write(9, true); return 0; }\n"
            ),
            (),
            ("4a", "4b"),
            None,
        ),
        (
            "10_gpio_write_sd_cs_38",
            (
                "board heltec_wifi_lora_32_V3;\n"
                f'pin_config "{pin_cfg}";\n'
                "use_gpio led = STD_DIG_PIN;\n"
                "fn f() -> u8 { gpio_write(38, true); return 0; }\n"
            ),
            (),
            ("4a",),
            None,
        ),
        (
            "11_unsatisfiable_requires",
            "fn f(a: u8(0..=10)) -> u8(0..=10) requires { a > 20 } ensures { result == 99 } { return a; }",
            ("contract",),
            (),
            "unsatisfiable precondition",
        ),
    ]


TRAP_CASES = _build_trap_cases()


@pytest.mark.parametrize(
    ("trap_id", "src", "expected_vc_kinds", "expected_hw_rules", "expected_substr"),
    TRAP_CASES,
    ids=[case[0] for case in TRAP_CASES],
)
def test_trap_programs(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    trap_id: str,
    src: str,
    expected_vc_kinds: tuple[str, ...],
    expected_hw_rules: tuple[str, ...],
    expected_substr: str | None,
) -> None:
    """All the trap programs must be rejected via both CLI and library APIs."""
    assert PIN_CONFIG.is_file(), f"Missing pin_config.h at {PIN_CONFIG.as_posix()}"
    cas_path = tmp_path / f"{trap_id}.cas"
    cas_path.write_text(src, encoding="utf-8")

    capsys.readouterr()
    rc = cascabel_main(["check", str(cas_path), "--timeout-ms", "15000"])
    captured = capsys.readouterr()
    cli_output = captured.out + captured.err
    assert rc != 0, f"{trap_id} unexpectedly passed CLI check"

    _, ver, hw = run_check(cas_path, timeout_ms=15000)
    assert not (ver.passed and hw.passed), f"{trap_id} unexpectedly passed run_check"

    if expected_vc_kinds:
        assert not ver.passed
        assert any(f.kind in expected_vc_kinds for f in ver.all_failures()), (
            f"{trap_id} expected VC kinds {expected_vc_kinds}, got {[f.format() for f in ver.all_failures()]}"
        )

    if expected_hw_rules:
        assert not hw.passed
        assert any(i.rule in expected_hw_rules for i in hw.issues), (
            f"{trap_id} expected HW rules {expected_hw_rules}, got {[i.format() for i in hw.issues]}"
        )

    if expected_substr is not None:
        needle = expected_substr.lower()
        assert needle in cli_output.lower(), f"{trap_id} missing {expected_substr!r} in CLI output: {cli_output}"
        lib_text = " ".join(
            [f.format() for f in ver.all_failures()] + [i.format() for i in hw.issues]
        ).lower()
        assert needle in lib_text, f"{trap_id} missing {expected_substr!r} in report: {lib_text}"


def test_q15_from_raw_sum_overflow_rejected() -> None:
    """Explicit q15_from_raw(q15_raw(a) + q15_raw(b)) over [0, 1] is also rejected."""
    src = (
        "fn f(a: q15(0.0..=1.0), b: q15(0.0..=1.0)) -> q15(0.0..=1.0) {\n"
        "    return q15_from_raw(q15_raw(a) + q15_raw(b));\n"
        "}\n"
    )
    ver = _verify_src(src)
    assert not ver.passed
    assert any(f.kind == "overflow" for f in ver.all_failures())


def test_use_gpio_alias_passes_and_emits_real_pin_26(tmp_path: Path) -> None:
    """gpio_mode(led, ...) and gpio_write(led, ...) resolve STD_DIG_PIN to GPIO 26 in C++."""
    assert PIN_CONFIG.is_file()
    cas_path = tmp_path / "gpio_alias_ok.cas"
    cas_path.write_text(
        f"""
        board heltec_wifi_lora_32_V3;
        pin_config "{PIN_CONFIG.as_posix()}";
        use_gpio led = STD_DIG_PIN;

        fn drive_led(on: bool) -> u8 {{
            gpio_mode(led, true);
            gpio_write(led, on);
            return 0;
        }}
        """,
        encoding="utf-8",
    )

    rc = cascabel_main(["check", str(cas_path), "--timeout-ms", "15000"])
    assert rc == 0

    checked, ver, hw = run_check(cas_path, timeout_ms=15000)
    assert ver.passed, [f.format() for f in ver.all_failures()]
    assert hw.passed, [i.format() for i in hw.issues]

    cpp = generate_cpp(checked)
    assert re.search(r"\bgpio_mode\(\s*26\s*,", cpp), cpp
    assert re.search(r"\bgpio_write\(\s*26\s*,", cpp), cpp
    assert "gpio_mode(led" not in cpp
    assert "gpio_write(led" not in cpp
    assert "38" not in cpp


def test_dynamic_pin_proven_in_use_gpio_passes(tmp_path: Path) -> None:
    """dynamic pin passes when Z3 proves every value belongs to declared use_gpio set."""
    assert PIN_CONFIG.is_file()
    cas_path = tmp_path / "dyn_pin_ok.cas"
    cas_path.write_text(
        f"""
        board heltec_wifi_lora_32_V3;
        pin_config "{PIN_CONFIG.as_posix()}";
        use_gpio aux = 2;
        use_gpio led = STD_DIG_PIN;

        fn drive_choice(cond: bool) -> u8 {{
            let pin: u8 = select_u8(cond, 2, 26);
            gpio_mode(pin, true);
            gpio_write(pin, true);
            return 0;
        }}
        """,
        encoding="utf-8",
    )

    rc = cascabel_main(["check", str(cas_path), "--timeout-ms", "15000"])
    assert rc == 0

    _, ver, hw = run_check(cas_path, timeout_ms=15000)
    assert ver.passed, [f.format() for f in ver.all_failures()]
    assert hw.passed, [i.format() for i in hw.issues]


def test_dynamic_pin_unproven_fails(tmp_path: Path) -> None:
    """dynamic pin p: u8(2..=34) fails when Z3 cannot prove p is in declared use_gpio set."""
    assert PIN_CONFIG.is_file()
    cas_path = tmp_path / "dyn_pin_bad.cas"
    cas_path.write_text(
        f"""
        board heltec_wifi_lora_32_V3;
        pin_config "{PIN_CONFIG.as_posix()}";
        use_gpio aux = 2;
        use_gpio led = STD_DIG_PIN;

        fn drive_any(p: u8(2..=34)) -> u8 {{
            gpio_write(p, true);
            return 0;
        }}
        """,
        encoding="utf-8",
    )

    rc = cascabel_main(["check", str(cas_path), "--timeout-ms", "15000"])
    assert rc != 0

    _, ver, hw = run_check(cas_path, timeout_ms=15000)
    assert not (ver.passed and hw.passed)
    assert not ver.passed


def test_gpio_mode_reserved_pin_and_undeclared_pin_fail(tmp_path: Path) -> None:
    """gpio_mode(9, true) fails reserved-pin check and undeclared gpio_write(34, true) fails 4a."""
    assert PIN_CONFIG.is_file()

    mode_path = tmp_path / "gpio_mode_reserved.cas"
    mode_path.write_text(
        f"""
        board heltec_wifi_lora_32_V3;
        pin_config "{PIN_CONFIG.as_posix()}";
        fn f() -> u8 {{ gpio_mode(9, true); return 0; }}
        """,
        encoding="utf-8",
    )
    assert cascabel_main(["check", str(mode_path), "--timeout-ms", "15000"]) != 0
    _, _, hw_mode = run_check(mode_path, timeout_ms=15000)
    assert not hw_mode.passed
    assert any(i.rule in ("4a", "4b") for i in hw_mode.issues)

    undecl_path = tmp_path / "gpio_write_undeclared_34.cas"
    undecl_path.write_text(
        f"""
        board heltec_wifi_lora_32_V3;
        pin_config "{PIN_CONFIG.as_posix()}";
        use_gpio led = STD_DIG_PIN;
        fn f() -> u8 {{ gpio_write(34, true); return 0; }}
        """,
        encoding="utf-8",
    )
    assert cascabel_main(["check", str(undecl_path), "--timeout-ms", "15000"]) != 0
    _, _, hw_undecl = run_check(undecl_path, timeout_ms=15000)
    assert not hw_undecl.passed
    assert any(i.rule == "4a" for i in hw_undecl.issues)


def test_precondition_satisfiability_timeout_fails() -> None:
    """timeout_ms=0 during precondition satisfiability check must fail with kind='timeout'."""
    src = """
    fn f(a: u8(0..=10)) -> u8(0..=10)
        requires { a >= 1 }
        ensures { result == a }
    {
        return a;
    }
    """
    ver = _verify_src(src, timeout_ms=0)
    assert not ver.passed
    assert any(f.kind == "timeout" for f in ver.all_failures())


def test_unreachable_if_and_else_branches_warn_while_passing() -> None:
    """unreachable if/else branches emit warnings in all_warnings() while ver.passed stays True."""
    dead_then_src = """
    fn dead_then(a: u8(0..=10)) -> u8(0..=10)
        requires { a <= 5 }
        ensures { result <= 5 }
    {
        if a > 8 {
            return 10;
        } else {
            return a;
        }
    }
    """
    ver_then = _verify_src(dead_then_src)
    assert ver_then.passed, [f.format() for f in ver_then.all_failures()]
    assert len(ver_then.all_warnings()) >= 1

    dead_else_src = """
    fn dead_else(a: u8(0..=10)) -> u8(0..=10)
        requires { a >= 5 }
        ensures { result >= 5 }
    {
        if a >= 2 {
            return a;
        } else {
            return 0;
        }
    }
    """
    ver_else = _verify_src(dead_else_src)
    assert ver_else.passed, [f.format() for f in ver_else.all_failures()]
    assert len(ver_else.all_warnings()) >= 1


def test_branch_reachability_timeout_fails() -> None:
    """timeout_ms=0 during branch reachability check must fail with kind='timeout'."""
    src = """
    fn f(a: u8(0..=10)) -> u8(0..=10) {
        if a > 5 {
            return 1;
        } else {
            return 2;
        }
    }
    """
    ver = _verify_src(src, timeout_ms=0)
    assert not ver.passed
    assert any(f.kind == "timeout" for f in ver.all_failures())


def test_counterexample_array_formatting() -> None:
    """array counterexamples store list of int ([0, 0, 0, 0]), never strings (['0', ...])."""
    src = """
    fn read_oob(arr: [u8(0..=10); 4], idx: u8(0..=4)) -> u8(0..=10) {
        return arr[idx];
    }
    """
    ver = _verify_src(src)
    assert not ver.passed
    bounds_fails = [f for f in ver.all_failures() if f.kind == "bounds"]
    assert bounds_fails, [f.format() for f in ver.all_failures()]

    fail = bounds_fails[0]
    ce = fail.counterexample
    assert "arr" in ce
    assert isinstance(ce["arr"], list)
    assert all(type(el) is int for el in ce["arr"])
    assert ce["arr"] == [0, 0, 0, 0]

    formatted = fail.format()
    assert "[0, 0, 0, 0]" in formatted
    assert "['0'" not in formatted
