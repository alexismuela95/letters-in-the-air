"""Tests for Cascabel parser (line/col diagnostics) and typechecker restrictions."""

from __future__ import annotations

import pytest

from cascabel.ast_nodes import CascabelError
from cascabel.parser import parse_source
from cascabel.typechecker import TypeChecker


def _check(src: str):
    return TypeChecker(parse_source(src)).check()


def test_valid_types_structs_enums_q15():
    src = """
    enum Mode { Idle, Active, Alert }
    struct State { mode: Mode, level: u8(0..=100), gain: q15(0.0..=1.0), buf: [i16(-1000..=1000); 4] }

    fn make_state(m: Mode) -> State {
        let arr: [i16(-1000..=1000); 4] = [0; 4];
        return State { mode: m, level: 50, gain: 0.5, buf: arr };
    }
    """
    checked = _check(src)
    assert "State" in checked.structs
    assert "Mode" in checked.enums
    assert "make_state" in checked.functions


def test_syntax_error_reports_line_and_column():
    src = "fn good() -> u8 {\n  return 1;\n}\nfn broken( -> u8 {\n  return 0;\n}\n"
    with pytest.raises(CascabelError) as exc_info:
        parse_source(src, filename="broken.cas")
    err = exc_info.value
    assert err.span is not None
    assert err.span.line == 4
    assert err.span.col > 1


def test_forbids_while_and_loop():
    src_while = """
    fn spin() -> u8 {
        while true {
            return 1;
        }
        return 0;
    }
    """
    with pytest.raises(CascabelError, match="while"):
        parse_source(src_while)

    src_loop = """
    fn spin2() -> u8 {
        loop {
            return 1;
        }
    }
    """
    with pytest.raises(CascabelError, match="while"):
        parse_source(src_loop)


def test_forbids_pointers_and_heap():
    with pytest.raises(CascabelError, match="Pointer"):
        parse_source("fn bad(x: u8) -> u8 { return *x; }")

    with pytest.raises(CascabelError, match="Pointer"):
        parse_source("fn bad(x: u8) -> u8 { return &x; }")

    with pytest.raises(CascabelError, match="Dynamic allocation"):
        _check("fn bad() -> i32 { return malloc(16); }")


def test_forbids_direct_and_mutual_recursion():
    direct = """
    fn fact(n: u8(0..=10)) -> u16 {
        if n == 0 { return 1; }
        return (n as u16) * fact(n - 1);
    }
    """
    with pytest.raises(CascabelError, match="Recursion is forbidden"):
        _check(direct)

    mutual = """
    fn ping(n: u8) -> u8 { return pong(n); }
    fn pong(n: u8) -> u8 { return ping(n); }
    """
    with pytest.raises(CascabelError, match="Recursion is forbidden"):
        _check(mutual)


def test_forbids_non_constant_loop_bound_and_nonzero_start():
    non_const = """
    fn f(n: u8(1..=10)) -> u16 {
        let mut s: u16 = 0;
        for i in 0..n {
            s = s + 1;
        }
        return s;
    }
    """
    with pytest.raises(CascabelError, match="compile-time positive constant"):
        _check(non_const)

    nonzero_start = """
    fn f() -> u16 {
        let mut s: u16 = 0;
        for i in 1..5 {
            s = s + 1;
        }
        return s;
    }
    """
    with pytest.raises(CascabelError, match="must start at 0"):
        parse_source(nonzero_start)


def test_forbids_unbalanced_fixed_ops():
    src = """
    #[fixed_ops]
    fn unbalanced(flag: bool) -> u8 {
        if flag {
            let a: u8 = 1 + 2;
            return a;
        } else {
            return 0;
        }
    }
    """
    with pytest.raises(CascabelError, match="fixed_ops"):
        _check(src)
