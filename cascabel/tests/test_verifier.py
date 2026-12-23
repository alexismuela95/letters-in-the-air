"""Tests for Cascabel Z3 verifier: PASS and FAIL cases across all error classes."""

from __future__ import annotations

from cascabel.parser import parse_source
from cascabel.typechecker import TypeChecker
from cascabel.verifier import verify_program


def _verify(src: str, timeout_ms: int = 5000):
    checked = TypeChecker(parse_source(src)).check()
    return verify_program(checked, timeout_ms=timeout_ms)


def test_pass_contracts_arrays_q15_and_invariant():
    src = """
    const LEN: u8 = 4;

    fn safe_add(a: u8(0..=50), b: u8(0..=50)) -> u8(0..=100)
        requires { a <= 50 && b <= 50 }
        ensures { result == a + b && result <= 100 }
    {
        return a + b;
    }

    fn caller(x: u8(0..=40)) -> u8(0..=100)
        ensures { result >= 10 && result <= 90 }
    {
        let y: u8(0..=100) = safe_add(x, 10);
        prove! { y <= 50 };
        return y;
    }

    fn sum_with_invariant(arr: [u8(0..=20); 4]) -> u16(0..=80)
        ensures { result <= 80 }
    {
        let mut s: u16(0..=80) = 0;
        for i in 0..LEN invariant { i >= 0 && i <= 4 && s >= 0 && s <= i * 20 } {
            s = s + (arr[i] as u16(0..=20));
        }
        return s;
    }

    #[fixed_ops]
    fn clamp01_q15(v: q15(0.0..=1.0), delta: q15(-0.25..=0.25)) -> q15(0.0..=1.0)
        ensures { result >= 0.0 && result <= 1.0 }
    {
        return q15_clamp01(q15_raw(v) + q15_raw(delta));
    }
    """
    rep = _verify(src)
    assert rep.passed, [f.format() for f in rep.all_failures()]
    assert rep.functions[3].fixed_ops is not None


def test_fail_integer_overflow_with_counterexample():
    src = """
    fn bad_sum(a: u8(0..=100), b: u8(0..=100)) -> u8(0..=150) {
        return a + b;
    }
    """
    rep = _verify(src)
    assert not rep.passed
    fails = rep.all_failures()
    assert any(f.kind == "overflow" and f.counterexample for f in fails)


def test_fail_q15_overflow_on_minus_one_square():
    # In Q15, (-1.0) * (-1.0) = (-32768 * -32768) >> 15 = +32768 > 32767 (overflows int16_t)
    src = """
    fn bad_q15_mul(a: q15, b: q15) -> q15 {
        return a * b;
    }
    """
    rep = _verify(src)
    assert not rep.passed
    assert any(f.kind == "overflow" for f in rep.all_failures())


def test_fail_div_by_zero():
    src = """
    fn bad_div(a: i32(-100..=100), b: i32(-5..=5)) -> i32 {
        return a / b;
    }
    """
    rep = _verify(src)
    assert not rep.passed
    assert any(f.kind == "overflow" and "zero" in f.message.lower() for f in rep.all_failures())


def test_fail_array_index_out_of_bounds_read_and_write():
    bad_read = """
    fn read_oob(arr: [u8; 4], idx: u8(0..=4)) -> u8 {
        return arr[idx];
    }
    """
    rep_r = _verify(bad_read)
    assert not rep_r.passed
    assert any(f.kind == "bounds" and f.counterexample for f in rep_r.all_failures())

    bad_write = """
    fn write_oob(idx: u8(0..=5)) -> u8 {
        let mut arr: [u8; 4] = [0; 4];
        arr[idx] = 7;
        return arr[0];
    }
    """
    rep_w = _verify(bad_write)
    assert not rep_w.passed
    assert any(f.kind == "bounds" for f in rep_w.all_failures())


def test_fail_contract_requires_and_ensures():
    bad_req = """
    fn need_small(x: u8) -> u8
        requires { x < 10 }
        ensures { result == x + 1 }
    {
        return x + 1;
    }
    fn bad_caller(v: u8(0..=20)) -> u8 {
        return need_small(v);
    }
    """
    rep = _verify(bad_req)
    assert not rep.passed
    assert any(f.kind == "contract" and "Precondition" in f.message for f in rep.all_failures())

    bad_ens = """
    fn wrong_ens(x: u8(0..=10)) -> u8
        ensures { result > 10 }
    {
        return x;
    }
    """
    rep2 = _verify(bad_ens)
    assert not rep2.passed
    assert any(f.kind == "contract" and "ensures" in f.message for f in rep2.all_failures())


def test_fail_loop_invariant_false_or_unpreserved():
    bad_inv = """
    fn broken_inv() -> u16 {
        let mut s: u16 = 0;
        for i in 0..10 invariant { i >= 0 && i <= 10 && s <= i * 5 } {
            s = s + 10;
        }
        return s;
    }
    """
    rep = _verify(bad_inv)
    assert not rep.passed
    assert any(f.kind == "invariant" for f in rep.all_failures())


def test_timeout_counts_strictly_as_failure():
    src = """
    fn simple(x: u8(0..=10)) -> u8(0..=10)
        ensures { result == x }
    {
        return x;
    }
    """
    # Zero ms budget forces immediate timeout before Z3 check; must fail, never pass
    rep = _verify(src, timeout_ms=0)
    assert not rep.passed
    assert any(f.kind == "timeout" for f in rep.all_failures())
