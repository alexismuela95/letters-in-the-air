"""Programs with one false statement or one possible error. Cascabel has to reject all of them.

Several come from an attack on Cascabel itself: an earlier version accepted 26 of these programs.
"""

from pathlib import Path

import pytest

from cascabel.ast_nodes import CascabelError
from cascabel.parser import parse_source
from cascabel.typechecker import TypeChecker
from cascabel.verifier import FunctionVerifier, verify_program


def accepted(text: str) -> bool:
    try:
        checked = TypeChecker(parse_source(text), source_dir=Path(".")).check()
    except CascabelError:
        return False
    return verify_program(checked).passed


FALSE = [
    ("-7 / 2 is not -4",
     'fn f()->i32 ensures{result==-4}{let a:i32=-7;let b:i32=2;return a/b;}'),
    ("-7 % 2 is not 1",
     'fn f()->i32 ensures{result==1}{let a:i32=-7;let b:i32=2;return a%b;}'),
    ("overflow add",
     'fn f(a:i32,b:i32)->i32{return a+b;}'),
    ("overflow hidden",
     'fn f(a:i32)->i32{return (a+1)-1;}'),
    ("overflow neg",
     'fn f(a:i32)->i32{return -a;}'),
    ("smallest number divided by -1",
     'fn f(a:i32,b:i32)->i32 requires{b!=0}{return a/b;}'),
    ("div zero",
     'fn f(a:i32(-100..=100),b:i32(-100..=100))->i32{return a/b;}'),
    ("mod zero",
     'fn f(a:i32(-100..=100),b:i32(-100..=100))->i32{return a%b;}'),
    ("u32 underflow",
     'fn f(a:u32,b:u32)->u32{return a-b;}'),
    ("cast narrow",
     'fn f(a:i32)->i16{return a as i16;}'),
    ("cast sign",
     'fn f(a:i32)->u32{return a as u32;}'),
    ("index",
     'fn f(x:[i32;4],i:i32)->i32{return x[i];}'),
    ("index +1",
     'fn f(x:[i32;4])->i32{let mut s:i32=0;for i in 0..4{s=x[i+1];}return s;}'),
    ("index in ensures",
     'fn f(x:[i32;4])->i32 ensures{result==x[9]}{return x[0];}'),
    ("div in ensures",
     'fn f(a:i32(-100..=100))->i32 ensures{a/0==a/0}{return a;}'),
    ("loop loses value",
     'fn f()->i32 ensures{result==0}{let mut s:i32=0;for i in 0..4{s=1;}return s;}'),
    ("bad invariant",
     'fn f()->i32{let mut s:i32=0;for i in 0..4 invariant{s<=2}{s=s+1;}return s;}'),
    ("callee false",
     'fn g(a:i32)->i32 ensures{result>a}{return a;} fn f()->i32 ensures{result>1}{return g(1);}'),
    ("callee no contract",
     'fn g(a:i32)->i32{return a;} fn f()->i32 ensures{result==1}{return g(1);}'),
    ("callee requires",
     'fn g(a:i32)->i32 requires{a>5}{return a;} fn f(x:i32)->i32{return g(x);}'),
    ("missing return",
     'fn f(a:i32)->i32{if a>0{return 1;}}'),
    ("else branch",
     'fn f(a:i32)->i32 ensures{result>0}{if a>0{return a;}else{return 0;}}'),
    ("a name used again inside an if",
     'fn f()->i32 ensures{result==2}{let a:i32=1;if true{let a:i32=2;}return a;}'),
    ("array store",
     'fn f()->i32 ensures{result==1}{let mut x:[i32;3]=[1;3];x[0]=5;return x[0];}'),
    ("array copy",
     'fn f()->i32 ensures{result==5}{let mut x:[i32;3]=[1;3];let mut y:[i32;3]=x;y[0]=5;return x[0];}'),
    ("q15 mul",
     'fn f(a:q15,b:q15)->q15{return a*b;}'),
    ("q15 add",
     'fn f(a:q15,b:q15)->q15{return a+b;}'),
    ("range param",
     'fn f(a:u8(0..=9))->u8(0..=9){return a+1;}'),
    ("range array",
     'fn f()->i32{let mut x:[u8(0..=9);2]=[0;2];x[1]=12;return 0;}'),
    ("range struct",
     'struct S{a:u8(0..=9)} fn f(n:u8)->S{return S{a:n};}'),
    ("prove false",
     'fn f(a:i32)->i32{prove!{a<5};return a;}'),
    ("forall false",
     'fn f(x:[i32;4])->i32{prove!{forall i in 0..4 => x[i]>0};return 0;}'),
    ("impossible requires",
     'fn f(a:i32)->i32 requires{a>1&&a<1} ensures{result==9}{return 0;}'),
    ("u8 wrap",
     'fn f(a:u8)->u8{let b:u8=a+a;return b;}'),
    ("int literal",
     'fn f()->i32{return 3000000000;}'),
    ("recursion",
     'fn f(a:i32)->i32{return f(a);}'),
    ("the name of a parameter used again",
     'fn f(a:i32)->i32 ensures{result==a}{let a:i32=5;return a;}'),
    ("a loop that uses the name of a variable",
     'fn f()->i32 ensures{result==9}{let mut s:i32=0;let i:i32=9;for i in 0..3{s=i;}return s;}'),
    ("a return without value and a false contract",
     'fn f(a:i32) ensures{a>5}{return;}'),
    ("a function without value and a false contract",
     'fn f(a:i32) ensures{a>5}{delay_ms(1);}'),
    ("forall that starts outside the list",
     'fn f(x:[i32;4])->i32 requires{x[0]==0}{prove!{forall i in 8..9 => x[i]==0};return 0;}'),
    ("forall outside the list",
     'fn f()->i32{let x:[i32;4]=[0;4];prove!{forall i in 0..9 => x[i]==0};return 0;}'),
    ("a contract that calls a function with a false requirement",
     'fn g(a:i32)->i32 requires{a>5} ensures{result==a&&a>5}{return a;} fn f()->i32 ensures{result==7}{prove!{exists i in 0..4 => g(i)==i||true};return 0;}'),
    ("u32 compared with a negative number",
     'fn f(a:i32(-9..=-1),b:u32(1..=9))->i32 ensures{result==1}{if a<b{return 1;}else{return 0;}}'),
    ("a negative number divided by u32",
     'fn f(a:i32(-9..=-6),b:u32(2..=3))->i32 ensures{result<0&&result>-9}{let q:i32=a/b;return q;}'),
    ("u32 compared with -1",
     'fn f(b:u32)->i32 ensures{result==1}{if b> -1{return 1;}else{return 0;}}'),
    ("u32 minus a larger number",
     'fn f(a:u32(0..=5))->i32 ensures{result==1}{if a-9<0{return 1;}else{return 0;}}'),
    ("product of two u16, which C calculates with sign",
     'fn f(a:u16,b:u16)->u32{return a*b;}'),
    ("sum of two i32 kept in u32",
     'fn f(a:i32(0..=2147483647),b:i32(0..=2147483647))->u32{return a+b;}'),
    ("300 passed as u8",
     'fn f()->i32 ensures{result==300}{let r:i32=select_u8(true,300,0);return r;}'),
    ("any number passed as u8",
     'fn f(n:i32)->i32 ensures{result==n}{let r:i32=select_u8(true,n,0);return r;}'),
    ("a negative delay",
     'fn f(){delay_ms(-1);}'),
    ("-1.0 is not -32767",
     'fn f()->q15 ensures{q15_raw(result)==-32767}{return -1.0;}'),
    ("1.5 in q15",
     'fn f()->q15{return 1.5;}'),
    ("const 300",
     'const A:u8=300; fn f()->i32{return A;}'),
    ("const array 300",
     'const A:[u8;2]=[300,1]; fn f()->i32{return A[0];}'),
    ("const range",
     'const A:u8(0..=9)=12; fn f()->u8(0..=9){return A;}'),
    ("a value that does not fit in a struct",
     'struct S{a:u8} fn f(n:i32)->i32 ensures{result==n}{return S{a:n}.a;}'),
    ("a value that does not fit in a list",
     'fn f(n:i32)->u8{let a:[u8;2]=[n,n];return a[0];}'),
    ("loop early return",
     'fn f(c:bool)->i32 ensures{result==0}{for i in 0..3{if c{return i;}}return 0;}'),
    ("loop early return inv",
     'fn f(c:i32)->i32 ensures{result==0}{let mut s:i32=0;for i in 0..50 invariant{s==0}{if c==i{return i;}}return s;}'),
    ("havoc",
     'fn f()->i32 ensures{result==50}{let mut s:i32=0;for i in 0..50 invariant{s<=i}{s=s+1;}return s;}'),
    ("struct in loop",
     'struct S{a:i32} fn f()->i32 ensures{result==0}{let mut s:S=S{a:0};for i in 0..50 invariant{i>=0}{s.a=1;}return s.a;}'),
    ("fixed_ops with an early return",
     '#[fixed_ops] fn f(c:bool,a:i32(0..=9))->i32{let mut s:i32=0;if c{return a+1;}else{s=a+1;}s=s+1;s=s+1;s=s+1;return s;}'),
    ("fixed_ops with &&",
     '#[fixed_ops] fn f(a:i32(0..=9))->i32{let b:bool=a>1&&a+1+1+1>5;return select_i32(b,1,0);}'),
    ("enum cast",
     'enum E{A,B} fn f(n:u8)->E{return n as E;}'),
    ("nested index",
     'fn f(x:[[i32;2];2])->i32{let mut y:[[i32;2];2]=x;y[1][2]=4;return 0;}'),
    ("nested write",
     'fn f(i:u8(0..=1))->i32 ensures{result==0}{let mut y:[[i32;2];2]=[[0;2];2];y[i][1]=4;return y[1][1];}'),
    ("a requirement that breaks another one",
     'fn g(a:i32)->i32 requires{a>5} ensures{a>5}{return a;} fn f()->i32 requires{g(1)==1} ensures{result==7}{return 0;}'),
    ("empty range",
     'fn f()->i32{let a:u8(9..=3)=5;return 0;}'),
    ("a loop that uses the name of a pin",
     'use_gpio led=26; fn f()->i32 ensures{result==2}{let mut s:i32=0;for led in 0..3{s=led;}return s;}'),
    ('structs that are equal and different',
     'struct P{a:i32} fn f(x:P,y:P)->bool requires{x.a==y.a} ensures{result}{return x!=y;}'),
    ('lists that are equal and different',
     'fn f(x:[i32;2],y:[i32;2])->bool requires{x[0]==y[0]&&x[1]==y[1]} ensures{result}{return x!=y;}'),
    ('a constant copied to a smaller type',
     'const A:i32=1000; const B:u8=A; fn f()->bool ensures{result}{return B>500;}'),
    ('a q15 constant copied to narrower limits',
     'const A:q15=0.5; const B:q15(0.0..=0.25)=A; fn f()->q15{return B;}'),
    ('a list of constants copied to a smaller type',
     'const A:[i32;2]=[1000,1]; const B:[u8;2]=A; fn f()->bool ensures{result}{return B[0]>500;}'),
    ("a q15 constant over its limits", "const A:q15(0.0..=0.5)=1; fn f()->q15{return A;}"),
]

TRUE = [
    ("sum",
     'fn f(a:i32(-100..=100),b:i32(-100..=100))->i32 ensures{result==a+b}{return a+b;}'),
    ("-7 / 2 is -3",
     'fn f()->i32 ensures{result==-3}{let a:i32=-7;let b:i32=2;return a/b;}'),
    ("-7 % 2 is -1",
     'fn f()->i32 ensures{result==-1}{let a:i32=-7;let b:i32=2;return a%b;}'),
    ("-7 / -2 is 3",
     'fn f()->i32 ensures{result==3}{let a:i32=-7;let b:i32=-2;return a/b;}'),
    ("i32 compared with a literal over its limit",
     'fn f(a:i32)->i32 ensures{result==1}{if a<3000000000{return 1;}else{return 0;}}'),
    ("the same name in two loops", "fn f()->i32{let mut s:i32=0;for i in 0..3{s=i;}for i in 0..3{s=i;}return s;}"),
    ("u32 with u32", "fn f(a:u32(0..=9),b:u32(1..=9))->u32{return (a+b)/b;}"),
]


@pytest.mark.parametrize("text", [text for _, text in FALSE], ids=[name for name, _ in FALSE])
def test_a_false_program_is_rejected(text):
    assert not accepted(text)


@pytest.mark.parametrize("text", [text for _, text in TRUE], ids=[name for name, _ in TRUE])
def test_a_correct_program_is_accepted(text):
    assert accepted(text)


def test_proved_limits_keep_their_expression_alive():
    """Z3 gives the number of a released expression to a new one, which would inherit its limits."""
    checked = TypeChecker(parse_source("fn f(a: i32) -> i32 { return a; }")).check()
    verifier = FunctionVerifier(checked, checked.program.functions[0])
    verifier.verify()
    alive = {expr.get_id() for expr in verifier.kept_exprs}
    assert verifier.proven_bounds and set(verifier.proven_bounds) <= alive


def test_return_inside_a_loop_is_not_part_of_the_language():
    assert not accepted("fn f() -> i32 { for i in 0..3 { if i == 1 { return 5; } } return 9; }")
