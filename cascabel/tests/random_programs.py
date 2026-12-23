"""Compare the verifier with a real C compiler, on programs made at random.

    python tests/random_programs.py 400 --seed 1

Each program is first checked without a contract. If Cascabel accepts it, the C code runs with the sanitizer
for undefined behavior and must finish without errors. Its result r is then used for two more checks:
`ensures { result == r }` must be accepted and `ensures { result != r }` must be rejected.
"""

import argparse
import random
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cascabel.ast_nodes import CascabelError
from cascabel.codegen import generate_cbmc_c
from cascabel.parser import parse_source
from cascabel.typechecker import TypeChecker
from cascabel.verifier import verify_program

TYPES = {"u8": (0, 255), "i16": (-900, 900), "u16": (0, 3000), "i32": (-5000, 5000), "u32": (0, 5000)}


class Writer:
    def __init__(self, seed: int) -> None:
        self.r = random.Random(seed)
        self.numbers: list[str] = []  # names that can be read
        self.changeable: dict[str, tuple[int, int, str]] = {}
        self.arrays: list[str] = []
        self.count = 0

    def name(self) -> str:
        self.count += 1
        return f"v{self.count}"

    def number(self, depth: int) -> str:
        r = self.r
        if depth == 0 or r.random() < 0.2:
            pick = r.random()
            if pick < 0.6 and self.numbers:
                return r.choice(self.numbers)
            if pick < 0.75 and self.arrays:
                return f"{r.choice(self.arrays)}[{r.choice(['0', '1', '2', 'at'])}]"
            return str(r.randint(0, 12)) if r.random() < 0.7 else f"(-{r.randint(1, 12)})"
        a, b = self.number(depth - 1), self.number(depth - 1)
        kind = r.random()
        if kind < 0.55:
            return f"({a} {r.choice('+-*')} {b})"
        if kind < 0.75:
            return f"({a} {r.choice('/%')} {r.choice(['2', '3', '7', '(-3)', b])})"
        if kind < 0.85:
            return f"select_i32({self.condition(depth - 1)}, {a}, {b})"
        if kind < 0.95:
            return f"{r.choice(['i32_min', 'i32_max'])}({a}, {b})"
        return f"({a} as i32)"

    def condition(self, depth: int) -> str:
        text = f"{self.number(depth)} {self.r.choice(['<', '<=', '>', '>=', '==', '!='])} {self.number(depth)}"
        return f"({text}) {self.r.choice(['&&', '||'])} ({self.condition(0)})" if depth and self.r.random() < 0.3 else text

    def limited(self, low: int, high: int, kind: str) -> str:
        value = f"i32_clamp({self.number(2)}, {low}, {high})"
        return value if kind == "i32" else f"{value} as {kind}({low}..={high})"

    def block(self, depth: int, size: int) -> list[str]:
        lines = []
        numbers, changeable, arrays = list(self.numbers), dict(self.changeable), list(self.arrays)
        for _ in range(size):
            kind = self.r.random()
            if kind < 0.35 or not self.changeable:
                name, base = self.name(), self.r.choice(list(TYPES))
                low, high = TYPES[base]
                lines.append(f"let mut {name}: {base}({low}..={high}) = {self.limited(low, high, base)};")
                self.numbers.append(name)
                self.changeable[name] = (low, high, base)
            elif kind < 0.45:
                name = self.name()
                lines.append(f"let mut {name}: [i32(-99..=99); 3] = [{', '.join(self.limited(-99, 99, 'i32') for _ in range(3))}];")
                self.arrays.append(name)
            elif kind < 0.6 and self.arrays:
                lines.append(f"{self.r.choice(self.arrays)}[{self.r.choice(['0', '2', 'at'])}] = {self.limited(-99, 99, 'i32')};")
            elif kind < 0.75 or not depth:
                name = self.r.choice(list(self.changeable))
                lines.append(f"{name} = {self.limited(*self.changeable[name])};")
            elif kind < 0.9:
                lines += [f"if {self.condition(1)} {{", *self.block(depth - 1, 2), "} else {", *self.block(depth - 1, 2), "}"]
            else:
                name = self.name()
                self.numbers.append(name)
                lines += [f"for {name} in 0..{self.r.randint(1, 4)} {{", *self.block(depth - 1, 2), "}"]
                self.numbers.remove(name)
        if depth < 2:  # the names of this block end here
            self.numbers, self.changeable, self.arrays = numbers, changeable, arrays
        return lines

    def program(self) -> tuple[list[str], str, str, str]:
        parameters, requires = [], []
        for name, base in zip("abc", self.r.sample(list(TYPES), 3)):
            low, high = TYPES[base]
            parameters.append(f"{name}: {base}({low}..={high})")
            requires.append(f"{name} == {self.r.randint(low, high)}")
            self.numbers.append(name)
        parameters.append("at: u8(0..=2)")
        requires.append(f"at == {self.r.randint(0, 2)}")
        body = "\n".join(self.block(2, 6))
        return requires, ", ".join(parameters), body, self.number(2)


def source(parts: tuple, number: int, contract: str = "") -> str:
    requires, parameters, body, result = parts
    return (f"fn f{number}({parameters}) -> i32\nrequires {{ {' && '.join(requires)} }}\n{contract}\n"
            f"{{\n{body}\nreturn {result};\n}}\n")


def accepted(text: str) -> tuple[str, str]:
    """Answer of Cascabel (yes, no, no time) and the C code."""
    try:
        checked = TypeChecker(parse_source(text, filename="random")).check()
        report = verify_program(checked, timeout_ms=8000)
    except CascabelError as error:
        return f"error: {error}", ""
    if any(f.kind == "timeout" for f in report.all_failures()):
        return "no time", ""
    return ("yes" if report.passed else "no"), generate_cbmc_c(checked)


def run_c(c_code: str, number: int, compiler: str) -> str:
    """Result printed by the program, or the error of the sanitizer."""
    start = c_code.index("int main(void)")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        (path / "p.c").write_text("#include <stdio.h>\n" + c_code[:start] + MAIN.format(n=number, args=ARGS[number]))
        built = subprocess.run([compiler, "-std=c99", "-w", "-O1", "-fsanitize=undefined", "-fno-sanitize-recover=undefined",
                                str(path / "p.c"), "-o", str(path / "p")], capture_output=True, text=True)
        if built.returncode:
            return "does not compile: " + built.stderr[:300]
        ran = subprocess.run([str(path / "p")], capture_output=True, text=True, timeout=10)
        return ran.stdout.strip() if ran.returncode == 0 else "fails: " + ran.stderr[:300]


MAIN = 'int main(void) {{ printf("%d", (int)f{n}({args})); return 0; }}\n'
ARGS: dict[int, str] = {}


def check(job: tuple[int, str]) -> tuple[int, str, str]:
    seed, compiler = job
    parts = Writer(seed).program()
    ARGS[seed] = ", ".join(r.split("==")[1].strip() for r in parts[0])
    text = source(parts, seed)
    answer, c_code = accepted(text)
    if answer != "yes":
        return seed, "bad program" if answer.startswith("error") else f"without contract: {answer}", answer
    result = run_c(c_code, seed, compiler)
    if not result.lstrip("-").isdigit():
        return seed, "WRONG", f"accepted, but in C it {result}\n{text}"
    value = result if not result.startswith("-") else f"({result})"
    same, _ = accepted(source(parts, seed, f"ensures {{ result == {value} }}"))
    other, _ = accepted(source(parts, seed, f"ensures {{ result != {value} }}"))
    if "no time" in (same, other):
        return seed, "with contract: no time", ""
    if (same, other) != ("yes", "no"):
        return seed, "WRONG", f"C gives {result}; '== {result}' accepted: {same}; '!= {result}' accepted: {other}\n{text}"
    return seed, "same as C", ""


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("programs", type=int, nargs="?", default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--compiler", default="cc")
    options = parser.parse_args()
    jobs = [(options.seed * 1_000_000 + i, options.compiler) for i in range(options.programs)]
    counts: Counter = Counter()
    with ProcessPoolExecutor() as pool:
        for seed, answer, detail in pool.map(check, jobs, chunksize=4):
            counts[answer] += 1
            if answer in ("WRONG", "bad program") and counts[answer] <= 3:
                print(f"--- program {seed}: {answer}\n{detail}\n")
    for answer, count in counts.most_common():
        print(f"{count:6d}  {answer}")
    return 1 if counts["WRONG"] or counts["bad program"] or not counts["same as C"] else 0


if __name__ == "__main__":
    sys.exit(main())
