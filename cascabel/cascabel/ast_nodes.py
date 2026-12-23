"""AST node definitions, types, and source span errors for Cascabel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class Span:
    """Source location (1-based line and column)."""

    line: int
    col: int
    end_line: int = 0
    end_col: int = 0

    def __str__(self) -> str:
        return f"{self.line}:{self.col}"


class CascabelError(Exception):
    """Base error raised with source line/column metadata."""

    def __init__(self, message: str, span: Optional[Span] = None, phase: str = "compiler") -> None:
        self.message = message
        self.span = span
        self.phase = phase
        loc = f" at {span}" if span else ""
        super().__init__(f"[{phase}]{loc}: {message}")


# --- Types ---

STORAGE_BOUNDS: dict[str, tuple[int, int]] = {
    "u8": (0, 255),
    "u16": (0, 65535),
    "u32": (0, 4294967295),
    "i16": (-32768, 32767),
    "i32": (-2147483648, 2147483647),
}

Q15_SCALE = 32768
Q15_MIN = -32768
Q15_MAX = 32767


def float_to_q15_raw(value: float) -> int:
    """Convert a float in [-1.0, 1.0] to signed Q15 raw integer."""
    raw = int(round(value * Q15_SCALE))
    if raw > Q15_MAX:
        return Q15_MAX
    if raw < Q15_MIN:
        return Q15_MIN
    return raw


@dataclass(frozen=True)
class TypeSpec:
    """Base type representation."""

    def cpp_type(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class VoidType(TypeSpec):
    def cpp_type(self) -> str:
        return "void"

    def __str__(self) -> str:
        return "void"


@dataclass(frozen=True)
class BoolType(TypeSpec):
    def cpp_type(self) -> str:
        return "bool"

    def __str__(self) -> str:
        return "bool"


@dataclass(frozen=True)
class IntRangeType(TypeSpec):
    base: str  # u8, u16, u32, i16, i32
    min_val: int
    max_val: int

    def cpp_type(self) -> str:
        mapping = {
            "u8": "uint8_t",
            "u16": "uint16_t",
            "u32": "uint32_t",
            "i16": "int16_t",
            "i32": "int32_t",
        }
        return mapping[self.base]

    def __str__(self) -> str:
        lo, hi = STORAGE_BOUNDS[self.base]
        if self.min_val == lo and self.max_val == hi:
            return self.base
        return f"{self.base}({self.min_val}..={self.max_val})"


@dataclass(frozen=True)
class Q15Type(TypeSpec):
    min_raw: int = Q15_MIN
    max_raw: int = Q15_MAX

    def cpp_type(self) -> str:
        return "int16_t"

    def __str__(self) -> str:
        if self.min_raw == Q15_MIN and self.max_raw == Q15_MAX:
            return "q15"
        return f"q15({self.min_raw / Q15_SCALE:.4f}..={self.max_raw / Q15_SCALE:.4f})"


@dataclass(frozen=True)
class ArrayType(TypeSpec):
    elem: TypeSpec
    size: int

    def cpp_type(self) -> str:
        # Multi-dimensional arrays are flattened into CascabelArray<...> or raw C arrays
        return f"CascabelArray<{self.elem.cpp_type()}, {self.size}>"

    def __str__(self) -> str:
        return f"[{self.elem}; {self.size}]"


@dataclass(frozen=True)
class NamedTypeRef(TypeSpec):
    """Unresolved type name (struct or enum) resolved during typechecking."""

    name: str

    def cpp_type(self) -> str:
        return self.name

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class StructType(TypeSpec):
    name: str
    fields: tuple[tuple[str, TypeSpec], ...]

    def cpp_type(self) -> str:
        return self.name

    def field_type(self, field_name: str) -> Optional[TypeSpec]:
        for fname, ftype in self.fields:
            if fname == field_name:
                return ftype
        return None

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class EnumType(TypeSpec):
    name: str
    variants: tuple[str, ...]

    def cpp_type(self) -> str:
        return self.name

    def variant_index(self, variant: str) -> Optional[int]:
        try:
            return self.variants.index(variant)
        except ValueError:
            return None

    def __str__(self) -> str:
        return self.name


# --- Expressions ---

@dataclass
class Expr:
    span: Span
    inferred_type: Optional[TypeSpec] = field(default=None, init=False, repr=False)


@dataclass
class IntLit(Expr):
    value: int


@dataclass
class FloatLit(Expr):
    value: float


@dataclass
class BoolLit(Expr):
    value: bool


@dataclass
class VarRef(Expr):
    name: str


@dataclass
class EnumLit(Expr):
    enum_name: str
    variant: str


@dataclass
class ArrayLit(Expr):
    elements: list[Expr]


@dataclass
class ArrayRepeatLit(Expr):
    value: Expr
    count: int


@dataclass
class StructLit(Expr):
    struct_name: str
    fields: list[tuple[str, Expr]]


@dataclass
class FieldAccess(Expr):
    target: Expr
    field_name: str


@dataclass
class IndexAccess(Expr):
    target: Expr
    index: Expr


@dataclass
class UnaryOp(Expr):
    op: str  # "-", "!"
    operand: Expr


@dataclass
class BinaryOp(Expr):
    op: str
    left: Expr
    right: Expr


@dataclass
class CastExpr(Expr):
    expr: Expr
    target_type: TypeSpec


@dataclass
class CallExpr(Expr):
    func_name: str
    args: list[Expr]


@dataclass
class QuantExpr(Expr):
    """Bounded quantifier for contracts: forall/exists i in 0..N => body."""

    kind: str  # "forall" | "exists"
    var_name: str
    bound: int
    body: Expr


# --- Statements & LValues ---

@dataclass
class LValue:
    span: Span


@dataclass
class VarLValue(LValue):
    name: str


@dataclass
class FieldLValue(LValue):
    target: LValue
    field_name: str


@dataclass
class IndexLValue(LValue):
    target: LValue
    index: Expr


@dataclass
class Stmt:
    span: Span


@dataclass
class LetStmt(Stmt):
    name: str
    mutable: bool
    type_ann: TypeSpec
    init: Expr


@dataclass
class AssignStmt(Stmt):
    target: LValue
    value: Expr


@dataclass
class IfStmt(Stmt):
    cond: Expr
    then_body: list[Stmt]
    else_body: list[Stmt]


@dataclass
class ForStmt(Stmt):
    var_name: str
    bound_expr: Expr  # must evaluate to compile-time positive integer
    bound_val: int = 0
    invariants: list[Expr] = field(default_factory=list)
    body: list[Stmt] = field(default_factory=list)


@dataclass
class ReturnStmt(Stmt):
    value: Optional[Expr]


@dataclass
class ProveStmt(Stmt):
    cond: Expr


@dataclass
class ExprStmt(Stmt):
    expr: Expr


# --- Top-level Declarations ---

@dataclass
class BoardDecl:
    name: str
    span: Span


@dataclass
class PinConfigDecl:
    path: str
    span: Span


@dataclass
class GpioDecl:
    name: str
    pin_ref: int | str  # int GPIO or macro name from pin_config.h
    span: Span


@dataclass
class I2cDecl:
    name: str
    address: int
    who_am_i_reg: Optional[int]
    expected_ids: list[int]
    span: Span


@dataclass
class SpiDecl:
    name: str
    bus: str  # "HSPI" | "FSPI"
    cs_pin: int | str
    sck_pin: int | str
    miso_pin: int | str
    mosi_pin: int | str
    span: Span


@dataclass
class LoraConfigDecl:
    sf: int
    bw_khz: float
    cr: int
    max_payload: int
    airtime_budget_ms: float
    span: Span


@dataclass
class ConstDecl:
    name: str
    type_ann: TypeSpec
    value: Expr
    span: Span


@dataclass
class StructDecl:
    name: str
    fields: list[tuple[str, TypeSpec, Span]]
    span: Span


@dataclass
class EnumDecl:
    name: str
    variants: list[str]
    span: Span


@dataclass
class Param:
    name: str
    type_ann: TypeSpec
    span: Span


@dataclass
class FnDecl:
    name: str
    params: list[Param]
    return_type: TypeSpec
    requires: list[Expr]
    ensures: list[Expr]
    body: list[Stmt]
    attributes: list[str]
    span: Span


@dataclass
class CppBlockDecl:
    """Optional Arduino sketch driver block (setup/loop helpers) emitted verbatim after verified functions."""

    code: str
    span: Span


@dataclass
class Program:
    board: Optional[BoardDecl] = None
    pin_config: Optional[PinConfigDecl] = None
    gpios: list[GpioDecl] = field(default_factory=list)
    i2c_devices: list[I2cDecl] = field(default_factory=list)
    spi_devices: list[SpiDecl] = field(default_factory=list)
    lora_config: Optional[LoraConfigDecl] = None
    consts: list[ConstDecl] = field(default_factory=list)
    structs: list[StructDecl] = field(default_factory=list)
    enums: list[EnumDecl] = field(default_factory=list)
    functions: list[FnDecl] = field(default_factory=list)
    cpp_blocks: list[CppBlockDecl] = field(default_factory=list)
