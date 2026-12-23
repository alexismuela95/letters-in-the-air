"""Static type checker, constant evaluator, and structural safety checks for Cascabel."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .ast_nodes import (
    ArrayLit,
    ArrayRepeatLit,
    ArrayType,
    AssignStmt,
    BinaryOp,
    BoolLit,
    BoolType,
    CallExpr,
    CascabelError,
    CastExpr,
    ConstDecl,
    EnumDecl,
    EnumLit,
    EnumType,
    Expr,
    ExprStmt,
    FieldAccess,
    FieldLValue,
    FloatLit,
    FnDecl,
    ForStmt,
    IfStmt,
    IndexAccess,
    IndexLValue,
    IntLit,
    IntRangeType,
    LetStmt,
    LValue,
    NamedTypeRef,
    Program,
    ProveStmt,
    Q15_MAX,
    Q15_MIN,
    Q15Type,
    QuantExpr,
    ReturnStmt,
    Span,
    STORAGE_BOUNDS,
    StructDecl,
    StructLit,
    StructType,
    TypeSpec,
    UnaryOp,
    VarLValue,
    VarRef,
    VoidType,
    float_to_q15_raw,
)

from .hardware import load_pin_config, resolve_declared_gpios

# Names that the generated C++ cannot use, and `result`, which contracts reserve.
RESERVED_NAMES = frozenset(
    """result alignas alignof and and_eq asm auto bitand bitor bool break case catch char char16_t char32_t class
    compl const constexpr const_cast continue decltype default delete do double dynamic_cast else enum explicit
    export extern false float for friend goto if inline int int8_t int16_t int32_t int64_t long mutable namespace
    new noexcept not not_eq nullptr operator or or_eq private protected public register reinterpret_cast return
    short signed sizeof static static_assert static_cast struct switch template this thread_local throw true try
    typedef typeid typename uint8_t uint16_t uint32_t uint64_t union unsigned using virtual void volatile wchar_t
    while xor xor_eq main CascabelArray cascabel_assert CASCABEL_ASSUME CASCABEL_ASSERT CASCABEL_RUNTIME_CHECKS
    NULL EOF HIGH LOW INPUT OUTPUT INPUT_PULLUP INPUT_PULLDOWN OPEN_DRAIN PULLUP PULLDOWN ANALOG CHANGE RISING FALLING
    LSBFIRST MSBFIRST PI HALF_PI TWO_PI DEG_TO_RAD RAD_TO_DEG EULER SERIAL DISPLAY DEFAULT EXTERNAL F PSTR PROGMEM
    IRAM_ATTR abs min max round constrain radians degrees sq bit bitRead bitSet bitClear bitWrite lowByte highByte
    interrupts noInterrupts _min _max assert setup loop delay millis micros""".split()
)

FORBIDDEN_BUILTINS = {"malloc", "calloc", "realloc", "free", "new", "delete"}


@dataclass(frozen=True)
class BuiltinSig:
    name: str
    params: tuple[TypeSpec, ...]
    ret: TypeSpec
    pure: bool = True


def _u8_full() -> IntRangeType:
    return IntRangeType("u8", 0, 255)


def _u16_full() -> IntRangeType:
    return IntRangeType("u16", 0, 65535)


def _u32_full() -> IntRangeType:
    return IntRangeType("u32", 0, 4294967295)


def _i32_full() -> IntRangeType:
    return IntRangeType("i32", -2147483648, 2147483647)


def _q15_full() -> Q15Type:
    return Q15Type(Q15_MIN, Q15_MAX)


def _q15_unit() -> Q15Type:
    return Q15Type(0, Q15_MAX)


BUILTINS: dict[str, BuiltinSig] = {
    "q15_raw": BuiltinSig("q15_raw", (_q15_full(),), IntRangeType("i32", Q15_MIN, Q15_MAX)),
    "q15_from_raw": BuiltinSig("q15_from_raw", (IntRangeType("i32", Q15_MIN, Q15_MAX),), _q15_full()),
    "q15_clamp01": BuiltinSig("q15_clamp01", (_i32_full(),), _q15_unit()),
    "q15_clamp": BuiltinSig("q15_clamp", (_i32_full(), _q15_full(), _q15_full()), _q15_full()),
    "q15_mul": BuiltinSig("q15_mul", (_q15_full(), _q15_full()), _q15_full()),
    "q15_acc_init": BuiltinSig("q15_acc_init", (_q15_full(),), _i32_full()),
    "q15_mac_step": BuiltinSig("q15_mac_step", (_i32_full(), _q15_full(), _q15_full()), _i32_full()),
    "q15_acc_to_raw": BuiltinSig("q15_acc_to_raw", (_i32_full(),), _i32_full()),
    "q15_relu": BuiltinSig("q15_relu", (_i32_full(),), _i32_full()),
    "q15_div01": BuiltinSig("q15_div01", (_i32_full(), _i32_full()), _q15_unit()),
    "i32_max": BuiltinSig("i32_max", (_i32_full(), _i32_full()), _i32_full()),
    "i32_min": BuiltinSig("i32_min", (_i32_full(), _i32_full()), _i32_full()),
    "i32_clamp": BuiltinSig("i32_clamp", (_i32_full(), _i32_full(), _i32_full()), _i32_full()),
    "select_i32": BuiltinSig("select_i32", (BoolType(), _i32_full(), _i32_full()), _i32_full()),
    "select_u8": BuiltinSig("select_u8", (BoolType(), _u8_full(), _u8_full()), _u8_full()),
    "gpio_mode": BuiltinSig("gpio_mode", (_u8_full(), BoolType()), VoidType(), pure=False),
    "gpio_write": BuiltinSig("gpio_write", (_u8_full(), BoolType()), VoidType(), pure=False),
    "delay_ms": BuiltinSig("delay_ms", (_u32_full(),), VoidType(), pure=False),
    "lora_tx_len": BuiltinSig("lora_tx_len", (_u8_full(),), _i32_full(), pure=False),
}


@dataclass
class CheckedProgram:
    program: Program
    structs: dict[str, StructType]
    enums: dict[str, EnumType]
    consts: dict[str, tuple[TypeSpec, Any]]
    functions: dict[str, FnDecl]
    fixed_op_counts: dict[str, int] = field(default_factory=dict)
    declared_gpios: dict[str, int] = field(default_factory=dict)
    gpio_decl_names: set[str] = field(default_factory=set)


def _is_int_type(t: TypeSpec) -> bool:
    return isinstance(t, IntRangeType)


def _is_q15_type(t: TypeSpec) -> bool:
    return isinstance(t, Q15Type)


def _types_compatible(expected: TypeSpec, actual: TypeSpec) -> bool:
    """Structural type compatibility (ignoring refined numeric bounds, checked by Z3)."""
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, IntRangeType) and isinstance(actual, IntRangeType):
        return True
    if isinstance(expected, Q15Type) and isinstance(actual, Q15Type):
        return True
    if isinstance(expected, ArrayType) and isinstance(actual, ArrayType):
        return expected.size == actual.size and _types_compatible(expected.elem, actual.elem)
    if isinstance(expected, StructType) and isinstance(actual, StructType):
        return expected.name == actual.name
    if isinstance(expected, EnumType) and isinstance(actual, EnumType):
        return expected.name == actual.name
    return expected == actual


class TypeChecker:
    """Resolve types, evaluate constants, enforce language restrictions."""

    def __init__(
        self,
        program: Program,
        source_dir: Optional[Path] = None,
        pin_config_override: Optional[Path] = None,
    ) -> None:
        self.program = program
        self.source_dir = source_dir
        self.pin_config_override = pin_config_override
        self.structs: dict[str, StructType] = {}
        self.enums: dict[str, EnumType] = {}
        self.consts: dict[str, tuple[TypeSpec, Any]] = {}
        self.declared_gpios: dict[str, int] = {}
        self.gpio_decl_names: set[str] = set()
        self.functions: dict[str, FnDecl] = {}
        self.call_graph: dict[str, set[str]] = {}
        self.fixed_op_counts: dict[str, int] = {}

    def _check_declared_names(self) -> None:
        """Names of the C++ language or of common Arduino macros would change or break the generated code."""
        p = self.program
        named = [*p.structs, *p.enums, *p.consts, *p.gpios, *p.functions]
        names = [(d.name, d.span) for d in named]
        names += [(v, e.span) for e in p.enums for v in e.variants]
        names += [(name, span) for s in p.structs for name, _, span in s.fields]
        for name, span in names:
            if name in RESERVED_NAMES or name.startswith("__"):
                raise CascabelError(f"'{name}' is a reserved name", span, phase="typechecker")

    def check(self) -> CheckedProgram:
        self._check_declared_names()
        self._register_types()
        self._resolve_consts()
        self._resolve_gpios()
        self._register_functions()
        for fn in self.program.functions:
            self._check_function(fn)
        self._check_no_recursion()
        for fn in self.program.functions:
            if "fixed_ops" in fn.attributes:
                self.fixed_op_counts[fn.name] = self._verify_fixed_ops_block(fn.body, fn.name)
        return CheckedProgram(
            program=self.program,
            structs=self.structs,
            enums=self.enums,
            consts=self.consts,
            functions=self.functions,
            fixed_op_counts=self.fixed_op_counts,
            declared_gpios=self.declared_gpios,
            gpio_decl_names=self.gpio_decl_names,
        )

    def _resolve_type(self, t: TypeSpec, span: Span, visiting: Optional[set[str]] = None) -> TypeSpec:
        if isinstance(t, NamedTypeRef):
            if t.name in self.structs:
                return self.structs[t.name]
            if t.name in self.enums:
                return self.enums[t.name]
            raise CascabelError(f"Unknown type '{t.name}'", span, phase="typechecker")
        if isinstance(t, ArrayType):
            return ArrayType(elem=self._resolve_type(t.elem, span, visiting), size=t.size)
        return t

    def _register_types(self) -> None:
        for e in self.program.enums:
            if e.name in self.enums or e.name in self.structs:
                raise CascabelError(f"Duplicate type name '{e.name}'", e.span, phase="typechecker")
            if len(set(e.variants)) != len(e.variants):
                raise CascabelError(f"Duplicate variant in enum '{e.name}'", e.span, phase="typechecker")
            self.enums[e.name] = EnumType(name=e.name, variants=tuple(e.variants))

        struct_map: dict[str, StructDecl] = {}
        for s in self.program.structs:
            if s.name in self.enums or s.name in struct_map:
                raise CascabelError(f"Duplicate type name '{s.name}'", s.span, phase="typechecker")
            struct_map[s.name] = s

        resolving: set[str] = set()

        def resolve_struct(name: str) -> StructType:
            if name in self.structs:
                return self.structs[name]
            if name in resolving:
                raise CascabelError(
                    f"Recursive struct definition involving '{name}' is forbidden",
                    struct_map[name].span,
                    phase="typechecker",
                )
            resolving.add(name)
            decl = struct_map[name]
            seen_fields: set[str] = set()
            fields: list[tuple[str, TypeSpec]] = []
            for fname, ftype, fspan in decl.fields:
                if fname in seen_fields:
                    raise CascabelError(f"Duplicate field '{fname}' in struct '{name}'", fspan, phase="typechecker")
                seen_fields.add(fname)
                resolved_ft = self._resolve_struct_field_type(ftype, fspan, struct_map, resolve_struct)
                fields.append((fname, resolved_ft))
            resolving.remove(name)
            st = StructType(name=name, fields=tuple(fields))
            self.structs[name] = st
            return st

        for name in struct_map:
            resolve_struct(name)

    def _resolve_struct_field_type(
        self,
        t: TypeSpec,
        span: Span,
        struct_map: dict[str, StructDecl],
        resolve_struct: Any,
    ) -> TypeSpec:
        if isinstance(t, NamedTypeRef):
            if t.name in struct_map:
                return resolve_struct(t.name)
            if t.name in self.enums:
                return self.enums[t.name]
            raise CascabelError(f"Unknown type '{t.name}'", span, phase="typechecker")
        if isinstance(t, ArrayType):
            return ArrayType(
                elem=self._resolve_struct_field_type(t.elem, span, struct_map, resolve_struct),
                size=t.size,
            )
        if isinstance(t, VoidType):
            raise CascabelError("Struct fields cannot have type 'void'", span, phase="typechecker")
        return t

    def _eval_const(self, expr: Expr, expected: TypeSpec) -> Any:
        value = self._const_value(expr, expected)
        self._check_const_range(value, expected, expr.span)
        return value

    def _check_const_range(self, value: Any, expected: TypeSpec, span: Span) -> None:
        """Every number of a constant fits in its type, also when it comes from another constant."""
        if isinstance(expected, ArrayType):
            for item in value:
                self._check_const_range(item, expected.elem, span)
        elif isinstance(expected, IntRangeType) and not expected.min_val <= value <= expected.max_val:
            raise CascabelError(f"Constant {value} out of range for {expected}", span, phase="typechecker")
        elif isinstance(expected, Q15Type) and not expected.min_raw <= value <= expected.max_raw:
            raise CascabelError(f"q15 constant (raw {value}) out of range for {expected}", span, phase="typechecker")

    def _const_value(self, expr: Expr, expected: TypeSpec) -> Any:
        number = expr.operand if isinstance(expr, UnaryOp) and expr.op == "-" else expr
        if _is_q15_type(expected) and isinstance(number, (IntLit, FloatLit)) and number.value > 1:
            raise CascabelError(f"q15 constant {number.value} is out of [-1.0, 1.0]", expr.span, phase="typechecker")
        if isinstance(expr, IntLit):
            if _is_int_type(expected):
                assert isinstance(expected, IntRangeType)
                if not (expected.min_val <= expr.value <= expected.max_val):
                    raise CascabelError(
                        f"Constant {expr.value} out of range for {expected}",
                        expr.span,
                        phase="typechecker",
                    )
                expr.inferred_type = expected
                return expr.value
            if _is_q15_type(expected):
                raw = float_to_q15_raw(float(expr.value))
                expr.inferred_type = expected
                return raw
            raise CascabelError(f"Expected {expected}, got integer literal", expr.span, phase="typechecker")

        if isinstance(expr, FloatLit):
            if not _is_q15_type(expected):
                raise CascabelError(f"Float literal only valid for q15, not {expected}", expr.span, phase="typechecker")
            assert isinstance(expected, Q15Type)
            raw = float_to_q15_raw(expr.value)
            if not (expected.min_raw <= raw <= expected.max_raw):
                raise CascabelError(
                    f"q15 constant {expr.value} (raw {raw}) out of range {expected}",
                    expr.span,
                    phase="typechecker",
                )
            expr.inferred_type = expected
            return raw

        if isinstance(expr, UnaryOp) and expr.op == "-":
            if isinstance(expr.operand, IntLit) and _is_int_type(expected):
                val = -expr.operand.value
                assert isinstance(expected, IntRangeType)
                if not (expected.min_val <= val <= expected.max_val):
                    raise CascabelError(f"Constant {val} out of range for {expected}", expr.span, phase="typechecker")
                expr.operand.inferred_type = expected
                expr.inferred_type = expected
                return val
            if isinstance(expr.operand, (FloatLit, IntLit)) and _is_q15_type(expected):
                fval = -float(expr.operand.value)
                raw = float_to_q15_raw(fval)
                assert isinstance(expected, Q15Type)
                if not (expected.min_raw <= raw <= expected.max_raw):
                    raise CascabelError(f"q15 constant {fval} out of range for {expected}", expr.span, phase="typechecker")
                expr.operand.inferred_type = expected
                expr.inferred_type = expected
                return raw

        if isinstance(expr, BoolLit):
            if not isinstance(expected, BoolType):
                raise CascabelError(f"Expected {expected}, got bool", expr.span, phase="typechecker")
            expr.inferred_type = expected
            return expr.value

        if isinstance(expr, VarRef) and expr.name in self.consts:
            ctype, cval = self.consts[expr.name]
            if not _types_compatible(expected, ctype):
                raise CascabelError(f"Expected {expected}, got {ctype}", expr.span, phase="typechecker")
            expr.inferred_type = ctype
            return cval

        if isinstance(expr, ArrayLit):
            if not isinstance(expected, ArrayType):
                raise CascabelError(f"Expected {expected}, got array literal", expr.span, phase="typechecker")
            if len(expr.elements) != expected.size:
                raise CascabelError(
                    f"Array literal length {len(expr.elements)} does not match expected {expected.size}",
                    expr.span,
                    phase="typechecker",
                )
            vals = [self._eval_const(el, expected.elem) for el in expr.elements]
            expr.inferred_type = expected
            return vals

        if isinstance(expr, ArrayRepeatLit):
            if not isinstance(expected, ArrayType):
                raise CascabelError(f"Expected {expected}, got array repeat literal", expr.span, phase="typechecker")
            if expr.count != expected.size:
                raise CascabelError(
                    f"Array repeat size {expr.count} does not match expected {expected.size}",
                    expr.span,
                    phase="typechecker",
                )
            v = self._eval_const(expr.value, expected.elem)
            expr.inferred_type = expected
            return [v for _ in range(expr.count)]

        raise CascabelError("Non-constant expression in const declaration", expr.span, phase="typechecker")

    def _resolve_consts(self) -> None:
        for c in self.program.consts:
            if c.name in self.consts:
                raise CascabelError(f"Duplicate constant '{c.name}'", c.span, phase="typechecker")
            rtype = self._resolve_type(c.type_ann, c.span)
            c.type_ann = rtype
            val = self._eval_const(c.value, rtype)
            self.consts[c.name] = (rtype, val)

    def _resolve_gpios(self) -> None:
        seen: set[str] = set()
        for g in self.program.gpios:
            if g.name in seen:
                raise CascabelError(f"Duplicate use_gpio '{g.name}'", g.span, phase="typechecker")
            if g.name in self.consts:
                raise CascabelError(
                    f"use_gpio '{g.name}' collides with existing constant",
                    g.span,
                    phase="typechecker",
                )
            seen.add(g.name)
        self.gpio_decl_names = seen
        pin_cfg, _, _ = load_pin_config(
            self.program,
            source_dir=self.source_dir,
            override_pin_config=self.pin_config_override,
        )
        resolved, _ = resolve_declared_gpios(self.program, pin_cfg)
        self.declared_gpios = resolved

    def _register_functions(self) -> None:
        for fn in self.program.functions:
            if fn.name in self.functions or fn.name in BUILTINS or fn.name in FORBIDDEN_BUILTINS:
                raise CascabelError(f"Invalid or duplicate function name '{fn.name}'", fn.span, phase="typechecker")
            for p in fn.params:
                p.type_ann = self._resolve_type(p.type_ann, p.span)
            fn.return_type = self._resolve_type(fn.return_type, fn.span)
            self.functions[fn.name] = fn
            self.call_graph[fn.name] = set()

    def _check_new_name(self, name: str, env: dict[str, tuple[TypeSpec, bool]], span: Span) -> None:
        """A name has one meaning in the whole function: the verifier and C++ have different scope rules."""
        reason = None
        if name in RESERVED_NAMES or name.startswith("__"):
            reason = "is a reserved name"
        elif name in env:
            reason = "is already used in this function (shadowing is not allowed)"
        elif name in self.consts:
            reason = "is already the name of a constant"
        elif name in self.gpio_decl_names:
            reason = "is already the name of a use_gpio"
        elif name in self.functions or name in BUILTINS:
            reason = "is already the name of a function"
        if reason:
            raise CascabelError(f"'{name}' {reason}", span, phase="typechecker")

    def _check_function(self, fn: FnDecl) -> None:
        env: dict[str, tuple[TypeSpec, bool]] = {}
        for p in fn.params:
            self._check_new_name(p.name, env, p.span)
            env[p.name] = (p.type_ann, False)

        # Check requires (without `result`)
        for req in fn.requires:
            rt = self._check_expr(req, env, fn.name, expected=BoolType(), in_contract=True)
            if not isinstance(rt, BoolType):
                raise CascabelError("requires clause must be bool", req.span, phase="typechecker")

        # Check ensures (with `result` if non-void)
        ens_env = dict(env)
        if not isinstance(fn.return_type, VoidType):
            ens_env["result"] = (fn.return_type, False)
        for ens in fn.ensures:
            et = self._check_expr(ens, ens_env, fn.name, expected=BoolType(), in_contract=True)
            if not isinstance(et, BoolType):
                raise CascabelError("ensures clause must be bool", ens.span, phase="typechecker")

        # Check body
        has_return = self._check_block(fn.body, dict(env), fn)
        if not isinstance(fn.return_type, VoidType) and not has_return:
            raise CascabelError(
                f"Function '{fn.name}' with return type {fn.return_type} may finish without returning",
                fn.span,
                phase="typechecker",
            )

    def _verify_fixed_ops_block(self, stmts: list[Any], fn_name: str) -> int:
        total = 0
        for st in stmts:
            if isinstance(st, (IfStmt, ForStmt)) and self._contains_return(st):
                raise CascabelError(
                    f"#[fixed_ops] violation in '{fn_name}': a return inside 'if' or 'for' skips operations",
                    st.span,
                    phase="typechecker",
                )
            if isinstance(st, (LetStmt, AssignStmt)):
                expr = st.init if isinstance(st, LetStmt) else st.value
                total += self._count_expr_ops(expr)
            elif isinstance(st, ReturnStmt):
                if st.value is not None:
                    total += self._count_expr_ops(st.value)
            elif isinstance(st, ForStmt):
                body_ops = self._verify_fixed_ops_block(st.body, fn_name)
                total += st.bound_val * body_ops
            elif isinstance(st, IfStmt):
                then_ops = self._verify_fixed_ops_block(st.then_body, fn_name)
                else_ops = self._verify_fixed_ops_block(st.else_body, fn_name)
                if then_ops != else_ops:
                    raise CascabelError(
                        f"#[fixed_ops] violation in '{fn_name}': unbalanced branch costs ({then_ops} vs {else_ops})",
                        st.span,
                        phase="typechecker",
                    )
                total += self._count_expr_ops(st.cond) + then_ops
            elif isinstance(st, ProveStmt):
                pass
            elif isinstance(st, ExprStmt):
                total += self._count_expr_ops(st.expr)
        return total

    def _contains_return(self, st: Any) -> bool:
        if isinstance(st, ReturnStmt):
            return True
        inner = st.then_body + st.else_body if isinstance(st, IfStmt) else st.body if isinstance(st, ForStmt) else []
        return any(self._contains_return(x) for x in inner)

    def _count_expr_ops(self, expr: Expr) -> int:
        if isinstance(expr, BinaryOp) and expr.op in ("&&", "||", "==>"):
            raise CascabelError(
                f"#[fixed_ops] violation: '{expr.op}' does not always evaluate its right side",
                expr.span,
                phase="typechecker",
            )
        if isinstance(expr, (IntLit, FloatLit, BoolLit, VarRef, EnumLit)):
            return 0
        if isinstance(expr, UnaryOp):
            return 1 + self._count_expr_ops(expr.operand)
        if isinstance(expr, CastExpr):
            return self._count_expr_ops(expr.expr)
        if isinstance(expr, BinaryOp):
            return 1 + self._count_expr_ops(expr.left) + self._count_expr_ops(expr.right)
        if isinstance(expr, FieldAccess):
            return self._count_expr_ops(expr.target)
        if isinstance(expr, IndexAccess):
            return 1 + self._count_expr_ops(expr.target) + self._count_expr_ops(expr.index)
        if isinstance(expr, ArrayLit):
            return sum(self._count_expr_ops(e) for e in expr.elements)
        if isinstance(expr, ArrayRepeatLit):
            return self._count_expr_ops(expr.value)
        if isinstance(expr, StructLit):
            return sum(self._count_expr_ops(v) for _, v in expr.fields)
        if isinstance(expr, CallExpr):
            arg_ops = sum(self._count_expr_ops(a) for a in expr.args)
            if expr.func_name in self.fixed_op_counts:
                return 1 + arg_ops + self.fixed_op_counts[expr.func_name]
            if expr.func_name in self.functions:
                callee = self.functions[expr.func_name]
                if "fixed_ops" not in callee.attributes:
                    raise CascabelError(
                        f"#[fixed_ops] function cannot call non-fixed_ops function '{expr.func_name}'",
                        expr.span,
                        phase="typechecker",
                    )
                return 1 + arg_ops + self._verify_fixed_ops_block(callee.body, callee.name)
            return 1 + arg_ops
        return 0

    def _check_block(self, stmts: list[Any], env: dict[str, tuple[TypeSpec, bool]], fn: FnDecl) -> bool:
        returned = False
        for st in stmts:
            if returned:
                raise CascabelError("Unreachable statement after return", st.span, phase="typechecker")
            if isinstance(st, LetStmt):
                self._check_new_name(st.name, env, st.span)
                st.type_ann = self._resolve_type(st.type_ann, st.span)
                val_t = self._check_expr(st.init, env, fn.name, expected=st.type_ann)
                if not _types_compatible(st.type_ann, val_t):
                    raise CascabelError(
                        f"Cannot initialize '{st.name}: {st.type_ann}' with {val_t}",
                        st.span,
                        phase="typechecker",
                    )
                env[st.name] = (st.type_ann, st.mutable)
            elif isinstance(st, AssignStmt):
                lhs_t = self._check_lvalue(st.target, env, fn.name)
                rhs_t = self._check_expr(st.value, env, fn.name, expected=lhs_t)
                if not _types_compatible(lhs_t, rhs_t):
                    raise CascabelError(
                        f"Cannot assign {rhs_t} to target of type {lhs_t}",
                        st.span,
                        phase="typechecker",
                    )
            elif isinstance(st, IfStmt):
                cond_t = self._check_expr(st.cond, env, fn.name, expected=BoolType())
                if not isinstance(cond_t, BoolType):
                    raise CascabelError("if condition must be bool", st.cond.span, phase="typechecker")
                r1 = self._check_block(st.then_body, dict(env), fn)
                r2 = self._check_block(st.else_body, dict(env), fn) if st.else_body else False
                if r1 and r2:
                    returned = True
            elif isinstance(st, ForStmt):
                bound = self._eval_loop_bound(st.bound_expr)
                st.bound_val = bound
                self._check_new_name(st.var_name, env, st.span)
                loop_env = dict(env)
                loop_env[st.var_name] = (IntRangeType("i32", 0, bound), False)
                for inv in st.invariants:
                    it = self._check_expr(inv, loop_env, fn.name, expected=BoolType(), in_contract=True)
                    if not isinstance(it, BoolType):
                        raise CascabelError("Loop invariant must be bool", inv.span, phase="typechecker")
                body_ret = self._check_block(st.body, loop_env, fn)
                if body_ret or self._contains_return(st):
                    raise CascabelError(
                        "'return' is not allowed inside 'for'",
                        st.span,
                        phase="typechecker",
                    )
            elif isinstance(st, ReturnStmt):
                if isinstance(fn.return_type, VoidType):
                    if st.value is not None:
                        raise CascabelError("Void function cannot return a value", st.span, phase="typechecker")
                else:
                    if st.value is None:
                        raise CascabelError("Missing return value", st.span, phase="typechecker")
                    rt = self._check_expr(st.value, env, fn.name, expected=fn.return_type)
                    if not _types_compatible(fn.return_type, rt):
                        raise CascabelError(
                            f"Return type mismatch: expected {fn.return_type}, got {rt}",
                            st.span,
                            phase="typechecker",
                        )
                returned = True
            elif isinstance(st, ProveStmt):
                pt = self._check_expr(st.cond, env, fn.name, expected=BoolType(), in_contract=True)
                if not isinstance(pt, BoolType):
                    raise CascabelError("prove! expression must be bool", st.span, phase="typechecker")
            elif isinstance(st, ExprStmt):
                self._check_expr(st.expr, env, fn.name)
        return returned

    def _eval_loop_bound(self, expr: Expr) -> int:
        if isinstance(expr, IntLit):
            if expr.value <= 0:
                raise CascabelError("Loop bound N must be > 0", expr.span, phase="typechecker")
            expr.inferred_type = IntRangeType("i32", expr.value, expr.value)
            return expr.value
        if isinstance(expr, VarRef) and expr.name in self.consts:
            ctype, cval = self.consts[expr.name]
            if isinstance(cval, int) and cval > 0 and isinstance(ctype, IntRangeType):
                expr.inferred_type = ctype
                return cval
        raise CascabelError(
            "For loop upper bound must be a compile-time positive constant integer",
            expr.span,
            phase="typechecker",
        )

    def _check_lvalue(self, lv: LValue, env: dict[str, tuple[TypeSpec, bool]], fn_name: str) -> TypeSpec:
        if isinstance(lv, VarLValue):
            if lv.name not in env:
                raise CascabelError(f"Undefined variable '{lv.name}'", lv.span, phase="typechecker")
            vtype, mutable = env[lv.name]
            if not mutable:
                raise CascabelError(f"Cannot assign to immutable variable '{lv.name}'", lv.span, phase="typechecker")
            return vtype
        if isinstance(lv, FieldLValue):
            base_t = self._check_lvalue(lv.target, env, fn_name)
            if not isinstance(base_t, StructType):
                raise CascabelError(f"Field access on non-struct type {base_t}", lv.span, phase="typechecker")
            ft = base_t.field_type(lv.field_name)
            if ft is None:
                raise CascabelError(f"Struct '{base_t.name}' has no field '{lv.field_name}'", lv.span, phase="typechecker")
            return ft
        if isinstance(lv, IndexLValue):
            base_t = self._check_lvalue(lv.target, env, fn_name)
            if not isinstance(base_t, ArrayType):
                raise CascabelError(f"Indexing non-array type {base_t}", lv.span, phase="typechecker")
            idx_t = self._check_expr(lv.index, env, fn_name)
            if not _is_int_type(idx_t):
                raise CascabelError("Array index must be an integer", lv.index.span, phase="typechecker")
            return base_t.elem
        raise CascabelError("Invalid assignment target", lv.span, phase="typechecker")

    def _check_expr(
        self,
        expr: Expr,
        env: dict[str, tuple[TypeSpec, bool]],
        fn_name: str,
        expected: Optional[TypeSpec] = None,
        in_contract: bool = False,
    ) -> TypeSpec:
        t = self._infer_expr(expr, env, fn_name, expected, in_contract)
        expr.inferred_type = t
        return t

    def _infer_expr(
        self,
        expr: Expr,
        env: dict[str, tuple[TypeSpec, bool]],
        fn_name: str,
        expected: Optional[TypeSpec],
        in_contract: bool,
    ) -> TypeSpec:
        if isinstance(expr, IntLit):
            if expr.value > 4294967295:
                raise CascabelError(f"Integer literal {expr.value} does not fit in 32 bits", expr.span, phase="typechecker")
            if expected and _is_int_type(expected):
                return expected
            return IntRangeType("i32", -2147483648, 2147483647)

        if isinstance(expr, FloatLit):
            if expr.value > 1.0:
                raise CascabelError(f"q15 literal {expr.value} is out of [-1.0, 1.0]", expr.span, phase="typechecker")
            if expected and _is_q15_type(expected):
                return expected
            return Q15Type()

        if isinstance(expr, BoolLit):
            return BoolType()

        if isinstance(expr, VarRef):
            if expr.name in env:
                return env[expr.name][0]
            if expr.name in self.consts:
                return self.consts[expr.name][0]
            if expr.name in self.declared_gpios:
                return _u8_full()
            raise CascabelError(f"Undefined identifier '{expr.name}'", expr.span, phase="typechecker")

        if isinstance(expr, EnumLit):
            if expr.enum_name not in self.enums:
                raise CascabelError(f"Unknown enum '{expr.enum_name}'", expr.span, phase="typechecker")
            et = self.enums[expr.enum_name]
            if et.variant_index(expr.variant) is None:
                raise CascabelError(
                    f"Enum '{expr.enum_name}' has no variant '{expr.variant}'",
                    expr.span,
                    phase="typechecker",
                )
            return et

        if isinstance(expr, ArrayLit):
            if not expr.elements:
                raise CascabelError("Empty array literals are not allowed", expr.span, phase="typechecker")
            elem_exp = expected.elem if isinstance(expected, ArrayType) else None
            first_t = self._check_expr(expr.elements[0], env, fn_name, expected=elem_exp, in_contract=in_contract)
            for el in expr.elements[1:]:
                et = self._check_expr(el, env, fn_name, expected=elem_exp or first_t, in_contract=in_contract)
                if not _types_compatible(first_t, et):
                    raise CascabelError("Inconsistent element types in array literal", el.span, phase="typechecker")
            return ArrayType(elem=elem_exp or first_t, size=len(expr.elements))

        if isinstance(expr, ArrayRepeatLit):
            if expr.count <= 0:
                raise CascabelError("Array repeat size must be > 0", expr.span, phase="typechecker")
            elem_exp = expected.elem if isinstance(expected, ArrayType) else None
            vt = self._check_expr(expr.value, env, fn_name, expected=elem_exp, in_contract=in_contract)
            return ArrayType(elem=elem_exp or vt, size=expr.count)

        if isinstance(expr, StructLit):
            if expr.struct_name not in self.structs:
                raise CascabelError(f"Unknown struct '{expr.struct_name}'", expr.span, phase="typechecker")
            st = self.structs[expr.struct_name]
            provided = {k: v for k, v in expr.fields}
            if len(provided) != len(expr.fields):
                raise CascabelError("Duplicate field in struct literal", expr.span, phase="typechecker")
            expected_names = {k for k, _ in st.fields}
            if set(provided.keys()) != expected_names:
                missing = sorted(expected_names - set(provided.keys()))
                extra = sorted(set(provided.keys()) - expected_names)
                raise CascabelError(
                    f"Struct '{st.name}' fields mismatch (missing={missing}, extra={extra})",
                    expr.span,
                    phase="typechecker",
                )
            for fname, ftype in st.fields:
                vt = self._check_expr(provided[fname], env, fn_name, expected=ftype, in_contract=in_contract)
                if not _types_compatible(ftype, vt):
                    raise CascabelError(
                        f"Field '{fname}' of '{st.name}' expects {ftype}, got {vt}",
                        provided[fname].span,
                        phase="typechecker",
                    )
            return st

        if isinstance(expr, FieldAccess):
            tt = self._check_expr(expr.target, env, fn_name, in_contract=in_contract)
            if not isinstance(tt, StructType):
                raise CascabelError(f"Field access on non-struct {tt}", expr.span, phase="typechecker")
            ft = tt.field_type(expr.field_name)
            if ft is None:
                raise CascabelError(f"Struct '{tt.name}' has no field '{expr.field_name}'", expr.span, phase="typechecker")
            return ft

        if isinstance(expr, IndexAccess):
            tt = self._check_expr(expr.target, env, fn_name, in_contract=in_contract)
            if not isinstance(tt, ArrayType):
                raise CascabelError(f"Indexing non-array type {tt}", expr.span, phase="typechecker")
            it = self._check_expr(expr.index, env, fn_name, in_contract=in_contract)
            if not _is_int_type(it):
                raise CascabelError("Array index must be integer", expr.index.span, phase="typechecker")
            return tt.elem

        if isinstance(expr, UnaryOp):
            ot = self._check_expr(expr.operand, env, fn_name, expected=expected, in_contract=in_contract)
            if expr.op == "!":
                if not isinstance(ot, BoolType):
                    raise CascabelError("'!' requires bool operand", expr.span, phase="typechecker")
                return BoolType()
            if expr.op == "-":
                if _is_int_type(ot):
                    return _i32_full() if not (expected and _is_int_type(expected)) else expected
                if _is_q15_type(ot):
                    return _q15_full() if not (expected and _is_q15_type(expected)) else expected
                raise CascabelError("Unary '-' requires integer or q15", expr.span, phase="typechecker")
            raise CascabelError(f"Unsupported unary operator '{expr.op}'", expr.span, phase="typechecker")

        if isinstance(expr, CastExpr):
            target = self._resolve_type(expr.target_type, expr.span)
            expr.target_type = target
            src_t = self._check_expr(expr.expr, env, fn_name, in_contract=in_contract)
            if _is_int_type(target) and (_is_int_type(src_t) or _is_q15_type(src_t) or isinstance(src_t, EnumType)):
                return target
            if isinstance(target, EnumType) and _is_int_type(src_t):
                return target
            if _is_q15_type(target) and (_is_q15_type(src_t) or _is_int_type(src_t)):
                return target
            raise CascabelError(f"Cannot cast {src_t} to {target}", expr.span, phase="typechecker")

        if isinstance(expr, BinaryOp):
            if expr.op in ("&&", "||", "==>"):
                lt = self._check_expr(expr.left, env, fn_name, expected=BoolType(), in_contract=in_contract)
                rt = self._check_expr(expr.right, env, fn_name, expected=BoolType(), in_contract=in_contract)
                if not (isinstance(lt, BoolType) and isinstance(rt, BoolType)):
                    raise CascabelError(f"Logical operator '{expr.op}' requires bool operands", expr.span, phase="typechecker")
                return BoolType()

            if expr.op in ("==", "!="):
                lt = self._check_expr(expr.left, env, fn_name, in_contract=in_contract)
                rt = self._check_expr(expr.right, env, fn_name, expected=lt, in_contract=in_contract)
                if not _types_compatible(lt, rt):
                    raise CascabelError(f"Cannot compare {lt} and {rt}", expr.span, phase="typechecker")
                if isinstance(lt, (ArrayType, StructType)):
                    raise CascabelError("Lists and structs are compared one value at a time", expr.span, phase="typechecker")
                return BoolType()

            if expr.op in ("<", "<=", ">", ">="):
                # Allow FloatLit on one side if other side is q15
                hint = None
                if isinstance(expr.left, FloatLit) or isinstance(expr.right, FloatLit):
                    hint = Q15Type()
                lt = self._check_expr(expr.left, env, fn_name, expected=hint, in_contract=in_contract)
                rt = self._check_expr(expr.right, env, fn_name, expected=lt, in_contract=in_contract)
                if not ((_is_int_type(lt) and _is_int_type(rt)) or (_is_q15_type(lt) and _is_q15_type(rt))):
                    raise CascabelError(f"Ordering '{expr.op}' requires matching integer or q15 operands", expr.span, phase="typechecker")
                return BoolType()

            if expr.op in ("+", "-", "*", "/", "%"):
                hint = expected if (expected and (_is_int_type(expected) or _is_q15_type(expected))) else None
                lt = self._check_expr(expr.left, env, fn_name, expected=hint, in_contract=in_contract)
                rt = self._check_expr(expr.right, env, fn_name, expected=lt, in_contract=in_contract)
                if _is_int_type(lt) and _is_int_type(rt):
                    return hint if (hint and _is_int_type(hint)) else _i32_full()
                if _is_q15_type(lt) and _is_q15_type(rt) and expr.op in ("+", "-", "*"):
                    return hint if (hint and _is_q15_type(hint)) else _q15_full()
                raise CascabelError(
                    f"Operator '{expr.op}' invalid for {lt} and {rt}",
                    expr.span,
                    phase="typechecker",
                )

        if isinstance(expr, QuantExpr):
            if not in_contract:
                raise CascabelError("Quantifiers are only allowed in contracts/prove!", expr.span, phase="typechecker")
            self._check_new_name(expr.var_name, env, expr.span)
            qenv = dict(env)
            qenv[expr.var_name] = (IntRangeType("i32", 0, expr.bound - 1), False)
            bt = self._check_expr(expr.body, qenv, fn_name, expected=BoolType(), in_contract=True)
            if not isinstance(bt, BoolType):
                raise CascabelError("Quantifier body must be bool", expr.body.span, phase="typechecker")
            return BoolType()

        if isinstance(expr, CallExpr):
            if expr.func_name in FORBIDDEN_BUILTINS:
                raise CascabelError(
                    f"Dynamic allocation '{expr.func_name}' is forbidden in Cascabel",
                    expr.span,
                    phase="typechecker",
                )
            if expr.func_name in BUILTINS:
                sig = BUILTINS[expr.func_name]
                if in_contract and not sig.pure:
                    raise CascabelError(f"Impure intrinsic '{expr.func_name}' forbidden in contracts", expr.span, phase="typechecker")
                if len(expr.args) != len(sig.params):
                    raise CascabelError(
                        f"'{expr.func_name}' expects {len(sig.params)} args, got {len(expr.args)}",
                        expr.span,
                        phase="typechecker",
                    )
                for idx, (arg, ptype) in enumerate(zip(expr.args, sig.params)):
                    if (
                        idx == 0
                        and expr.func_name in ("gpio_mode", "gpio_write")
                        and len(expr.args) == 2
                        and isinstance(arg, VarRef)
                        and arg.name in self.gpio_decl_names
                        and arg.name not in env
                        and arg.name not in self.consts
                    ):
                        arg.inferred_type = _u8_full()
                        continue
                    at = self._check_expr(arg, env, fn_name, expected=ptype, in_contract=in_contract)
                    if not _types_compatible(ptype, at):
                        raise CascabelError(
                            f"Argument to '{expr.func_name}' expects {ptype}, got {at}",
                            arg.span,
                            phase="typechecker",
                        )
                return sig.ret
            if expr.func_name in self.functions:
                callee = self.functions[expr.func_name]
                if fn_name in self.call_graph:
                    self.call_graph[fn_name].add(callee.name)
                if len(expr.args) != len(callee.params):
                    raise CascabelError(
                        f"'{expr.func_name}' expects {len(callee.params)} args, got {len(expr.args)}",
                        expr.span,
                        phase="typechecker",
                    )
                for arg, param in zip(expr.args, callee.params):
                    at = self._check_expr(arg, env, fn_name, expected=param.type_ann, in_contract=in_contract)
                    if not _types_compatible(param.type_ann, at):
                        raise CascabelError(
                            f"Parameter '{param.name}' of '{callee.name}' expects {param.type_ann}, got {at}",
                            arg.span,
                            phase="typechecker",
                        )
                return callee.return_type
            raise CascabelError(f"Unknown function '{expr.func_name}'", expr.span, phase="typechecker")

        raise CascabelError(f"Unsupported expression {type(expr).__name__}", expr.span, phase="typechecker")

    def _check_no_recursion(self) -> None:
        WHITE, GRAY, BLACK = 0, 1, 2
        color: dict[str, int] = {name: WHITE for name in self.functions}

        def dfs(node: str, stack: list[str]) -> None:
            color[node] = GRAY
            for nxt in sorted(self.call_graph.get(node, ())):
                if color[nxt] == GRAY:
                    cycle = " -> ".join(stack[stack.index(nxt) :] + [nxt])
                    raise CascabelError(
                        f"Recursion is forbidden in Cascabel: cycle {cycle}",
                        self.functions[node].span,
                        phase="typechecker",
                    )
                if color[nxt] == WHITE:
                    dfs(nxt, stack + [nxt])
            color[node] = BLACK

        for fn_name in sorted(self.functions):
            if color[fn_name] == WHITE:
                dfs(fn_name, [fn_name])
