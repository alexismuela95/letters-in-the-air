"""Lark parser and AST transformer for Cascabel."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lark import Lark, Token, Transformer, UnexpectedCharacters, UnexpectedToken, v_args
from lark.exceptions import VisitError
from lark.tree import Meta

from .ast_nodes import (
    ArrayLit,
    ArrayRepeatLit,
    ArrayType,
    BinaryOp,
    BoardDecl,
    BoolLit,
    BoolType,
    CallExpr,
    CascabelError,
    CastExpr,
    ConstDecl,
    CppBlockDecl,
    EnumDecl,
    EnumLit,
    ExprStmt,
    FieldAccess,
    FieldLValue,
    FloatLit,
    FnDecl,
    ForStmt,
    GpioDecl,
    I2cDecl,
    IfStmt,
    IndexAccess,
    IndexLValue,
    IntLit,
    IntRangeType,
    LetStmt,
    LoraConfigDecl,
    NamedTypeRef,
    Param,
    PinConfigDecl,
    Program,
    ProveStmt,
    Q15Type,
    QuantExpr,
    ReturnStmt,
    Span,
    SpiDecl,
    STORAGE_BOUNDS,
    StructDecl,
    StructLit,
    TypeSpec,
    UnaryOp,
    VarLValue,
    VarRef,
    VoidType,
    AssignStmt,
    float_to_q15_raw,
)

GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")
_PARSER = Lark(
    GRAMMAR_PATH.read_text(encoding="utf-8"),
    parser="lalr",
    propagate_positions=True,
    maybe_placeholders=False,
)


def _meta_span(meta: Meta) -> Span:
    if getattr(meta, "empty", True):
        return Span(1, 1, 1, 1)
    return Span(
        line=meta.line,
        col=meta.column,
        end_line=getattr(meta, "end_line", meta.line),
        end_col=getattr(meta, "end_column", meta.column),
    )


def _tok_span(tok: Token) -> Span:
    return Span(
        line=tok.line or 1,
        col=tok.column or 1,
        end_line=getattr(tok, "end_line", None) or (tok.line or 1),
        end_col=getattr(tok, "end_column", None) or (tok.column or 1),
    )


def _parse_int(tok: Token) -> int:
    s = str(tok)
    return int(s, 16) if s.startswith(("0x", "0X")) else int(s, 10)


class _AstBuilder(Transformer):
    """Transform Lark CST into typed Cascabel AST nodes."""

    def start(self, items: list[Any]) -> Program:
        prog = Program()
        for item in items:
            if isinstance(item, BoardDecl):
                if prog.board is not None:
                    raise CascabelError("Duplicate board declaration", item.span, phase="parser")
                prog.board = item
            elif isinstance(item, PinConfigDecl):
                if prog.pin_config is not None:
                    raise CascabelError("Duplicate pin_config declaration", item.span, phase="parser")
                prog.pin_config = item
            elif isinstance(item, GpioDecl):
                prog.gpios.append(item)
            elif isinstance(item, I2cDecl):
                prog.i2c_devices.append(item)
            elif isinstance(item, SpiDecl):
                prog.spi_devices.append(item)
            elif isinstance(item, LoraConfigDecl):
                if prog.lora_config is not None:
                    raise CascabelError("Duplicate lora_config declaration", item.span, phase="parser")
                prog.lora_config = item
            elif isinstance(item, ConstDecl):
                prog.consts.append(item)
            elif isinstance(item, StructDecl):
                prog.structs.append(item)
            elif isinstance(item, EnumDecl):
                prog.enums.append(item)
            elif isinstance(item, FnDecl):
                prog.functions.append(item)
            elif isinstance(item, CppBlockDecl):
                prog.cpp_blocks.append(item)
        return prog

    @v_args(meta=True)
    def board_decl(self, meta: Meta, children: list[Any]) -> BoardDecl:
        return BoardDecl(name=str(children[0]), span=_meta_span(meta))

    @v_args(meta=True)
    def pin_config_decl(self, meta: Meta, children: list[Any]) -> PinConfigDecl:
        raw = str(children[0])
        path = bytes(raw[1:-1], "utf-8").decode("unicode_escape")
        return PinConfigDecl(path=path, span=_meta_span(meta))

    def pin_int(self, children: list[Any]) -> int:
        return _parse_int(children[0])

    def pin_macro(self, children: list[Any]) -> str:
        return str(children[0])

    @v_args(meta=True)
    def gpio_decl(self, meta: Meta, children: list[Any]) -> GpioDecl:
        return GpioDecl(name=str(children[0]), pin_ref=children[1], span=_meta_span(meta))

    def int_range_single(self, children: list[Any]) -> list[int]:
        return [_parse_int(children[0])]

    def int_range_span(self, children: list[Any]) -> list[int]:
        lo, hi = _parse_int(children[0]), _parse_int(children[1])
        if lo > hi:
            raise CascabelError(f"Invalid range {lo}..={hi}", _tok_span(children[0]), phase="parser")
        return list(range(lo, hi + 1))

    def who_am_i_clause(self, children: list[Any]) -> tuple[int, list[int]]:
        reg = _parse_int(children[0])
        expected: list[int] = []
        for rng in children[1:]:
            expected.extend(rng)
        return reg, expected

    @v_args(meta=True)
    def i2c_decl(self, meta: Meta, children: list[Any]) -> I2cDecl:
        name = str(children[0])
        addr = _parse_int(children[1])
        who_reg = None
        expected: list[int] = []
        if len(children) > 2:
            who_reg, expected = children[2]
        return I2cDecl(
            name=name,
            address=addr,
            who_am_i_reg=who_reg,
            expected_ids=expected,
            span=_meta_span(meta),
        )

    @v_args(meta=True)
    def spi_decl(self, meta: Meta, children: list[Any]) -> SpiDecl:
        return SpiDecl(
            name=str(children[0]),
            bus=str(children[1]),
            cs_pin=children[2],
            sck_pin=children[3],
            miso_pin=children[4],
            mosi_pin=children[5],
            span=_meta_span(meta),
        )

    @v_args(meta=True)
    def lora_config_decl(self, meta: Meta, children: list[Any]) -> LoraConfigDecl:
        sf = _parse_int(children[0])
        bw = float(str(children[1]))
        cr = _parse_int(children[2])
        max_payload = _parse_int(children[3])
        budget = float(str(children[4]))
        return LoraConfigDecl(
            sf=sf,
            bw_khz=bw,
            cr=cr,
            max_payload=max_payload,
            airtime_budget_ms=budget,
            span=_meta_span(meta),
        )

    def pos_int(self, children: list[Any]) -> int:
        return _parse_int(children[0])

    def neg_int(self, children: list[Any]) -> int:
        return -_parse_int(children[0])

    def pos_float(self, children: list[Any]) -> float:
        return float(str(children[0]))

    def neg_float(self, children: list[Any]) -> float:
        return -float(str(children[0]))

    @v_args(meta=True)
    def int_range_type(self, meta: Meta, children: list[Any]) -> IntRangeType:
        base, lo, hi = str(children[0]), int(children[1]), int(children[2])
        s_lo, s_hi = STORAGE_BOUNDS[base]
        if lo > hi or lo < s_lo or hi > s_hi:
            raise CascabelError(
                f"Range {lo}..={hi} does not fit in {base} ({s_lo}..={s_hi})",
                _meta_span(meta),
                phase="parser",
            )
        return IntRangeType(base=base, min_val=lo, max_val=hi)

    def int_base_type(self, children: list[Any]) -> IntRangeType:
        base = str(children[0])
        lo, hi = STORAGE_BOUNDS[base]
        return IntRangeType(base=base, min_val=lo, max_val=hi)

    @v_args(meta=True)
    def q15_range_type(self, meta: Meta, children: list[Any]) -> Q15Type:
        lo_f, hi_f = float(children[0]), float(children[1])
        if lo_f > hi_f or lo_f < -1.0 or hi_f > 1.0:
            raise CascabelError(
                f"q15 range {lo_f}..={hi_f} must lie within -1.0..=1.0",
                _meta_span(meta),
                phase="parser",
            )
        return Q15Type(min_raw=float_to_q15_raw(lo_f), max_raw=float_to_q15_raw(hi_f))

    def q15_base_type(self, _: list[Any]) -> Q15Type:
        return Q15Type()

    def bool_type(self, _: list[Any]) -> BoolType:
        return BoolType()

    def void_type(self, _: list[Any]) -> VoidType:
        return VoidType()

    @v_args(meta=True)
    def array_type(self, meta: Meta, children: list[Any]) -> ArrayType:
        elem, size = children[0], _parse_int(children[1])
        if size <= 0:
            raise CascabelError("Array size must be >= 1", _meta_span(meta), phase="parser")
        return ArrayType(elem=elem, size=size)

    def named_type(self, children: list[Any]) -> NamedTypeRef:
        return NamedTypeRef(name=str(children[0]))

    @v_args(meta=True)
    def const_decl(self, meta: Meta, children: list[Any]) -> ConstDecl:
        return ConstDecl(
            name=str(children[0]),
            type_ann=children[1],
            value=children[2],
            span=_meta_span(meta),
        )

    @v_args(meta=True)
    def field_decl(self, meta: Meta, children: list[Any]) -> tuple[str, TypeSpec, Span]:
        return (str(children[0]), children[1], _meta_span(meta))

    def field_decl_list(self, children: list[Any]) -> list[tuple[str, TypeSpec, Span]]:
        return children

    @v_args(meta=True)
    def struct_decl(self, meta: Meta, children: list[Any]) -> StructDecl:
        fields = children[1] if len(children) > 1 else []
        return StructDecl(name=str(children[0]), fields=fields, span=_meta_span(meta))

    def ident_list(self, children: list[Any]) -> list[str]:
        return [str(c) for c in children]

    @v_args(meta=True)
    def enum_decl(self, meta: Meta, children: list[Any]) -> EnumDecl:
        variants = children[1] if len(children) > 1 else []
        if not variants:
            raise CascabelError(f"Enum {children[0]} must define at least one variant", _meta_span(meta), phase="parser")
        return EnumDecl(name=str(children[0]), variants=variants, span=_meta_span(meta))

    def attr(self, children: list[Any]) -> tuple[str, str]:
        return ("attr", str(children[0]))

    @v_args(meta=True)
    def param(self, meta: Meta, children: list[Any]) -> Param:
        return Param(name=str(children[0]), type_ann=children[1], span=_meta_span(meta))

    def param_list(self, children: list[Any]) -> list[Param]:
        return children

    def ret_type(self, children: list[Any]) -> TypeSpec:
        return children[0]

    def requires_clause(self, children: list[Any]) -> tuple[str, Any]:
        return ("requires", children[0])

    def ensures_clause(self, children: list[Any]) -> tuple[str, Any]:
        return ("ensures", children[0])

    def block(self, children: list[Any]) -> list[Any]:
        return children

    @v_args(meta=True)
    def fn_decl(self, meta: Meta, children: list[Any]) -> FnDecl:
        attrs: list[str] = []
        idx = 0
        while idx < len(children) and isinstance(children[idx], tuple) and children[idx][0] == "attr":
            attrs.append(children[idx][1])
            idx += 1
        name = str(children[idx])
        idx += 1
        params: list[Param] = []
        if idx < len(children) - 1 and isinstance(children[idx], list) and (
            not children[idx] or isinstance(children[idx][0], Param)
        ):
            params = children[idx]
            idx += 1
        ret_t: TypeSpec = VoidType()
        if idx < len(children) and isinstance(children[idx], TypeSpec):
            ret_t = children[idx]
            idx += 1
        reqs: list[Any] = []
        enss: list[Any] = []
        while idx < len(children) and isinstance(children[idx], tuple):
            kind, expr = children[idx]
            if kind == "requires":
                reqs.append(expr)
            else:
                enss.append(expr)
            idx += 1
        body = children[idx]
        return FnDecl(
            name=name,
            params=params,
            return_type=ret_t,
            requires=reqs,
            ensures=enss,
            body=body,
            attributes=attrs,
            span=_meta_span(meta),
        )

    @v_args(meta=True)
    def cpp_block_decl(self, meta: Meta, children: list[Any]) -> CppBlockDecl:
        raw = str(children[0])
        start = raw.find("<<<") + 3
        end = raw.rfind(">>>")
        return CppBlockDecl(code=raw[start:end].strip("\r\n"), span=_meta_span(meta))

    @v_args(meta=True)
    def let_stmt(self, meta: Meta, children: list[Any]) -> LetStmt:
        if len(children) == 4:
            return LetStmt(
                span=_meta_span(meta),
                mutable=True,
                name=str(children[1]),
                type_ann=children[2],
                init=children[3],
            )
        return LetStmt(
            span=_meta_span(meta),
            mutable=False,
            name=str(children[0]),
            type_ann=children[1],
            init=children[2],
        )

    def _expr_to_lvalue(self, expr: Any) -> LValue:
        if isinstance(expr, VarRef):
            return VarLValue(span=expr.span, name=expr.name)
        if isinstance(expr, FieldAccess):
            return FieldLValue(
                span=expr.span,
                target=self._expr_to_lvalue(expr.target),
                field_name=expr.field_name,
            )
        if isinstance(expr, IndexAccess):
            return IndexLValue(
                span=expr.span,
                target=self._expr_to_lvalue(expr.target),
                index=expr.index,
            )
        raise CascabelError("Invalid assignment target", expr.span, phase="parser")

    @v_args(meta=True)
    def assign_stmt(self, meta: Meta, children: list[Any]) -> AssignStmt:
        return AssignStmt(
            span=_meta_span(meta),
            target=self._expr_to_lvalue(children[0]),
            value=children[1],
        )

    @v_args(meta=True)
    def if_stmt(self, meta: Meta, children: list[Any]) -> IfStmt:
        cond = children[0]
        then_body = children[1]
        else_body: list[Any] = []
        if len(children) == 3:
            third = children[2]
            else_body = [third] if isinstance(third, IfStmt) else third
        return IfStmt(span=_meta_span(meta), cond=cond, then_body=then_body, else_body=else_body)

    def invariant_clause(self, children: list[Any]) -> Any:
        return children[0]

    @v_args(meta=True)
    def for_stmt(self, meta: Meta, children: list[Any]) -> ForStmt:
        var_name = str(children[0])
        start_expr = children[1]
        end_expr = children[2]
        if not isinstance(start_expr, IntLit) or start_expr.value != 0:
            raise CascabelError(
                "For loops in Cascabel must start at 0 (`for i in 0..N`)",
                start_expr.span,
                phase="parser",
            )
        invariants = children[3:-1]
        body = children[-1]
        return ForStmt(
            span=_meta_span(meta),
            var_name=var_name,
            bound_expr=end_expr,
            invariants=invariants,
            body=body,
        )

    @v_args(meta=True)
    def while_stmt(self, meta: Meta, children: list[Any]) -> Any:
        raise CascabelError(
            "Unbounded 'while'/'loop' constructs are forbidden; use constant-bound 'for i in 0..N'",
            _meta_span(meta),
            phase="parser",
        )

    @v_args(meta=True)
    def return_stmt(self, meta: Meta, children: list[Any]) -> ReturnStmt:
        return ReturnStmt(span=_meta_span(meta), value=children[0] if children else None)

    @v_args(meta=True)
    def prove_stmt(self, meta: Meta, children: list[Any]) -> ProveStmt:
        return ProveStmt(span=_meta_span(meta), cond=children[0])

    @v_args(meta=True)
    def expr_stmt(self, meta: Meta, children: list[Any]) -> ExprStmt:
        return ExprStmt(span=_meta_span(meta), expr=children[0])

    @v_args(meta=True)
    def quant_expr(self, meta: Meta, children: list[Any]) -> QuantExpr:
        kind = str(children[0])
        var_name = str(children[1])
        start_expr = children[2]
        end_expr = children[3]
        if not isinstance(start_expr, IntLit) or start_expr.value != 0:
            raise CascabelError(
                "Quantifiers must start at 0 (`forall i in 0..N => ...`)",
                start_expr.span,
                phase="parser",
            )
        if not isinstance(end_expr, IntLit) or end_expr.value <= 0:
            raise CascabelError(
                "Quantifier bound N must be a positive integer literal",
                end_expr.span,
                phase="parser",
            )
        return QuantExpr(
            span=_meta_span(meta),
            kind=kind,
            var_name=var_name,
            bound=end_expr.value,
            body=children[4],
        )

    @v_args(meta=True)
    def implies_expr(self, meta: Meta, children: list[Any]) -> Any:
        if len(children) == 1:
            return children[0]
        return BinaryOp(span=_meta_span(meta), op="==>", left=children[0], right=children[1])

    def _left_assoc(self, meta: Meta, children: list[Any]) -> Any:
        cur = children[0]
        for i in range(1, len(children), 2):
            op = str(children[i])
            rhs = children[i + 1]
            cur = BinaryOp(span=_meta_span(meta), op=op, left=cur, right=rhs)
        return cur

    @v_args(meta=True)
    def or_expr(self, meta: Meta, children: list[Any]) -> Any:
        cur = children[0]
        for rhs in children[1:]:
            cur = BinaryOp(span=_meta_span(meta), op="||", left=cur, right=rhs)
        return cur

    @v_args(meta=True)
    def and_expr(self, meta: Meta, children: list[Any]) -> Any:
        cur = children[0]
        for rhs in children[1:]:
            cur = BinaryOp(span=_meta_span(meta), op="&&", left=cur, right=rhs)
        return cur

    @v_args(meta=True)
    def cmp_expr(self, meta: Meta, children: list[Any]) -> Any:
        return self._left_assoc(meta, children)

    @v_args(meta=True)
    def add_expr(self, meta: Meta, children: list[Any]) -> Any:
        return self._left_assoc(meta, children)

    @v_args(meta=True)
    def mul_expr(self, meta: Meta, children: list[Any]) -> Any:
        return self._left_assoc(meta, children)

    cond_implies = implies_expr
    cond_or = or_expr
    cond_and = and_expr
    cond_cmp = cmp_expr
    cond_add = add_expr
    cond_mul = mul_expr

    @v_args(meta=True)
    def unary_expr(self, meta: Meta, children: list[Any]) -> Any:
        op = str(children[0])
        if op in ("*", "&"):
            raise CascabelError(
                f"Pointer/reference operator '{op}' is forbidden in Cascabel",
                _meta_span(meta),
                phase="parser",
            )
        return UnaryOp(span=_meta_span(meta), op=op, operand=children[1])

    cond_unary = unary_expr

    @v_args(meta=True)
    def cast_expr(self, meta: Meta, children: list[Any]) -> Any:
        if len(children) == 1:
            return children[0]
        return CastExpr(span=_meta_span(meta), expr=children[0], target_type=children[1])

    cond_cast = cast_expr

    @v_args(meta=True)
    def field_access(self, meta: Meta, children: list[Any]) -> FieldAccess:
        return FieldAccess(span=_meta_span(meta), target=children[0], field_name=str(children[1]))

    @v_args(meta=True)
    def index_access(self, meta: Meta, children: list[Any]) -> IndexAccess:
        return IndexAccess(span=_meta_span(meta), target=children[0], index=children[1])

    @v_args(meta=True)
    def int_lit(self, meta: Meta, children: list[Any]) -> IntLit:
        return IntLit(span=_meta_span(meta), value=_parse_int(children[0]))

    @v_args(meta=True)
    def float_lit(self, meta: Meta, children: list[Any]) -> FloatLit:
        return FloatLit(span=_meta_span(meta), value=float(str(children[0])))

    @v_args(meta=True)
    def bool_lit(self, meta: Meta, children: list[Any]) -> BoolLit:
        return BoolLit(span=_meta_span(meta), value=(str(children[0]) == "true"))

    @v_args(meta=True)
    def enum_lit(self, meta: Meta, children: list[Any]) -> EnumLit:
        return EnumLit(span=_meta_span(meta), enum_name=str(children[0]), variant=str(children[1]))

    def arg_list(self, children: list[Any]) -> list[Any]:
        return children

    @v_args(meta=True)
    def call_expr(self, meta: Meta, children: list[Any]) -> CallExpr:
        args = children[1] if len(children) > 1 else []
        return CallExpr(span=_meta_span(meta), func_name=str(children[0]), args=args)

    def struct_field(self, children: list[Any]) -> tuple[str, Any]:
        return (str(children[0]), children[1])

    def struct_field_list(self, children: list[Any]) -> list[tuple[str, Any]]:
        return children

    @v_args(meta=True)
    def struct_lit(self, meta: Meta, children: list[Any]) -> StructLit:
        fields = children[1] if len(children) > 1 else []
        return StructLit(span=_meta_span(meta), struct_name=str(children[0]), fields=fields)

    @v_args(meta=True)
    def array_repeat_lit(self, meta: Meta, children: list[Any]) -> ArrayRepeatLit:
        return ArrayRepeatLit(span=_meta_span(meta), value=children[0], count=_parse_int(children[1]))

    @v_args(meta=True)
    def array_lit(self, meta: Meta, children: list[Any]) -> ArrayLit:
        elems = children[0] if children else []
        return ArrayLit(span=_meta_span(meta), elements=elems)

    @v_args(meta=True)
    def var_ref(self, meta: Meta, children: list[Any]) -> VarRef:
        return VarRef(span=_meta_span(meta), name=str(children[0]))


def parse_source(source: str, filename: str = "<input>") -> Program:
    """Parse Cascabel source code into an AST Program, reporting line/column on error."""
    try:
        tree = _PARSER.parse(source)
    except UnexpectedCharacters as exc:
        span = Span(line=exc.line, col=exc.column)
        raise CascabelError(
            f"Unexpected character {exc.char!r} in {filename}",
            span=span,
            phase="parser",
        ) from exc
    except UnexpectedToken as exc:
        span = Span(line=exc.line, col=exc.column)
        expected = ", ".join(sorted(exc.expected)) if exc.expected else "valid syntax"
        raise CascabelError(
            f"Unexpected token {str(exc.token)!r} in {filename}; expected {expected}",
            span=span,
            phase="parser",
        ) from exc
    try:
        return _AstBuilder().transform(tree)
    except VisitError as exc:
        if isinstance(exc.orig_exc, CascabelError):
            raise exc.orig_exc from exc
        raise CascabelError(f"Cannot read {filename}: {exc.orig_exc}", phase="parser") from exc
