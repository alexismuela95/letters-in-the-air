"""Z3-based formal verifier for Cascabel programs."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Optional

import z3

from .ast_nodes import (
    ArrayLit,
    ArrayRepeatLit,
    ArrayType,
    AssignStmt,
    BinaryOp,
    BoolLit,
    BoolType,
    CallExpr,
    CastExpr,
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
    ProveStmt,
    Q15_MAX,
    Q15_MIN,
    Q15_SCALE,
    Q15Type,
    QuantExpr,
    ReturnStmt,
    Span,
    StructLit,
    StructType,
    TypeSpec,
    UnaryOp,
    VarLValue,
    VarRef,
    VoidType,
    float_to_q15_raw,
)
from .typechecker import BUILTINS, CheckedProgram

I32_MIN = -2147483648
I32_MAX = 2147483647
U32_MAX = 4294967295


@dataclass
class VcFailure:
    func_name: str
    kind: str  # "overflow" | "bounds" | "contract" | "invariant" | "timeout" | "termination"
    message: str
    span: Span
    counterexample: dict[str, Any] = field(default_factory=dict)

    def format(self) -> str:
        ce = ""
        if self.counterexample:
            items = ", ".join(
                f"{k}={_format_ce_display(v)}" for k, v in sorted(self.counterexample.items())
            )
            ce = f" | counterexample: {{{items}}}"
        return f"[{self.kind}] fn {self.func_name} at {self.span}: {self.message}{ce}"


@dataclass
class VcWarning:
    func_name: str
    kind: str  # "unreachable"
    message: str
    span: Span

    def format(self) -> str:
        return f"[warn-{self.kind}] fn {self.func_name} at {self.span}: {self.message}"


@dataclass
class FunctionReport:
    name: str
    verified: bool
    vcs_checked: int
    elapsed_ms: float
    fixed_ops: Optional[int] = None
    failures: list[VcFailure] = field(default_factory=list)
    warnings: list[VcWarning] = field(default_factory=list)


@dataclass
class VerificationReport:
    passed: bool
    functions: list[FunctionReport] = field(default_factory=list)
    total_ms: float = 0.0

    def all_failures(self) -> list[VcFailure]:
        out: list[VcFailure] = []
        for fn in self.functions:
            out.extend(fn.failures)
        return out

    def all_warnings(self) -> list[VcWarning]:
        out: list[VcWarning] = []
        for fn in self.functions:
            out.extend(fn.warnings)
        return out


class _TimeoutReached(Exception):
    """Raised internally when per-function Z3 verification budget expires."""


class _SymbolicStore:
    """Symbolic representation of a Cascabel value (scalars, structs, fixed arrays)."""

    pass


def _type_bounds(t: TypeSpec) -> Optional[tuple[int, int]]:
    if isinstance(t, IntRangeType):
        return (t.min_val, t.max_val)
    if isinstance(t, Q15Type):
        return (t.min_raw, t.max_raw)
    if isinstance(t, EnumType):
        return (0, len(t.variants) - 1)
    return None


def _is_unsigned(expr: Expr) -> bool:
    """True if C calculates the expression with uint32_t. Smaller integers are promoted to int32_t."""
    if isinstance(expr, IntLit):
        return False
    if isinstance(expr, UnaryOp):
        return expr.op == "-" and _is_unsigned(expr.operand)
    if isinstance(expr, BinaryOp):
        return expr.op in ("+", "-", "*", "/", "%") and (_is_unsigned(expr.left) or _is_unsigned(expr.right))
    t = expr.inferred_type
    return isinstance(t, IntRangeType) and t.base == "u32"


def _fresh_sym(prefix: str, t: TypeSpec, counter: list[int], assumptions: list[z3.ExprRef]) -> Any:
    counter[0] += 1
    uid = counter[0]
    if isinstance(t, BoolType):
        return z3.Bool(f"{prefix}_{uid}")
    if isinstance(t, (IntRangeType, Q15Type, EnumType)):
        v = z3.Int(f"{prefix}_{uid}")
        bounds = _type_bounds(t)
        if bounds is not None:
            assumptions.append(z3.And(v >= bounds[0], v <= bounds[1]))
        return v
    if isinstance(t, ArrayType):
        return [_fresh_sym(f"{prefix}_{i}", t.elem, counter, assumptions) for i in range(t.size)]
    if isinstance(t, StructType):
        return {
            fname: _fresh_sym(f"{prefix}_{fname}", ftype, counter, assumptions)
            for fname, ftype in t.fields
        }
    raise ValueError(f"Unsupported symbolic type: {t}")


def _clone_sym(val: Any) -> Any:
    if isinstance(val, list):
        return [_clone_sym(x) for x in val]
    if isinstance(val, dict):
        return {k: _clone_sym(v) for k, v in val.items()}
    return val


def _ite_sym(cond: z3.BoolRef, a: Any, b: Any) -> Any:
    if isinstance(a, list) and isinstance(b, list):
        return [_ite_sym(cond, x, y) for x, y in zip(a, b)]
    if isinstance(a, dict) and isinstance(b, dict):
        return {k: _ite_sym(cond, a[k], b[k]) for k in a}
    return z3.If(cond, a, b)


def _const_to_sym(val: Any, t: TypeSpec) -> Any:
    if isinstance(t, BoolType):
        return z3.BoolVal(bool(val))
    if isinstance(t, (IntRangeType, Q15Type, EnumType)):
        return z3.IntVal(int(val))
    if isinstance(t, ArrayType):
        return [_const_to_sym(el, t.elem) for el in val]
    raise ValueError(f"Unsupported constant type: {t}")


def _format_ce_value(raw: Any, t: Optional[TypeSpec]) -> Any:
    if isinstance(t, Q15Type) and isinstance(raw, int) and not isinstance(raw, bool):
        return f"{raw / Q15_SCALE:.4f} (raw={raw})"
    if isinstance(t, EnumType) and isinstance(raw, int) and not isinstance(raw, bool) and 0 <= raw < len(t.variants):
        return f"{t.name}::{t.variants[raw]}"
    if isinstance(raw, int) and not isinstance(raw, bool):
        return raw
    return repr(raw)


def _format_ce_display(v: Any) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(_format_ce_display(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_format_ce_display(val)}" for k, val in v.items()) + "}"
    return str(v)


def _collect_mutated_vars(stmts: list[Any]) -> set[str]:
    mutated: set[str] = set()
    for st in stmts:
        if isinstance(st, AssignStmt):
            lv: LValue = st.target
            while not isinstance(lv, VarLValue):
                lv = lv.target  # type: ignore[assignment]
            mutated.add(lv.name)
        elif isinstance(st, IfStmt):
            mutated |= _collect_mutated_vars(st.then_body)
            mutated |= _collect_mutated_vars(st.else_body)
        elif isinstance(st, ForStmt):
            mutated |= _collect_mutated_vars(st.body)
    return mutated


class FunctionVerifier:
    """Verify a single Cascabel function with Z3."""

    def __init__(
        self,
        checked: CheckedProgram,
        fn: FnDecl,
        timeout_ms: int = 15000,
    ) -> None:
        self.checked = checked
        self.fn = fn
        self.timeout_ms = timeout_ms
        self.start_time = time.monotonic()
        self.sym_counter = [0]
        self.vcs_checked = 0
        self.failures: list[VcFailure] = []
        self.warnings: list[VcWarning] = []
        self.if_branch_states: dict[int, list[Any]] = {}
        self.declared_gpios: dict[str, int] = getattr(checked, "declared_gpios", {})
        self.gpio_decl_names: set[str] = getattr(checked, "gpio_decl_names", set())
        self.const_syms: dict[str, Any] = {
            name: _const_to_sym(cval, ctype)
            for name, (ctype, cval) in checked.consts.items()
        }
        self.param_syms: dict[str, tuple[Any, TypeSpec]] = {}

    def verify(self) -> FunctionReport:
        # Use QF_LIA fast solver when possible; falls back automatically on nonlinear VCs
        self.solver = z3.SolverFor("QF_LIA")
        self.pushed_count = 0
        self.proven_bounds: dict[int, tuple[int, int]] = {}
        self.kept_exprs: list[Any] = []
        self.if_branch_states = {}
        assumptions: list[z3.ExprRef] = []
        self._main_assumptions_id = id(assumptions)
        env: dict[str, Any] = {}
        type_env: dict[str, TypeSpec] = {}
        for p in self.fn.params:
            sym = _fresh_sym(p.name, p.type_ann, self.sym_counter, assumptions)
            env[p.name] = sym
            type_env[p.name] = p.type_ann
            self.param_syms[p.name] = (sym, p.type_ann)
            self._record_type_bounds(sym, p.type_ann)

        aborted = False
        try:
            for req in self.fn.requires:
                req_expr = self._eval_expr(
                    req, env, type_env, assumptions, z3.BoolVal(True), check_vcs=True
                )
                assumptions.append(req_expr)

            pre_span = self.fn.requires[0].span if self.fn.requires else self.fn.span
            pre_res, _ = self._check_solver(
                [],
                assumptions,
                pre_span,
                f"precondition satisfiability of '{self.fn.name}'",
            )
            if pre_res == z3.unsat:
                self.failures.append(
                    VcFailure(
                        func_name=self.fn.name,
                        kind="contract",
                        message="unsatisfiable precondition: no value satisfies requires and the ranges of the parameters",
                        span=pre_span,
                    )
                )
                aborted = True
            else:
                always_returned = self._exec_block(
                    self.fn.body,
                    env,
                    type_env,
                    assumptions,
                    z3.BoolVal(True),
                )
                if not always_returned and isinstance(self.fn.return_type, VoidType):
                    for ens in self.fn.ensures:
                        ens_expr = self._eval_expr(
                            ens, env, type_env, assumptions, z3.BoolVal(True), check_vcs=True, env_ctx=(env, type_env)
                        )
                        self._check_vc(
                            ens_expr,
                            z3.BoolVal(True),
                            assumptions,
                            "contract",
                            "ensures postcondition may not hold at end of function",
                            ens.span,
                            env,
                            type_env,
                        )
        except _TimeoutReached:
            aborted = True

        if not aborted:
            for st, ever_then, ever_else, has_else in self.if_branch_states.values():
                if not ever_then:
                    self.warnings.append(
                        VcWarning(
                            func_name=self.fn.name,
                            kind="unreachable",
                            message="'if' branch is unreachable under the contracts",
                            span=st.span,
                        )
                    )
                if not ever_else:
                    msg = (
                        "'else' branch is unreachable under the contracts"
                        if has_else
                        else "the condition of 'if' is always true under the contracts"
                    )
                    self.warnings.append(
                        VcWarning(
                            func_name=self.fn.name,
                            kind="unreachable",
                            message=msg,
                            span=st.span,
                        )
                    )

        elapsed = (time.monotonic() - self.start_time) * 1000.0
        return FunctionReport(
            name=self.fn.name,
            verified=(len(self.failures) == 0),
            vcs_checked=self.vcs_checked,
            elapsed_ms=elapsed,
            fixed_ops=self.checked.fixed_op_counts.get(self.fn.name),
            failures=self.failures,
            warnings=self.warnings,
        )

    def _set_bounds(self, expr: Any, bounds: tuple[int, int]) -> None:
        # Z3 can give the id of a released expression to a new one, so the expression has to stay alive.
        self.kept_exprs.append(expr)
        self.proven_bounds[expr.get_id()] = bounds

    def _record_type_bounds(self, sym: Any, t: TypeSpec) -> None:
        bounds = _type_bounds(t)
        if bounds is not None and isinstance(sym, z3.ArithRef):
            self._set_bounds(sym, bounds)
        elif isinstance(t, ArrayType) and isinstance(sym, list):
            for el in sym:
                self._record_type_bounds(el, t.elem)
        elif isinstance(t, StructType) and isinstance(sym, dict):
            for fn_name, ft in t.fields:
                self._record_type_bounds(sym[fn_name], ft)

    def _remaining_ms(self) -> int:
        elapsed = (time.monotonic() - self.start_time) * 1000.0
        rem = int(self.timeout_ms - elapsed)
        return rem

    def _bind_scalar(
        self,
        prefix: str,
        expr_val: Any,
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
    ) -> Any:
        """Bind a scalar Z3 expression to a fresh variable to prevent exponential AST growth."""
        if isinstance(expr_val, (z3.IntNumRef,)) or z3.is_true(expr_val) or z3.is_false(expr_val):
            return expr_val
        if z3.is_const(expr_val) and expr_val.decl().kind() == z3.Z3_OP_UNINTERPRETED:
            return expr_val
        self.sym_counter[0] += 1
        uid = self.sym_counter[0]
        if z3.is_bool(expr_val):
            sym = z3.Bool(f"{prefix}_{uid}")
        else:
            sym = z3.Int(f"{prefix}_{uid}")
            if isinstance(expr_val, z3.ArithRef) and z3.is_true(path_cond):
                pb = self.proven_bounds.get(expr_val.get_id())
                if pb is not None:
                    self._set_bounds(sym, pb)
        if z3.is_true(path_cond):
            assumptions.append(sym == expr_val)
        else:
            assumptions.append(z3.Implies(path_cond, sym == expr_val))
        return sym

    def _bind_value(
        self,
        prefix: str,
        val: Any,
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
    ) -> Any:
        if isinstance(val, list):
            return [self._bind_value(f"{prefix}_{i}", x, assumptions, path_cond) for i, x in enumerate(val)]
        if isinstance(val, dict):
            return {k: self._bind_value(f"{prefix}_{k}", v, assumptions, path_cond) for k, v in val.items()}
        return self._bind_scalar(prefix, val, assumptions, path_cond)

    def _check_solver(
        self,
        extra_exprs: list[z3.BoolRef],
        assumptions: list[z3.ExprRef],
        span: Span,
        context: str,
        need_model: bool = False,
    ) -> tuple[z3.CheckSatResult, Optional[z3.ModelRef]]:
        """Run Z3 satisfiability check with shared budget, push/pop, and nonlinear fallback."""
        rem = self._remaining_ms()
        if rem <= 0:
            self.failures.append(
                VcFailure(
                    func_name=self.fn.name,
                    kind="timeout",
                    message=f"Verification timed out ({self.timeout_ms} ms) while checking: {context}",
                    span=span,
                )
            )
            raise _TimeoutReached()

        # Reuse persistent solver when checking against the main assumptions stack
        # (inductive loop step passes a temporary step_assumptions list).
        if len(assumptions) >= self.pushed_count and self._is_main_stack(assumptions):
            for a in assumptions[self.pushed_count :]:
                self.solver.add(a)
            self.pushed_count = len(assumptions)
            solver = self.solver
            solver.push()
            is_pushed = True
        else:
            solver = z3.Solver()
            for a in assumptions:
                solver.add(a)
            is_pushed = False

        try:
            solver.set("timeout", max(1, rem))
            for e in extra_exprs:
                solver.add(e)

            res = solver.check()
            # Fallback if a custom tactic solver cannot handle nonlinear terms
            if res == z3.unknown and "logic" in str(solver.reason_unknown()).lower():
                if solver is self.solver:
                    if is_pushed:
                        solver.pop()
                        is_pushed = False
                    # Permanently switch this function's solver to general Solver()
                    gen = z3.Solver()
                    for a in assumptions:
                        gen.add(a)
                    self.solver = gen
                    self.pushed_count = len(assumptions)
                    self.solver.push()
                    solver = self.solver
                    is_pushed = True
                else:
                    fb = z3.Solver()
                    for a in assumptions:
                        fb.add(a)
                    solver = fb
                    is_pushed = False
                solver.set("timeout", max(1, rem))
                for e in extra_exprs:
                    solver.add(e)
                res = solver.check()

            if res == z3.unknown:
                reason = solver.reason_unknown()
                self.failures.append(
                    VcFailure(
                        func_name=self.fn.name,
                        kind="timeout",
                        message=f"Z3 returned unknown/timeout ({reason}) for: {context}",
                        span=span,
                    )
                )
                raise _TimeoutReached()

            model = solver.model() if (res == z3.sat and need_model) else None
            return res, model
        finally:
            if is_pushed:
                solver.pop()

    def _check_vc(
        self,
        cond: z3.BoolRef,
        path_cond: z3.BoolRef,
        assumptions: list[z3.ExprRef],
        kind: str,
        message: str,
        span: Span,
        env: dict[str, Any],
        type_env: dict[str, TypeSpec],
    ) -> None:
        res, model = self._check_solver(
            [path_cond, z3.Not(cond)],
            assumptions,
            span,
            message,
            need_model=True,
        )
        self.vcs_checked += 1
        if res == z3.unsat:
            return

        assert model is not None
        ce: dict[str, Any] = {}
        for pname, (psym, ptype) in self.param_syms.items():
            val = self._extract_model_val(model, psym, ptype)
            if val is not None:
                ce[pname] = val
        for vname, vsym in env.items():
            if vname not in ce and isinstance(vsym, (z3.ArithRef, z3.BoolRef)):
                val = self._extract_model_val(model, vsym, type_env.get(vname))
                if val is not None:
                    ce[vname] = val
        self.failures.append(
            VcFailure(
                func_name=self.fn.name,
                kind=kind,
                message=message,
                span=span,
                counterexample=ce,
            )
        )

    def _is_main_stack(self, assumptions: list[z3.ExprRef]) -> bool:
        if not hasattr(self, "_main_assumptions_id"):
            self._main_assumptions_id = id(assumptions)
        return id(assumptions) == self._main_assumptions_id

    def _extract_model_val(self, model: z3.ModelRef, sym: Any, t: Optional[TypeSpec]) -> Any:
        if isinstance(sym, z3.BoolRef):
            ev = model.eval(sym, model_completion=False)
            if z3.is_true(ev):
                return True
            if z3.is_false(ev):
                return False
            return None
        if isinstance(sym, z3.ArithRef):
            ev = model.eval(sym, model_completion=False)
            if z3.is_int_value(ev):
                return _format_ce_value(ev.as_long(), t)
            return None
        if isinstance(sym, list):
            elem_t = t.elem if isinstance(t, ArrayType) else None
            items = [self._extract_model_val(model, s, elem_t) for s in sym]
            return items if any(x is not None for x in items) else None
        if isinstance(sym, dict):
            res = {}
            for k, v in sym.items():
                ft = t.field_type(k) if isinstance(t, StructType) else None
                val = self._extract_model_val(model, v, ft)
                if val is not None:
                    res[k] = val
            return res if res else None
        return None

    def _check_fit(
        self,
        val: Any,
        target_type: TypeSpec,
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
        span: Span,
        env: dict[str, Any],
        type_env: dict[str, TypeSpec],
        context: str,
    ) -> None:
        bounds = _type_bounds(target_type)
        if bounds is not None:
            lo, hi = bounds
            # Sound fast-path: if value is a literal or symbol already proven within [lo, hi] unconditionally
            if isinstance(val, z3.IntNumRef):
                iv = val.as_long()
                if lo <= iv <= hi:
                    return
            elif isinstance(val, z3.ArithRef):
                pb = self.proven_bounds.get(val.get_id())
                if pb is not None and pb[0] >= lo and pb[1] <= hi:
                    return
            self._check_vc(
                z3.And(val >= lo, val <= hi),
                path_cond,
                assumptions,
                "overflow",
                f"{context}: value may fall outside {target_type} [{lo}..={hi}]",
                span,
                env,
                type_env,
            )
            if isinstance(val, z3.ArithRef) and z3.is_true(path_cond):
                prev = self.proven_bounds.get(val.get_id())
                self._set_bounds(val, (max(lo, prev[0]) if prev else lo, min(hi, prev[1]) if prev else hi))
        elif isinstance(target_type, ArrayType) and isinstance(val, list):
            for el in val:
                self._check_fit(el, target_type.elem, assumptions, path_cond, span, env, type_env, context)
        elif isinstance(target_type, StructType) and isinstance(val, dict):
            for fname, ftype in target_type.fields:
                self._check_fit(val[fname], ftype, assumptions, path_cond, span, env, type_env, f"{context}.{fname}")

    def _exec_block(
        self,
        stmts: list[Any],
        env: dict[str, Any],
        type_env: dict[str, TypeSpec],
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
    ) -> bool:
        """Execute block symbolically; returns True if all paths in block definitely returned."""
        for st in stmts:
            if isinstance(st, LetStmt):
                val = self._eval_expr(st.init, env, type_env, assumptions, path_cond, check_vcs=True, env_ctx=(env, type_env))
                self._check_fit(val, st.type_ann, assumptions, path_cond, st.span, env, type_env, f"let '{st.name}'")
                env[st.name] = self._bind_value(f"let_{st.name}", val, assumptions, path_cond)
                type_env[st.name] = st.type_ann
            elif isinstance(st, AssignStmt):
                rhs = self._eval_expr(st.value, env, type_env, assumptions, path_cond, check_vcs=True, env_ctx=(env, type_env))
                rhs = self._bind_value("assign", rhs, assumptions, path_cond)
                self._assign_lvalue(st.target, rhs, env, type_env, assumptions, path_cond, st.span)
            elif isinstance(st, ProveStmt):
                cond = self._eval_expr(st.cond, env, type_env, assumptions, path_cond, check_vcs=True, env_ctx=(env, type_env))
                self._check_vc(
                    cond,
                    path_cond,
                    assumptions,
                    "contract",
                    "prove! assertion failed",
                    st.span,
                    env,
                    type_env,
                )
                assumptions.append(z3.Implies(path_cond, cond))
            elif isinstance(st, ReturnStmt):
                ret_env = dict(env)
                ret_types = dict(type_env)
                if st.value is not None:
                    ret_val = self._eval_expr(
                        st.value, env, type_env, assumptions, path_cond, check_vcs=True, env_ctx=(env, type_env)
                    )
                    self._check_fit(
                        ret_val,
                        self.fn.return_type,
                        assumptions,
                        path_cond,
                        st.span,
                        env,
                        type_env,
                        "return value",
                    )
                    ret_env["result"] = ret_val
                    ret_types["result"] = self.fn.return_type
                for ens in self.fn.ensures:
                    ens_expr = self._eval_expr(
                        ens, ret_env, ret_types, assumptions, path_cond, check_vcs=True, env_ctx=(ret_env, ret_types)
                    )
                    self._check_vc(
                        ens_expr,
                        path_cond,
                        assumptions,
                        "contract",
                        "ensures postcondition may not hold on return",
                        ens.span,
                        ret_env,
                        ret_types,
                    )
                return True
            elif isinstance(st, IfStmt):
                cond = self._eval_expr(st.cond, env, type_env, assumptions, path_cond, check_vcs=True, env_ctx=(env, type_env))
                state = self.if_branch_states.setdefault(
                    id(st),
                    [st, False, False, bool(st.else_body)],
                )
                then_res, _ = self._check_solver(
                    [path_cond, cond],
                    assumptions,
                    st.span,
                    f"reachability of if-branch in '{self.fn.name}'",
                )
                else_res, _ = self._check_solver(
                    [path_cond, z3.Not(cond)],
                    assumptions,
                    st.span,
                    f"reachability of else-branch in '{self.fn.name}'",
                )
                state[1] = state[1] or (then_res == z3.sat)
                state[2] = state[2] or (else_res == z3.sat)

                then_env = {k: _clone_sym(v) for k, v in env.items()}
                then_types = dict(type_env)
                else_env = {k: _clone_sym(v) for k, v in env.items()}
                else_types = dict(type_env)

                r_then = (
                    True
                    if then_res == z3.unsat
                    else self._exec_block(st.then_body, then_env, then_types, assumptions, z3.And(path_cond, cond))
                )
                if else_res == z3.unsat:
                    r_else = True
                elif st.else_body:
                    r_else = self._exec_block(
                        st.else_body, else_env, else_types, assumptions, z3.And(path_cond, z3.Not(cond))
                    )
                else:
                    r_else = False

                if r_then and r_else:
                    return True
                if r_then:
                    # Only else path continues
                    path_cond = z3.And(path_cond, z3.Not(cond))
                    for k in env:
                        env[k] = else_env[k]
                elif r_else:
                    path_cond = z3.And(path_cond, cond)
                    for k in env:
                        env[k] = then_env[k]
                else:
                    for k in env:
                        env[k] = _ite_sym(cond, then_env[k], else_env[k])
            elif isinstance(st, ForStmt):
                self._verify_for_loop(st, env, type_env, assumptions, path_cond)
            elif isinstance(st, ExprStmt):
                self._eval_expr(st.expr, env, type_env, assumptions, path_cond, check_vcs=True, env_ctx=(env, type_env))
        return False

    def _verify_for_loop(
        self,
        st: ForStmt,
        env: dict[str, Any],
        type_env: dict[str, TypeSpec],
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
    ) -> None:
        bound = st.bound_val
        if bound <= 0:
            self.failures.append(
                VcFailure(
                    func_name=self.fn.name,
                    kind="termination",
                    message=f"Loop bound must be > 0, got {bound}",
                    span=st.span,
                )
            )
            return

        if not st.invariants:
            if bound > 32:
                self.failures.append(
                    VcFailure(
                        func_name=self.fn.name,
                        kind="invariant",
                        message=f"Loop with bound {bound} > 32 requires explicit invariant clauses",
                        span=st.span,
                    )
                )
                return
            # Exact bounded symbolic unrolling for small constant loops
            for idx_val in range(bound):
                env[st.var_name] = z3.IntVal(idx_val)
                type_env[st.var_name] = IntRangeType("i32", 0, bound)
                self._exec_block(st.body, env, type_env, assumptions, path_cond)
            env.pop(st.var_name, None)
            type_env.pop(st.var_name, None)
            return

        # Full inductive invariant verification
        # 1. Base case: i = 0
        base_env = {k: _clone_sym(v) for k, v in env.items()}
        base_types = dict(type_env)
        base_env[st.var_name] = z3.IntVal(0)
        base_types[st.var_name] = IntRangeType("i32", 0, bound)
        for inv in st.invariants:
            inv0 = self._eval_expr(inv, base_env, base_types, assumptions, path_cond, check_vcs=True, env_ctx=(base_env, base_types))
            self._check_vc(
                inv0,
                path_cond,
                assumptions,
                "invariant",
                "Loop invariant may not hold at loop entry (i = 0)",
                inv.span,
                base_env,
                base_types,
            )

        # 2. Inductive step: havoc mutated vars, assume 0 <= i < bound and inv(i), run body, assert inv(i+1)
        mutated = _collect_mutated_vars(st.body)
        step_assumptions = list(assumptions)
        step_env = {k: _clone_sym(v) for k, v in env.items()}
        step_types = dict(type_env)
        for vname in sorted(mutated):
            if vname in step_types:
                step_env[vname] = _fresh_sym(f"havoc_{vname}", step_types[vname], self.sym_counter, step_assumptions)
        i_sym = z3.Int(f"iter_{st.var_name}_{self.sym_counter[0] + 1}")
        self.sym_counter[0] += 1
        step_assumptions.append(z3.And(i_sym >= 0, i_sym < bound))
        step_env[st.var_name] = i_sym
        step_types[st.var_name] = IntRangeType("i32", 0, bound)

        for inv in st.invariants:
            invi = self._eval_expr(inv, step_env, step_types, step_assumptions, path_cond, check_vcs=True, env_ctx=(step_env, step_types))
            step_assumptions.append(z3.Implies(path_cond, invi))

        self._exec_block(st.body, step_env, step_types, step_assumptions, path_cond)

        step_env[st.var_name] = i_sym + 1
        for inv in st.invariants:
            inv_next = self._eval_expr(
                inv, step_env, step_types, step_assumptions, path_cond, check_vcs=True, env_ctx=(step_env, step_types)
            )
            self._check_vc(
                inv_next,
                path_cond,
                step_assumptions,
                "invariant",
                "Loop invariant may not be preserved by loop body (i -> i + 1)",
                inv.span,
                step_env,
                step_types,
            )

        # 3. Post-loop state: havoc mutated vars, assume inv(bound)
        for vname in sorted(mutated):
            if vname in type_env:
                env[vname] = _fresh_sym(f"post_{vname}", type_env[vname], self.sym_counter, assumptions)
        post_env = {k: _clone_sym(v) for k, v in env.items()}
        post_types = dict(type_env)
        post_env[st.var_name] = z3.IntVal(bound)
        post_types[st.var_name] = IntRangeType("i32", 0, bound)
        for inv in st.invariants:
            inv_end = self._eval_expr(
                inv, post_env, post_types, assumptions, path_cond, check_vcs=True, env_ctx=(post_env, post_types)
            )
            assumptions.append(z3.Implies(path_cond, inv_end))

    def _assign_lvalue(
        self,
        lv: LValue,
        rhs: Any,
        env: dict[str, Any],
        type_env: dict[str, TypeSpec],
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
        span: Span,
    ) -> None:
        def update(target_lv: LValue) -> tuple[Any, TypeSpec]:
            if isinstance(target_lv, VarLValue):
                vt = type_env[target_lv.name]
                self._check_fit(rhs, vt, assumptions, path_cond, span, env, type_env, f"assignment to '{target_lv.name}'")
                env[target_lv.name] = rhs
                return env[target_lv.name], vt
            if isinstance(target_lv, FieldLValue):
                parent_val, parent_t = self._resolve_lvalue_ref(target_lv.target, env, type_env, assumptions, path_cond)
                assert isinstance(parent_t, StructType)
                ft = parent_t.field_type(target_lv.field_name)
                assert ft is not None
                self._check_fit(rhs, ft, assumptions, path_cond, span, env, type_env, f"assignment to '.{target_lv.field_name}'")
                new_struct = dict(parent_val)
                new_struct[target_lv.field_name] = rhs
                self._write_back_lvalue(target_lv.target, new_struct, env, type_env, assumptions, path_cond)
                return new_struct, parent_t
            if isinstance(target_lv, IndexLValue):
                arr_val, arr_t = self._resolve_lvalue_ref(target_lv.target, env, type_env, assumptions, path_cond)
                assert isinstance(arr_t, ArrayType)
                idx = self._eval_expr(
                    target_lv.index, env, type_env, assumptions, path_cond, check_vcs=True, env_ctx=(env, type_env)
                )
                self._check_vc(
                    z3.And(idx >= 0, idx < arr_t.size),
                    path_cond,
                    assumptions,
                    "bounds",
                    f"Array index out of bounds [0..{arr_t.size - 1}] on write",
                    target_lv.index.span,
                    env,
                    type_env,
                )
                self._check_fit(rhs, arr_t.elem, assumptions, path_cond, span, env, type_env, "array element assignment")
                if z3.is_int_value(idx):
                    k = idx.as_long()
                    new_arr = list(arr_val)
                    if 0 <= k < arr_t.size:
                        new_arr[k] = rhs
                else:
                    new_arr = [
                        _ite_sym(idx == j, rhs, arr_val[j])
                        for j in range(arr_t.size)
                    ]
                self._write_back_lvalue(target_lv.target, new_arr, env, type_env, assumptions, path_cond)
                return new_arr, arr_t
            raise ValueError("Unknown lvalue")

        update(lv)

    def _resolve_lvalue_ref(
        self,
        lv: LValue,
        env: dict[str, Any],
        type_env: dict[str, TypeSpec],
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
    ) -> tuple[Any, TypeSpec]:
        if isinstance(lv, VarLValue):
            return env[lv.name], type_env[lv.name]
        if isinstance(lv, FieldLValue):
            p, pt = self._resolve_lvalue_ref(lv.target, env, type_env, assumptions, path_cond)
            assert isinstance(pt, StructType)
            ft = pt.field_type(lv.field_name)
            assert ft is not None
            return p[lv.field_name], ft
        if isinstance(lv, IndexLValue):
            arr, at = self._resolve_lvalue_ref(lv.target, env, type_env, assumptions, path_cond)
            assert isinstance(at, ArrayType)
            idx = self._eval_expr(lv.index, env, type_env, assumptions, path_cond, check_vcs=True, env_ctx=(env, type_env))
            self._check_vc(
                z3.And(idx >= 0, idx < at.size),
                path_cond,
                assumptions,
                "bounds",
                f"Array index out of bounds [0..{at.size - 1}]",
                lv.index.span,
                env,
                type_env,
            )
            val = arr[0]
            for j in range(1, at.size):
                val = _ite_sym(idx == j, arr[j], val)
            return val, at.elem
        raise ValueError("Unknown lvalue")

    def _write_back_lvalue(
        self,
        lv: LValue,
        new_val: Any,
        env: dict[str, Any],
        type_env: dict[str, TypeSpec],
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
    ) -> None:
        if isinstance(lv, VarLValue):
            env[lv.name] = new_val
            return
        if isinstance(lv, FieldLValue):
            parent_val, _ = self._resolve_lvalue_ref(lv.target, env, type_env, assumptions, path_cond)
            updated = dict(parent_val)
            updated[lv.field_name] = new_val
            self._write_back_lvalue(lv.target, updated, env, type_env, assumptions, path_cond)
            return
        if isinstance(lv, IndexLValue):
            arr_val, arr_t = self._resolve_lvalue_ref(lv.target, env, type_env, assumptions, path_cond)
            assert isinstance(arr_t, ArrayType)
            idx = self._eval_expr(lv.index, env, type_env, assumptions, path_cond, check_vcs=False, env_ctx=(env, type_env))
            updated = [_ite_sym(idx == j, new_val, arr_val[j]) for j in range(arr_t.size)]
            self._write_back_lvalue(lv.target, updated, env, type_env, assumptions, path_cond)
            return
        raise ValueError("Unknown lvalue")

    def _eval_expr(
        self,
        expr: Expr,
        env: dict[str, Any],
        type_env: dict[str, TypeSpec],
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
        check_vcs: bool = True,
        env_ctx: Optional[tuple[dict[str, Any], dict[str, TypeSpec]]] = None,
    ) -> Any:
        c_env, c_types = env_ctx if env_ctx is not None else (env, type_env)

        if isinstance(expr, IntLit):
            return z3.IntVal(expr.value)
        if isinstance(expr, FloatLit):
            return z3.IntVal(float_to_q15_raw(expr.value))
        if isinstance(expr, BoolLit):
            return z3.BoolVal(expr.value)
        if isinstance(expr, VarRef):
            if expr.name in env:
                return env[expr.name]
            if expr.name in self.const_syms:
                return self.const_syms[expr.name]
            if expr.name in self.declared_gpios:
                return z3.IntVal(self.declared_gpios[expr.name])
            if expr.name in self.gpio_decl_names:
                return _fresh_sym(
                    f"gpio_{expr.name}",
                    IntRangeType("u8", 0, 255),
                    self.sym_counter,
                    assumptions,
                )
            return self.const_syms[expr.name]
        if isinstance(expr, EnumLit):
            et = self.checked.enums[expr.enum_name]
            idx = et.variant_index(expr.variant)
            assert idx is not None
            return z3.IntVal(idx)
        if isinstance(expr, ArrayLit):
            values = [self._eval_expr(e, env, type_env, assumptions, path_cond, check_vcs, env_ctx) for e in expr.elements]
            if check_vcs:
                self._check_fit(values, expr.inferred_type, assumptions, path_cond, expr.span, c_env, c_types, "array element")
            return values
        if isinstance(expr, ArrayRepeatLit):
            v = self._eval_expr(expr.value, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
            if check_vcs:
                self._check_fit(v, expr.inferred_type.elem, assumptions, path_cond, expr.span, c_env, c_types, "array element")
            return [_clone_sym(v) for _ in range(expr.count)]
        if isinstance(expr, StructLit):
            members = {
                k: self._eval_expr(v, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
                for k, v in expr.fields
            }
            if check_vcs:
                self._check_fit(members, expr.inferred_type, assumptions, path_cond, expr.span, c_env, c_types, f"struct '{expr.struct_name}'")
            return members
        if isinstance(expr, FieldAccess):
            target = self._eval_expr(expr.target, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
            return target[expr.field_name]
        if isinstance(expr, IndexAccess):
            arr = self._eval_expr(expr.target, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
            idx = self._eval_expr(expr.index, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
            arr_t = expr.target.inferred_type
            assert isinstance(arr_t, ArrayType)
            if check_vcs:
                self._check_vc(
                    z3.And(idx >= 0, idx < arr_t.size),
                    path_cond,
                    assumptions,
                    "bounds",
                    f"Array index out of bounds [0..{arr_t.size - 1}]",
                    expr.index.span,
                    c_env,
                    c_types,
                )
            if z3.is_int_value(idx):
                k = idx.as_long()
                if 0 <= k < arr_t.size:
                    return arr[k]
            res = arr[0]
            for j in range(1, arr_t.size):
                res = _ite_sym(idx == j, arr[j], res)
            if not z3.is_int_value(idx) and isinstance(res, (z3.ArithRef, z3.BoolRef)):
                res = self._bind_scalar("idx", res, assumptions, path_cond)
            return res

        if isinstance(expr, UnaryOp):
            if expr.op == "-" and isinstance(expr.operand, FloatLit):
                return z3.IntVal(float_to_q15_raw(-expr.operand.value))  # -1.0 exists in q15 and 1.0 does not
            op = self._eval_expr(expr.operand, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
            if expr.op == "!":
                return z3.Not(op)
            if expr.op == "-":
                res = -op
                if check_vcs:
                    if isinstance(expr.inferred_type, Q15Type):
                        self._check_vc(
                            z3.And(res >= Q15_MIN, res <= Q15_MAX),
                            path_cond,
                            assumptions,
                            "overflow",
                            "q15 negation overflow (e.g. -(-1.0))",
                            expr.span,
                            c_env,
                            c_types,
                        )
                    else:
                        lo, hi = (0, U32_MAX) if _is_unsigned(expr) else (I32_MIN, I32_MAX)
                        self._check_vc(
                            z3.And(res >= lo, res <= hi),
                            path_cond,
                            assumptions,
                            "overflow",
                            "Unsigned integer negation" if lo == 0 else "Signed integer negation overflow",
                            expr.span,
                            c_env,
                            c_types,
                        )
                return res

        if isinstance(expr, CastExpr):
            val = self._eval_expr(expr.expr, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
            if check_vcs:
                self._check_fit(val, expr.target_type, assumptions, path_cond, expr.span, c_env, c_types, f"cast to {expr.target_type}")
            return val

        if isinstance(expr, QuantExpr):
            items: list[z3.BoolRef] = []
            for j in range(expr.bound):
                qenv = dict(env)
                qenv[expr.var_name] = z3.IntVal(j)
                qtypes = dict(type_env)
                qtypes[expr.var_name] = IntRangeType("i32", 0, expr.bound - 1)
                items.append(self._eval_expr(expr.body, qenv, qtypes, assumptions, path_cond, check_vcs, env_ctx))
            return z3.And(*items) if expr.kind == "forall" else z3.Or(*items)

        if isinstance(expr, BinaryOp):
            if expr.op == "==>":
                l = self._eval_expr(expr.left, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
                r = self._eval_expr(expr.right, env, type_env, assumptions, z3.And(path_cond, l), check_vcs, env_ctx)
                return z3.Implies(l, r)
            if expr.op == "&&":
                l = self._eval_expr(expr.left, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
                r = self._eval_expr(expr.right, env, type_env, assumptions, z3.And(path_cond, l), check_vcs, env_ctx)
                return z3.And(l, r)
            if expr.op == "||":
                l = self._eval_expr(expr.left, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
                r = self._eval_expr(expr.right, env, type_env, assumptions, z3.And(path_cond, z3.Not(l)), check_vcs, env_ctx)
                return z3.Or(l, r)

            l = self._eval_expr(expr.left, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
            r = self._eval_expr(expr.right, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
            if check_vcs and (_is_unsigned(expr.left) != _is_unsigned(expr.right)):
                # C converts the signed side to u32, and a negative value becomes a very large one.
                signed = r if _is_unsigned(expr.left) else l
                self._check_vc(
                    signed >= 0,
                    path_cond,
                    assumptions,
                    "overflow",
                    f"'{expr.op}' mixes u32 with a value that may be negative",
                    expr.span,
                    c_env,
                    c_types,
                )
            if expr.op == "==":
                return l == r
            if expr.op == "!=":
                return l != r
            if expr.op == "<":
                return l < r
            if expr.op == "<=":
                return l <= r
            if expr.op == ">":
                return l > r
            if expr.op == ">=":
                return l >= r

            # Arithmetic (+, -, *, /, %)
            if isinstance(expr.inferred_type, Q15Type):
                if expr.op == "+":
                    res = l + r
                elif expr.op == "-":
                    res = l - r
                elif expr.op == "*":
                    # Q15 fixed-point multiply: ((int32_t)l * r) >> 15
                    res = (l * r) / Q15_SCALE
                else:
                    raise ValueError(f"Unsupported q15 op {expr.op}")
                if check_vcs:
                    self._check_vc(
                        z3.And(res >= Q15_MIN, res <= Q15_MAX),
                        path_cond,
                        assumptions,
                        "overflow",
                        f"q15 arithmetic '{expr.op}' may overflow [-32768, 32767]",
                        expr.span,
                        c_env,
                        c_types,
                    )
                return res

            if expr.op in ("+", "-", "*"):
                res = l + r if expr.op == "+" else (l - r if expr.op == "-" else l * r)
                if check_vcs:
                    if _is_unsigned(expr):
                        lo, hi = 0, U32_MAX
                    else:
                        lo, hi = I32_MIN, I32_MAX
                    self._check_vc(
                        z3.And(res >= lo, res <= hi),
                        path_cond,
                        assumptions,
                        "overflow",
                        f"Integer arithmetic '{expr.op}' may overflow [{lo}..={hi}]",
                        expr.span,
                        c_env,
                        c_types,
                    )
                return res

            if expr.op in ("/", "%"):
                if check_vcs:
                    self._check_vc(
                        r != 0,
                        path_cond,
                        assumptions,
                        "overflow",
                        f"Division/modulo by zero on '{expr.op}'",
                        expr.span,
                        c_env,
                        c_types,
                    )
                    self._check_vc(
                        z3.Not(z3.And(l == I32_MIN, r == -1)),
                        path_cond,
                        assumptions,
                        "overflow",
                        "Signed INT32_MIN / -1 overflow",
                        expr.span,
                        c_env,
                        c_types,
                    )
                # Exact C/C++ truncating division semantics for signed integers
                abs_l = z3.If(l >= 0, l, -l)
                abs_r = z3.If(r >= 0, r, -r)
                q_abs = abs_l / abs_r
                q = z3.If((l >= 0) == (r >= 0), q_abs, -q_abs)
                if expr.op == "/":
                    return q
                return l - q * r

        if isinstance(expr, CallExpr):
            args = [
                self._eval_expr(a, env, type_env, assumptions, path_cond, check_vcs, env_ctx)
                for a in expr.args
            ]
            return self._eval_call(expr, args, assumptions, path_cond, check_vcs, c_env, c_types)

        raise ValueError(f"Unsupported expr in verifier: {type(expr).__name__}")

    def _eval_call(
        self,
        expr: CallExpr,
        args: list[Any],
        assumptions: list[z3.ExprRef],
        path_cond: z3.BoolRef,
        check_vcs: bool,
        c_env: dict[str, Any],
        c_types: dict[str, TypeSpec],
    ) -> Any:
        name = expr.func_name

        if name in BUILTINS and check_vcs:
            for number, (arg_val, ptype) in enumerate(zip(args, BUILTINS[name].params), 1):
                self._check_fit(
                    arg_val, ptype, assumptions, path_cond, expr.span, c_env, c_types, f"argument {number} of '{name}'"
                )

        if name == "q15_raw":
            return args[0]
        if name == "q15_from_raw":
            if check_vcs:
                self._check_vc(
                    z3.And(args[0] >= Q15_MIN, args[0] <= Q15_MAX),
                    path_cond,
                    assumptions,
                    "overflow",
                    "q15_from_raw argument may fall outside [-32768, 32767]",
                    expr.span,
                    c_env,
                    c_types,
                )
            return args[0]
        if name == "q15_clamp01":
            v = args[0]
            sym = self._bind_scalar("q01", z3.If(v < 0, z3.IntVal(0), z3.If(v > Q15_MAX, z3.IntVal(Q15_MAX), v)), assumptions, path_cond)
            if isinstance(sym, z3.ArithRef) and z3.is_true(path_cond):
                assumptions.append(z3.And(sym >= 0, sym <= Q15_MAX))
                self._set_bounds(sym, (0, Q15_MAX))
            return sym
        if name == "q15_clamp":
            v, lo, hi = args
            if check_vcs:
                self._check_vc(
                    lo <= hi,
                    path_cond,
                    assumptions,
                    "contract",
                    "q15_clamp requires lo <= hi",
                    expr.span,
                    c_env,
                    c_types,
                )
            sym = self._bind_scalar("qcl", z3.If(v < lo, lo, z3.If(v > hi, hi, v)), assumptions, path_cond)
            if isinstance(sym, z3.ArithRef) and z3.is_true(path_cond):
                assumptions.append(z3.And(sym >= lo, sym <= hi))
                if z3.is_int_value(lo) and z3.is_int_value(hi):
                    self._set_bounds(sym, (lo.as_long(), hi.as_long()))
            return sym
        if name == "q15_mul":
            res = (args[0] * args[1]) / Q15_SCALE
            if check_vcs:
                self._check_vc(
                    z3.And(res >= Q15_MIN, res <= Q15_MAX),
                    path_cond,
                    assumptions,
                    "overflow",
                    "q15_mul result may overflow [-32768, 32767]",
                    expr.span,
                    c_env,
                    c_types,
                )
            return self._bind_scalar("qmul", res, assumptions, path_cond)
        if name == "q15_acc_init":
            res = args[0] * Q15_SCALE
            if check_vcs:
                self._check_vc(
                    z3.And(res >= I32_MIN, res <= I32_MAX),
                    path_cond,
                    assumptions,
                    "overflow",
                    "q15_acc_init overflow",
                    expr.span,
                    c_env,
                    c_types,
                )
            sym = self._bind_scalar("qacc0", res, assumptions, path_cond)
            if isinstance(sym, z3.ArithRef) and z3.is_true(path_cond):
                self._set_bounds(sym, (I32_MIN, I32_MAX))
            return sym
        if name == "q15_mac_step":
            acc, w, x = args
            res = acc + w * x
            if check_vcs:
                self._check_vc(
                    z3.And(res >= I32_MIN, res <= I32_MAX),
                    path_cond,
                    assumptions,
                    "overflow",
                    "q15_mac_step 32-bit accumulator may overflow",
                    expr.span,
                    c_env,
                    c_types,
                )
            sym = self._bind_scalar("qmac", res, assumptions, path_cond)
            if isinstance(sym, z3.ArithRef) and z3.is_true(path_cond):
                self._set_bounds(sym, (I32_MIN, I32_MAX))
            return sym
        if name == "q15_acc_to_raw":
            a = args[0]
            if z3.is_int_value(a):
                return z3.IntVal(a.as_long() >> 15)
            # Linear encoding of floor(a / 32768) == (a >> 15): pure QF_LIA, no `div`
            self.sym_counter[0] += 1
            q = z3.Int(f"qshr_{self.sym_counter[0]}")
            c = z3.And(Q15_SCALE * q <= a, a <= Q15_SCALE * q + (Q15_SCALE - 1))
            assumptions.append(c if z3.is_true(path_cond) else z3.Implies(path_cond, c))
            return q
        if name == "q15_relu":
            v = args[0]
            sym = self._bind_scalar("qrelu", z3.If(v > 0, v, z3.IntVal(0)), assumptions, path_cond)
            if isinstance(sym, z3.ArithRef) and z3.is_true(path_cond):
                assumptions.append(sym >= 0)
            return sym
        if name == "q15_div01":
            num, den = args
            if check_vcs:
                self._check_vc(
                    z3.And(num >= 0, num <= den, den > 0),
                    path_cond,
                    assumptions,
                    "contract",
                    "q15_div01 requires 0 <= num <= den and den > 0",
                    expr.span,
                    c_env,
                    c_types,
                )
                # Also verify numerator scaling (num * 32767) does not overflow i32
                self._check_vc(
                    num <= I32_MAX // Q15_MAX,
                    path_cond,
                    assumptions,
                    "overflow",
                    "q15_div01 intermediate product num * 32767 may overflow i32",
                    expr.span,
                    c_env,
                    c_types,
                )
            ret_sym = _fresh_sym("q15_div01", Q15Type(0, Q15_MAX), self.sym_counter, assumptions)
            # Keep pure QF_LIA bounds [0, 32767] when denominator is symbolic; exact when constant
            if z3.is_int_value(den):
                assumptions.append(z3.Implies(path_cond, ret_sym == (num * Q15_MAX) / den))
            else:
                assumptions.append(z3.Implies(path_cond, z3.And(ret_sym >= 0, ret_sym <= Q15_MAX)))
                assumptions.append(z3.Implies(path_cond, z3.Implies(num == 0, ret_sym == 0)))
                assumptions.append(z3.Implies(path_cond, z3.Implies(num == den, ret_sym == Q15_MAX)))
            return ret_sym
        if name == "i32_max":
            sym = self._bind_scalar("imax", z3.If(args[0] >= args[1], args[0], args[1]), assumptions, path_cond)
            if isinstance(sym, z3.ArithRef) and z3.is_true(path_cond):
                assumptions.append(z3.And(sym >= args[0], sym >= args[1]))
            return sym
        if name == "i32_min":
            sym = self._bind_scalar("imin", z3.If(args[0] <= args[1], args[0], args[1]), assumptions, path_cond)
            if isinstance(sym, z3.ArithRef) and z3.is_true(path_cond):
                assumptions.append(z3.And(sym <= args[0], sym <= args[1]))
            return sym
        if name == "i32_clamp":
            v, lo, hi = args
            if check_vcs:
                self._check_vc(
                    lo <= hi,
                    path_cond,
                    assumptions,
                    "contract",
                    "i32_clamp requires lo <= hi",
                    expr.span,
                    c_env,
                    c_types,
                )
            sym = self._bind_scalar("iclamp", z3.If(v < lo, lo, z3.If(v > hi, hi, v)), assumptions, path_cond)
            if isinstance(sym, z3.ArithRef) and z3.is_true(path_cond):
                assumptions.append(z3.And(sym >= lo, sym <= hi))
                if z3.is_int_value(lo) and z3.is_int_value(hi):
                    self._set_bounds(sym, (lo.as_long(), hi.as_long()))
            return sym
        if name in ("select_i32", "select_u8"):
            return self._bind_scalar("sel", z3.If(args[0], args[1], args[2]), assumptions, path_cond)
        if name in ("gpio_mode", "gpio_write", "delay_ms"):
            # Parameter type bounds were checked by caller argument check if any
            if name in ("gpio_mode", "gpio_write") and check_vcs:
                self._check_vc(
                    z3.And(args[0] >= 0, args[0] <= 255),
                    path_cond,
                    assumptions,
                    "overflow",
                    f"{name} pin must be in 0..=255",
                    expr.span,
                    c_env,
                    c_types,
                )
                allowed_pins = sorted(set(self.declared_gpios.values()))
                first_arg = expr.args[0]
                if (
                    isinstance(first_arg, VarRef)
                    and first_arg.name in self.gpio_decl_names
                    and first_arg.name not in self.declared_gpios
                ):
                    self._check_vc(
                        z3.BoolVal(False),
                        path_cond,
                        assumptions,
                        "contract",
                        f"{name}: use_gpio '{first_arg.name}' could not be resolved to a GPIO number",
                        expr.span,
                        c_env,
                        c_types,
                    )
                elif not allowed_pins:
                    self._check_vc(
                        z3.BoolVal(False),
                        path_cond,
                        assumptions,
                        "contract",
                        f"{name}: pin does not belong to any declared use_gpio (none declared)",
                        expr.span,
                        c_env,
                        c_types,
                    )
                else:
                    in_declared = z3.Or(*(args[0] == z3.IntVal(p) for p in allowed_pins))
                    self._check_vc(
                        in_declared,
                        path_cond,
                        assumptions,
                        "contract",
                        f"{name}: pin may not belong to declared use_gpio pins {allowed_pins}",
                        expr.span,
                        c_env,
                        c_types,
                    )
            return None
        if name == "lora_tx_len":
            if check_vcs:
                self._check_vc(
                    z3.And(args[0] >= 0, args[0] <= 255),
                    path_cond,
                    assumptions,
                    "contract",
                    "LoRa packet length must not exceed 255 bytes",
                    expr.span,
                    c_env,
                    c_types,
                )
                if self.checked.program.lora_config is not None:
                    mp = self.checked.program.lora_config.max_payload
                    self._check_vc(
                        args[0] <= mp,
                        path_cond,
                        assumptions,
                        "contract",
                        f"LoRa packet length may exceed configured max_payload ({mp} bytes)",
                        expr.span,
                        c_env,
                        c_types,
                    )
            return _fresh_sym("lora_tx_ret", IntRangeType("i32", I32_MIN, I32_MAX), self.sym_counter, assumptions)

        # User-defined function: modular contract verification
        callee = self.checked.functions[name]
        call_env: dict[str, Any] = {}
        call_types: dict[str, TypeSpec] = {}
        for param, arg_val in zip(callee.params, args):
            if check_vcs:
                self._check_fit(
                    arg_val,
                    param.type_ann,
                    assumptions,
                    path_cond,
                    expr.span,
                    c_env,
                    c_types,
                    f"argument '{param.name}' of '{callee.name}'",
                )
            call_env[param.name] = arg_val
            call_types[param.name] = param.type_ann

        if check_vcs:
            for req in callee.requires:
                req_c = self._eval_expr(
                    req, call_env, call_types, assumptions, path_cond, check_vcs=False, env_ctx=(c_env, c_types)
                )
                self._check_vc(
                    req_c,
                    path_cond,
                    assumptions,
                    "contract",
                    f"Precondition (requires) of '{callee.name}' may fail at call site",
                    expr.span,
                    c_env,
                    c_types,
                )

        if isinstance(callee.return_type, VoidType):
            return None

        ret_sym = _fresh_sym(f"ret_{callee.name}", callee.return_type, self.sym_counter, assumptions)
        call_env["result"] = ret_sym
        call_types["result"] = callee.return_type
        for ens in callee.ensures:
            ens_c = self._eval_expr(
                ens, call_env, call_types, assumptions, path_cond, check_vcs=False, env_ctx=(c_env, c_types)
            )
            assumptions.append(z3.Implies(path_cond, ens_c))
        return ret_sym


def verify_program(checked: CheckedProgram, timeout_ms: int = 15000) -> VerificationReport:
    """Verify all functions in a checked Cascabel program."""
    t0 = time.monotonic()
    reports: list[FunctionReport] = []
    for fn in checked.program.functions:
        reports.append(FunctionVerifier(checked, fn, timeout_ms=timeout_ms).verify())
    total_ms = (time.monotonic() - t0) * 1000.0
    return VerificationReport(
        passed=all(r.verified for r in reports),
        functions=reports,
        total_ms=total_ms,
    )
