"""Hardware contract analyzer for Heltec WiFi LoRa 32 V3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Optional

from .airtime import calculate_lora_airtime_ms
from .ast_nodes import (
    ArrayLit,
    ArrayRepeatLit,
    AssignStmt,
    BinaryOp,
    CallExpr,
    CastExpr,
    ConstDecl,
    Expr,
    ExprStmt,
    FieldAccess,
    FieldLValue,
    ForStmt,
    IfStmt,
    IndexAccess,
    IndexLValue,
    IntLit,
    IntRangeType,
    LetStmt,
    LValue,
    Program,
    ProveStmt,
    QuantExpr,
    ReturnStmt,
    Span,
    Stmt,
    StructLit,
    UnaryOp,
    VarRef,
)

# Reserved GPIOs on Heltec WiFi LoRa 32 V3 (ESP32-S3 + SX1262 + SSD1306)
RESERVED_PINS: dict[int, str] = {
    # SX1262 LoRa radio (8-14)
    8: "SX1262 LoRa NSS/CS",
    9: "SX1262 LoRa SCK",
    10: "SX1262 LoRa MOSI",
    11: "SX1262 LoRa MISO",
    12: "SX1262 LoRa RST",
    13: "SX1262 LoRa BUSY",
    14: "SX1262 LoRa DIO1",
    # SSD1306 OLED (17, 18, 21)
    17: "OLED SSD1306 SDA",
    18: "OLED SSD1306 SCL",
    21: "OLED SSD1306 RST",
    # USB & UART0 console (19, 20, 43, 44)
    19: "USB OTG D-",
    20: "USB OTG D+",
    43: "UART0 TX (CP2102 USB console)",
    44: "UART0 RX (CP2102 USB console)",
    # Board control
    35: "Onboard white LED",
    36: "Vext external power control",
    # Strapping / boot pins (0, 3, 45, 46)
    0: "Strapping pin / PRG button (BOOT)",
    3: "Strapping pin (JTAG)",
    45: "Strapping pin (VDD_SPI 1.8V selector)",
    46: "Strapping pin (Boot/ROM log)",
}

# Additional internal pins on Heltec V3 (not safe as free general-purpose GPIO suggestions)
INTERNAL_AUX_PINS: dict[int, str] = {
    1: "VBAT_ADC battery voltage divider",
    15: "32.768 kHz crystal XTAL_32K_P",
    16: "32.768 kHz crystal XTAL_32K_N",
    26: "Internal Flash/PSRAM SPICS1",
    37: "VBAT_CTRL battery divider switch",
}

# Valid user-accessible header GPIOs on Heltec WiFi LoRa 32 V3
HEADER_CANDIDATE_PINS: list[int] = [34, 2, 5, 6, 7, 33, 38, 39, 40, 41, 42, 47, 48]


KNOWN_BOARDS = ("heltec_wifi_lora_32_V3", "esp32s3", "esp32s3_generic")


@dataclass
class PinConfigData:
    path: Path
    macros: dict[str, int | float | str] = field(default_factory=dict)
    pin_macros: dict[str, int] = field(default_factory=dict)
    i2c_addrs: dict[str, int] = field(default_factory=dict)


@dataclass
class HardwareIssue:
    rule: str  # "4a".."4f"
    message: str
    span: Optional[Span] = None
    suggestion: Optional[str] = None

    def format(self) -> str:
        loc = f" at {self.span}" if self.span else ""
        sug = f" | suggestion: {self.suggestion}" if self.suggestion else ""
        return f"[hw-{self.rule}]{loc}: {self.message}{sug}"


@dataclass
class HardwareReport:
    passed: bool
    issues: list[HardwareIssue] = field(default_factory=list)
    airtime_ms: Optional[float] = None
    free_pins: list[int] = field(default_factory=list)


_DEFINE_RE = re.compile(r"^\s*#define\s+([A-Za-z_][A-Za-z0-9_]*)\s+(.+?)\s*(?://.*)?$")

# Macros in pin_config.h that represent GPIO numbers
_GPIO_MACRO_PREFIXES = ("STD_I2C_", "STD_UART_", "STD_DIG_", "STD_SD_", "STD_ADC_")


def parse_pin_config(path: Path) -> PinConfigData:
    """Parse #define directives from a pin_config.h header."""
    data = PinConfigData(path=path)
    text = re.sub(r"/\*.*?\*/", " ", path.read_text(encoding="utf-8"), flags=re.S)
    defined = {m[1]: m[2].strip() for m in map(_DEFINE_RE.match, text.splitlines()) if m}

    def value(raw: str) -> str:
        """Remove parentheses and follow a macro that points to another one."""
        for _ in range(len(defined) + 1):
            while raw.startswith("(") and raw.endswith(")"):
                raw = raw[1:-1].strip()
            if raw not in defined:
                break
            raw = defined[raw]
        return raw

    for line in text.splitlines():
        m = _DEFINE_RE.match(line)
        if not m:
            continue
        name, raw_val = m.group(1), value(m.group(2).strip())
        if raw_val.startswith('"') and raw_val.endswith('"'):
            data.macros[name] = raw_val[1:-1]
            continue
        clean = raw_val.rstrip("fFuUlL")
        try:
            if clean.startswith(("0x", "0X")):
                val: int | float = int(clean, 16)
            elif "." in clean:
                val = float(clean)
            else:
                val = int(clean, 10)
        except ValueError:
            data.macros[name] = raw_val
            continue

        data.macros[name] = val
        if isinstance(val, int):
            if name.endswith("_ADDR"):
                data.i2c_addrs[name] = val
            elif any(name.startswith(p) for p in _GPIO_MACRO_PREFIXES) and not name.endswith("_PORT"):
                data.pin_macros[name] = val
    return data


def _undefined_macro_issue(macro_name: str, span: Optional[Span]) -> HardwareIssue:
    return HardwareIssue(
        rule="4a",
        message=f"Undefined pin macro '{macro_name}' (no matching #define in pin_config.h)",
        span=span,
    )


def load_pin_config(
    program: Program,
    source_dir: Optional[Path] = None,
    override_pin_config: Optional[Path] = None,
) -> tuple[Optional[PinConfigData], Optional[Path], Optional[str]]:
    """Locate and parse pin_config.h if declared or overridden."""
    cfg_path: Optional[Path] = override_pin_config
    if cfg_path is None and program.pin_config is not None:
        raw_p = Path(program.pin_config.path)
        if raw_p.is_absolute():
            cfg_path = raw_p
        elif source_dir is not None:
            cfg_path = (source_dir / raw_p).resolve()
        else:
            cfg_path = raw_p.resolve()

    if cfg_path is None:
        return None, None, None
    if not cfg_path.is_file():
        return None, cfg_path, f"pin_config.h not found at '{cfg_path}'"
    return parse_pin_config(cfg_path), cfg_path, None


def _resolve_pin(
    ref: int | str,
    pin_cfg: Optional[PinConfigData],
    issues: Optional[list[HardwareIssue]],
    span: Span,
) -> Optional[int]:
    if isinstance(ref, int):
        return ref
    if pin_cfg and ref in pin_cfg.pin_macros:
        return pin_cfg.pin_macros[ref]
    if pin_cfg and ref in pin_cfg.macros and isinstance(pin_cfg.macros[ref], int):
        return int(pin_cfg.macros[ref])
    if issues is not None:
        issues.append(_undefined_macro_issue(ref, span))
    return None


def resolve_declared_gpios(
    program: Program,
    pin_cfg: Optional[PinConfigData],
) -> tuple[dict[str, int], list[tuple[str, Span]]]:
    """Resolve every use_gpio declaration to a physical GPIO number."""
    resolved: dict[str, int] = {}
    unresolved: list[tuple[str, Span]] = []
    for g in program.gpios:
        pnum = _resolve_pin(g.pin_ref, pin_cfg, None, g.span)
        if pnum is not None:
            resolved[g.name] = pnum
        else:
            unresolved.append((str(g.pin_ref), g.span))
    return resolved, unresolved


def _eval_static_int_expr(
    expr: Expr,
    env: dict[str, int],
    shadowed: set[str] | frozenset[str] = frozenset(),
) -> Optional[int]:
    if isinstance(expr, IntLit):
        return expr.value
    if isinstance(expr, VarRef):
        if expr.name in shadowed:
            return None
        val = env.get(expr.name)
        return val if isinstance(val, int) and not isinstance(val, bool) else None
    if isinstance(expr, UnaryOp) and expr.op == "-":
        inner = _eval_static_int_expr(expr.operand, env, shadowed)
        return -inner if inner is not None else None
    if isinstance(expr, CastExpr):
        if isinstance(expr.target_type, IntRangeType):
            return _eval_static_int_expr(expr.expr, env, shadowed)
        return None
    if isinstance(expr, BinaryOp) and expr.op in ("+", "-", "*", "//", "/", "%"):
        left = _eval_static_int_expr(expr.left, env, shadowed)
        right = _eval_static_int_expr(expr.right, env, shadowed)
        if left is None or right is None:
            return None
        if expr.op == "+":
            return left + right
        if expr.op == "-":
            return left - right
        if expr.op == "*":
            return left * right
        if right == 0:
            return None
        if expr.op == "//":
            return left // right
        q = abs(left) // abs(right)
        if (left < 0) != (right < 0):
            q = -q
        if expr.op == "/":
            return q
        return left - q * right
    return None


def _eval_const_int_decls(consts: list[ConstDecl]) -> dict[str, int]:
    const_ints: dict[str, int] = {}
    for c in consts:
        if isinstance(c.type_ann, IntRangeType):
            val = _eval_static_int_expr(c.value, const_ints)
            if val is not None:
                const_ints[c.name] = val
    return const_ints


def _eval_const_pin(
    expr: Expr,
    declared_gpio_map: dict[str, int],
    const_ints: dict[str, int],
    shadowed_names: set[str],
) -> Optional[int]:
    env = {**const_ints, **declared_gpio_map}
    return _eval_static_int_expr(expr, env, shadowed_names)


def _collect_gpio_calls(program: Program) -> list[tuple[CallExpr, set[str]]]:
    calls: list[tuple[CallExpr, set[str]]] = []

    def walk_expr(expr: Expr, shadowed: set[str]) -> None:
        if isinstance(expr, CallExpr):
            if expr.func_name in ("gpio_write", "gpio_mode"):
                calls.append((expr, set(shadowed)))
            for arg in expr.args:
                walk_expr(arg, shadowed)
        elif isinstance(expr, UnaryOp):
            walk_expr(expr.operand, shadowed)
        elif isinstance(expr, BinaryOp):
            walk_expr(expr.left, shadowed)
            walk_expr(expr.right, shadowed)
        elif isinstance(expr, CastExpr):
            walk_expr(expr.expr, shadowed)
        elif isinstance(expr, FieldAccess):
            walk_expr(expr.target, shadowed)
        elif isinstance(expr, IndexAccess):
            walk_expr(expr.target, shadowed)
            walk_expr(expr.index, shadowed)
        elif isinstance(expr, ArrayLit):
            for el in expr.elements:
                walk_expr(el, shadowed)
        elif isinstance(expr, ArrayRepeatLit):
            walk_expr(expr.value, shadowed)
        elif isinstance(expr, StructLit):
            for _, val in expr.fields:
                walk_expr(val, shadowed)
        elif isinstance(expr, QuantExpr):
            walk_expr(expr.body, shadowed | {expr.var_name})

    def walk_lvalue(lv: LValue, shadowed: set[str]) -> None:
        if isinstance(lv, FieldLValue):
            walk_lvalue(lv.target, shadowed)
        elif isinstance(lv, IndexLValue):
            walk_lvalue(lv.target, shadowed)
            walk_expr(lv.index, shadowed)

    def walk_block(stmts: list[Stmt], shadowed: set[str]) -> None:
        local_shadowed = set(shadowed)
        for st in stmts:
            if isinstance(st, ExprStmt):
                walk_expr(st.expr, local_shadowed)
            elif isinstance(st, LetStmt):
                walk_expr(st.init, local_shadowed)
                local_shadowed.add(st.name)
            elif isinstance(st, AssignStmt):
                walk_lvalue(st.target, local_shadowed)
                walk_expr(st.value, local_shadowed)
            elif isinstance(st, ReturnStmt):
                if st.value is not None:
                    walk_expr(st.value, local_shadowed)
            elif isinstance(st, IfStmt):
                walk_expr(st.cond, local_shadowed)
                walk_block(st.then_body, local_shadowed)
                walk_block(st.else_body, local_shadowed)
            elif isinstance(st, ForStmt):
                walk_expr(st.bound_expr, local_shadowed)
                loop_shadowed = local_shadowed | {st.var_name}
                for inv in st.invariants:
                    walk_expr(inv, loop_shadowed)
                walk_block(st.body, loop_shadowed)
            elif isinstance(st, ProveStmt):
                walk_expr(st.cond, local_shadowed)

    for fn in program.functions:
        fn_shadowed = {p.name for p in fn.params}
        for req in fn.requires:
            walk_expr(req, fn_shadowed)
        for ens in fn.ensures:
            walk_expr(ens, fn_shadowed | {"result"})
        walk_block(fn.body, fn_shadowed)

    return calls


def _compute_free_pins(used_pins: set[int]) -> list[int]:
    blocked = set(RESERVED_PINS.keys()) | set(INTERNAL_AUX_PINS.keys()) | used_pins
    return [p for p in HEADER_CANDIDATE_PINS if p not in blocked]


def check_hardware(
    program: Program,
    source_dir: Optional[Path] = None,
    override_pin_config: Optional[Path] = None,
) -> HardwareReport:
    """Validate all hardware contracts (rules a-f) for Heltec WiFi LoRa 32 V3."""
    issues: list[HardwareIssue] = []
    board = program.board.name if program.board else "heltec_wifi_lora_32_V3"

    if board not in KNOWN_BOARDS:
        issues.append(
            HardwareIssue(
                rule="4b",
                message=f"Unknown board '{board}': its pins are not known",
                span=program.board.span,
                suggestion=f"Use board {KNOWN_BOARDS[0]};",
            )
        )

    # Load pin_config.h if declared or overridden
    pin_cfg, _, cfg_err = load_pin_config(
        program,
        source_dir=source_dir,
        override_pin_config=override_pin_config,
    )
    if cfg_err is not None:
        issues.append(
            HardwareIssue(
                rule="4a",
                message=cfg_err,
                span=program.pin_config.span if program.pin_config else None,
            )
        )

    declared_gpio_map, unresolved = resolve_declared_gpios(program, pin_cfg)
    declared_gpio_pins = set(declared_gpio_map.values())
    for macro_name, span in unresolved:
        issues.append(_undefined_macro_issue(macro_name, span))

    # Track every GPIO assignment: pin -> list[(label, span)]
    gpio_uses: dict[int, list[tuple[str, Optional[Span]]]] = {}
    macro_alias_used: dict[str, tuple[str, Optional[Span]]] = {}
    flushed_macros: set[str] = set()

    def record_gpio(pin: int, label: str, span: Optional[Span]) -> None:
        gpio_uses.setdefault(pin, []).append((label, span))

    def record_pin_ref(pin: int, ref: int | str, label: str, span: Optional[Span]) -> None:
        if isinstance(ref, str) and pin_cfg and ref in pin_cfg.pin_macros:
            # First alias avoids double-counting pin_config.h:<macro>; subsequent ones collide
            if ref not in macro_alias_used:
                macro_alias_used[ref] = (label, span)
                return
            if ref not in flushed_macros:
                first_label, first_span = macro_alias_used[ref]
                record_gpio(pin, first_label, first_span)
                flushed_macros.add(ref)
        record_gpio(pin, label, span)

    if pin_cfg is not None:
        cfg_span = program.pin_config.span if program.pin_config else None
        for macro_name, pin_num in pin_cfg.pin_macros.items():
            record_gpio(pin_num, f"pin_config.h:{macro_name}", cfg_span)

    seen_gpio_names: set[str] = set()
    for g in program.gpios:
        if g.name in seen_gpio_names:
            issues.append(
                HardwareIssue(
                    rule="4a",
                    message=f"Duplicate use_gpio name '{g.name}'",
                    span=g.span,
                )
            )
        else:
            seen_gpio_names.add(g.name)
        pnum = _resolve_pin(g.pin_ref, pin_cfg, None, g.span)
        if pnum is not None:
            record_pin_ref(pnum, g.pin_ref, f"use_gpio {g.name}", g.span)

    for spi in program.spi_devices:
        for role_name, ref in (
            ("cs", spi.cs_pin),
            ("sck", spi.sck_pin),
            ("miso", spi.miso_pin),
            ("mosi", spi.mosi_pin),
        ):
            pnum = _resolve_pin(ref, pin_cfg, issues, spi.span)
            if pnum is not None:
                record_pin_ref(pnum, ref, f"use_spi {spi.name}.{role_name}", spi.span)

    used_pins = set(gpio_uses.keys())
    free_pins = _compute_free_pins(used_pins)
    free_hint = (
        f"Use a free safe GPIO such as GPIO {free_pins[0]} (all free: {free_pins})"
        if free_pins
        else "No free safe header GPIOs remain"
    )

    # Rule 4(a): GPIO collision (same GPIO assigned to >=2 distinct uses)
    for pin_num, owners in sorted(gpio_uses.items()):
        if len(owners) > 1:
            labels = ", ".join(lbl for lbl, _ in owners)
            first_span = next((sp for _, sp in owners if sp is not None), None)
            issues.append(
                HardwareIssue(
                    rule="4a",
                    message=f"GPIO {pin_num} conflict: assigned to multiple uses ({labels})",
                    span=first_span,
                    suggestion=free_hint,
                )
            )

    # Rule 4(b): Reserved pins
    for pin_num, owners in sorted(gpio_uses.items()):
        if pin_num in RESERVED_PINS:
            labels = ", ".join(lbl for lbl, _ in owners)
            first_span = next((sp for _, sp in owners if sp is not None), None)
            issues.append(
                HardwareIssue(
                    rule="4b",
                    message=(
                        f"GPIO {pin_num} is reserved ({RESERVED_PINS[pin_num]}) "
                        f"and cannot be used by {labels}"
                    ),
                    span=first_span,
                    suggestion=free_hint,
                )
            )

    # Rules 4(a) & 4(b) on gpio_write / gpio_mode calls inside verified Cascabel functions
    const_ints = _eval_const_int_decls(program.consts)
    for call, shadowed_names in _collect_gpio_calls(program):
        if not call.args:
            continue
        pnum = _eval_const_pin(call.args[0], declared_gpio_map, const_ints, shadowed_names)
        if pnum is None:
            continue
        if pnum in RESERVED_PINS:
            issues.append(
                HardwareIssue(
                    rule="4b",
                    message=f"GPIO {pnum} is reserved ({RESERVED_PINS[pnum]}) and cannot be used in {call.func_name}",
                    span=call.span,
                    suggestion=free_hint,
                )
            )
        if pnum not in declared_gpio_pins:
            if pnum in gpio_uses:
                owners = ", ".join(lbl for lbl, _ in gpio_uses[pnum])
                issues.append(
                    HardwareIssue(
                        rule="4a",
                        message=f"GPIO {pnum} in {call.func_name} is not declared with use_gpio and collides with ({owners})",
                        span=call.span,
                        suggestion=free_hint,
                    )
                )
            else:
                issues.append(
                    HardwareIssue(
                        rule="4a",
                        message=f"GPIO {pnum} in {call.func_name} is not declared with any use_gpio (declared: {sorted(declared_gpio_pins)})",
                        span=call.span,
                        suggestion=f"Declare 'use_gpio pin_{pnum} = {pnum};' or use a declared use_gpio",
                    )
                )

    # Rule 4(c): I2C address collision without WHO_AM_I verification on every device at that address
    i2c_by_addr: dict[int, list[tuple[str, bool, Optional[Span]]]] = {}
    for dev in program.i2c_devices:
        has_who = dev.who_am_i_reg is not None and len(dev.expected_ids) > 0
        i2c_by_addr.setdefault(dev.address, []).append((dev.name, has_who, dev.span))
    if pin_cfg is not None:
        # Check if pin_config defines an I2C address not already covered by a matching use_i2c declaration
        for macro_name, addr in pin_cfg.i2c_addrs.items():
            # Only add if no explicit use_i2c already covers this address, OR treat as unverified extra if distinct
            if addr not in i2c_by_addr:
                i2c_by_addr.setdefault(addr, []).append(
                    (f"pin_config.h:{macro_name}", False, program.pin_config.span if program.pin_config else None)
                )

    for addr, devs in sorted(i2c_by_addr.items()):
        if len(devs) > 1:
            missing_who = [name for name, ok, _ in devs if not ok]
            if missing_who:
                names = ", ".join(name for name, _, _ in devs)
                first_span = next((sp for _, _, sp in devs if sp is not None), None)
                issues.append(
                    HardwareIssue(
                        rule="4c",
                        message=(
                            f"I2C address 0x{addr:02x} shared by [{names}] without WHO_AM_I check on: "
                            f"{', '.join(missing_who)}"
                        ),
                        span=first_span,
                        suggestion="Add 'who_am_i <reg> expect [<id>, ...]' to every device sharing this I2C address",
                    )
                )

    # Rule 4(d) & 4(e): LoRa payload <= 255 bytes and Time-on-Air <= budget
    airtime_ms: Optional[float] = None
    if program.lora_config is not None:
        lc = program.lora_config
        if lc.max_payload > 255:
            issues.append(
                HardwareIssue(
                    rule="4d",
                    message=f"LoRa max_payload={lc.max_payload} exceeds SX1262 hardware limit of 255 bytes",
                    span=lc.span,
                    suggestion="Reduce max_payload to <= 255 bytes",
                )
            )
        calc_payload = min(lc.max_payload, 255)
        try:
            airtime_ms = calculate_lora_airtime_ms(payload_bytes=calc_payload, sf=lc.sf, bw_khz=lc.bw_khz, cr=lc.cr)
        except ValueError as exc:
            issues.append(HardwareIssue(rule="4e", message=str(exc), span=lc.span))
        if airtime_ms is not None and airtime_ms > lc.airtime_budget_ms:
            issues.append(
                HardwareIssue(
                    rule="4e",
                    message=(
                        f"LoRa Time-on-Air {airtime_ms:.2f} ms (payload={calc_payload}B, "
                        f"SF{lc.sf}, BW{lc.bw_khz:g}, CR4/{lc.cr if lc.cr > 4 else lc.cr + 4}) "
                        f"exceeds budget {lc.airtime_budget_ms:.2f} ms"
                    ),
                    span=lc.span,
                    suggestion="Reduce max_payload, lower SF, widen BW, or raise airtime_budget_ms",
                )
            )

    # Rule 4(f): SD SPI bus vs SX1262 radio SPI bus
    # Per heltec_unofficial.h:
    #   - With heltec_wifi_lora_32_V3 (ARDUINO_heltec_wifi_32_lora_V3 defined), radio uses FSPI (default SPI)
    #   - With generic esp32s3 (ARDUINO_heltec_wifi_32_lora_V3 NOT defined), radio creates SPIClass(HSPI)
    radio_bus = "HSPI" if board in ("esp32s3", "esp32s3_generic") else "FSPI"
    for spi in program.spi_devices:
        bus_upper = spi.bus.upper()
        if bus_upper == radio_bus:
            alt_bus = "FSPI" if radio_bus == "HSPI" else "HSPI"
            issues.append(
                HardwareIssue(
                    rule="4f",
                    message=(
                        f"SPI device '{spi.name}' uses bus {bus_upper}, which collides with the SX1262 radio "
                        f"SPI bus ({radio_bus}) on board '{board}'"
                    ),
                    span=spi.span,
                    suggestion=f"Use bus {alt_bus} for '{spi.name}' (SPIClass(..., {alt_bus}))",
                )
            )

    return HardwareReport(
        passed=(len(issues) == 0),
        issues=issues,
        airtime_ms=airtime_ms,
        free_pins=free_pins,
    )
