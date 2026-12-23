"""Command line of Cascabel: check, header, build and flash."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Optional

from .ast_nodes import CascabelError
from .codegen import generate_cbmc_c, generate_cpp, generate_header
from .hardware import HardwareReport, check_hardware
from .parser import parse_source
from .typechecker import CheckedProgram, TypeChecker
from .verifier import VerificationReport, verify_program

DEFAULT_FQBN = "esp32:esp32:heltec_wifi_lora_32_V3:UploadSpeed=115200"


def _arduino_cli() -> str:
    found = shutil.which("arduino-cli")
    if not found:
        raise CascabelError("arduino-cli is not installed or is not in PATH", phase="cli")
    return found


def run_check(
    source_path: Path,
    pin_config_override: Optional[Path] = None,
    timeout_ms: int = 15000,
) -> tuple[CheckedProgram, VerificationReport, HardwareReport]:
    """Parse, typecheck, verify with Z3, and check hardware contracts."""
    source = source_path.read_text(encoding="utf-8")
    program = parse_source(source, filename=str(source_path))
    checked = TypeChecker(
        program,
        source_dir=source_path.parent,
        pin_config_override=pin_config_override,
    ).check()
    hw_report = check_hardware(
        program,
        source_dir=source_path.parent,
        override_pin_config=pin_config_override,
    )
    ver_report = verify_program(checked, timeout_ms=timeout_ms)
    return checked, ver_report, hw_report


def _print_reports(ver: VerificationReport, hw: HardwareReport) -> bool:
    for fn in ver.functions:
        status = "VERIFIED" if fn.verified else "FAILED"
        ops = f", fixed_ops={fn.fixed_ops}" if fn.fixed_ops is not None else ""
        print(f"  [z3] {fn.name}: {status} ({fn.vcs_checked} VCs, {fn.elapsed_ms:.1f} ms{ops})")
        for fail in fn.failures:
            print(f"       {fail.format()}")
        for warn in getattr(fn, "warnings", []):
            print(f"       {warn.format()}")

    if hw.airtime_ms is not None:
        print(f"  [hw] LoRa Time-on-Air: {hw.airtime_ms:.2f} ms")
    if hw.passed:
        print("  [hw] Hardware contracts: OK")
    else:
        for issue in hw.issues:
            print(f"  [hw] FAIL {issue.format()}")

    return ver.passed and hw.passed


def _prepare_sketch_dir(
    source_path: Path,
    checked: CheckedProgram,
    out_dir: Path,
    runtime_checks: bool,
    pin_config_override: Optional[Path] = None,
) -> Path:
    sketch_name = source_path.stem
    sketch_dir = out_dir / sketch_name
    sketch_dir.mkdir(parents=True, exist_ok=True)
    ino_path = sketch_dir / f"{sketch_name}.ino"
    ino_path.write_text(generate_cpp(checked, runtime_checks=runtime_checks), encoding="utf-8")

    # Arduino only sees the files inside the folder of the sketch
    if checked.program.pin_config is not None:
        source = pin_config_override or source_path.parent / checked.program.pin_config.path
        shutil.copyfile(source, sketch_dir / "pin_config.h")

    return sketch_dir


def main(argv: Optional[list[str]] = None) -> int:
    try:
        return _main(argv)
    except (CascabelError, OSError, UnicodeDecodeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cascabel",
        description="A small language for the Heltec WiFi LoRa 32 V3 that proves the program before it is loaded",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd, text in (
        ("check", "verify a program"),
        ("header", "verify a program and write a C++ header that does not need Arduino"),
        ("build", "verify a program and compile it for the board"),
        ("flash", "verify, compile and load a program"),
    ):
        p = sub.add_parser(cmd, help=text)
        p.add_argument("file", type=Path, help="program (.cas)")
        p.add_argument("--pin-config", type=Path, help="another pin_config.h")
        p.add_argument("--timeout-ms", type=int, default=15000, help="limit of time for each function")
        if cmd == "header":
            p.add_argument("-o", "--output", type=Path, help="header to write (default: next to the program)")
        if cmd in ("build", "flash"):
            p.add_argument("--runtime-checks", action="store_true", help="also check the contracts on the board")
            p.add_argument("--out-dir", type=Path, help="folder for the sketch (default: build/)")
            p.add_argument("--fqbn", default=DEFAULT_FQBN, help="name of the board for arduino-cli")
            p.add_argument("--emit-cbmc", action="store_true", help="also write a C program for CBMC")
            p.add_argument("--no-compile", action="store_true", help="only write the sketch")
        if cmd == "flash":
            p.add_argument("--port", required=True, help="serial port, for example COM3 or /dev/ttyUSB0")

    args = parser.parse_args(argv)
    source_path: Path = args.file.resolve()
    if not source_path.is_file():
        print(f"Error: file not found: {source_path}", file=sys.stderr)
        return 1

    try:
        checked, ver_report, hw_report = run_check(
            source_path,
            pin_config_override=args.pin_config,
            timeout_ms=args.timeout_ms,
        )
    except CascabelError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"Cascabel check: {source_path.name}")
    ok = _print_reports(ver_report, hw_report)
    if not ok:
        return 1

    if args.command == "check":
        return 0
    if args.command == "header":
        output = args.output or source_path.with_suffix(".h")
        output.write_text(generate_header(checked), encoding="utf-8", newline="\n")
        print(f"  [cpp] {output}")
        return 0

    out_dir = args.out_dir or (source_path.parent / "build")
    sketch_dir = _prepare_sketch_dir(
        source_path,
        checked,
        out_dir,
        runtime_checks=args.runtime_checks,
        pin_config_override=args.pin_config,
    )
    print(f"  [cpp] {sketch_dir / (source_path.stem + '.ino')}")

    if args.emit_cbmc:
        cbmc_path = sketch_dir / f"{source_path.stem}_cbmc.c"
        cbmc_path.write_text(generate_cbmc_c(checked), encoding="utf-8")
        print(f"  [cbmc] {cbmc_path}")

    if args.no_compile:
        return 0

    cli = _arduino_cli()
    compile_cmd = [cli, "compile", "--fqbn", args.fqbn, "--warnings", "default", str(sketch_dir)]
    res = subprocess.run(compile_cmd, text=True)
    if res.returncode != 0:
        return res.returncode

    if args.command == "flash":
        upload_cmd = [cli, "upload", "-p", args.port, "--fqbn", args.fqbn, str(sketch_dir)]
        res = subprocess.run(upload_cmd, text=True)
        return res.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
