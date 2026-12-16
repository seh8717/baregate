"""Command-line interface for baregate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import NoReturn, Sequence

from baregate import __version__
from baregate.checks import (
    ALL_CHECKS,
    CheckConfig,
    load_check_config,
    run_checks,
    validate_check_names,
)
from baregate.errors import BaregateError, ConfigError
from baregate.parity import run_parity


class _BaregateArgumentParser(argparse.ArgumentParser):
    """ArgumentParser that formats errors cleanly as 'ERROR: ...' with exit code 2."""

    def error(self, message: str) -> NoReturn:
        sys.stderr.write(f"ERROR: {message}\n")
        raise SystemExit(2)


def _build_parser() -> argparse.ArgumentParser:
    parser = _BaregateArgumentParser(
        prog="baregate",
        description=(
            "Zero-dependency firmware binary equivalence gate "
            "and deterministic bare-metal C safety checks."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"baregate {__version__}",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # baregate parity
    p_parity = sub.add_parser(
        "parity",
        allow_abbrev=False,
        description="Compare ELF, Intel HEX and linker map pairs. GNU build-id masking is on by default.",
        help="Verify build-id-masked binary equivalence across ELF, Intel HEX, and linker .map",
    )
    p_parity.add_argument("--ref-elf", required=True, help="Baseline reference ELF file")
    p_parity.add_argument("--cand-elf", required=True, help="Candidate ELF file")
    p_parity.add_argument("--ref-hex", help="Baseline Intel HEX file")
    p_parity.add_argument("--cand-hex", help="Candidate Intel HEX file")
    p_parity.add_argument("--ref-map", help="Baseline GNU ld/LLD .map file")
    p_parity.add_argument("--cand-map", help="Candidate GNU ld/LLD .map file")
    p_parity.add_argument(
        "--allow-partial",
        action="store_true",
        help="Permit omitted HEX or map pairs and report skipped artifacts",
    )
    p_parity.add_argument(
        "--build-id-section",
        help="Section name containing GNU build-id note (when merged by linker script)",
    )
    p_parity.add_argument(
        "--build-id-symbol",
        help="Defined .symtab symbol pointing to a GNU build-id note header or its verified digest",
    )
    p_parity.add_argument(
        "--no-build-id",
        action="store_true",
        help="Disable build-id lookup and masking while retaining all PT_LOAD checks",
    )
    p_parity.add_argument(
        "--strict-renames",
        action="store_true",
        help="Treat local/static symbol renames at identical address/size as failures",
    )
    p_parity.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text)",
    )

    # baregate check
    p_check = sub.add_parser(
        "check",
        help="Run deterministic bare-metal C safety checks",
    )
    p_check.add_argument(
        "paths",
        nargs="*",
        help="C source/header files or directories to scan",
    )
    p_check.add_argument(
        "--config",
        help="Path to baregate.json configuration file",
    )
    p_check.add_argument(
        "--only",
        help=f"Comma-separated subset of checks ({','.join(ALL_CHECKS)})",
    )
    p_check.add_argument(
        "--extensions",
        help="Comma-separated file extensions to scan (default: .c,.h)",
    )
    p_check.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="Exclusion glob (repeatable). Supplied values replace the configured exclude list.",
    )
    p_check.add_argument(
        "--fpu-allow",
        action="append",
        default=[],
        help=(
            "FPU file, glob, func or file:func (repeatable). "
            "Supplied values replace the configured fpu_double.allowlist list."
        ),
    )
    p_check.add_argument(
        "--fail-on-literals",
        action=argparse.BooleanOptionalAction,
        help="Fail on unsuffixed floating-point literals in fpu-double",
    )
    p_check.add_argument(
        "--allowed-headers",
        action="append",
        default=[],
        help=(
            "Header path/glob relative to the config directory or working directory (repeatable). "
            "Supplied values replace the configured section_guard.allowed_headers list."
        ),
    )
    p_check.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="Output format (default: text)",
    )

    return parser


def _split_csv_list(raw: str) -> list[str]:
    return [part.strip() for part in raw.split(",") if part.strip()]


def _run_parity_cli(args: argparse.Namespace) -> int:
    report = run_parity(
        ref_elf_path=args.ref_elf,
        cand_elf_path=args.cand_elf,
        ref_hex_path=args.ref_hex,
        cand_hex_path=args.cand_hex,
        ref_map_path=args.ref_map,
        cand_map_path=args.cand_map,
        build_id_section=args.build_id_section,
        build_id_symbol=args.build_id_symbol,
        no_build_id=args.no_build_id,
        strict_renames=args.strict_renames,
        allow_partial=args.allow_partial,
    )
    if args.format == "json":
        sys.stdout.write(json.dumps(report.to_dict(), indent=2, sort_keys=False) + "\n")
    else:
        sys.stdout.write(report.format_text() + "\n")
    return report.exit_code


def _run_check_cli(args: argparse.Namespace) -> int:
    base_dir = Path.cwd()
    if args.config is not None:
        cfg_path = Path(args.config)
        cfg = load_check_config(cfg_path)
        base_dir = cfg_path.resolve().parent
        # Resolve config-relative paths when positional paths are omitted.
        if cfg.paths and not args.paths:
            cfg.paths = [
                str(Path(p) if Path(p).is_absolute() else (base_dir / p))
                for p in cfg.paths
            ]
    else:
        cfg = CheckConfig()

    if args.paths:
        # Positional inputs are read from the working directory. Keep configured
        # policy paths anchored at the config file even when inputs are overridden.
        cfg.paths = list(args.paths)

    if args.only is not None:
        only = _split_csv_list(args.only)
        validate_check_names(only)
        cfg.only = only

    if args.extensions is not None:
        exts = _split_csv_list(args.extensions)
        if not exts:
            raise ConfigError("--extensions must specify at least one extension")
        cfg.extensions = [e if e.startswith(".") else f".{e}" for e in exts]

    if args.exclude:
        cfg.exclude = args.exclude

    if args.fpu_allow:
        cfg.fpu_allowlist = [p for item in args.fpu_allow for p in _split_csv_list(item)]

    if args.fail_on_literals is not None:
        cfg.fail_on_literals = args.fail_on_literals

    if args.allowed_headers:
        cfg.allowed_headers = [p for item in args.allowed_headers for p in _split_csv_list(item)]

    report = run_checks(cfg, base_dir=base_dir)
    if args.format == "json":
        sys.stdout.write(json.dumps(report.to_dict(), indent=2, sort_keys=False) + "\n")
    else:
        sys.stdout.write(report.format_text() + "\n")
    return report.exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning exit code 0 (pass), 1 (diff/violation), or 2 (error)."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
        if args.command == "parity":
            return _run_parity_cli(args)
        if args.command == "check":
            return _run_check_cli(args)
        raise ConfigError(f"Unsupported command: {args.command}")
    except BaregateError as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 2
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2
