"""Deterministic bare-metal C safety guards: fpu-double, section-guard, control-flow."""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
import json
from pathlib import Path, PurePosixPath
import re
from typing import Any

from baregate import __version__
from baregate.c_scan import (
    DirectiveLine,
    FunctionSpan,
    ScanResult,
    Token,
    find_matching_delim,
    is_compound_literal_brace,
    is_unsuffixed_float_literal,
    scan_c_source,
)
from baregate.errors import ConfigError, SourceInputError

ALL_CHECKS = ("fpu-double", "section-guard", "control-flow")
DEFAULT_EXTENSIONS = (".c", ".h")
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_DOUBLE_TYPES = frozenset({"double", "float64", "float64_t"})


@dataclass
class CheckConfig:
    paths: list[str] = field(default_factory=list)
    extensions: list[str] = field(default_factory=lambda: list(DEFAULT_EXTENSIONS))
    exclude: list[str] = field(default_factory=list)
    only: list[str] = field(default_factory=lambda: list(ALL_CHECKS))
    fpu_allowlist: list[str] = field(default_factory=list)
    fail_on_literals: bool = False
    allowed_headers: list[str] = field(default_factory=list)
    check_switch_default: bool = True
    check_else_if_else: bool = True
    check_goto: bool = True


@dataclass(frozen=True)
class CheckFinding:
    file: str
    line: int
    col: int
    check: str
    severity: str  # "FAIL" or "INFO"
    code: str
    message: str
    function: str | None = None


@dataclass(frozen=True)
class CheckReport:
    passed: bool
    exit_code: int
    checks_run: tuple[str, ...]
    files_scanned: int
    fail_count: int
    info_count: int
    unsuffixed_literal_count: int
    counts_by_check: dict[str, int]
    findings: tuple[CheckFinding, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": "check",
            "version": __version__,
            "status": "pass" if self.passed else "fail",
            "exit_code": self.exit_code,
            "checks_run": list(self.checks_run),
            "files_scanned": self.files_scanned,
            "summary": {
                "fail_count": self.fail_count,
                "info_count": self.info_count,
                "unsuffixed_literal_count": self.unsuffixed_literal_count,
                "counts_by_check": dict(self.counts_by_check),
            },
            "findings": [
                {
                    "file": f.file,
                    "line": f.line,
                    "col": f.col,
                    "check": f.check,
                    "severity": f.severity,
                    "code": f.code,
                    "function": f.function,
                    "message": f.message,
                }
                for f in self.findings
            ],
        }

    def format_text(self) -> str:
        lines: list[str] = []
        status = "PASS" if self.passed else "FAIL"
        lines.append(f"baregate check: {status}")
        lines.append(
            f"  checks={','.join(self.checks_run)} files={self.files_scanned} "
            f"fails={self.fail_count} info={self.info_count} "
            f"unsuffixed_literals={self.unsuffixed_literal_count}"
        )
        for f in self.findings:
            fn_part = f" ({f.function})" if f.function else ""
            lines.append(
                f"  {f.file}:{f.line}:{f.col}: [{f.severity}] "
                f"({f.check}/{f.code}){fn_part} {f.message}"
            )
        return "\n".join(lines)


def _expect_str_list(obj: Any, field_name: str) -> list[str]:
    if not isinstance(obj, list) or not all(isinstance(x, str) for x in obj):
        raise ConfigError(f"Config field '{field_name}' must be a list of strings")
    return list(obj)


def _expect_bool(obj: Any, field_name: str) -> bool:
    if not isinstance(obj, bool):
        raise ConfigError(f"Config field '{field_name}' must be a boolean")
    return obj


def load_check_config(path: str | Path) -> CheckConfig:
    """Load and strictly validate a baregate.json configuration file."""
    p = Path(path)
    try:
        raw_text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ConfigError(f"Invalid UTF-8 in config file '{p}': {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"Cannot read config file '{p}': {exc}") from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"Invalid JSON in config file '{p}': {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"Config file '{p}' must contain a JSON object at top level")

    allowed_top = {
        "paths",
        "extensions",
        "exclude",
        "only",
        "fpu_double",
        "section_guard",
        "control_flow",
    }
    unknown = sorted(set(data) - allowed_top)
    if unknown:
        raise ConfigError(
            f"Unknown config key(s) in '{p}': {', '.join(unknown)}"
        )

    cfg = CheckConfig()
    if "paths" in data:
        cfg.paths = _expect_str_list(data["paths"], "paths")
    if "extensions" in data:
        exts = _expect_str_list(data["extensions"], "extensions")
        cfg.extensions = [e if e.startswith(".") else f".{e}" for e in exts]
    if "exclude" in data:
        cfg.exclude = _expect_str_list(data["exclude"], "exclude")
    if "only" in data:
        only = _expect_str_list(data["only"], "only")
        validate_check_names(only)
        cfg.only = only

    if "fpu_double" in data:
        sec = data["fpu_double"]
        if not isinstance(sec, dict):
            raise ConfigError("Config section 'fpu_double' must be a JSON object")
        bad = sorted(set(sec) - {"allowlist", "fail_on_literals"})
        if bad:
            raise ConfigError(f"Unknown key(s) in 'fpu_double': {', '.join(bad)}")
        if "allowlist" in sec:
            cfg.fpu_allowlist = _expect_str_list(sec["allowlist"], "fpu_double.allowlist")
        if "fail_on_literals" in sec:
            cfg.fail_on_literals = _expect_bool(
                sec["fail_on_literals"], "fpu_double.fail_on_literals"
            )

    if "section_guard" in data:
        sec = data["section_guard"]
        if not isinstance(sec, dict):
            raise ConfigError("Config section 'section_guard' must be a JSON object")
        bad = sorted(set(sec) - {"allowed_headers"})
        if bad:
            raise ConfigError(f"Unknown key(s) in 'section_guard': {', '.join(bad)}")
        if "allowed_headers" in sec:
            cfg.allowed_headers = _expect_str_list(
                sec["allowed_headers"], "section_guard.allowed_headers"
            )

    if "control_flow" in data:
        sec = data["control_flow"]
        if not isinstance(sec, dict):
            raise ConfigError("Config section 'control_flow' must be a JSON object")
        bad = sorted(
            set(sec) - {"check_switch_default", "check_else_if_else", "check_goto"}
        )
        if bad:
            raise ConfigError(f"Unknown key(s) in 'control_flow': {', '.join(bad)}")
        if "check_switch_default" in sec:
            cfg.check_switch_default = _expect_bool(
                sec["check_switch_default"], "control_flow.check_switch_default"
            )
        if "check_else_if_else" in sec:
            cfg.check_else_if_else = _expect_bool(
                sec["check_else_if_else"], "control_flow.check_else_if_else"
            )
        if "check_goto" in sec:
            cfg.check_goto = _expect_bool(sec["check_goto"], "control_flow.check_goto")

    return cfg


def validate_check_names(names: list[str]) -> None:
    if not names:
        raise ConfigError("At least one check must be enabled")
    invalid = [name for name in names if name not in ALL_CHECKS]
    if invalid:
        raise ConfigError(
            f"Unknown check name(s): {', '.join(invalid)} "
            f"(valid: {', '.join(ALL_CHECKS)})"
        )


def _norm_path(path: Path, base: Path | None = None) -> str:
    if base is not None:
        try:
            return path.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            # An out-of-root symlink must not inherit the spelling of an approved path.
            return path.resolve().as_posix()
    return path.as_posix()


def _matches_path_pattern(rel_posix: str, pattern: str) -> bool:
    pat = pattern.replace("\\", "/").removeprefix("./")
    rel = rel_posix.replace("\\", "/").removeprefix("./")
    basename = rel.rsplit("/", 1)[-1]
    if "/" not in pat:
        if fnmatchcase(basename, pat):
            return True
    if rel.endswith("/" + pat) or fnmatchcase(rel, pat):
        return True
    return False


def _split_allow_entry(entry: str) -> tuple[str | None, str | None]:
    """Split allowlist entry into (file_pattern, func_name)."""
    if ":" in entry:
        left, right = entry.rsplit(":", 1)
        # Distinguish 'path/to/file.c:func' from Windows drive path 'C:/...'.
        if _IDENT_RE.match(right) and not (len(left) == 1 and left.isalpha()):
            return (left, right)
    return (entry, None)


def _is_fpu_allowed(
    rel_posix: str, func_name: str | None, allowlist: list[str]
) -> bool:
    for entry in allowlist:
        file_pat, func_pat = _split_allow_entry(entry)
        if func_pat is not None:
            if (
                func_name is not None
                and func_name == func_pat
                and file_pat is not None
                and _matches_path_pattern(rel_posix, file_pat)
            ):
                return True
        else:
            assert file_pat is not None
            if _matches_path_pattern(rel_posix, file_pat):
                return True
            if (
                func_name is not None
                and "/" not in file_pat
                and "." not in file_pat
                and func_name == file_pat
            ):
                return True
    return False


def _collect_source_files(
    paths: list[str], extensions: list[str], exclude: list[str], base_dir: Path
) -> list[tuple[Path, str]]:
    if not paths:
        raise ConfigError(
            "No input paths provided; pass file/directory paths or set 'paths' in baregate.json"
        )
    ext_set = {e.lower() for e in extensions}
    seen: set[Path] = set()
    collected: list[tuple[Path, str]] = []

    for raw in paths:
        p = Path(raw)
        if not p.exists():
            raise SourceInputError(f"Input path does not exist: '{raw}'")
        if p.is_file():
            if p.suffix.lower() not in ext_set:
                raise SourceInputError(f"Unsupported source file extension: '{raw}'")
            resolved = p.resolve()
            rel = _norm_path(p, base_dir)
            if resolved not in seen and not any(
                _matches_path_pattern(rel, pat) for pat in exclude
            ):
                seen.add(resolved)
                collected.append((p, rel))
        elif p.is_dir():
            for item in sorted(p.rglob("*")):
                if not item.is_file():
                    continue
                if item.suffix.lower() not in ext_set:
                    continue
                resolved = item.resolve()
                rel = _norm_path(item, base_dir)
                if resolved in seen:
                    continue
                if any(_matches_path_pattern(rel, pat) for pat in exclude):
                    continue
                seen.add(resolved)
                collected.append((item, rel))
        else:
            raise SourceInputError(f"Unsupported input path type: '{raw}'")

    if not collected:
        raise SourceInputError("No source files matched the input paths, extensions and exclusions")
    collected.sort(key=lambda pair: pair[1])
    return collected


def _enclosing_function(
    tok_idx: int, functions: tuple[FunctionSpan, ...]
) -> str | None:
    for fn in functions:
        if fn.header_start_idx <= tok_idx <= fn.body_close_idx:
            return fn.name
    return None


def _check_fpu_double(
    rel_posix: str,
    scan: ScanResult,
    cfg: CheckConfig,
    findings: list[CheckFinding],
) -> int:
    """Run fpu-double guard on tokens and #define bodies; return unsuffixed literal count."""
    unsuffixed_count = 0
    tokens = scan.tokens
    n = len(tokens)
    i = 0

    while i < n:
        tok = tokens[i]
        fn_name = _enclosing_function(i, scan.functions)
        allowed = _is_fpu_allowed(rel_posix, fn_name, cfg.fpu_allowlist)

        if tok.kind == "IDENT":
            if (
                tok.text == "long"
                and i + 1 < n
                and tokens[i + 1].kind == "IDENT"
                and tokens[i + 1].text == "double"
            ):
                if not allowed:
                    findings.append(
                        CheckFinding(
                            file=rel_posix,
                            line=tok.line,
                            col=tok.col,
                            check="fpu-double",
                            severity="FAIL",
                            code="FPU_DOUBLE_TYPE",
                            function=fn_name,
                            message=(
                                "Forbidden 'long double' type outside fpu-double allowlist; "
                                "use single-precision 'float' for deterministic hardware FPU execution"
                            ),
                        )
                    )
                i += 2
                continue
            if tok.text in _DOUBLE_TYPES:
                if not allowed:
                    findings.append(
                        CheckFinding(
                            file=rel_posix,
                            line=tok.line,
                            col=tok.col,
                            check="fpu-double",
                            severity="FAIL",
                            code="FPU_DOUBLE_TYPE",
                            function=fn_name,
                            message=(
                                f"Forbidden '{tok.text}' type outside fpu-double allowlist; "
                                "use single-precision 'float' for deterministic hardware FPU execution"
                            ),
                        )
                    )
                i += 1
                continue

        if tok.kind == "NUMBER" and is_unsuffixed_float_literal(tok.text):
            if not allowed:
                unsuffixed_count += 1
                sev = "FAIL" if cfg.fail_on_literals else "INFO"
                findings.append(
                    CheckFinding(
                        file=rel_posix,
                        line=tok.line,
                        col=tok.col,
                        check="fpu-double",
                        severity=sev,
                        code="FPU_UNSUFFIXED_LITERAL",
                        function=fn_name,
                        message=(
                            f"Unsuffixed floating-point literal '{tok.text}' has double type in C; "
                            "append 'f' for single-precision float"
                        ),
                    )
                )
        i += 1

    # Also check #define macro bodies (file-level allowlist applies).
    file_allowed = _is_fpu_allowed(rel_posix, None, cfg.fpu_allowlist)
    if not file_allowed:
        for d in scan.directives:
            if d.name != "define":
                continue
            body_tokens = _define_body_tokens(d)
            unsuffixed_count += _scan_fpu_token_slice(
                rel_posix, body_tokens, cfg, findings
            )

    return unsuffixed_count


def _define_body_tokens(d: DirectiveLine) -> tuple[Token, ...]:
    """Return replacement-list tokens of a #define directive (skipping macro name & params)."""
    toks = d.tokens
    if not toks:
        return ()
    idx = 1
    # Function-like macro parameter list must immediately follow the name (no space),
    # approximated safely by checking '(' right after macro name on same column adjacency.
    if (
        idx < len(toks)
        and toks[idx].kind == "PUNCT"
        and toks[idx].text == "("
        and toks[idx].line == toks[0].line
        and toks[idx].col == toks[0].col + len(toks[0].text)
    ):
        close = find_matching_delim(toks, idx)
        if close is not None:
            idx = close + 1
    return toks[idx:]


def _scan_fpu_token_slice(
    rel_posix: str,
    toks: tuple[Token, ...],
    cfg: CheckConfig,
    findings: list[CheckFinding],
) -> int:
    unsuffixed = 0
    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok.kind == "IDENT":
            if (
                tok.text == "long"
                and i + 1 < n
                and toks[i + 1].kind == "IDENT"
                and toks[i + 1].text == "double"
            ):
                findings.append(
                    CheckFinding(
                        file=rel_posix,
                        line=tok.line,
                        col=tok.col,
                        check="fpu-double",
                        severity="FAIL",
                        code="FPU_DOUBLE_TYPE",
                        message="Forbidden 'long double' type in #define macro outside fpu-double allowlist",
                    )
                )
                i += 2
                continue
            if tok.text in _DOUBLE_TYPES:
                findings.append(
                    CheckFinding(
                        file=rel_posix,
                        line=tok.line,
                        col=tok.col,
                        check="fpu-double",
                        severity="FAIL",
                        code="FPU_DOUBLE_TYPE",
                        message=f"Forbidden '{tok.text}' type in #define macro outside fpu-double allowlist",
                    )
                )
                i += 1
                continue
        elif tok.kind == "NUMBER" and is_unsuffixed_float_literal(tok.text):
            unsuffixed += 1
            sev = "FAIL" if cfg.fail_on_literals else "INFO"
            findings.append(
                CheckFinding(
                    file=rel_posix,
                    line=tok.line,
                    col=tok.col,
                    check="fpu-double",
                    severity=sev,
                    code="FPU_UNSUFFIXED_LITERAL",
                    message=(
                        f"Unsuffixed floating-point literal '{tok.text}' in #define macro has double type in C; "
                        "append 'f' for single-precision float"
                    ),
                )
            )
        i += 1
    return unsuffixed


def _scan_section_tokens(
    rel_posix: str,
    toks: tuple[Token, ...],
    findings: list[CheckFinding],
    functions: tuple[FunctionSpan, ...] = (),
) -> None:
    i = 0
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok.kind == "IDENT" and tok.text == "__section__":
            if i + 1 < n and toks[i + 1].kind == "PUNCT" and toks[i + 1].text == "(":
                fn_name = _enclosing_function(i, functions) if functions else None
                findings.append(
                    CheckFinding(
                        file=rel_posix,
                        line=tok.line,
                        col=tok.col,
                        check="section-guard",
                        severity="FAIL",
                        code="SECTION_ATTRIBUTE",
                        function=fn_name,
                        message=(
                            "Linker section directive '__section__(...)' is forbidden "
                            "outside configured allowed_headers"
                        ),
                    )
                )
                close = find_matching_delim(toks, i + 1)
                i = close + 1 if close is not None else i + 1
                continue

        if tok.kind == "IDENT" and tok.text == "__attribute__":
            if i + 1 < n and toks[i + 1].kind == "PUNCT" and toks[i + 1].text == "(":
                close = find_matching_delim(toks, i + 1)
                if close is not None:
                    has_sec = False
                    for k in range(i + 2, close):
                        if (
                            toks[k].kind == "IDENT"
                            and toks[k].text in ("section", "__section__")
                            and k + 1 < close
                            and toks[k + 1].kind == "PUNCT"
                            and toks[k + 1].text == "("
                        ):
                            has_sec = True
                            break
                    if has_sec:
                        fn_name = _enclosing_function(i, functions) if functions else None
                        findings.append(
                            CheckFinding(
                                file=rel_posix,
                                line=tok.line,
                                col=tok.col,
                                check="section-guard",
                                severity="FAIL",
                                code="SECTION_ATTRIBUTE",
                                function=fn_name,
                                message=(
                                    "Linker section attribute '__attribute__((...section(...)))' "
                                    "is forbidden outside configured allowed_headers"
                                ),
                            )
                        )
                    i = close + 1
                    continue
        i += 1


def _matches_allowed_header(rel_posix: str, pattern: str) -> bool:
    """Match from the scan root, without an implicit basename or suffix wildcard."""
    if Path(rel_posix).is_absolute() or Path(pattern).is_absolute():
        return False
    parts = PurePosixPath(rel_posix).parts
    glob_parts = PurePosixPath(pattern.replace("\\", "/")).parts
    return len(parts) == len(glob_parts) and all(
        fnmatchcase(part, glob) for part, glob in zip(parts, glob_parts)
    )


def _check_section_guard(
    rel_posix: str,
    scan: ScanResult,
    cfg: CheckConfig,
    findings: list[CheckFinding],
) -> None:
    if any(_matches_allowed_header(rel_posix, pat) for pat in cfg.allowed_headers):
        return

    for d in scan.directives:
        if d.name == "pragma" and d.tokens and d.tokens[0].kind == "IDENT":
            if d.tokens[0].text == "section":
                findings.append(
                    CheckFinding(
                        file=rel_posix,
                        line=d.line,
                        col=d.col,
                        check="section-guard",
                        severity="FAIL",
                        code="SECTION_PRAGMA",
                        message=(
                            "Linker section directive '#pragma section' is forbidden "
                            "outside configured allowed_headers"
                        ),
                    )
                )
        elif d.name == "define":
            _scan_section_tokens(rel_posix, _define_body_tokens(d), findings)

    _scan_section_tokens(rel_posix, scan.tokens, findings, functions=scan.functions)


@dataclass
class _SwitchFrame:
    line: int
    col: int
    has_default: bool = False


@dataclass(frozen=True)
class _LabelDef:
    name: str
    tok_idx: int
    line: int
    col: int
    scope_path: tuple[int, ...]


@dataclass(frozen=True)
class _GotoUse:
    target: str
    tok_idx: int
    line: int
    col: int
    scope_path: tuple[int, ...]


class _ControlFlowAnalyzer:
    """Recursive-descent statement analyzer for a single C function body."""

    def __init__(
        self,
        rel_posix: str,
        fn: FunctionSpan,
        tokens: tuple[Token, ...],
        cfg: CheckConfig,
        findings: list[CheckFinding],
    ) -> None:
        self.rel_posix = rel_posix
        self.fn = fn
        self.tokens = tokens
        self.cfg = cfg
        self.findings = findings
        self.pos = fn.body_open_idx
        self.end = fn.body_close_idx + 1
        self._next_scope_id = 0
        self._scope_stack: list[int] = []
        self._switch_stack: list[_SwitchFrame] = []
        self._labels: dict[str, _LabelDef] = {}
        self._gotos: list[_GotoUse] = []

    def run(self) -> None:
        self._parse_block()
        if self.cfg.check_goto:
            self._validate_gotos()

    def _emit(self, tok: Token, code: str, message: str) -> None:
        self.findings.append(
            CheckFinding(
                file=self.rel_posix,
                line=tok.line,
                col=tok.col,
                check="control-flow",
                severity="FAIL",
                code=code,
                function=self.fn.name,
                message=message,
            )
        )

    def _push_scope(self) -> None:
        sid = self._next_scope_id
        self._next_scope_id += 1
        self._scope_stack.append(sid)

    def _pop_scope(self) -> None:
        self._scope_stack.pop()

    def _peek(self, offset: int = 0) -> Token | None:
        idx = self.pos + offset
        if idx < self.end:
            return self.tokens[idx]
        return None

    def _skip_balanced_parens(self) -> None:
        tok = self._peek()
        if tok is not None and tok.kind == "PUNCT" and tok.text == "(":
            close = find_matching_delim(self.tokens, self.pos)
            if close is not None and close < self.end:
                self.pos = close + 1
                return
            self.pos += 1

    def _parse_block(self) -> None:
        tok = self._peek()
        if tok is None or tok.kind != "PUNCT" or tok.text != "{":
            return
        self.pos += 1
        self._push_scope()
        while self.pos < self.end:
            cur = self.tokens[self.pos]
            if cur.kind == "PUNCT" and cur.text == "}":
                self.pos += 1
                break
            self._parse_stmt()
        self._pop_scope()

    def _parse_substmt(self) -> None:
        """Parse a control-structure body, giving unbraced bodies their own scope."""
        tok = self._peek()
        if tok is None:
            return
        if tok.kind == "PUNCT" and tok.text == "{":
            self._parse_block()
            return
        self._push_scope()
        self._parse_stmt()
        self._pop_scope()

    def _parse_stmt(self) -> None:
        # Consume zero or more leading labels / case / default prefixes.
        while self.pos < self.end:
            tok = self.tokens[self.pos]
            if tok.kind == "PUNCT" and tok.text == "}":
                return
            if tok.kind == "IDENT" and tok.text == "case":
                self.pos += 1
                self._skip_case_expr_to_colon()
                continue
            if (
                tok.kind == "IDENT"
                and tok.text == "default"
                and self._peek(1) is not None
                and self._peek(1).kind == "PUNCT"  # type: ignore[union-attr]
                and self._peek(1).text == ":"  # type: ignore[union-attr]
            ):
                if self._switch_stack:
                    self._switch_stack[-1].has_default = True
                self.pos += 2
                continue
            if (
                tok.kind == "IDENT"
                and self._peek(1) is not None
                and self._peek(1).kind == "PUNCT"  # type: ignore[union-attr]
                and self._peek(1).text == ":"  # type: ignore[union-attr]
            ):
                self._labels[tok.text] = _LabelDef(
                    name=tok.text,
                    tok_idx=self.pos,
                    line=tok.line,
                    col=tok.col,
                    scope_path=tuple(self._scope_stack),
                )
                self.pos += 2
                continue
            break

        tok = self._peek()
        if tok is None or (tok.kind == "PUNCT" and tok.text == "}"):
            return

        if tok.kind == "PUNCT" and tok.text == "{":
            self._parse_block()
            return

        if tok.kind == "PUNCT" and tok.text == ";":
            self.pos += 1
            return

        if tok.kind == "IDENT" and tok.text == "if":
            self._parse_if_chain()
            return

        if tok.kind == "IDENT" and tok.text == "switch":
            self._parse_switch()
            return

        if tok.kind == "IDENT" and tok.text in ("while", "for"):
            self.pos += 1
            self._skip_balanced_parens()
            self._parse_substmt()
            return

        if tok.kind == "IDENT" and tok.text == "do":
            self.pos += 1
            self._parse_substmt()
            nxt = self._peek()
            if nxt is not None and nxt.kind == "IDENT" and nxt.text == "while":
                self.pos += 1
                self._skip_balanced_parens()
            semi = self._peek()
            if semi is not None and semi.kind == "PUNCT" and semi.text == ";":
                self.pos += 1
            return

        if tok.kind == "IDENT" and tok.text == "goto":
            self._parse_goto()
            return

        self._parse_simple_stmt()

    def _skip_case_expr_to_colon(self) -> None:
        pdepth = 0
        ternary = 0
        while self.pos < self.end:
            t = self.tokens[self.pos]
            self.pos += 1
            if t.kind != "PUNCT":
                continue
            if t.text in ("(", "["):
                pdepth += 1
            elif t.text in (")", "]"):
                pdepth = max(0, pdepth - 1)
            elif t.text == "?" and pdepth == 0:
                ternary += 1
            elif t.text == ":" and pdepth == 0:
                if ternary > 0:
                    ternary -= 1
                else:
                    return
            elif t.text == ";" and pdepth == 0:
                return

    def _parse_if_chain(self) -> None:
        if_tok = self.tokens[self.pos]
        self.pos += 1
        self._skip_balanced_parens()
        self._parse_substmt()

        has_else_if = False
        has_final_else = False
        last_else_if_tok = if_tok

        while self.pos < self.end:
            nxt = self._peek()
            if nxt is None or nxt.kind != "IDENT" or nxt.text != "else":
                break
            self.pos += 1
            after_else = self._peek()
            if (
                after_else is not None
                and after_else.kind == "IDENT"
                and after_else.text == "if"
            ):
                has_else_if = True
                last_else_if_tok = after_else
                self.pos += 1
                self._skip_balanced_parens()
                self._parse_substmt()
            else:
                has_final_else = True
                self._parse_substmt()
                break

        if self.cfg.check_else_if_else and has_else_if and not has_final_else:
            self._emit(
                last_else_if_tok,
                "ELSE_IF_NO_FINAL_ELSE",
                (
                    f"'if ... else if' chain starting at line {if_tok.line} "
                    "must end with a terminating 'else' branch"
                ),
            )

    def _parse_switch(self) -> None:
        sw_tok = self.tokens[self.pos]
        self.pos += 1
        self._skip_balanced_parens()
        frame = _SwitchFrame(line=sw_tok.line, col=sw_tok.col)
        self._switch_stack.append(frame)
        self._parse_substmt()
        self._switch_stack.pop()

        if self.cfg.check_switch_default and not frame.has_default:
            self._emit(
                sw_tok,
                "SWITCH_NO_DEFAULT",
                "switch statement is missing a direct 'default:' branch",
            )

    def _parse_goto(self) -> None:
        goto_tok = self.tokens[self.pos]
        goto_idx = self.pos
        self.pos += 1
        nxt = self._peek()
        if nxt is not None and nxt.kind == "PUNCT" and nxt.text == "*":
            if self.cfg.check_goto:
                self._emit(
                    goto_tok,
                    "GOTO_COMPUTED",
                    "Computed 'goto *expr' is forbidden for deterministic control flow",
                )
        elif nxt is not None and nxt.kind == "IDENT":
            self._gotos.append(
                _GotoUse(
                    target=nxt.text,
                    tok_idx=goto_idx,
                    line=goto_tok.line,
                    col=goto_tok.col,
                    scope_path=tuple(self._scope_stack),
                )
            )
            self.pos += 1
        elif self.cfg.check_goto:
            self._emit(
                goto_tok,
                "GOTO_INVALID",
                "Unstructured or malformed 'goto' statement",
            )
        self._parse_simple_stmt()

    def _parse_simple_stmt(self) -> None:
        """Consume a declaration or expression statement up to its terminating ';'."""
        while self.pos < self.end:
            t = self.tokens[self.pos]
            if t.kind == "PUNCT":
                if t.text == ";":
                    self.pos += 1
                    return
                if t.text == "}":
                    return
                if t.text in ("(", "["):
                    close = find_matching_delim(self.tokens, self.pos)
                    self.pos = close + 1 if close is not None and close < self.end else self.pos + 1
                    continue
                if t.text == "{":
                    # Initializer, local struct/enum body, or compound literal (Type){...}.
                    _ = is_compound_literal_brace(self.tokens, self.pos)
                    close = find_matching_delim(self.tokens, self.pos)
                    self.pos = close + 1 if close is not None and close < self.end else self.pos + 1
                    continue
            self.pos += 1

    def _validate_gotos(self) -> None:
        for g in self._gotos:
            lbl = self._labels.get(g.target)
            if lbl is None:
                self._emit(
                    self.tokens[g.tok_idx],
                    "GOTO_UNDEFINED_LABEL",
                    f"'goto {g.target}' targets an undefined label in function '{self.fn.name}'",
                )
                continue
            if lbl.tok_idx <= g.tok_idx:
                self._emit(
                    self.tokens[g.tok_idx],
                    "GOTO_BACKWARD",
                    (
                        f"Backward jump 'goto {g.target}' to line {lbl.line} is forbidden; "
                        "only forward jumps are allowed"
                    ),
                )
                continue
            if not _is_scope_prefix(lbl.scope_path, g.scope_path):
                self._emit(
                    self.tokens[g.tok_idx],
                    "GOTO_NON_ENCLOSING_BLOCK",
                    (
                        f"'goto {g.target}' jumps into an inner or sibling block "
                        f"(label at line {lbl.line}); target label must be in the same "
                        "or an enclosing block"
                    ),
                )


def _is_scope_prefix(target_scope: tuple[int, ...], from_scope: tuple[int, ...]) -> bool:
    if len(target_scope) > len(from_scope):
        return False
    return from_scope[: len(target_scope)] == target_scope


def _check_control_flow(
    rel_posix: str,
    scan: ScanResult,
    cfg: CheckConfig,
    findings: list[CheckFinding],
) -> None:
    for fn in scan.functions:
        analyzer = _ControlFlowAnalyzer(rel_posix, fn, scan.tokens, cfg, findings)
        analyzer.run()


def run_checks(cfg: CheckConfig, *, base_dir: Path | None = None) -> CheckReport:
    """Execute enabled bare-metal C safety checks across configured files."""
    validate_check_names(cfg.only)
    root = base_dir if base_dir is not None else Path.cwd()
    files = _collect_source_files(cfg.paths, cfg.extensions, cfg.exclude, root)

    enabled = set(cfg.only)
    findings: list[CheckFinding] = []
    unsuffixed_total = 0

    for file_path, rel_posix in files:
        try:
            source = file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            raise SourceInputError(f"Invalid UTF-8 in source file '{file_path}': {exc}") from exc
        except OSError as exc:
            raise SourceInputError(f"Cannot read source file '{file_path}': {exc}") from exc

        scan = scan_c_source(source)
        if "fpu-double" in enabled:
            unsuffixed_total += _check_fpu_double(rel_posix, scan, cfg, findings)
        if "section-guard" in enabled:
            _check_section_guard(rel_posix, scan, cfg, findings)
        if "control-flow" in enabled:
            _check_control_flow(rel_posix, scan, cfg, findings)

    findings.sort(key=lambda f: (f.file, f.line, f.col, f.check, f.code))
    fail_count = sum(1 for f in findings if f.severity == "FAIL")
    info_count = sum(1 for f in findings if f.severity != "FAIL")
    counts_by_check = {name: 0 for name in cfg.only}
    for f in findings:
        counts_by_check[f.check] = counts_by_check.get(f.check, 0) + 1

    passed = fail_count == 0
    return CheckReport(
        passed=passed,
        exit_code=0 if passed else 1,
        checks_run=tuple(cfg.only),
        files_scanned=len(files),
        fail_count=fail_count,
        info_count=info_count,
        unsuffixed_literal_count=unsuffixed_total,
        counts_by_check=counts_by_check,
        findings=tuple(findings),
    )
