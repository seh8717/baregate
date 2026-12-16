"""Line-preserving C tokenizer and top-level FunctionSpan analyzer.

Handles C line continuations (backslash-newline) with exact 1-based physical
line/column tracking, block and line comments, string/character escapes,
hexadecimal and leading-dot floating-point literals, preprocessor directives,
and distinguishes compound literals (Type){...} from function bodies.
"""

from __future__ import annotations

from dataclasses import dataclass

_MULTI_PUNCT = (
    "...",
    "<<=",
    ">>=",
    "->",
    "++",
    "--",
    "<<",
    ">>",
    "<=",
    ">=",
    "==",
    "!=",
    "&&",
    "||",
    "+=",
    "-=",
    "*=",
    "/=",
    "%=",
    "&=",
    "|=",
    "^=",
    "##",
)

_NON_FUNC_KEYWORDS = frozenset(
    {
        "if",
        "else",
        "while",
        "for",
        "switch",
        "do",
        "struct",
        "union",
        "enum",
        "sizeof",
        "typeof",
        "__typeof__",
        "_Alignof",
        "__alignof__",
        "__attribute__",
        "__section__",
        "return",
        "typedef",
        "case",
        "default",
        "goto",
    }
)

_POST_PARAM_QUALIFIERS = frozenset(
    {
        "const",
        "volatile",
        "restrict",
        "__restrict",
        "__restrict__",
        "inline",
        "__inline",
        "__inline__",
        "noexcept",
    }
)

_COMPOUND_LIT_KEYWORDS = frozenset({"return", "case", "sizeof", "else"})


@dataclass(frozen=True)
class Token:
    kind: str  # "IDENT", "NUMBER", "STRING", "CHAR", "PUNCT"
    text: str
    line: int
    col: int


@dataclass(frozen=True)
class DirectiveLine:
    line: int
    col: int
    name: str
    raw_text: str
    tokens: tuple[Token, ...]


@dataclass(frozen=True)
class FunctionSpan:
    name: str
    start_line: int
    end_line: int
    header_start_idx: int
    body_open_idx: int
    body_close_idx: int


@dataclass(frozen=True)
class ScanResult:
    tokens: tuple[Token, ...]
    directives: tuple[DirectiveLine, ...]
    functions: tuple[FunctionSpan, ...]


def _splice_line_continuations(source: str) -> tuple[str, list[int], list[int]]:
    """Apply ISO C Phase 1/2 line splicing while preserving physical line/col."""
    chars: list[str] = []
    plines: list[int] = []
    pcols: list[int] = []

    line = 1
    col = 1
    i = 0
    n = len(source)

    while i < n:
        ch = source[i]
        if ch == "\r":
            if i + 1 < n and source[i + 1] == "\n":
                i += 2
            else:
                i += 1
            chars.append("\n")
            plines.append(line)
            pcols.append(col)
            line += 1
            col = 1
            continue

        if ch == "\\":
            if i + 1 < n and source[i + 1] == "\n":
                i += 2
                line += 1
                col = 1
                continue
            if i + 2 < n and source[i + 1] == "\r" and source[i + 2] == "\n":
                i += 3
                line += 1
                col = 1
                continue
            if i + 1 < n and source[i + 1] == "\r":
                i += 2
                line += 1
                col = 1
                continue

        chars.append(ch)
        plines.append(line)
        pcols.append(col)
        if ch == "\n":
            line += 1
            col = 1
        else:
            col += 1
        i += 1

    return ("".join(chars), plines, pcols)


def _is_ident_start(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch == "_"


def _is_ident_part(ch: str) -> bool:
    return _is_ident_start(ch) or ("0" <= ch <= "9")


def _is_hex_digit(ch: str) -> bool:
    return ("0" <= ch <= "9") or ("a" <= ch <= "f") or ("A" <= ch <= "F")


def _scan_number(text: str, start: int) -> int:
    """Scan a C numeric literal starting at start; return end index."""
    n = len(text)
    i = start

    # Hexadecimal integer or hexadecimal floating-point literal (0x... / 0X...).
    if text[i] == "0" and i + 1 < n and text[i + 1] in ("x", "X"):
        i += 2
        while i < n and _is_hex_digit(text[i]):
            i += 1
        if i < n and text[i] == ".":
            i += 1
            while i < n and _is_hex_digit(text[i]):
                i += 1
        if i < n and text[i] in ("p", "P"):
            i += 1
            if i < n and text[i] in ("+", "-"):
                i += 1
            while i < n and "0" <= text[i] <= "9":
                i += 1
        while i < n and _is_ident_part(text[i]):
            i += 1
        return i

    # Binary integer literal (0b... / 0B...).
    if text[i] == "0" and i + 1 < n and text[i + 1] in ("b", "B"):
        i += 2
        while i < n and text[i] in ("0", "1"):
            i += 1
        while i < n and _is_ident_part(text[i]):
            i += 1
        return i

    # Leading-dot floating-point literal (.5, .25e-2f).
    if text[i] == ".":
        i += 1
        while i < n and "0" <= text[i] <= "9":
            i += 1
    else:
        while i < n and "0" <= text[i] <= "9":
            i += 1
        if i < n and text[i] == ".":
            i += 1
            while i < n and "0" <= text[i] <= "9":
                i += 1

    if i < n and text[i] in ("e", "E"):
        # Confirm exponent digits follow optional +/-.
        j = i + 1
        if j < n and text[j] in ("+", "-"):
            j += 1
        if j < n and "0" <= text[j] <= "9":
            i = j
            while i < n and "0" <= text[i] <= "9":
                i += 1

    while i < n and _is_ident_part(text[i]):
        i += 1
    return i


def _scan_quoted(text: str, start: int, quote: str) -> int:
    """Scan string or character literal starting at opening quote; return end index."""
    n = len(text)
    i = start + 1
    while i < n:
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == quote:
            return i + 1
        if ch == "\n":
            return i
        i += 1
    return n


def _tokenize_range(
    ltext: str,
    plines: list[int],
    pcols: list[int],
    start: int,
    end: int,
    *,
    collect_directives: bool,
) -> tuple[list[Token], list[DirectiveLine]]:
    tokens: list[Token] = []
    directives: list[DirectiveLine] = []
    i = start
    at_line_start = True

    while i < end:
        ch = ltext[i]
        if ch == "\n":
            at_line_start = True
            i += 1
            continue
        if ch in (" ", "\t", "\f", "\v"):
            i += 1
            continue

        # Line comment // ...
        if ch == "/" and i + 1 < end and ltext[i + 1] == "/":
            nl = ltext.find("\n", i + 2, end)
            i = end if nl == -1 else nl
            continue

        # Block comment /* ... */
        if ch == "/" and i + 1 < end and ltext[i + 1] == "*":
            close = ltext.find("*/", i + 2, end)
            i = end if close == -1 else close + 2
            continue

        # Preprocessor directive line starting with '#' at start of logical line.
        if collect_directives and at_line_start and ch == "#":
            d_line = plines[i]
            d_col = pcols[i]
            nl = ltext.find("\n", i + 1, end)
            d_end = end if nl == -1 else nl
            sub_tokens, _ = _tokenize_range(
                ltext, plines, pcols, i + 1, d_end, collect_directives=False
            )
            if sub_tokens and sub_tokens[0].kind == "IDENT":
                d_name = sub_tokens[0].text
                d_body_tokens = tuple(sub_tokens[1:])
            else:
                d_name = ""
                d_body_tokens = tuple(sub_tokens)
            directives.append(
                DirectiveLine(
                    line=d_line,
                    col=d_col,
                    name=d_name,
                    raw_text=ltext[i:d_end].strip(),
                    tokens=d_body_tokens,
                )
            )
            i = d_end
            at_line_start = True
            continue

        at_line_start = False

        # String / char literals with optional encoding prefix (L, u, U, u8).
        if ch in ('"', "'"):
            q_end = _scan_quoted(ltext, i, ch)
            kind = "STRING" if ch == '"' else "CHAR"
            tokens.append(Token(kind, ltext[i:q_end], plines[i], pcols[i]))
            i = q_end
            continue

        if (
            ch == "u"
            and i + 2 < end
            and ltext[i + 1] == "8"
            and ltext[i + 2] in ('"', "'")
        ):
            quote = ltext[i + 2]
            q_end = _scan_quoted(ltext, i + 2, quote)
            kind = "STRING" if quote == '"' else "CHAR"
            tokens.append(Token(kind, ltext[i:q_end], plines[i], pcols[i]))
            i = q_end
            continue

        if ch in ("L", "u", "U") and i + 1 < end and ltext[i + 1] in ('"', "'"):
            quote = ltext[i + 1]
            q_end = _scan_quoted(ltext, i + 1, quote)
            kind = "STRING" if quote == '"' else "CHAR"
            tokens.append(Token(kind, ltext[i:q_end], plines[i], pcols[i]))
            i = q_end
            continue

        # Identifiers / keywords.
        if _is_ident_start(ch):
            j = i + 1
            while j < end and _is_ident_part(ltext[j]):
                j += 1
            tokens.append(Token("IDENT", ltext[i:j], plines[i], pcols[i]))
            i = j
            continue

        # Numeric literals (including leading-dot floats like .5f).
        if ("0" <= ch <= "9") or (
            ch == "." and i + 1 < end and "0" <= ltext[i + 1] <= "9"
        ):
            j = _scan_number(ltext, i)
            tokens.append(Token("NUMBER", ltext[i:j], plines[i], pcols[i]))
            i = j
            continue

        # Multi-character punctuation/operators.
        matched_punct = False
        for op in _MULTI_PUNCT:
            if ltext.startswith(op, i) and i + len(op) <= end:
                tokens.append(Token("PUNCT", op, plines[i], pcols[i]))
                i += len(op)
                matched_punct = True
                break
        if matched_punct:
            continue

        tokens.append(Token("PUNCT", ch, plines[i], pcols[i]))
        i += 1

    return tokens, directives


def is_float_literal(text: str) -> bool:
    """Return True if a NUMBER token text represents a C floating-point literal."""
    if not text:
        return False
    lower = text.lower()
    if lower.startswith("0x"):
        return "p" in lower
    if lower.startswith("0b"):
        return False
    return ("." in lower) or ("e" in lower)


def is_unsuffixed_float_literal(text: str) -> bool:
    """Return True if text is a C float literal without an f/F/l/L suffix."""
    if not is_float_literal(text):
        return False
    return text[-1] not in ("f", "F", "l", "L")


def find_matching_delim(
    tokens: tuple[Token, ...] | list[Token], open_idx: int
) -> int | None:
    """Find matching closing delimiter for '{', '(', or '[' at open_idx."""
    pairs = {"{": "}", "(": ")", "[": "]"}
    open_ch = tokens[open_idx].text
    close_ch = pairs.get(open_ch)
    if close_ch is None:
        return None
    depth = 0
    for idx in range(open_idx, len(tokens)):
        t = tokens[idx]
        if t.kind != "PUNCT":
            continue
        if t.text == open_ch:
            depth += 1
        elif t.text == close_ch:
            depth -= 1
            if depth == 0:
                return idx
    return None


def _find_matching_open(
    tokens: tuple[Token, ...] | list[Token], close_idx: int, min_idx: int = 0
) -> int | None:
    """Walk backward over a parenthesis or array suffix."""
    if close_idx < min_idx or tokens[close_idx].text not in (")", "]"):
        return None
    close = tokens[close_idx].text
    opening = "(" if close == ")" else "["
    depth = 0
    for idx in range(close_idx, min_idx - 1, -1):
        t = tokens[idx]
        if t.kind != "PUNCT":
            continue
        if t.text == close:
            depth += 1
        elif t.text == opening:
            depth -= 1
            if depth == 0:
                return idx
    return None


def find_matching_open_paren(
    tokens: tuple[Token, ...] | list[Token], close_idx: int, min_idx: int = 0
) -> int | None:
    """Find the matching opening parenthesis for a closing parenthesis."""
    if close_idx < min_idx or tokens[close_idx].text != ")":
        return None
    return _find_matching_open(tokens, close_idx, min_idx)


def is_compound_literal_brace(
    tokens: tuple[Token, ...] | list[Token], open_idx: int
) -> bool:
    """Return True if '{' at open_idx begins a C99 compound literal (Type){...}."""
    if open_idx <= 0 or tokens[open_idx].text != "{":
        return False
    if tokens[open_idx - 1].kind != "PUNCT" or tokens[open_idx - 1].text != ")":
        return False
    lparen = find_matching_open_paren(tokens, open_idx - 1)
    if lparen is None:
        return False
    if lparen == 0:
        return True
    prev = tokens[lparen - 1]
    if prev.kind == "PUNCT" and prev.text != ")":
        return True
    if prev.kind == "IDENT" and prev.text in _COMPOUND_LIT_KEYWORDS:
        return True
    return False


def _strip_trailing_func_attrs(
    tokens: list[Token], start_idx: int, end_idx: int
) -> int:
    """Return index of last header token before '{' after skipping trailing attributes."""
    pos = end_idx - 1
    while pos >= start_idx:
        t = tokens[pos]
        if t.kind == "IDENT" and t.text in _POST_PARAM_QUALIFIERS:
            pos -= 1
            continue
        if t.kind == "PUNCT" and t.text == ")":
            lparen = find_matching_open_paren(tokens, pos, min_idx=start_idx)
            if lparen is not None and lparen > start_idx:
                before = tokens[lparen - 1]
                if before.kind == "IDENT" and before.text in (
                    "__attribute__",
                    "__section__",
                    "__asm__",
                    "__asm",
                    "asm",
                ):
                    pos = lparen - 2
                    continue
        break
    return pos


def _extract_function_name(
    tokens: list[Token], header_start: int, open_idx: int
) -> str | None:
    """Extract function name from a top-level header preceding '{', or None."""
    if header_start >= open_idx:
        return None
    if is_compound_literal_brace(tokens, open_idx):
        return None

    first = tokens[header_start]
    if first.kind == "IDENT" and first.text == "typedef":
        return None

    # Reject variable/const initializers containing top-level '='.
    pdepth = 0
    for idx in range(header_start, open_idx):
        t = tokens[idx]
        if t.kind == "PUNCT":
            if t.text in ("(", "["):
                pdepth += 1
            elif t.text in (")", "]"):
                pdepth = max(0, pdepth - 1)
            elif t.text == "=" and pdepth == 0:
                return None

    # Work inward from parameter lists and array bounds. Grouped pointer
    # declarators can contain another suffix, e.g. (*table(void))[4].
    end = _strip_trailing_func_attrs(tokens, header_start, open_idx)
    while end >= header_start and tokens[end].text in (")", "]"):
        array = tokens[end].text == "]"
        suffix = _find_matching_open(tokens, end, header_start)
        if suffix is None or suffix <= header_start:
            return None
        end = suffix - 1
        if array and tokens[end].text == "]":
            continue

        # Peel grouping parentheses around the name or a pointer declarator.
        while end >= header_start and tokens[end].text == ")":
            group = find_matching_open_paren(tokens, end, header_start)
            if group is None:
                return None
            header_start, end = group + 1, end - 1
            if header_start <= end and tokens[header_start].text == "*":
                break
        if end >= header_start and not array:
            ident = tokens[end]
            if ident.kind == "IDENT" and ident.text not in _NON_FUNC_KEYWORDS:
                return ident.text
    return None


def _find_top_level_functions(
    tokens: list[Token], start_idx: int, end_idx: int, out: list[FunctionSpan]
) -> None:
    """Scan [start_idx, end_idx) at file/extern-'C' scope for FunctionSpans."""
    stmt_start = start_idx
    idx = start_idx
    while idx < end_idx:
        t = tokens[idx]
        if t.kind == "PUNCT" and t.text == ";":
            stmt_start = idx + 1
            idx += 1
            continue
        if t.kind == "PUNCT" and t.text == "{":
            close_idx = find_matching_delim(tokens, idx)
            if close_idx is None or close_idx >= end_idx:
                break

            # Recurse into extern "C" { ... } blocks as top-level scope.
            if (
                stmt_start + 2 == idx
                and tokens[stmt_start].kind == "IDENT"
                and tokens[stmt_start].text == "extern"
                and tokens[stmt_start + 1].kind == "STRING"
            ):
                _find_top_level_functions(tokens, idx + 1, close_idx, out)
                stmt_start = close_idx + 1
                idx = close_idx + 1
                continue

            func_name = _extract_function_name(tokens, stmt_start, idx)
            if func_name is not None:
                out.append(
                    FunctionSpan(
                        name=func_name,
                        start_line=tokens[stmt_start].line,
                        end_line=tokens[close_idx].line,
                        header_start_idx=stmt_start,
                        body_open_idx=idx,
                        body_close_idx=close_idx,
                    )
                )
                stmt_start = close_idx + 1
                idx = close_idx + 1
                continue

            # An unrecognized definition must never become part of the next
            # function's allowlisted header, even if it lacks a trailing ';'.
            stmt_start = close_idx + 1
            idx = close_idx + 1
            continue
        idx += 1


def scan_c_source(source: str) -> ScanResult:
    """Tokenize C source code and extract preprocessor directives and FunctionSpans."""
    ltext, plines, pcols = _splice_line_continuations(source)
    tokens, directives = _tokenize_range(
        ltext, plines, pcols, 0, len(ltext), collect_directives=True
    )
    functions: list[FunctionSpan] = []
    _find_top_level_functions(tokens, 0, len(tokens), functions)
    return ScanResult(
        tokens=tuple(tokens),
        directives=tuple(directives),
        functions=tuple(functions),
    )
