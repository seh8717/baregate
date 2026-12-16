#!/usr/bin/env python3
"""Render plain terminal text (command + output) as an inert terminal-window SVG.

Stdlib-only. Emits strictly static vector shapes and text using system monospace
fonts, with no scripts, external references, embedded images, or CSS imports.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys
import textwrap
from xml.sax.saxutils import escape as xml_escape

FONT_FAMILY = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
BG_COLOR = "#0d1117"
TITLEBAR_BG = "#161b22"
BORDER_COLOR = "#30363d"
TEXT_COLOR = "#e6edf3"
MUTED_COLOR = "#8b949e"
PROMPT_COLOR = "#3fb950"
CMD_COLOR = "#f0f6fc"
HEADER_COLOR = "#79c0ff"

PASS_COLOR = "#3fb950"
FAIL_COLOR = "#f85149"
WARN_COLOR = "#d29922"
INFO_COLOR = "#58a6ff"
TAG_COLOR = "#79c0ff"

TITLEBAR_HEIGHT = 36
PAD_X = 18
PAD_TOP = 20
PAD_BOTTOM = 18
FONT_SIZE = 13
LINE_HEIGHT = 20
CHAR_WIDTH = 7.85
MIN_WIDTH = 480

_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_TOKEN_RE = re.compile(
    r"(?P<pass>\[PASS\]|\bPASS\b)"
    r"|(?P<fail>\[FAIL\]|\bFAIL\b|\bERROR\b)"
    r"|(?P<warn>\[WARN(?:ING)?\]|\bWARN(?:ING)?\b|\[RENAME\]|\[quality warning check\])"
    r"|(?P<info>\[INFO\]|\bINFO\b)"
    r"|(?P<tag>\[(?:build|tools|symbol\+fts|table|\d+/\d+)\])"
)

_TOKEN_STYLE: dict[str, tuple[str, bool]] = {
    "pass": (PASS_COLOR, True),
    "fail": (FAIL_COLOR, True),
    "warn": (WARN_COLOR, True),
    "info": (INFO_COLOR, True),
    "tag": (TAG_COLOR, False),
}


def _escape_attr(value: str) -> str:
    return xml_escape(value, {'"': "&quot;", "'": "&apos;"})


def _sanitize_lines(text: str, max_cols: int | None) -> list[str]:
    raw_lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    while raw_lines and raw_lines[-1] == "":
        raw_lines.pop()

    lines: list[str] = []
    for raw in raw_lines:
        cleaned = _CTRL_RE.sub("", raw.expandtabs(4)).rstrip()
        if max_cols is None or len(cleaned) <= max_cols or not cleaned:
            lines.append(cleaned)
            continue

        leading = len(cleaned) - len(cleaned.lstrip(" "))
        subsequent = min(leading + 2, max(0, max_cols - 20))
        wrapped = textwrap.wrap(
            cleaned[leading:],
            width=max_cols,
            initial_indent=" " * leading,
            subsequent_indent=" " * subsequent,
            break_long_words=False,
            break_on_hyphens=False,
            drop_whitespace=True,
            replace_whitespace=False,
        )
        lines.extend(wrapped or [cleaned])
    return lines


def _render_line_content(line: str) -> str:
    if line.startswith("$ "):
        cmd = xml_escape(line[1:])
        return (
            f'<tspan fill="{PROMPT_COLOR}" font-weight="700">$</tspan>'
            f'<tspan fill="{CMD_COLOR}" font-weight="700">{cmd}</tspan>'
        )

    stripped = line.strip()
    if stripped.startswith("=== ") and stripped.endswith(" ==="):
        return f'<tspan fill="{HEADER_COLOR}" font-weight="700">{xml_escape(line)}</tspan>'

    if stripped == "...":
        return f'<tspan fill="{MUTED_COLOR}">{xml_escape(line)}</tspan>'

    parts: list[str] = []
    pos = 0
    for match in _TOKEN_RE.finditer(line):
        start, end = match.span()
        if start > pos:
            parts.append(xml_escape(line[pos:start]))
        kind = match.lastgroup
        assert kind is not None
        color, bold = _TOKEN_STYLE[kind]
        weight_attr = ' font-weight="700"' if bold else ""
        parts.append(f'<tspan fill="{color}"{weight_attr}>{xml_escape(match.group(0))}</tspan>')
        pos = end
    if pos < len(line):
        parts.append(xml_escape(line[pos:]))
    return "".join(parts)


def render_terminal_svg(
    text: str,
    *,
    title: str | None = None,
    max_cols: int | None = None,
) -> str:
    lines = _sanitize_lines(text, max_cols=max_cols)
    longest = max((len(line) for line in lines), default=40)
    content_width = int(round(longest * CHAR_WIDTH + PAD_X * 2))
    title_width = int(round(len(title) * 7.5 + 160)) if title else 0
    width = max(MIN_WIDTH, content_width, title_width)
    height = TITLEBAR_HEIGHT + PAD_TOP + max(1, len(lines)) * LINE_HEIGHT + PAD_BOTTOM

    aria_label = _escape_attr(title if title else "Terminal demo output")
    out: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{aria_label}">'
        ),
    ]
    if title:
        out.append(f"  <title>{xml_escape(title)}</title>")

    out.extend(
        [
            (
                f'  <rect x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" '
                f'rx="10" ry="10" fill="{BG_COLOR}" stroke="{BORDER_COLOR}" stroke-width="1"/>'
            ),
            (
                f'  <path d="M 1 10.5 A 9.5 9.5 0 0 1 10.5 1 H {width - 10.5:.1f} '
                f'A 9.5 9.5 0 0 1 {width - 1} 10.5 V {TITLEBAR_HEIGHT} H 1 Z" '
                f'fill="{TITLEBAR_BG}"/>'
            ),
            (
                f'  <line x1="1" y1="{TITLEBAR_HEIGHT}" x2="{width - 1}" y2="{TITLEBAR_HEIGHT}" '
                f'stroke="{BORDER_COLOR}" stroke-width="1"/>'
            ),
            '  <circle cx="20" cy="18" r="5.5" fill="#ff5f56"/>',
            '  <circle cx="38" cy="18" r="5.5" fill="#ffbd2e"/>',
            '  <circle cx="56" cy="18" r="5.5" fill="#27c93f"/>',
        ]
    )

    if title:
        out.append(
            f'  <text x="{width / 2:.1f}" y="22.5" text-anchor="middle" fill="{MUTED_COLOR}" '
            f'font-family="{FONT_FAMILY}" font-size="12">{xml_escape(title)}</text>'
        )

    out.append(
        f'  <g font-family="{FONT_FAMILY}" font-size="{FONT_SIZE}" fill="{TEXT_COLOR}">'
    )
    first_baseline = TITLEBAR_HEIGHT + PAD_TOP + FONT_SIZE
    for idx, line in enumerate(lines):
        if not line:
            continue
        y = first_baseline + idx * LINE_HEIGHT
        rendered = _render_line_content(line)
        out.append(f'    <text x="{PAD_X}" y="{y}" xml:space="preserve">{rendered}</text>')

    out.append("  </g>")
    out.append("</svg>")
    return "\n".join(out) + "\n"


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render plain terminal text to an inert terminal-window SVG."
    )
    parser.add_argument("input", type=Path, help="Input plain-text file")
    parser.add_argument("output", type=Path, help="Output SVG file")
    parser.add_argument("--title", default=None, help="Optional window title text")
    parser.add_argument(
        "--max-cols",
        type=int,
        default=None,
        help="Optional soft-wrap column width before fitting the window width",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.max_cols is not None and args.max_cols < 40:
        print("ERROR: --max-cols must be at least 40", file=sys.stderr)
        return 2
    text = args.input.read_text(encoding="utf-8")
    svg = render_terminal_svg(text, title=args.title, max_cols=args.max_cols)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(svg, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
