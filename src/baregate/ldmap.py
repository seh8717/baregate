"""GNU ld and LLD linker .map parser and output-section comparator."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re

from baregate.errors import BinaryFormatError

NON_ALLOC_PREFIXES = (
    ".debug",
    ".zdebug",
    ".stab",
    ".mdebug",
)

NON_ALLOC_EXACT = frozenset(
    {
        ".comment",
        ".ident",
        ".pdr",
        ".reginfo",
        ".symtab",
        ".strtab",
        ".shstrtab",
        ".ARM.attributes",
        ".riscv.attributes",
        ".gnu.attributes",
        ".gnu.build.attributes",
    }
)

# GNU ld single-line output section:
# .text           0x0000000008000000     0x1234 [load address 0x0000000008000000]
_GNU_SINGLE_RE = re.compile(
    r"^(?P<name>\S+)\s+0x(?P<addr>[0-9a-fA-F]+)\s+0x(?P<size>[0-9a-fA-F]+)"
    r"(?:\s+load address\s+0x(?P<lma>[0-9a-fA-F]+))?(?:\s+.*)?$"
)

# GNU ld wrapped line 1 (name alone at column 0) + line 2 (indented addr/size):
_GNU_NAME_ONLY_RE = re.compile(r"^(?P<name>[.A-Za-z_][.A-Za-z0-9_\-]*)\s*$")
_GNU_CONT_RE = re.compile(
    r"^\s+0x(?P<addr>[0-9a-fA-F]+)\s+0x(?P<size>[0-9a-fA-F]+)"
    r"(?:\s+load address\s+0x(?P<lma>[0-9a-fA-F]+))?(?:\s+.*)?$"
)

# LLD tabular output section:
#     8000000          8000000     1234     4 .text
_LLD_HEADER_RE = re.compile(r"^\s*VMA\s+LMA\s+Size\s+Align\s+Out\s+In\s+Symbol\s*$")
_LLD_ROW_RE = re.compile(
    r"^\s*(?P<vaddr>[0-9a-fA-F]+)\s+(?P<lma>[0-9a-fA-F]+)\s+"
    r"(?P<size>[0-9a-fA-F]+)\s+(?P<align>[0-9a-fA-F]+)\s(?P<rest>.*)$"
)

_GNU_STOP_HEADERS = (
    "Cross Reference Table",
)

_GNU_SKIP_PREFIXES = (
    "LOAD ",
    "START GROUP",
    "END GROUP",
    "OUTPUT(",
    "/DISCARD/",
    "DISCARD",
)


@dataclass(frozen=True)
class MapSection:
    name: str
    address: int
    size: int
    lma: int | None = None
    allocated: bool = True


@dataclass(frozen=True)
class MapDiffItem:
    severity: str  # "DIFF" or "INFO"
    kind: str
    section: str
    message: str


@dataclass(frozen=True)
class MemoryRegion:
    name: str
    origin: int
    length: int


@dataclass(frozen=True)
class LinkerMap:
    flavor: str  # "gnu-ld" or "lld"
    sections: tuple[MapSection, ...]
    regions: tuple[MemoryRegion, ...] = ()


def is_non_alloc_section_name(name: str) -> bool:
    """Return True if a section name is a standard non-allocated metadata/debug section."""
    if name in NON_ALLOC_EXACT:
        return True
    return any(name.startswith(prefix) for prefix in NON_ALLOC_PREFIXES)


def _classify_alloc(
    name: str,
    elf_alloc_names: frozenset[str] | None,
    elf_non_alloc_names: frozenset[str] | None,
) -> bool:
    if elf_alloc_names is not None and name in elf_alloc_names:
        return True
    if elf_non_alloc_names is not None and name in elf_non_alloc_names:
        return False
    return not is_non_alloc_section_name(name)


def parse_ldmap_file(
    path: str | Path,
    *,
    elf_alloc_names: frozenset[str] | None = None,
    elf_non_alloc_names: frozenset[str] | None = None,
) -> LinkerMap:
    """Read and parse a GNU ld or LLD .map file from disk."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise BinaryFormatError(f"Invalid UTF-8 in linker map '{p}': {exc}") from exc
    except OSError as exc:
        raise BinaryFormatError(f"Cannot read linker map '{p}': {exc}") from exc
    return parse_ldmap_text(
        text,
        source_name=str(p),
        elf_alloc_names=elf_alloc_names,
        elf_non_alloc_names=elf_non_alloc_names,
    )


def parse_ldmap_text(
    text: str,
    source_name: str = "<memory>",
    *,
    elf_alloc_names: frozenset[str] | None = None,
    elf_non_alloc_names: frozenset[str] | None = None,
) -> LinkerMap:
    """Parse GNU ld or LLD linker map text into output sections."""
    lines = text.splitlines()
    for idx, line in enumerate(lines):
        if line.strip() == "Linker script and memory map":
            result = _parse_gnu_ld_map(
                lines[idx + 1 :],
                regions=_gnu_memory_regions(lines[:idx]),
                elf_alloc_names=elf_alloc_names,
                elf_non_alloc_names=elf_non_alloc_names,
            )
            break
        if _LLD_HEADER_RE.match(line):
            result = _parse_lld_map(
                lines[idx + 1 :],
                elf_alloc_names=elf_alloc_names,
                elf_non_alloc_names=elf_non_alloc_names,
            )
            break
    else:
        raise BinaryFormatError(
            f"Unrecognized linker map '{source_name}': expected GNU ld "
            "'Linker script and memory map' or LLD 'VMA LMA Size Align Out In Symbol' header"
        )
    if not result.sections:
        raise BinaryFormatError(f"Linker map '{source_name}' contains no output sections")
    return result


def _gnu_memory_regions(lines: list[str]) -> tuple[MemoryRegion, ...]:
    """Read the optional GNU ld table preceding the output-section listing."""
    regions: dict[str, MemoryRegion] = {}
    in_table = False
    for line in lines:
        row = line.strip()
        if row == "Memory Configuration":
            in_table = True
            continue
        if not in_table:
            continue
        if not row:
            if regions:
                break
            continue
        if row.split()[:3] == ["Name", "Origin", "Length"]:
            continue
        match = _GNU_SINGLE_RE.match(row)
        if match is None:
            raise BinaryFormatError(f"Malformed GNU memory region: {row}")
        name = match.group("name")
        if name in regions:
            raise BinaryFormatError(f"Duplicate GNU memory region '{name}'")
        regions[name] = MemoryRegion(name, int(match.group("addr"), 16), int(match.group("size"), 16))
    return tuple(regions.values())


def _parse_gnu_ld_map(
    lines: list[str],
    *,
    regions: tuple[MemoryRegion, ...],
    elf_alloc_names: frozenset[str] | None,
    elf_non_alloc_names: frozenset[str] | None,
) -> LinkerMap:
    sections: list[MapSection] = []
    i = 0
    n = len(lines)

    while i < n:
        raw = lines[i]
        stripped = raw.strip()
        if stripped in _GNU_STOP_HEADERS:
            break
        if not raw or raw[0].isspace():
            i += 1
            continue
        if any(raw.startswith(prefix) for prefix in _GNU_SKIP_PREFIXES):
            i += 1
            continue

        m = _GNU_SINGLE_RE.match(raw)
        if m:
            name = m.group("name")
            addr = int(m.group("addr"), 16)
            size = int(m.group("size"), 16)
            lma = int(m.group("lma"), 16) if m.group("lma") is not None else None
            sections.append(
                MapSection(
                    name=name,
                    address=addr,
                    size=size,
                    lma=lma,
                    allocated=_classify_alloc(name, elf_alloc_names, elf_non_alloc_names),
                )
            )
            i += 1
            continue

        m_name = _GNU_NAME_ONLY_RE.match(raw)
        if m_name and i + 1 < n:
            m_cont = _GNU_CONT_RE.match(lines[i + 1])
            if m_cont:
                name = m_name.group("name")
                addr = int(m_cont.group("addr"), 16)
                size = int(m_cont.group("size"), 16)
                lma = (
                    int(m_cont.group("lma"), 16)
                    if m_cont.group("lma") is not None
                    else None
                )
                sections.append(
                    MapSection(
                        name=name,
                        address=addr,
                        size=size,
                        lma=lma,
                        allocated=_classify_alloc(
                            name, elf_alloc_names, elf_non_alloc_names
                        ),
                    )
                )
                i += 2
                continue
        i += 1

    return LinkerMap(flavor="gnu-ld", sections=tuple(sections), regions=regions)


def _parse_lld_map(
    lines: list[str],
    *,
    elf_alloc_names: frozenset[str] | None,
    elf_non_alloc_names: frozenset[str] | None,
) -> LinkerMap:
    sections: list[MapSection] = []
    for raw in lines:
        m = _LLD_ROW_RE.match(raw)
        if not m:
            continue
        rest = m.group("rest")
        # In LLD maps, output sections start at column 0 of the Out column (no leading space).
        if not rest or rest[0].isspace():
            continue
        name = rest.split()[0]
        vaddr = int(m.group("vaddr"), 16)
        lma = int(m.group("lma"), 16)
        size = int(m.group("size"), 16)
        sections.append(
            MapSection(
                name=name,
                address=vaddr,
                size=size,
                lma=lma if lma != vaddr else None,
                allocated=_classify_alloc(name, elf_alloc_names, elf_non_alloc_names),
            )
        )
    return LinkerMap(flavor="lld", sections=tuple(sections))


def _index_sections(linker_map: LinkerMap) -> dict[tuple[str, int], MapSection]:
    counts: Counter[str] = Counter()
    indexed = {}
    for section in linker_map.sections:
        counts[section.name] += 1
        indexed[section.name, counts[section.name]] = section
    return indexed


def compare_linker_maps(ref: LinkerMap, cand: LinkerMap) -> list[MapDiffItem]:
    """Compare output sections between baseline and candidate linker maps."""
    ref_index = _index_sections(ref)
    cand_index = _index_sections(cand)

    items: list[MapDiffItem] = []
    ref_regions = {r.name: r for r in ref.regions}
    cand_regions = {r.name: r for r in cand.regions}
    for name in sorted(ref_regions.keys() | cand_regions.keys()):
        before, after = ref_regions.get(name), cand_regions.get(name)
        if before == after:
            continue
        if before is None:
            change = "added"
        elif after is None:
            change = "removed"
        else:
            change = (
                f"origin 0x{before.origin:X} -> 0x{after.origin:X}, "
                f"length 0x{before.length:X} -> 0x{after.length:X}"
            )
        items.append(MapDiffItem(
            "DIFF", "MAP_MEMORY_REGION_DIFF", name, f"GNU memory region '{name}' {change}"
        ))

    for key in sorted(ref_index.keys() | cand_index.keys()):
        name, occurrence = key
        label = name if occurrence == 1 else f"{name}#{occurrence}"
        r = ref_index.get(key)
        c = cand_index.get(key)
        if r is not None and c is None:
            sev = "DIFF" if r.allocated else "INFO"
            items.append(
                MapDiffItem(
                    severity=sev,
                    kind="MAP_SECTION_REMOVED",
                    section=name,
                    message=(
                        f"Linker map section '{label}' removed "
                        f"(was addr=0x{r.address:08X}, size=0x{r.size:X})"
                    ),
                )
            )
        elif r is None and c is not None:
            sev = "DIFF" if c.allocated else "INFO"
            items.append(
                MapDiffItem(
                    severity=sev,
                    kind="MAP_SECTION_ADDED",
                    section=name,
                    message=(
                        f"Linker map section '{label}' added "
                        f"(addr=0x{c.address:08X}, size=0x{c.size:X})"
                    ),
                )
            )
        elif r is not None and c is not None:
            is_alloc = r.allocated or c.allocated
            sev = "DIFF" if is_alloc else "INFO"
            changes: list[str] = []
            if r.address != c.address:
                changes.append(f"addr 0x{r.address:08X} -> 0x{c.address:08X}")
            if r.size != c.size:
                changes.append(f"size 0x{r.size:X} -> 0x{c.size:X}")
            if r.lma != c.lma:
                r_lma = "none" if r.lma is None else f"0x{r.lma:08X}"
                c_lma = "none" if c.lma is None else f"0x{c.lma:08X}"
                changes.append(f"lma {r_lma} -> {c_lma}")
            if changes:
                items.append(
                    MapDiffItem(
                        severity=sev,
                        kind="MAP_SECTION_CHANGED",
                        section=name,
                        message=f"Linker map section '{label}' changed: {', '.join(changes)}",
                    )
                )
    return items
