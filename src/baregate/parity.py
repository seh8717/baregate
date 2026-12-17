"""Firmware binary equivalence gate (ELF32/ELF64 + Intel HEX + linker .map)."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from baregate import __version__
from baregate._ranges import unmasked_spans
from baregate.elf import (
    BuildIdInfo,
    ElfFile,
    ElfSymbol,
    SHN_LORESERVE,
    SHN_UNDEF,
    SHT_PROGBITS,
    STB_LOCAL,
    SectionHeader,
    bind_name,
    elf_allows_loaded_ehdr_shdr_ignore,
    elf_header_shdr_fields,
    elf_standard_ehsize,
    find_build_id,
    is_debug_section_name,
    parse_elf_file,
    read_elf_header_field,
    sym_type_name,
)
from baregate.errors import BinaryFormatError, ConfigError
from baregate.ihex import compare_hex_images, parse_ihex_file
from baregate.ldmap import compare_linker_maps, parse_ldmap_file


@dataclass(frozen=True)
class ParityFinding:
    category: str  # "elf", "build_id", "symtab", "hex", "map"
    severity: str  # "FAIL", "RENAME", "INFO"
    code: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParityReport:
    passed: bool
    exit_code: int
    ref_elf: str
    cand_elf: str
    build_id_summary: dict[str, Any]
    elf_summary: dict[str, Any]
    symbol_summary: dict[str, Any]
    hex_summary: dict[str, Any] | None
    map_summary: dict[str, Any] | None
    findings: tuple[ParityFinding, ...]

    @property
    def skipped_artifacts(self) -> list[str]:
        return [
            name for name, summary in (("hex", self.hex_summary), ("map", self.map_summary))
            if summary is None
        ]

    def to_dict(self) -> dict[str, Any]:
        skipped = self.skipped_artifacts
        return {
            "command": "parity",
            "coverage": {"mode": "partial" if skipped else "full", "skipped": skipped},
            "version": __version__,
            "status": "pass" if self.passed else "fail",
            "exit_code": self.exit_code,
            "ref_elf": self.ref_elf,
            "cand_elf": self.cand_elf,
            "build_id": self.build_id_summary,
            "elf": self.elf_summary,
            "symbols": self.symbol_summary,
            "hex": self.hex_summary,
            "map": self.map_summary,
            "findings": [
                {
                    "category": f.category,
                    "severity": f.severity,
                    "code": f.code,
                    "message": f.message,
                    "details": f.details,
                }
                for f in self.findings
            ],
        }

    def format_text(self) -> str:
        lines: list[str] = []
        status_word = "PASS" if self.passed else "FAIL"
        skipped = self.skipped_artifacts
        coverage = f"PARTIAL, skipped={','.join(skipped)}" if skipped else "FULL"
        lines.append(f"baregate parity: {status_word} ({coverage})")
        lines.append(f"  ref ELF:  {self.ref_elf}")
        lines.append(f"  cand ELF: {self.cand_elf}")

        bid = self.build_id_summary
        if bid.get("mode") == "disabled":
            lines.append("  build-id: disabled (--no-build-id)")
        elif bid.get("status") == "matched":
            paddrs = ", ".join(
                f"0x{s:08X}..0x{e:08X}" for s, e in bid.get("paddr_ranges", [])
            ) or "none"
            lines.append(
                f"  build-id: masked {bid['size']} bytes in {bid['section']} "
                f"(vaddr=0x{bid['vaddr']:08X}, paddr={paddrs})"
            )
            lines.append(f"    ref:  {bid['ref_digest']}")
            lines.append(f"    cand: {bid['cand_digest']}")
        else:
            lines.append(f"  build-id: {bid.get('status', 'error')}")

        lines.append(
            f"  ELF alloc sections: ref={self.elf_summary['ref_alloc_sections']}, "
            f"cand={self.elf_summary['cand_alloc_sections']}, "
            f"diffs={self.elf_summary['section_diffs']}"
        )
        ref_dbg = self.symbol_summary.get("ref_debug_excluded", 0)
        cand_dbg = self.symbol_summary.get("cand_debug_excluded", 0)
        lines.append(
            f"  symbols (.symtab): ref={self.symbol_summary['ref_count']}, "
            f"cand={self.symbol_summary['cand_count']}, "
            f"local_renames={self.symbol_summary['local_renames']}, "
            f"diffs={self.symbol_summary['diffs']}"
        )
        if ref_dbg or cand_dbg:
            lines.append(
                f"    debug-section symbols excluded: "
                f"ref={ref_dbg}, cand={cand_dbg} "
                "(included in ref/cand counts)"
            )
        if self.hex_summary is not None:
            lines.append(
                f"  Intel HEX: ref={self.hex_summary['ref_bytes']}B, "
                f"cand={self.hex_summary['cand_bytes']}B, "
                f"masked={self.hex_summary['masked_bytes']}B, "
                f"diff_bytes={self.hex_summary['diff_bytes']}"
            )
        if self.map_summary is not None:
            lines.append(
                f"  linker map: ref={self.map_summary['ref_sections']}, "
                f"cand={self.map_summary['cand_sections']}, "
                f"diffs={self.map_summary['alloc_diffs']}, "
                f"info={self.map_summary['non_alloc_info']}"
            )

        if self.findings:
            lines.append("  findings:")
            for f in self.findings:
                lines.append(f"    [{f.severity}] ({f.category}/{f.code}) {f.message}")
        return "\n".join(lines)


def run_parity(
    *,
    ref_elf_path: str | Path,
    cand_elf_path: str | Path,
    ref_hex_path: str | Path | None = None,
    cand_hex_path: str | Path | None = None,
    ref_map_path: str | Path | None = None,
    cand_map_path: str | Path | None = None,
    build_id_section: str | None = None,
    build_id_symbol: str | None = None,
    no_build_id: bool = False,
    strict_renames: bool = False,
    allow_partial: bool = False,
) -> ParityReport:
    """Compare baseline and candidate firmware artifacts for binary equivalence."""
    if (ref_hex_path is None) != (cand_hex_path is None):
        raise ConfigError("Both --ref-hex and --cand-hex must be provided together")
    if (ref_map_path is None) != (cand_map_path is None):
        raise ConfigError("Both --ref-map and --cand-map must be provided together")
    if not allow_partial and (ref_hex_path is None or ref_map_path is None):
        raise ConfigError(
            "Full parity requires ELF, Intel HEX and linker map pairs. "
            "Use --allow-partial to omit a HEX or map pair."
        )
    if no_build_id and (build_id_section is not None or build_id_symbol is not None):
        raise ConfigError(
            "--no-build-id cannot be combined with --build-id-section or --build-id-symbol"
        )

    ref_elf = parse_elf_file(ref_elf_path)
    cand_elf = parse_elf_file(cand_elf_path)
    findings: list[ParityFinding] = []

    # 1. ELF header compatibility.
    _compare_elf_headers(ref_elf, cand_elf, findings)

    # 2. Build-id resolution & location/size parity.
    elf_mask: tuple[int, int, int] | None = None
    physical_mask_ranges: tuple[tuple[int, int], ...] = ()
    build_id_summary: dict[str, Any]

    if no_build_id:
        build_id_summary = {"mode": "disabled", "status": "disabled"}
    else:
        ref_bid = find_build_id(
            ref_elf, section_name=build_id_section, symbol_name=build_id_symbol
        )
        cand_bid = find_build_id(
            cand_elf, section_name=build_id_section, symbol_name=build_id_symbol
        )
        if ref_bid is None and cand_bid is None:
            raise BinaryFormatError(
                "GNU build-id note not found in either ELF; pass --build-id-section, "
                "--build-id-symbol, or --no-build-id"
            )
        if ref_bid is None or cand_bid is None:
            missing_side = "reference" if ref_bid is None else "candidate"
            findings.append(
                ParityFinding(
                    category="build_id",
                    severity="FAIL",
                    code="BUILD_ID_PRESENCE_DIFF",
                    message=f"GNU build-id missing from {missing_side} ELF",
                )
            )
            build_id_summary = {"mode": "masked", "status": "presence_mismatch"}
        else:
            bid_ok, build_id_summary = _check_build_id_consistency(
                ref_bid, cand_bid, findings
            )
            if bid_ok:
                elf_mask = (ref_bid.section_index, ref_bid.section_offset, ref_bid.size)
                physical_mask_ranges = ref_bid.paddr_ranges

    # 3. Compare the loader view independently of the section header view.
    _compare_loads(ref_elf, cand_elf, physical_mask_ranges, findings)
    elf_summary = _compare_alloc_sections(ref_elf, cand_elf, elf_mask, findings)

    # 4. .symtab comparison.
    symbol_summary = _compare_symtabs(
        ref_elf, cand_elf, strict_renames=strict_renames, findings=findings
    )

    # 5. Optional Intel HEX comparison.
    hex_summary: dict[str, Any] | None = None
    if ref_hex_path is not None and cand_hex_path is not None:
        ref_hex = parse_ihex_file(ref_hex_path)
        cand_hex = parse_ihex_file(cand_hex_path)
        hex_cmp = compare_hex_images(ref_hex, cand_hex, masked_ranges=physical_mask_ranges)
        for d in hex_cmp.diffs:
            findings.append(
                ParityFinding(
                    category="hex",
                    severity="FAIL",
                    code=d.kind,
                    message=d.message,
                    details={
                        "address": d.address,
                        "end_address": d.end_address,
                        "ref_byte": d.ref_byte,
                        "cand_byte": d.cand_byte,
                    },
                )
            )
        hex_summary = {
            "ref_hex": str(ref_hex_path),
            "cand_hex": str(cand_hex_path),
            "ref_bytes": hex_cmp.ref_bytes,
            "cand_bytes": hex_cmp.cand_bytes,
            "masked_bytes": hex_cmp.masked_bytes,
            "diff_bytes": hex_cmp.diff_bytes,
            "matched": hex_cmp.matched,
        }

    # 6. Optional linker .map comparison.
    map_summary: dict[str, Any] | None = None
    if ref_map_path is not None and cand_map_path is not None:
        elf_alloc_names = frozenset(
            s.name for s in (*ref_elf.sections, *cand_elf.sections) if s.is_alloc
        )
        elf_non_alloc_names = frozenset(
            s.name
            for s in (*ref_elf.sections, *cand_elf.sections)
            if not s.is_alloc and s.name and s.name not in elf_alloc_names
        )
        ref_map = parse_ldmap_file(
            ref_map_path,
            elf_alloc_names=elf_alloc_names,
            elf_non_alloc_names=elf_non_alloc_names,
        )
        cand_map = parse_ldmap_file(
            cand_map_path,
            elf_alloc_names=elf_alloc_names,
            elf_non_alloc_names=elf_non_alloc_names,
        )
        map_diffs = compare_linker_maps(ref_map, cand_map)
        alloc_diffs = 0
        non_alloc_info = 0
        for item in map_diffs:
            if item.severity == "DIFF":
                alloc_diffs += 1
                sev = "FAIL"
            else:
                non_alloc_info += 1
                sev = "INFO"
            findings.append(
                ParityFinding(
                    category="map",
                    severity=sev,
                    code=item.kind,
                    message=item.message,
                    details={"region" if item.kind == "MAP_MEMORY_REGION_DIFF" else "section": item.section},
                )
            )
        map_summary = {
            "ref_map": str(ref_map_path),
            "cand_map": str(cand_map_path),
            "ref_flavor": ref_map.flavor,
            "cand_flavor": cand_map.flavor,
            "ref_sections": len(ref_map.sections),
            "cand_sections": len(cand_map.sections),
            "ref_regions": len(ref_map.regions),
            "cand_regions": len(cand_map.regions),
            "alloc_diffs": alloc_diffs,
            "non_alloc_info": non_alloc_info,
        }

    passed = not any(f.severity == "FAIL" for f in findings)
    return ParityReport(
        passed=passed,
        exit_code=0 if passed else 1,
        ref_elf=str(ref_elf_path),
        cand_elf=str(cand_elf_path),
        build_id_summary=build_id_summary,
        elf_summary=elf_summary,
        symbol_summary=symbol_summary,
        hex_summary=hex_summary,
        map_summary=map_summary,
        findings=tuple(findings),
    )


def _compare_elf_headers(
    ref_elf: ElfFile, cand_elf: ElfFile, findings: list[ParityFinding]
) -> None:
    if ref_elf.elf_class != cand_elf.elf_class:
        findings.append(
            ParityFinding(
                category="elf",
                severity="FAIL",
                code="ELF_CLASS_DIFF",
                message=f"ELF class differs: ref=ELF{ref_elf.bits}, cand=ELF{cand_elf.bits}",
            )
        )
    if ref_elf.endian != cand_elf.endian:
        findings.append(
            ParityFinding(
                category="elf",
                severity="FAIL",
                code="ELF_ENDIAN_DIFF",
                message=(
                    f"ELF endianness differs: ref={ref_elf.endian_name}, "
                    f"cand={cand_elf.endian_name}"
                ),
            )
        )
    if ref_elf.e_machine != cand_elf.e_machine:
        findings.append(
            ParityFinding(
                category="elf",
                severity="FAIL",
                code="ELF_MACHINE_DIFF",
                message=(
                    f"ELF e_machine differs: ref={ref_elf.e_machine}, "
                    f"cand={cand_elf.e_machine}"
                ),
            )
        )
    if ref_elf.e_entry != cand_elf.e_entry:
        findings.append(
            ParityFinding(
                category="elf",
                severity="FAIL",
                code="ELF_ENTRY_DIFF",
                message=(
                    f"ELF entry point differs: ref=0x{ref_elf.e_entry:08X}, "
                    f"cand=0x{cand_elf.e_entry:08X}"
                ),
            )
        )


def _format_ehdr_shdr_value(name: str, value: int) -> str:
    if name == "e_shoff":
        return f"0x{value:X}"
    return str(value)


def _compare_loads(
    ref: ElfFile,
    cand: ElfFile,
    masked_ranges: tuple[tuple[int, int], ...],
    findings: list[ParityFinding],
) -> None:
    """Compare PT_LOADs in loader order.

    Masks verified physical build-id digest bytes. When both ELFs match the
    standard layout (standard e_ehsize, section table present, no program header
    table / entry point / allocated section overlapping the ELF header), also
    ignores e_shoff, e_shnum, and e_shstrndx differences in matching PT_LOADs
    that load the full ELF header from file offset 0.
    """
    left, right = ref.load_segments, cand.load_segments
    for side, elf, loads in (("reference", ref, left), ("candidate", cand, right)):
        if not any(p.p_filesz for p in loads) and not any(
            s.is_alloc and not s.is_nobits and s.sh_size for s in elf.sections
        ):
            raise BinaryFormatError(f"{side} ELF has no file-backed PT_LOAD or allocated section")

    if len(left) != len(right):
        findings.append(ParityFinding(
            "elf", "FAIL", "LOAD_LAYOUT_DIFF",
            f"PT_LOAD count changed from {len(left)} to {len(right)}",
        ))
        return

    allow_ehdr_ignore = (
        ref.elf_class == cand.elf_class
        and ref.endian == cand.endian
        and elf_allows_loaded_ehdr_shdr_ignore(ref)
        and elf_allows_loaded_ehdr_shdr_ignore(cand)
    )
    std_ehsize = elf_standard_ehsize(ref.elf_class) if allow_ehdr_ignore else 0
    shdr_fields = elf_header_shdr_fields(ref.elf_class) if allow_ehdr_ignore else ()
    shdr_rel_masks = tuple((f.offset, f.offset + f.size) for f in shdr_fields)
    ignored_fields: dict[str, tuple[int, int]] = {}
    ignored_segments: list[int] = []

    fields = ("p_paddr", "p_vaddr", "p_filesz", "p_memsz", "p_flags", "p_align")
    for index, (r, c) in enumerate(zip(left, right)):
        changed = [name for name in fields if getattr(r, name) != getattr(c, name)]
        if changed:
            findings.append(ParityFinding(
                "elf", "FAIL", "LOAD_LAYOUT_DIFF",
                f"PT_LOAD[{index}] differs in {', '.join(changed)}",
            ))
            continue

        # Offsets select bytes within each file and need not be identical.
        r_bytes = memoryview(ref.raw)[r.p_offset : r.p_offset + r.p_filesz]
        c_bytes = memoryview(cand.raw)[c.p_offset : c.p_offset + c.p_filesz]

        ehdr_masks_tuple: tuple[tuple[int, int], ...] = ()
        if allow_ehdr_ignore and r.p_offset == 0 and c.p_offset == 0 and r.p_filesz >= std_ehsize:
            ehdr_masks_tuple = shdr_rel_masks
            seg_ignored_any = False
            for hdr_field in shdr_fields:
                f_start = hdr_field.offset
                f_end = f_start + hdr_field.size
                if r_bytes[f_start:f_end] != c_bytes[f_start:f_end]:
                    if hdr_field.name not in ignored_fields:
                        ignored_fields[hdr_field.name] = (
                            read_elf_header_field(ref, hdr_field),
                            read_elf_header_field(cand, hdr_field),
                        )
                    seg_ignored_any = True
            if seg_ignored_any:
                ignored_segments.append(index)

        load_diff_found = False
        for span_start, span_stop in unmasked_spans(r.p_paddr, r.p_filesz, masked_ranges):
            for sub_start, sub_stop in unmasked_spans(
                span_start, span_stop - span_start, ehdr_masks_tuple
            ):
                abs_start = span_start + sub_start
                abs_stop = span_start + sub_stop
                if r_bytes[abs_start:abs_stop] != c_bytes[abs_start:abs_stop]:
                    findings.append(ParityFinding(
                        "elf", "FAIL", "LOAD_BYTES_DIFF",
                        f"PT_LOAD[{index}] bytes differ in physical range "
                        f"0x{r.p_paddr + abs_start:X}..0x{r.p_paddr + abs_stop:X}",
                    ))
                    load_diff_found = True
                    break
            if load_diff_found:
                break

    if ignored_fields:
        ordered_names = [f.name for f in shdr_fields if f.name in ignored_fields]
        parts = [
            f"{name} {_format_ehdr_shdr_value(name, ignored_fields[name][0])}"
            f" -> {_format_ehdr_shdr_value(name, ignored_fields[name][1])}"
            for name in ordered_names
        ]
        seg_label = ", ".join(f"PT_LOAD[{idx}]" for idx in ignored_segments)
        findings.append(
            ParityFinding(
                category="elf",
                severity="INFO",
                code="LOAD_ELF_HEADER_SHDR_IGNORED",
                message=(
                    f"Ignored ELF header section-table field diff in {seg_label}: "
                    f"{', '.join(parts)}"
                ),
                details={
                    "segments": ignored_segments,
                    "fields": {
                        name: {
                            "ref": ignored_fields[name][0],
                            "cand": ignored_fields[name][1],
                        }
                        for name in ordered_names
                    },
                },
            )
        )


def _check_build_id_consistency(
    ref_bid: BuildIdInfo,
    cand_bid: BuildIdInfo,
    findings: list[ParityFinding],
) -> tuple[bool, dict[str, Any]]:
    ok = True
    if ref_bid.section_name != cand_bid.section_name:
        ok = False
        findings.append(
            ParityFinding(
                category="build_id",
                severity="FAIL",
                code="BUILD_ID_SECTION_MOVED",
                message=(
                    f"GNU build-id moved sections: "
                    f"ref='{ref_bid.section_name}', cand='{cand_bid.section_name}'"
                ),
            )
        )
    if ref_bid.size != cand_bid.size:
        ok = False
        findings.append(
            ParityFinding(
                category="build_id",
                severity="FAIL",
                code="BUILD_ID_RESIZED",
                message=(
                    f"GNU build-id digest size changed: "
                    f"ref={ref_bid.size} bytes, cand={cand_bid.size} bytes"
                ),
            )
        )
    if ref_bid.vaddr != cand_bid.vaddr or ref_bid.section_offset != cand_bid.section_offset:
        ok = False
        findings.append(
            ParityFinding(
                category="build_id",
                severity="FAIL",
                code="BUILD_ID_MOVED",
                message=(
                    f"GNU build-id VMA/offset moved: "
                    f"ref=0x{ref_bid.vaddr:08X} (+0x{ref_bid.section_offset:x}), "
                    f"cand=0x{cand_bid.vaddr:08X} (+0x{cand_bid.section_offset:x})"
                ),
            )
        )
    if ref_bid.paddr_ranges != cand_bid.paddr_ranges:
        ok = False
        findings.append(
            ParityFinding(
                category="build_id",
                severity="FAIL",
                code="BUILD_ID_PADDR_MOVED",
                message=(
                    f"GNU build-id physical load address changed: "
                    f"ref={ref_bid.paddr_ranges}, cand={cand_bid.paddr_ranges}"
                ),
            )
        )

    summary = {
        "mode": "masked",
        "status": "matched" if ok else "mismatch",
        "section": ref_bid.section_name,
        "vaddr": ref_bid.vaddr,
        "section_offset": ref_bid.section_offset,
        "size": ref_bid.size,
        "paddr_ranges": [list(r) for r in ref_bid.paddr_ranges],
        "ref_digest": ref_bid.digest_hex,
        "cand_digest": cand_bid.digest_hex,
    }
    return ok, summary


def _indexed_alloc_sections(elf: ElfFile) -> dict[tuple[str, int], SectionHeader]:
    counts: Counter[str] = Counter()
    result: dict[tuple[str, int], SectionHeader] = {}
    for sec in elf.sections:
        if not sec.is_alloc:
            continue
        occ = counts[sec.name]
        counts[sec.name] += 1
        result[(sec.name, occ)] = sec
    return result


def _compare_alloc_sections(
    ref_elf: ElfFile,
    cand_elf: ElfFile,
    elf_mask: tuple[int, int, int] | None,
    findings: list[ParityFinding],
) -> dict[str, Any]:
    ref_map = _indexed_alloc_sections(ref_elf)
    cand_map = _indexed_alloc_sections(cand_elf)
    keys = sorted(set(ref_map) | set(cand_map))
    section_diffs = 0

    for key in keys:
        name, occ = key
        label = name if occ == 0 else f"{name}#{occ}"
        r = ref_map.get(key)
        c = cand_map.get(key)
        if r is not None and c is None:
            section_diffs += 1
            findings.append(
                ParityFinding(
                    category="elf",
                    severity="FAIL",
                    code="SECTION_REMOVED",
                    message=(
                        f"Allocated ELF section '{label}' removed "
                        f"(vaddr=0x{r.sh_addr:08X}, size=0x{r.sh_size:X})"
                    ),
                )
            )
            continue
        if r is None and c is not None:
            section_diffs += 1
            findings.append(
                ParityFinding(
                    category="elf",
                    severity="FAIL",
                    code="SECTION_ADDED",
                    message=(
                        f"Allocated ELF section '{label}' added "
                        f"(vaddr=0x{c.sh_addr:08X}, size=0x{c.sh_size:X})"
                    ),
                )
            )
            continue

        assert r is not None and c is not None
        meta_diffs: list[str] = []
        if r.sh_type != c.sh_type:
            meta_diffs.append(f"sh_type {r.sh_type} -> {c.sh_type}")
        if r.sh_flags != c.sh_flags:
            meta_diffs.append(f"sh_flags 0x{r.sh_flags:X} -> 0x{c.sh_flags:X}")
        if r.sh_addr != c.sh_addr:
            meta_diffs.append(f"vaddr 0x{r.sh_addr:08X} -> 0x{c.sh_addr:08X}")
        if r.sh_size != c.sh_size:
            meta_diffs.append(f"size 0x{r.sh_size:X} -> 0x{c.sh_size:X}")
        r_paddr = ref_elf.section_paddr(r)
        c_paddr = cand_elf.section_paddr(c)
        if r_paddr != c_paddr:
            rp = "none" if r_paddr is None else f"0x{r_paddr:08X}"
            cp = "none" if c_paddr is None else f"0x{c_paddr:08X}"
            meta_diffs.append(f"paddr {rp} -> {cp}")

        if meta_diffs:
            section_diffs += 1
            findings.append(
                ParityFinding(
                    category="elf",
                    severity="FAIL",
                    code="SECTION_META_DIFF",
                    message=f"ELF section '{label}' metadata differs: {', '.join(meta_diffs)}",
                    details={"section": label},
                )
            )
            continue

        if r.is_nobits or r.sh_size == 0:
            continue

        r_bytes = ref_elf.section_bytes(r)
        c_bytes = cand_elf.section_bytes(c)

        mask_start = -1
        mask_end = -1
        if elf_mask is not None and r.index == elf_mask[0]:
            mask_start = elf_mask[1]
            mask_end = mask_start + elf_mask[2]

        if mask_start >= 0:
            # Compare slices before and after the exact build-id digest range.
            pre_eq = r_bytes[:mask_start] == c_bytes[:mask_start]
            post_eq = r_bytes[mask_end:] == c_bytes[mask_end:]
            if pre_eq and post_eq:
                continue
        else:
            if r_bytes == c_bytes:
                continue

        first_off = -1
        diff_count = 0
        for idx in range(len(r_bytes)):
            if mask_start <= idx < mask_end:
                continue
            if r_bytes[idx] != c_bytes[idx]:
                if first_off == -1:
                    first_off = idx
                diff_count += 1

        if diff_count > 0:
            section_diffs += 1
            first_vaddr = r.sh_addr + first_off
            findings.append(
                ParityFinding(
                    category="elf",
                    severity="FAIL",
                    code="SECTION_BYTES_DIFF",
                    message=(
                        f"ELF section '{label}' differs by {diff_count} byte(s); "
                        f"first diff at offset 0x{first_off:X} (vaddr 0x{first_vaddr:08X}): "
                        f"ref=0x{r_bytes[first_off]:02X}, cand=0x{c_bytes[first_off]:02X}"
                    ),
                    details={
                        "section": label,
                        "diff_bytes": diff_count,
                        "first_offset": first_off,
                        "first_vaddr": first_vaddr,
                        "ref_byte": r_bytes[first_off],
                        "cand_byte": c_bytes[first_off],
                    },
                )
            )

    return {
        "ref_bits": ref_elf.bits,
        "cand_bits": cand_elf.bits,
        "ref_endian": ref_elf.endian_name,
        "cand_endian": cand_elf.endian_name,
        "ref_alloc_sections": len(ref_map),
        "cand_alloc_sections": len(cand_map),
        "section_diffs": section_diffs,
    }


def _sym_exact_key(sym: ElfSymbol) -> tuple[str, int, int, int, int, bool]:
    return (sym.name, *_sym_layout_key(sym))


def _sym_layout_key(sym: ElfSymbol) -> tuple[int, int, int, int, bool]:
    # Section indices can be renumbered, but a definition cannot become an import.
    return (sym.bind, sym.sym_type, sym.value, sym.size, sym.shndx != SHN_UNDEF)


def _overlaps_load_file_range(elf: ElfFile, sec: SectionHeader) -> bool:
    sec_start = sec.sh_offset
    sec_end = sec.sh_offset + sec.sh_size
    for ph in elf.load_segments:
        if ph.p_filesz <= 0:
            continue
        ph_start = ph.p_offset
        ph_end = ph.p_offset + ph.p_filesz
        if sec.sh_size == 0:
            if ph_start <= sec_start < ph_end:
                return True
        elif sec_start < ph_end and ph_start < sec_end:
            return True
    return False


def _is_unloaded_debug_section(elf: ElfFile, sec: SectionHeader) -> bool:
    return (
        not sec.is_alloc
        and sec.sh_type == SHT_PROGBITS
        and sec.sh_addr == 0
        and is_debug_section_name(sec.name)
        and not _overlaps_load_file_range(elf, sec)
    )


def _excluded_debug_section_indices(elf: ElfFile) -> frozenset[int]:
    limit = min(SHN_LORESERVE, len(elf.sections))
    return frozenset(
        idx
        for idx in range(1, limit)
        if _is_unloaded_debug_section(elf, elf.sections[idx])
    )


def _compare_symtabs(
    ref_elf: ElfFile,
    cand_elf: ElfFile,
    *,
    strict_renames: bool,
    findings: list[ParityFinding],
) -> dict[str, Any]:
    if not ref_elf.has_symtab and not cand_elf.has_symtab:
        findings.append(
            ParityFinding(
                category="symtab",
                severity="INFO",
                code="NO_SYMTAB",
                message="Neither ELF contains a .symtab section; symbol comparison skipped",
            )
        )
        return {
            "ref_count": 0,
            "cand_count": 0,
            "ref_debug_excluded": 0,
            "cand_debug_excluded": 0,
            "counts_include_debug_excluded": True,
            "local_renames": 0,
            "diffs": 0,
        }

    if ref_elf.has_symtab != cand_elf.has_symtab:
        missing = "reference" if not ref_elf.has_symtab else "candidate"
        findings.append(
            ParityFinding(
                category="symtab",
                severity="FAIL",
                code="SYMTAB_PRESENCE_DIFF",
                message=f".symtab section is missing from {missing} ELF",
            )
        )
        return {
            "ref_count": len(ref_elf.symbols),
            "cand_count": len(cand_elf.symbols),
            "ref_debug_excluded": 0,
            "cand_debug_excluded": 0,
            "counts_include_debug_excluded": True,
            "local_renames": 0,
            "diffs": 1,
        }

    ref_excluded_secs = _excluded_debug_section_indices(ref_elf)
    cand_excluded_secs = _excluded_debug_section_indices(cand_elf)
    ref_symbols = [s for s in ref_elf.symbols if s.shndx not in ref_excluded_secs]
    cand_symbols = [s for s in cand_elf.symbols if s.shndx not in cand_excluded_secs]
    ref_debug_excluded = len(ref_elf.symbols) - len(ref_symbols)
    cand_debug_excluded = len(cand_elf.symbols) - len(cand_symbols)

    # Step A: Exact multiset match on name, layout and definition status.
    ref_counts = Counter(_sym_exact_key(s) for s in ref_symbols)
    cand_counts = Counter(_sym_exact_key(s) for s in cand_symbols)

    ref_rem: list[ElfSymbol] = []
    cand_rem: list[ElfSymbol] = []

    ref_matched_budget = ref_counts & cand_counts
    ref_skip = Counter(ref_matched_budget)
    for sym in ref_symbols:
        k = _sym_exact_key(sym)
        if ref_skip[k] > 0:
            ref_skip[k] -= 1
        else:
            ref_rem.append(sym)

    cand_skip = Counter(ref_matched_budget)
    for sym in cand_symbols:
        k = _sym_exact_key(sym)
        if cand_skip[k] > 0:
            cand_skip[k] -= 1
        else:
            cand_rem.append(sym)

    # Step B: Match renames at identical layout and definition status.
    ref_by_layout: dict[tuple[int, int, int, int, bool], list[ElfSymbol]] = defaultdict(list)
    cand_by_layout: dict[tuple[int, int, int, int, bool], list[ElfSymbol]] = defaultdict(list)
    for sym in ref_rem:
        ref_by_layout[_sym_layout_key(sym)].append(sym)
    for sym in cand_rem:
        cand_by_layout[_sym_layout_key(sym)].append(sym)

    local_renames = 0
    diffs = 0
    still_ref: list[ElfSymbol] = []
    still_cand: list[ElfSymbol] = []

    all_layout_keys = sorted(set(ref_by_layout) | set(cand_by_layout))
    for lk in all_layout_keys:
        r_list = sorted(ref_by_layout.get(lk, []), key=lambda s: s.name)
        c_list = sorted(cand_by_layout.get(lk, []), key=lambda s: s.name)
        pair_count = min(len(r_list), len(c_list))
        for i in range(pair_count):
            rs = r_list[i]
            cs = c_list[i]
            if rs.bind == STB_LOCAL:
                local_renames += 1
                sev = "FAIL" if strict_renames else "RENAME"
                if strict_renames:
                    diffs += 1
                findings.append(
                    ParityFinding(
                        category="symtab",
                        severity=sev,
                        code="LOCAL_SYMBOL_RENAME",
                        message=(
                            f"Local symbol renamed at 0x{rs.value:08X} "
                            f"(size=0x{rs.size:X}, type={sym_type_name(rs.sym_type)}): "
                            f"'{rs.name}' -> '{cs.name}'"
                        ),
                        details={
                            "old_name": rs.name,
                            "new_name": cs.name,
                            "bind": bind_name(rs.bind),
                            "type": sym_type_name(rs.sym_type),
                            "address": rs.value,
                            "size": rs.size,
                        },
                    )
                )
            else:
                diffs += 1
                findings.append(
                    ParityFinding(
                        category="symtab",
                        severity="FAIL",
                        code="NONLOCAL_SYMBOL_RENAME",
                        message=(
                            f"{bind_name(rs.bind)} symbol renamed at 0x{rs.value:08X} "
                            f"(size=0x{rs.size:X}, type={sym_type_name(rs.sym_type)}): "
                            f"'{rs.name}' -> '{cs.name}'"
                        ),
                        details={
                            "old_name": rs.name,
                            "new_name": cs.name,
                            "bind": bind_name(rs.bind),
                            "type": sym_type_name(rs.sym_type),
                            "address": rs.value,
                            "size": rs.size,
                        },
                    )
                )
        still_ref.extend(r_list[pair_count:])
        still_cand.extend(c_list[pair_count:])

    # Step C: Match remaining symbols by name to report attribute/address changes vs add/remove.
    ref_by_name: dict[str, list[ElfSymbol]] = defaultdict(list)
    cand_by_name: dict[str, list[ElfSymbol]] = defaultdict(list)
    for sym in still_ref:
        ref_by_name[sym.name].append(sym)
    for sym in still_cand:
        cand_by_name[sym.name].append(sym)

    for name in sorted(set(ref_by_name) | set(cand_by_name)):
        r_list = sorted(
            ref_by_name.get(name, []),
            key=_sym_layout_key,
        )
        c_list = sorted(
            cand_by_name.get(name, []),
            key=_sym_layout_key,
        )
        pair_count = min(len(r_list), len(c_list))
        for i in range(pair_count):
            rs = r_list[i]
            cs = c_list[i]
            diffs += 1
            changes: list[str] = []
            if (rs.shndx == SHN_UNDEF) != (cs.shndx == SHN_UNDEF):
                changes.append(
                    "undefined -> defined" if rs.shndx == SHN_UNDEF else "defined -> undefined"
                )
            if rs.bind != cs.bind:
                changes.append(f"bind {bind_name(rs.bind)} -> {bind_name(cs.bind)}")
            if rs.sym_type != cs.sym_type:
                changes.append(
                    f"type {sym_type_name(rs.sym_type)} -> {sym_type_name(cs.sym_type)}"
                )
            if rs.value != cs.value:
                changes.append(f"addr 0x{rs.value:08X} -> 0x{cs.value:08X}")
            if rs.size != cs.size:
                changes.append(f"size 0x{rs.size:X} -> 0x{cs.size:X}")
            findings.append(
                ParityFinding(
                    category="symtab",
                    severity="FAIL",
                    code="SYMBOL_CHANGED",
                    message=f"Symbol '{name}' changed: {', '.join(changes)}",
                    details={
                        "name": name,
                        "ref": {
                            "bind": bind_name(rs.bind),
                            "type": sym_type_name(rs.sym_type),
                            "address": rs.value,
                            "size": rs.size,
                            "defined": rs.shndx != SHN_UNDEF,
                        },
                        "cand": {
                            "bind": bind_name(cs.bind),
                            "type": sym_type_name(cs.sym_type),
                            "address": cs.value,
                            "size": cs.size,
                            "defined": cs.shndx != SHN_UNDEF,
                        },
                    },
                )
            )
        for rs in r_list[pair_count:]:
            diffs += 1
            findings.append(
                ParityFinding(
                    category="symtab",
                    severity="FAIL",
                    code="SYMBOL_REMOVED",
                    message=(
                        f"Symbol '{rs.name}' removed "
                        f"({bind_name(rs.bind)} {sym_type_name(rs.sym_type)} "
                        f"addr=0x{rs.value:08X} size=0x{rs.size:X})"
                    ),
                )
            )
        for cs in c_list[pair_count:]:
            diffs += 1
            findings.append(
                ParityFinding(
                    category="symtab",
                    severity="FAIL",
                    code="SYMBOL_ADDED",
                    message=(
                        f"Symbol '{cs.name}' added "
                        f"({bind_name(cs.bind)} {sym_type_name(cs.sym_type)} "
                        f"addr=0x{cs.value:08X} size=0x{cs.size:X})"
                    ),
                )
            )

    return {
        "ref_count": len(ref_elf.symbols),
        "cand_count": len(cand_elf.symbols),
        "ref_debug_excluded": ref_debug_excluded,
        "cand_debug_excluded": cand_debug_excluded,
        "counts_include_debug_excluded": True,
        "local_renames": local_renames,
        "diffs": diffs,
    }
