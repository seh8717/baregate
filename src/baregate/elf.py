"""Pure-stdlib ELF32/ELF64 parser (little-endian and big-endian).

Provides bounds-checked parsing of ELF headers, program headers (PT_LOAD),
section headers, symbol tables (.symtab), VMA-to-LMA physical address mapping,
and GNU build-id note resolution.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct

from baregate.errors import BinaryFormatError

ELF_MAGIC = b"\x7fELF"

ELFCLASS32 = 1
ELFCLASS64 = 2

ELFDATA2LSB = 1
ELFDATA2MSB = 2

EV_CURRENT = 1

PT_LOAD = 1

SHT_NULL = 0
SHT_PROGBITS = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_NOTE = 7
SHT_NOBITS = 8

SHF_WRITE = 0x1
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4

SHN_UNDEF = 0
SHN_LORESERVE = 0xFF00
SHN_ABS = 0xFFF1
SHN_COMMON = 0xFFF2
SHN_XINDEX = 0xFFFF

PN_XNUM = 0xFFFF

STB_LOCAL = 0
STB_GLOBAL = 1
STB_WEAK = 2

STT_NOTYPE = 0
STT_OBJECT = 1
STT_FUNC = 2
STT_SECTION = 3
STT_FILE = 4
STT_COMMON = 5
STT_TLS = 6

NT_GNU_BUILD_ID = 3
GNU_NOTE_NAME = b"GNU\x00"

DEBUG_SECTION_PREFIXES = (
    ".debug",
    ".zdebug",
    ".gnu.debuglto_",
)


def is_debug_section_name(name: str) -> bool:
    """Return True if a section name identifies a DWARF or LTO debug section."""
    return name.startswith(DEBUG_SECTION_PREFIXES)


BIND_NAMES = {
    STB_LOCAL: "LOCAL",
    STB_GLOBAL: "GLOBAL",
    STB_WEAK: "WEAK",
}

TYPE_NAMES = {
    STT_NOTYPE: "NOTYPE",
    STT_OBJECT: "OBJECT",
    STT_FUNC: "FUNC",
    STT_SECTION: "SECTION",
    STT_FILE: "FILE",
    STT_COMMON: "COMMON",
    STT_TLS: "TLS",
}


def bind_name(bind: int) -> str:
    return BIND_NAMES.get(bind, f"BIND_{bind}")


def sym_type_name(sym_type: int) -> str:
    return TYPE_NAMES.get(sym_type, f"TYPE_{sym_type}")


def _align_up(value: int, align: int) -> int:
    if align <= 1:
        return value
    return (value + align - 1) & ~(align - 1)


def _check_slice(data_len: int, offset: int, size: int, what: str) -> None:
    if offset < 0 or size < 0 or offset > data_len or size > data_len - offset:
        raise BinaryFormatError(
            f"ELF bounds error: {what} (offset=0x{offset:x}, size=0x{size:x}) "
            f"exceeds file size (0x{data_len:x})"
        )


def _read_cstr(table: bytes, offset: int, what: str) -> str:
    if offset < 0 or offset >= len(table):
        raise BinaryFormatError(
            f"ELF string table offset out of bounds for {what}: "
            f"offset={offset}, table_size={len(table)}"
        )
    end = table.find(b"\x00", offset)
    if end == -1:
        raw = table[offset:]
    else:
        raw = table[offset:end]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise BinaryFormatError(f"Invalid UTF-8 in ELF string for {what}: {exc}") from exc


@dataclass(frozen=True)
class ElfHeaderField:
    name: str
    offset: int
    size: int
    fmt: str


_ELF32_SHDR_HEADER_FIELDS: tuple[ElfHeaderField, ...] = (
    ElfHeaderField("e_shoff", 32, 4, "I"),
    ElfHeaderField("e_shnum", 48, 2, "H"),
    ElfHeaderField("e_shstrndx", 50, 2, "H"),
)

_ELF64_SHDR_HEADER_FIELDS: tuple[ElfHeaderField, ...] = (
    ElfHeaderField("e_shoff", 40, 8, "Q"),
    ElfHeaderField("e_shnum", 60, 2, "H"),
    ElfHeaderField("e_shstrndx", 62, 2, "H"),
)


def elf_standard_ehsize(elf_class: int) -> int:
    """Return the standard ELF header size in bytes (52 for ELF32, 64 for ELF64)."""
    if elf_class == ELFCLASS32:
        return 52
    if elf_class == ELFCLASS64:
        return 64
    raise ValueError(f"Unsupported ELF class: {elf_class}")


def elf_header_shdr_fields(elf_class: int) -> tuple[ElfHeaderField, ...]:
    """Return the ELF header fields that locate the non-loaded section header table."""
    if elf_class == ELFCLASS32:
        return _ELF32_SHDR_HEADER_FIELDS
    if elf_class == ELFCLASS64:
        return _ELF64_SHDR_HEADER_FIELDS
    raise ValueError(f"Unsupported ELF class: {elf_class}")


def read_elf_header_field(elf: ElfFile, field: ElfHeaderField) -> int:
    """Decode a raw integer field from the ELF header at file offset 0."""
    return int(struct.unpack_from(elf.endian + field.fmt, elf.raw, field.offset)[0])


def elf_allows_loaded_ehdr_shdr_ignore(elf: ElfFile) -> bool:
    """Return True when an ELF matches the standard layout for ignoring loaded
    e_shoff/e_shnum/e_shstrndx differences in PT_LOAD byte comparisons.
    """
    std_ehsize = elf_standard_ehsize(elf.elf_class)
    if elf.elf_class == ELFCLASS32:
        e_phoff, e_shoff = struct.unpack_from(elf.endian + "II", elf.raw, 28)
        (e_ehsize,) = struct.unpack_from(elf.endian + "H", elf.raw, 40)
    else:
        e_phoff, e_shoff = struct.unpack_from(elf.endian + "QQ", elf.raw, 32)
        (e_ehsize,) = struct.unpack_from(elf.endian + "H", elf.raw, 52)

    if e_ehsize != std_ehsize:
        return False
    if e_shoff == 0 or not elf.sections:
        return False
    if elf.program_headers and e_phoff < std_ehsize:
        return False

    entry_candidates = (elf.e_entry, elf.e_entry & ~1)
    for ph in elf.load_segments:
        if ph.p_filesz <= 0 or ph.p_offset >= std_ehsize:
            continue
        ov_len = min(ph.p_offset + ph.p_filesz, std_ehsize) - ph.p_offset
        for entry in entry_candidates:
            if (
                ph.p_vaddr <= entry < ph.p_vaddr + ov_len
                or ph.p_paddr <= entry < ph.p_paddr + ov_len
            ):
                return False

    for sec in elf.sections:
        if sec.is_alloc and not sec.is_nobits and sec.sh_size > 0 and sec.sh_offset < std_ehsize:
            return False

    return True


@dataclass(frozen=True)
class ProgramHeader:
    index: int
    p_type: int
    p_flags: int
    p_offset: int
    p_vaddr: int
    p_paddr: int
    p_filesz: int
    p_memsz: int
    p_align: int


@dataclass(frozen=True)
class SectionHeader:
    index: int
    name: str
    sh_name: int
    sh_type: int
    sh_flags: int
    sh_addr: int
    sh_offset: int
    sh_size: int
    sh_link: int
    sh_info: int
    sh_addralign: int
    sh_entsize: int

    @property
    def is_alloc(self) -> bool:
        return bool(self.sh_flags & SHF_ALLOC)

    @property
    def is_nobits(self) -> bool:
        return self.sh_type == SHT_NOBITS


@dataclass(frozen=True)
class ElfSymbol:
    name: str
    bind: int
    sym_type: int
    value: int
    size: int
    shndx: int
    section_name: str


@dataclass(frozen=True)
class BuildIdInfo:
    section_name: str
    section_index: int
    section_offset: int
    file_offset: int
    vaddr: int
    size: int
    digest: bytes
    paddr_ranges: tuple[tuple[int, int], ...]

    @property
    def digest_hex(self) -> str:
        return self.digest.hex()


@dataclass(frozen=True)
class ElfFile:
    elf_class: int
    endian: str
    e_type: int
    e_machine: int
    e_entry: int
    e_flags: int
    program_headers: tuple[ProgramHeader, ...]
    sections: tuple[SectionHeader, ...]
    symbols: tuple[ElfSymbol, ...]
    has_symtab: bool
    raw: bytes

    @property
    def bits(self) -> int:
        return 32 if self.elf_class == ELFCLASS32 else 64

    @property
    def endian_name(self) -> str:
        return "little" if self.endian == "<" else "big"

    @property
    def load_segments(self) -> tuple[ProgramHeader, ...]:
        return tuple(ph for ph in self.program_headers if ph.p_type == PT_LOAD)

    def section_bytes(self, section: SectionHeader) -> bytes:
        if section.is_nobits or section.sh_size == 0:
            return b""
        return self.raw[section.sh_offset : section.sh_offset + section.sh_size]

    def sections_by_name(self, name: str) -> list[SectionHeader]:
        return [sec for sec in self.sections if sec.name == name]

    def map_file_range_to_paddr(
        self, file_offset: int, vaddr: int, size: int
    ) -> tuple[tuple[int, int], ...]:
        """Return only a complete, unambiguous file/VMA-to-LMA mapping."""
        if size <= 0 or vaddr + size > 1 << self.bits:
            return ()

        loads = [ph for ph in self.load_segments if ph.p_filesz]
        ranges: list[tuple[int, int]] = []
        cursor = file_offset
        end = file_offset + size
        for ph in sorted(loads, key=lambda p: p.p_offset):
            start = max(file_offset, ph.p_offset)
            stop = min(end, ph.p_offset + ph.p_filesz)
            if start >= stop:
                continue
            # A gap, duplicate file mapping or VMA mismatch invalidates the whole mask.
            if start != cursor or ph.p_vaddr - ph.p_offset != vaddr - file_offset:
                return ()
            p_start = ph.p_paddr + (start - ph.p_offset)
            p_end = p_start + (stop - start)
            if p_end > 1 << self.bits:
                return ()
            # Never hide bytes also loaded from a different part of the ELF.
            if any(
                other is not ph
                and other.p_paddr < p_end
                and p_start < other.p_paddr + other.p_filesz
                for other in loads
            ):
                return ()
            ranges.append((p_start, p_end))
            cursor = stop
        return _coalesce_ranges(ranges) if cursor == end else ()

    def section_paddr(self, section: SectionHeader) -> int | None:
        """Compute physical load address (LMA) for an allocated section."""
        if not section.is_alloc:
            return None
        loads = self.load_segments
        if not loads:
            return None

        if not section.is_nobits:
            for ph in loads:
                if (
                    ph.p_filesz > 0
                    and ph.p_offset <= section.sh_offset
                    and section.sh_offset + section.sh_size <= ph.p_offset + ph.p_filesz
                    and ph.p_vaddr <= section.sh_addr
                    and (section.sh_addr - ph.p_vaddr)
                    == (section.sh_offset - ph.p_offset)
                ):
                    return ph.p_paddr + (section.sh_offset - ph.p_offset)
            # VMA containment alone cannot validate a file-backed section.
            return None

        for ph in loads:
            if (
                ph.p_memsz > 0
                and ph.p_vaddr <= section.sh_addr
                and section.sh_addr + section.sh_size <= ph.p_vaddr + ph.p_memsz
            ):
                return ph.p_paddr + (section.sh_addr - ph.p_vaddr)
        return None


def _coalesce_ranges(ranges: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if not ranges:
        return ()
    ordered = sorted(ranges)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start, end in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return tuple(merged)


def parse_elf_file(path: str | Path) -> ElfFile:
    """Read and parse an ELF file from disk."""
    p = Path(path)
    try:
        data = p.read_bytes()
    except OSError as exc:
        raise BinaryFormatError(f"Cannot read ELF file '{p}': {exc}") from exc
    return parse_elf_bytes(data, source_name=str(p))


def parse_elf_bytes(data: bytes, source_name: str = "<memory>") -> ElfFile:
    """Parse an ELF32 or ELF64 image from bytes with strict bounds checks."""
    data_len = len(data)
    if data_len < 16:
        raise BinaryFormatError(
            f"'{source_name}' is too small ({data_len} bytes) to be an ELF file"
        )
    if data[:4] != ELF_MAGIC:
        raise BinaryFormatError(f"'{source_name}' does not have ELF magic bytes")

    elf_class = data[4]
    ei_data = data[5]
    ei_version = data[6]

    if elf_class not in (ELFCLASS32, ELFCLASS64):
        raise BinaryFormatError(
            f"'{source_name}' has unsupported ELF class: {elf_class}"
        )
    if ei_data == ELFDATA2LSB:
        endian = "<"
    elif ei_data == ELFDATA2MSB:
        endian = ">"
    else:
        raise BinaryFormatError(
            f"'{source_name}' has unsupported ELF data encoding: {ei_data}"
        )
    if ei_version != EV_CURRENT:
        raise BinaryFormatError(
            f"'{source_name}' has unsupported ELF ident version: {ei_version}"
        )

    if elf_class == ELFCLASS32:
        eh_fmt = endian + "HHIIIIIHHHHHH"
        min_ehsize = 52
        min_phentsize = 32
        min_shentsize = 40
    else:
        eh_fmt = endian + "HHIQQQIHHHHHH"
        min_ehsize = 64
        min_phentsize = 56
        min_shentsize = 64

    if data_len < min_ehsize:
        raise BinaryFormatError(
            f"'{source_name}' is truncated: expected at least {min_ehsize} bytes "
            f"for ELF header, got {data_len}"
        )

    (
        e_type,
        e_machine,
        e_version,
        e_entry,
        e_phoff,
        e_shoff,
        e_flags,
        e_ehsize,
        e_phentsize,
        e_phnum,
        e_shentsize,
        e_shnum,
        e_shstrndx,
    ) = struct.unpack_from(eh_fmt, data, 16)

    if e_version != EV_CURRENT:
        raise BinaryFormatError(
            f"'{source_name}' has unsupported ELF version: {e_version}"
        )
    if e_ehsize < min_ehsize:
        raise BinaryFormatError(
            f"'{source_name}' has invalid e_ehsize={e_ehsize} (< {min_ehsize})"
        )

    # Parse section headers first so extended counts in section 0 can be resolved.
    raw_sections: list[tuple[int, int, int, int, int, int, int, int, int, int]] = []
    if e_shoff != 0:
        if e_shentsize < min_shentsize:
            raise BinaryFormatError(
                f"'{source_name}' has invalid e_shentsize={e_shentsize} (< {min_shentsize})"
            )
        sh_fmt = endian + ("IIIIIIIIII" if elf_class == ELFCLASS32 else "IIQQQQIIQQ")

        # Peek section 0 for extended e_shnum / e_shstrndx / e_phnum.
        _check_slice(data_len, e_shoff, e_shentsize, "section header 0")
        sec0 = struct.unpack_from(sh_fmt, data, e_shoff)
        if e_shnum == 0:
            e_shnum = sec0[5]  # sh_size
        if e_shstrndx == SHN_XINDEX:
            e_shstrndx = sec0[6]  # sh_link
        if e_phnum == PN_XNUM:
            e_phnum = sec0[7]  # sh_info

        _check_slice(data_len, e_shoff, e_shnum * e_shentsize, "section header table")
        for idx in range(e_shnum):
            off = e_shoff + idx * e_shentsize
            fields = struct.unpack_from(sh_fmt, data, off)
            sh_type = fields[1]
            sh_offset = fields[4]
            sh_size = fields[5]
            if sh_type != SHT_NOBITS and sh_size > 0:
                _check_slice(data_len, sh_offset, sh_size, f"section[{idx}]")
            raw_sections.append(fields)
    elif e_shnum != 0:
        raise BinaryFormatError(
            f"'{source_name}' has e_shnum={e_shnum} but e_shoff=0"
        )

    # Parse program headers.
    program_headers: list[ProgramHeader] = []
    if e_phnum > 0:
        if e_phoff == 0:
            raise BinaryFormatError(
                f"'{source_name}' has e_phnum={e_phnum} but e_phoff=0"
            )
        if e_phentsize < min_phentsize:
            raise BinaryFormatError(
                f"'{source_name}' has invalid e_phentsize={e_phentsize} (< {min_phentsize})"
            )
        _check_slice(data_len, e_phoff, e_phnum * e_phentsize, "program header table")
        if elf_class == ELFCLASS32:
            ph_fmt = endian + "IIIIIIII"
            for idx in range(e_phnum):
                off = e_phoff + idx * e_phentsize
                (
                    p_type,
                    p_offset,
                    p_vaddr,
                    p_paddr,
                    p_filesz,
                    p_memsz,
                    p_flags,
                    p_align,
                ) = struct.unpack_from(ph_fmt, data, off)
                if p_type == PT_LOAD:
                    if p_filesz > p_memsz:
                        raise BinaryFormatError(
                            f"'{source_name}' PT_LOAD[{idx}] has p_filesz (0x{p_filesz:x}) "
                            f"> p_memsz (0x{p_memsz:x})"
                        )
                    if p_filesz > 0:
                        _check_slice(data_len, p_offset, p_filesz, f"PT_LOAD[{idx}]")
                program_headers.append(
                    ProgramHeader(
                        index=idx,
                        p_type=p_type,
                        p_flags=p_flags,
                        p_offset=p_offset,
                        p_vaddr=p_vaddr,
                        p_paddr=p_paddr,
                        p_filesz=p_filesz,
                        p_memsz=p_memsz,
                        p_align=p_align,
                    )
                )
        else:
            ph_fmt = endian + "IIQQQQQQ"
            for idx in range(e_phnum):
                off = e_phoff + idx * e_phentsize
                (
                    p_type,
                    p_flags,
                    p_offset,
                    p_vaddr,
                    p_paddr,
                    p_filesz,
                    p_memsz,
                    p_align,
                ) = struct.unpack_from(ph_fmt, data, off)
                if p_type == PT_LOAD:
                    if p_filesz > p_memsz:
                        raise BinaryFormatError(
                            f"'{source_name}' PT_LOAD[{idx}] has p_filesz (0x{p_filesz:x}) "
                            f"> p_memsz (0x{p_memsz:x})"
                        )
                    if p_filesz > 0:
                        _check_slice(data_len, p_offset, p_filesz, f"PT_LOAD[{idx}]")
                program_headers.append(
                    ProgramHeader(
                        index=idx,
                        p_type=p_type,
                        p_flags=p_flags,
                        p_offset=p_offset,
                        p_vaddr=p_vaddr,
                        p_paddr=p_paddr,
                        p_filesz=p_filesz,
                        p_memsz=p_memsz,
                        p_align=p_align,
                    )
                )

    # Resolve section names from shstrtab.
    shstrtab = b""
    if raw_sections and e_shstrndx != SHN_UNDEF:
        if e_shstrndx >= len(raw_sections):
            raise BinaryFormatError(
                f"'{source_name}' e_shstrndx={e_shstrndx} out of range "
                f"(section count={len(raw_sections)})"
            )
        str_sec = raw_sections[e_shstrndx]
        if str_sec[1] == SHT_NOBITS:
            raise BinaryFormatError(
                f"'{source_name}' shstrtab section {e_shstrndx} has SHT_NOBITS type"
            )
        shstrtab = data[str_sec[4] : str_sec[4] + str_sec[5]]

    sections: list[SectionHeader] = []
    for idx, fields in enumerate(raw_sections):
        (
            sh_name,
            sh_type,
            sh_flags,
            sh_addr,
            sh_offset,
            sh_size,
            sh_link,
            sh_info,
            sh_addralign,
            sh_entsize,
        ) = fields
        if shstrtab:
            name = _read_cstr(shstrtab, sh_name, f"section[{idx}].sh_name")
        else:
            name = ""
        sections.append(
            SectionHeader(
                index=idx,
                name=name,
                sh_name=sh_name,
                sh_type=sh_type,
                sh_flags=sh_flags,
                sh_addr=sh_addr,
                sh_offset=sh_offset,
                sh_size=sh_size,
                sh_link=sh_link,
                sh_info=sh_info,
                sh_addralign=sh_addralign,
                sh_entsize=sh_entsize,
            )
        )

    # Parse .symtab (SHT_SYMTAB).
    symbols: list[ElfSymbol] = []
    has_symtab = False
    sym_min_size = 16 if elf_class == ELFCLASS32 else 24
    sym_fmt = endian + ("IIIBBH" if elf_class == ELFCLASS32 else "IBBHQQ")

    for sec in sections:
        if sec.sh_type != SHT_SYMTAB:
            continue
        has_symtab = True
        if sec.sh_size == 0:
            continue
        if sec.sh_entsize < sym_min_size:
            raise BinaryFormatError(
                f"'{source_name}' symtab '{sec.name}' has invalid sh_entsize={sec.sh_entsize} "
                f"(< {sym_min_size})"
            )
        if sec.sh_size % sec.sh_entsize != 0:
            raise BinaryFormatError(
                f"'{source_name}' symtab '{sec.name}' sh_size={sec.sh_size} "
                f"is not a multiple of sh_entsize={sec.sh_entsize}"
            )
        if sec.sh_link >= len(sections):
            raise BinaryFormatError(
                f"'{source_name}' symtab '{sec.name}' sh_link={sec.sh_link} out of range"
            )
        str_sec = sections[sec.sh_link]
        if str_sec.is_nobits:
            raise BinaryFormatError(
                f"'{source_name}' symtab string table '{str_sec.name}' is SHT_NOBITS"
            )
        strtab = data[str_sec.sh_offset : str_sec.sh_offset + str_sec.sh_size]

        count = sec.sh_size // sec.sh_entsize
        for i in range(count):
            off = sec.sh_offset + i * sec.sh_entsize
            if elf_class == ELFCLASS32:
                st_name, st_value, st_size, st_info, _st_other, st_shndx = (
                    struct.unpack_from(sym_fmt, data, off)
                )
            else:
                st_name, st_info, _st_other, st_shndx, st_value, st_size = (
                    struct.unpack_from(sym_fmt, data, off)
                )
            # Skip STN_UNDEF (entry 0).
            if i == 0 and st_name == 0 and st_value == 0 and st_size == 0 and st_shndx == 0:
                continue
            sym_name = _read_cstr(strtab, st_name, f"symtab[{i}].st_name") if strtab else ""
            bind = st_info >> 4
            sym_type = st_info & 0xF
            if 0 < st_shndx < min(SHN_LORESERVE, len(sections)):
                sec_name = sections[st_shndx].name
            elif st_shndx == SHN_ABS:
                sec_name = "*ABS*"
            elif st_shndx == SHN_COMMON:
                sec_name = "*COM*"
            elif st_shndx == SHN_UNDEF:
                sec_name = "*UND*"
            else:
                sec_name = f"*SHN_{st_shndx}*"
            symbols.append(
                ElfSymbol(
                    name=sym_name,
                    bind=bind,
                    sym_type=sym_type,
                    value=st_value,
                    size=st_size,
                    shndx=st_shndx,
                    section_name=sec_name,
                )
            )
        break

    return ElfFile(
        elf_class=elf_class,
        endian=endian,
        e_type=e_type,
        e_machine=e_machine,
        e_entry=e_entry,
        e_flags=e_flags,
        program_headers=tuple(program_headers),
        sections=tuple(sections),
        symbols=tuple(symbols),
        has_symtab=has_symtab,
        raw=data,
    )


def _parse_gnu_build_id_in_buffer(
    buf: bytes, endian: str, align: int, start_offset: int = 0
) -> tuple[int, int] | None:
    """Parse ELF note stream in buf starting at start_offset.

    Returns (desc_offset_in_buf, desc_size) for NT_GNU_BUILD_ID or None.
    """
    hdr_fmt = endian + "III"
    pos = start_offset
    buf_len = len(buf)
    while pos + 12 <= buf_len:
        namesz, descsz, note_type = struct.unpack_from(hdr_fmt, buf, pos)
        if namesz == 0 and descsz == 0 and note_type == 0:
            break
        name_start = pos + 12
        name_end = name_start + namesz
        if name_end > buf_len:
            return None
        # Relative to the start of the current note entry, align header+name up.
        desc_rel = _align_up(12 + namesz, align)
        desc_start = pos + desc_rel
        desc_end = desc_start + descsz
        if desc_end > buf_len:
            return None
        name_bytes = buf[name_start:name_end]
        if note_type == NT_GNU_BUILD_ID and name_bytes == GNU_NOTE_NAME and descsz > 0:
            return (desc_start, descsz)
        next_rel = _align_up(desc_rel + descsz, align)
        if next_rel <= 0:
            return None
        pos += next_rel
    return None


def _scan_merged_gnu_build_id(
    buf: bytes, endian: str, align: int
) -> list[tuple[int, int]]:
    """Scan a merged section buffer for embedded GNU build-id notes."""
    matches: list[tuple[int, int]] = []
    hdr_fmt = endian + "III"
    search_pos = 0
    while True:
        idx = buf.find(GNU_NOTE_NAME, search_pos)
        if idx == -1:
            break
        search_pos = idx + 1
        note_pos = idx - 12
        if note_pos < 0 or (note_pos % 4) != 0:
            continue
        namesz, descsz, note_type = struct.unpack_from(hdr_fmt, buf, note_pos)
        if namesz != 4 or note_type != NT_GNU_BUILD_ID or not (1 <= descsz <= 64):
            continue
        desc_start = note_pos + _align_up(12 + namesz, align)
        if desc_start + descsz <= len(buf):
            matches.append((desc_start, descsz))
    return matches


def _make_build_id_info(
    elf: ElfFile, sec: SectionHeader, desc_offset: int, desc_size: int
) -> BuildIdInfo:
    file_offset = sec.sh_offset + desc_offset
    std_ehsize = elf_standard_ehsize(elf.elf_class)
    if file_offset < std_ehsize:
        raise BinaryFormatError(
            f"GNU build-id digest in section '{sec.name}' overlaps ELF header "
            f"(digest offset=0x{file_offset:x} < 0x{std_ehsize:x})"
        )
    vaddr = sec.sh_addr + desc_offset
    digest = elf.raw[file_offset : file_offset + desc_size]
    paddr_ranges = (
        elf.map_file_range_to_paddr(file_offset, vaddr, desc_size) if sec.is_alloc else ()
    )
    return BuildIdInfo(
        section_name=sec.name,
        section_index=sec.index,
        section_offset=desc_offset,
        file_offset=file_offset,
        vaddr=vaddr,
        size=desc_size,
        digest=digest,
        paddr_ranges=paddr_ranges,
    )


def find_build_id(
    elf: ElfFile,
    *,
    section_name: str | None = None,
    symbol_name: str | None = None,
) -> BuildIdInfo | None:
    """Locate GNU build-id descriptor bytes and physical load ranges in an ELF."""
    if symbol_name is not None:
        return _find_build_id_by_symbol(elf, symbol_name, section_name=section_name)

    if section_name is not None:
        matches = elf.sections_by_name(section_name)
        if not matches:
            raise BinaryFormatError(
                f"Specified build-id section '{section_name}' not found in ELF"
            )
        for sec in matches:
            if sec.is_nobits or sec.sh_size == 0:
                continue
            buf = elf.section_bytes(sec)
            align = 8 if (elf.elf_class == ELFCLASS64 and sec.sh_addralign == 8) else 4
            found = _parse_gnu_build_id_in_buffer(buf, elf.endian, align, start_offset=0)
            if found is not None:
                return _make_build_id_info(elf, sec, found[0], found[1])
            # Section may have .note.gnu.build-id merged at a non-zero offset.
            scanned = _scan_merged_gnu_build_id(buf, elf.endian, align)
            if len(scanned) == 1:
                return _make_build_id_info(elf, sec, scanned[0][0], scanned[0][1])
            if len(scanned) > 1:
                raise BinaryFormatError(
                    f"Multiple GNU build-id note candidates found in section '{section_name}'; "
                    "specify --build-id-symbol to disambiguate"
                )
        return None

    # Default search: .note.gnu.build-id first, then any SHT_NOTE section.
    candidates: list[SectionHeader] = []
    candidates.extend(elf.sections_by_name(".note.gnu.build-id"))
    for sec in elf.sections:
        if sec.sh_type == SHT_NOTE and sec not in candidates:
            candidates.append(sec)

    # Prefer SHF_ALLOC note sections when multiple exist.
    candidates.sort(key=lambda s: (0 if s.name == ".note.gnu.build-id" else 1, 0 if s.is_alloc else 1, s.index))

    for sec in candidates:
        if sec.is_nobits or sec.sh_size == 0:
            continue
        buf = elf.section_bytes(sec)
        align = 8 if (elf.elf_class == ELFCLASS64 and sec.sh_addralign == 8) else 4
        found = _parse_gnu_build_id_in_buffer(buf, elf.endian, align, start_offset=0)
        if found is not None:
            return _make_build_id_info(elf, sec, found[0], found[1])
    return None


def _find_build_id_by_symbol(
    elf: ElfFile, symbol_name: str, *, section_name: str | None = None
) -> BuildIdInfo:
    if not elf.has_symtab:
        raise BinaryFormatError(
            f"Cannot resolve --build-id-symbol '{symbol_name}': ELF has no .symtab"
        )
    matching = [sym for sym in elf.symbols if sym.name == symbol_name]
    if not matching:
        raise BinaryFormatError(
            f"Specified build-id symbol '{symbol_name}' not found in .symtab"
        )
    if len(matching) > 1 and section_name is not None:
        matching = [sym for sym in matching if sym.section_name == section_name]
    if not matching:
        raise BinaryFormatError(
            f"Specified build-id symbol '{symbol_name}' not found in section '{section_name}'"
        )
    if len(matching) > 1:
        raise BinaryFormatError(
            f"Symbol '{symbol_name}' is ambiguous ({len(matching)} matches); "
            "pass --build-id-section to narrow it"
        )

    sym = matching[0]
    if 0 < sym.shndx < min(SHN_LORESERVE, len(elf.sections)):
        sec = elf.sections[sym.shndx]
    elif sym.shndx == SHN_ABS:
        # Linker-defined absolute symbols carry no section index. Do not guess
        # between overlapping sections, even when one happens to contain a note.
        candidates = [
            s for s in elf.sections
            if s.is_alloc and not s.is_nobits
            and s.sh_addr <= sym.value < s.sh_addr + s.sh_size
        ]
        if len(candidates) != 1:
            raise BinaryFormatError(
                f"Absolute build-id symbol '{symbol_name}' must map to exactly one allocated section"
            )
        sec = candidates[0]
    else:
        raise BinaryFormatError(
            f"Build-id symbol '{symbol_name}' is undefined or has invalid section index {sym.shndx}"
        )

    if sec.sh_type not in (SHT_NOTE, SHT_PROGBITS) or sec.sh_flags & SHF_EXECINSTR:
        raise BinaryFormatError(
            f"Build-id symbol '{symbol_name}' requires a non-executable NOTE or PROGBITS section"
        )
    if section_name is not None and sec.name != section_name:
        raise BinaryFormatError(
            f"Build-id symbol '{symbol_name}' is in section '{sec.name}', "
            f"not requested section '{section_name}'"
        )

    rel_offset = sym.value - sec.sh_addr
    if rel_offset < 0 or rel_offset >= sec.sh_size:
        raise BinaryFormatError(
            f"Build-id symbol '{symbol_name}' offset 0x{rel_offset:x} is outside "
            f"section '{sec.name}' (size 0x{sec.sh_size:x})"
        )

    buf = elf.section_bytes(sec)
    # A GNU note has a 12-byte header and a 4-byte owner at either alignment.
    # Require the symbol to point exactly at the header or descriptor. A size
    # alone cannot distinguish arbitrary firmware data from a build-id digest.
    prefix_size = 12 + len(GNU_NOTE_NAME)
    matches = []
    for pos in (rel_offset, rel_offset - prefix_size):
        desc = pos + prefix_size
        if pos < 0 or desc > len(buf) or buf[pos + 12 : desc] != GNU_NOTE_NAME:
            continue
        namesz, size, kind = struct.unpack_from(elf.endian + "III", buf, pos)
        if namesz != len(GNU_NOTE_NAME) or kind != NT_GNU_BUILD_ID:
            continue
        if not size or desc + size > len(buf):
            continue
        if rel_offset == desc and sym.size not in (0, size):
            continue
        matches.append((desc, size))
    if len(matches) == 1:
        return _make_build_id_info(elf, sec, *matches[0])

    raise BinaryFormatError(
        f"Build-id symbol '{symbol_name}' at '{sec.name}+0x{rel_offset:x}' does not point "
        "to a unique GNU build-id note header or its exact digest"
    )
