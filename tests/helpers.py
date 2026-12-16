"""Synthetic ELF32/ELF64, Intel HEX, and linker map factories for baregate tests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import struct
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


@dataclass
class SynthSection:
    name: str
    sh_type: int
    sh_flags: int
    vaddr: int
    data: bytes = b""
    size_override: int | None = None
    lma: int | None = None
    align: int = 4
    in_load: bool = True


@dataclass
class SynthSymbol:
    name: str
    bind: int
    sym_type: int
    value: int
    size: int
    section_name: str | None = None
    shndx_override: int | None = None


def build_gnu_build_id_note(digest: bytes, endian: str = "<", align: int = 4) -> bytes:
    """Build a GNU NT_GNU_BUILD_ID note payload with 4- or 8-byte alignment."""
    hdr = struct.pack(endian + "III", 4, len(digest), 3) + b"GNU\x00"
    if align > 1:
        pad1 = (-len(hdr)) % align
        hdr += b"\x00" * pad1
    out = hdr + digest
    if align > 1:
        pad2 = (-len(out)) % align
        out += b"\x00" * pad2
    return out


def build_synthetic_elf(
    *,
    bits: int = 32,
    endian: str = "<",
    e_machine: int = 40,
    e_entry: int = 0x08000000,
    sections: list[SynthSection],
    symbols: list[SynthSymbol] | None = None,
    include_symtab: bool = True,
) -> bytes:
    """Construct a valid ELF32 or ELF64 (LE or BE) image for unit testing."""
    assert bits in (32, 64)
    assert endian in ("<", ">")

    eh_size = 52 if bits == 32 else 64
    ph_size = 32 if bits == 32 else 56
    sh_size = 40 if bits == 32 else 64
    sym_size = 16 if bits == 32 else 24

    # Assign section indices (1..N for user sections).
    sec_index_by_name: dict[str, int] = {}
    for idx, s in enumerate(sections, start=1):
        sec_index_by_name.setdefault(s.name, idx)

    # Build shstrtab.
    shstrtab = bytearray(b"\x00")
    sh_name_offs: dict[str, int] = {"": 0}
    extra_names = [".symtab", ".strtab", ".shstrtab"] if include_symtab else [".shstrtab"]
    for name in [s.name for s in sections] + extra_names:
        if name not in sh_name_offs:
            sh_name_offs[name] = len(shstrtab)
            shstrtab.extend(name.encode("utf-8") + b"\x00")

    # Build .symtab and .strtab if requested.
    symtab_bytes = b""
    strtab_bytes = bytearray(b"\x00")
    if include_symtab:
        sym_entries: list[bytes] = []
        # STN_UNDEF
        if bits == 32:
            sym_entries.append(struct.pack(endian + "IIIBBH", 0, 0, 0, 0, 0, 0))
        else:
            sym_entries.append(struct.pack(endian + "IBBHQQ", 0, 0, 0, 0, 0, 0))

        for sym in (symbols or []):
            name_off = len(strtab_bytes)
            strtab_bytes.extend(sym.name.encode("utf-8") + b"\x00")
            st_info = ((sym.bind & 0xF) << 4) | (sym.sym_type & 0xF)
            if sym.shndx_override is not None:
                shndx = sym.shndx_override
            elif sym.section_name is None:
                shndx = 0
            elif sym.section_name == "*ABS*":
                shndx = 0xFFF1
            else:
                shndx = sec_index_by_name[sym.section_name]
            if bits == 32:
                sym_entries.append(
                    struct.pack(endian + "IIIBBH", name_off, sym.value, sym.size, st_info, 0, shndx)
                )
            else:
                sym_entries.append(
                    struct.pack(endian + "IBBHQQ", name_off, st_info, 0, shndx, sym.value, sym.size)
                )
        symtab_bytes = b"".join(sym_entries)

    load_secs = [s for s in sections if s.in_load and (s.sh_flags & 0x2)]
    phnum = len(load_secs)
    phoff = eh_size if phnum > 0 else 0

    cursor = eh_size + phnum * ph_size
    cursor = (cursor + 15) & ~15

    blob = bytearray(cursor)
    sec_file_offs: list[int] = []
    sec_sizes: list[int] = []

    for s in sections:
        size = s.size_override if s.size_override is not None else len(s.data)
        sec_sizes.append(size)
        if s.sh_type == 8:  # SHT_NOBITS
            sec_file_offs.append(len(blob))
        else:
            pad = (-len(blob)) % max(1, s.align)
            blob.extend(b"\x00" * pad)
            sec_file_offs.append(len(blob))
            blob.extend(s.data)

    symtab_off = 0
    strtab_off = 0
    if include_symtab:
        pad = (-len(blob)) % 8
        blob.extend(b"\x00" * pad)
        symtab_off = len(blob)
        blob.extend(symtab_bytes)
        strtab_off = len(blob)
        blob.extend(strtab_bytes)

    shstrtab_off = len(blob)
    blob.extend(shstrtab)

    pad = (-len(blob)) % 8
    blob.extend(b"\x00" * pad)
    shoff = len(blob)

    # Program headers (one PT_LOAD per loadable section).
    ph_bytes = bytearray()
    for s, foff, sz in zip(sections, sec_file_offs, sec_sizes):
        if not (s.in_load and (s.sh_flags & 0x2)):
            continue
        p_filesz = 0 if s.sh_type == 8 else sz
        p_memsz = sz
        p_paddr = s.lma if s.lma is not None else s.vaddr
        p_flags = 4 | (2 if (s.sh_flags & 1) else 0) | (1 if (s.sh_flags & 4) else 0)
        if bits == 32:
            ph_bytes.extend(
                struct.pack(
                    endian + "IIIIIIII",
                    1,
                    foff,
                    s.vaddr,
                    p_paddr,
                    p_filesz,
                    p_memsz,
                    p_flags,
                    max(1, s.align),
                )
            )
        else:
            ph_bytes.extend(
                struct.pack(
                    endian + "IIQQQQQQ",
                    1,
                    p_flags,
                    foff,
                    s.vaddr,
                    p_paddr,
                    p_filesz,
                    p_memsz,
                    max(1, s.align),
                )
            )

    def pack_shdr(
        name_off: int,
        sh_type: int,
        sh_flags: int,
        sh_addr: int,
        sh_offset: int,
        sh_sz: int,
        sh_link: int,
        sh_info: int,
        sh_align: int,
        sh_entsize: int,
    ) -> bytes:
        fmt = endian + ("IIIIIIIIII" if bits == 32 else "IIQQQQIIQQ")
        return struct.pack(
            fmt,
            name_off,
            sh_type,
            sh_flags,
            sh_addr,
            sh_offset,
            sh_sz,
            sh_link,
            sh_info,
            sh_align,
            sh_entsize,
        )

    sh_entries: list[bytes] = [pack_shdr(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]
    for s, foff, sz in zip(sections, sec_file_offs, sec_sizes):
        sh_entries.append(
            pack_shdr(
                sh_name_offs[s.name],
                s.sh_type,
                s.sh_flags,
                s.vaddr,
                foff,
                sz,
                0,
                0,
                s.align,
                0,
            )
        )

    if include_symtab:
        strtab_idx = len(sh_entries) + 1
        sh_entries.append(
            pack_shdr(
                sh_name_offs[".symtab"],
                2,
                0,
                0,
                symtab_off,
                len(symtab_bytes),
                strtab_idx,
                1,
                8 if bits == 64 else 4,
                sym_size,
            )
        )
        sh_entries.append(
            pack_shdr(
                sh_name_offs[".strtab"],
                3,
                0,
                0,
                strtab_off,
                len(strtab_bytes),
                0,
                0,
                1,
                0,
            )
        )

    shstrndx = len(sh_entries)
    sh_entries.append(
        pack_shdr(
            sh_name_offs[".shstrtab"],
            3,
            0,
            0,
            shstrtab_off,
            len(shstrtab),
            0,
            0,
            1,
            0,
        )
    )

    shnum = len(sh_entries)
    blob.extend(b"".join(sh_entries))

    ei_class = 1 if bits == 32 else 2
    ei_data = 1 if endian == "<" else 2
    ident = b"\x7fELF" + bytes([ei_class, ei_data, 1]) + b"\x00" * 9
    eh_fmt = endian + ("HHIIIIIHHHHHH" if bits == 32 else "HHIQQQIHHHHHH")
    ehdr = ident + struct.pack(
        eh_fmt,
        2,
        e_machine,
        1,
        e_entry,
        phoff,
        shoff,
        0,
        eh_size,
        ph_size,
        phnum,
        sh_size,
        shnum,
        shstrndx,
    )
    blob[0:eh_size] = ehdr
    if phnum > 0:
        blob[phoff : phoff + len(ph_bytes)] = ph_bytes
    return bytes(blob)


def ihex_record(addr: int, rec_type: int, payload: bytes) -> str:
    body = bytes([len(payload), (addr >> 8) & 0xFF, addr & 0xFF, rec_type]) + payload
    checksum = (-sum(body)) & 0xFF
    return ":" + body.hex().upper() + f"{checksum:02X}"


def build_ihex(
    chunks: list[tuple[int, bytes]],
    *,
    start_linear: int | None = None,
    start_segment: tuple[int, int] | None = None,
    use_segment_records: bool = False,
) -> str:
    lines: list[str] = []
    cur_base: int | None = None
    for base_addr, data in chunks:
        pos = 0
        while pos < len(data):
            addr = base_addr + pos
            if use_segment_records:
                seg = (addr >> 4) & 0xF000
                if seg != cur_base:
                    lines.append(ihex_record(0, 0x02, struct.pack(">H", seg)))
                    cur_base = seg
                off = addr - (seg << 4)
                chunk_len = min(16, len(data) - pos, 0x10000 - off)
                lines.append(ihex_record(off, 0x00, data[pos : pos + chunk_len]))
            else:
                upper = (addr >> 16) & 0xFFFF
                if upper != cur_base:
                    lines.append(ihex_record(0, 0x04, struct.pack(">H", upper)))
                    cur_base = upper
                off = addr & 0xFFFF
                chunk_len = min(16, len(data) - pos, 0x10000 - off)
                lines.append(ihex_record(off, 0x00, data[pos : pos + chunk_len]))
            pos += chunk_len
    if start_segment is not None:
        lines.append(
            ihex_record(0, 0x03, struct.pack(">HH", start_segment[0], start_segment[1]))
        )
    if start_linear is not None:
        lines.append(ihex_record(0, 0x05, struct.pack(">I", start_linear)))
    lines.append(ihex_record(0, 0x01, b""))
    return "\n".join(lines) + "\n"
