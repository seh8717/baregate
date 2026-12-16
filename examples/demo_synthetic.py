"""Zero-external-tool synthetic demonstration of baregate parity and check.

Generates a temporary baseline and refactored ELF32 + Intel HEX + GNU ld .map
pair (with differing GNU build-id digests and a renamed local static symbol),
plus sample bare-metal C files, executes baregate CLI commands, prints concise
output, and removes all temporary files automatically.
"""

from __future__ import annotations

import io
from pathlib import Path
import struct
import sys
import tempfile
import time
from contextlib import redirect_stderr, redirect_stdout

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from baregate.cli import main as baregate_main  # noqa: E402


def _ihex_record(addr: int, rec_type: int, payload: bytes) -> str:
    body = bytes([len(payload), (addr >> 8) & 0xFF, addr & 0xFF, rec_type]) + payload
    checksum = (-sum(body)) & 0xFF
    return ":" + body.hex().upper() + f"{checksum:02X}"


def _build_ihex(chunks: list[tuple[int, bytes]], start_linear: int) -> str:
    lines: list[str] = []
    cur_upper: int | None = None
    for base_addr, data in sorted(chunks):
        pos = 0
        while pos < len(data):
            addr = base_addr + pos
            upper = (addr >> 16) & 0xFFFF
            if upper != cur_upper:
                lines.append(_ihex_record(0, 0x04, struct.pack(">H", upper)))
                cur_upper = upper
            chunk_len = min(16, len(data) - pos, 0x10000 - (addr & 0xFFFF))
            lines.append(_ihex_record(addr & 0xFFFF, 0x00, data[pos : pos + chunk_len]))
            pos += chunk_len
    lines.append(_ihex_record(0, 0x05, struct.pack(">I", start_linear)))
    lines.append(_ihex_record(0, 0x01, b""))
    return "\n".join(lines) + "\n"


def _build_synthetic_elf32(
    *,
    text_bytes: bytes,
    data_bytes: bytes,
    build_id: bytes,
    local_helper_name: str,
) -> bytes:
    """Build a minimal valid ELF32-LE firmware image with VMA != LMA .data."""
    text_vaddr = 0x08000000
    note_vaddr = 0x08000100
    data_lma = 0x08000200
    data_vaddr = 0x20000000
    bss_vaddr = 0x20000020

    note_bytes = struct.pack("<III", 4, len(build_id), 3) + b"GNU\x00" + build_id

    # String tables
    shstr_entries = [
        b"",
        b".text",
        b".note.gnu.build-id",
        b".data",
        b".bss",
        b".symtab",
        b".strtab",
        b".shstrtab",
    ]
    shstr_offsets: dict[bytes, int] = {}
    shstrtab = bytearray()
    for name in shstr_entries:
        shstr_offsets[name] = len(shstrtab)
        shstrtab.extend(name + b"\x00")

    str_entries = [b"", b"reset_handler", local_helper_name.encode("ascii"), b"g_state"]
    str_offsets: dict[bytes, int] = {}
    strtab = bytearray()
    for name in str_entries:
        str_offsets[name] = len(strtab)
        strtab.extend(name + b"\x00")

    # Symbol table: STN_UNDEF, local helper, global reset_handler, global g_state
    symtab = b"".join(
        [
            struct.pack("<IIIBBH", 0, 0, 0, 0, 0, 0),
            struct.pack(
                "<IIIBBH",
                str_offsets[local_helper_name.encode("ascii")],
                text_vaddr + 0x10,
                0x10,
                (0 << 4) | 2,  # STB_LOCAL | STT_FUNC
                0,
                1,
            ),
            struct.pack(
                "<IIIBBH",
                str_offsets[b"reset_handler"],
                text_vaddr,
                0x10,
                (1 << 4) | 2,  # STB_GLOBAL | STT_FUNC
                0,
                1,
            ),
            struct.pack(
                "<IIIBBH",
                str_offsets[b"g_state"],
                data_vaddr,
                len(data_bytes),
                (1 << 4) | 1,  # STB_GLOBAL | STT_OBJECT
                0,
                3,
            ),
        ]
    )

    # File layout: ELF header (52) + 3 Phdrs (96) = 148 -> pad to 0x100
    text_off = 0x100
    note_off = 0x200
    data_off = 0x300
    symtab_off = 0x400
    strtab_off = symtab_off + len(symtab)
    shstrtab_off = strtab_off + len(strtab)
    shdr_off = (shstrtab_off + len(shstrtab) + 3) & ~3

    # 3 PT_LOAD segments: .text, .note.gnu.build-id, .data+.bss (VMA != LMA)
    phdrs = b"".join(
        [
            struct.pack("<IIIIIIII", 1, text_off, text_vaddr, text_vaddr, len(text_bytes), len(text_bytes), 5, 4),
            struct.pack("<IIIIIIII", 1, note_off, note_vaddr, note_vaddr, len(note_bytes), len(note_bytes), 4, 4),
            struct.pack("<IIIIIIII", 1, data_off, data_vaddr, data_lma, len(data_bytes), 0x30, 6, 4),
        ]
    )

    shdrs = b"".join(
        [
            struct.pack("<IIIIIIIIII", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            struct.pack("<IIIIIIIIII", shstr_offsets[b".text"], 1, 0x6, text_vaddr, text_off, len(text_bytes), 0, 0, 4, 0),
            struct.pack("<IIIIIIIIII", shstr_offsets[b".note.gnu.build-id"], 7, 0x2, note_vaddr, note_off, len(note_bytes), 0, 0, 4, 0),
            struct.pack("<IIIIIIIIII", shstr_offsets[b".data"], 1, 0x3, data_vaddr, data_off, len(data_bytes), 0, 0, 4, 0),
            struct.pack("<IIIIIIIIII", shstr_offsets[b".bss"], 8, 0x3, bss_vaddr, data_off + len(data_bytes), 0x10, 0, 0, 4, 0),
            struct.pack("<IIIIIIIIII", shstr_offsets[b".symtab"], 2, 0, 0, symtab_off, len(symtab), 6, 2, 4, 16),
            struct.pack("<IIIIIIIIII", shstr_offsets[b".strtab"], 3, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0),
            struct.pack("<IIIIIIIIII", shstr_offsets[b".shstrtab"], 3, 0, 0, shstrtab_off, len(shstrtab), 0, 0, 1, 0),
        ]
    )

    ehdr = (
        b"\x7fELF\x01\x01\x01" + b"\x00" * 9
        + struct.pack(
            "<HHIIIIIHHHHHH",
            2,  # ET_EXEC
            40,  # EM_ARM
            1,  # EV_CURRENT
            text_vaddr,
            52,
            shdr_off,
            0,
            52,
            32,
            3,
            40,
            8,
            7,
        )
    )

    buf = bytearray(shdr_off + len(shdrs))
    buf[0 : len(ehdr)] = ehdr
    buf[52 : 52 + len(phdrs)] = phdrs
    buf[text_off : text_off + len(text_bytes)] = text_bytes
    buf[note_off : note_off + len(note_bytes)] = note_bytes
    buf[data_off : data_off + len(data_bytes)] = data_bytes
    buf[symtab_off : symtab_off + len(symtab)] = symtab
    buf[strtab_off : strtab_off + len(strtab)] = strtab
    buf[shstrtab_off : shstrtab_off + len(shstrtab)] = shstrtab
    buf[shdr_off : shdr_off + len(shdrs)] = shdrs
    return bytes(buf)


def _build_gnu_map(debug_info_size: int) -> str:
    return (
        "Archive member included to satisfy reference by file (symbol)\n\n"
        "Linker script and memory map\n\n"
        ".text           0x08000000       0x20\n"
        " .text.reset    0x08000000       0x20 startup.o\n"
        ".note.gnu.build-id\n"
        "                0x08000100       0x24\n"
        ".data           0x20000000       0x10 load address 0x08000200\n"
        ".bss            0x20000020       0x10\n"
        f".debug_info     0x00000000     0x{debug_info_size:x}\n"
    )


def _run_cli(args: list[str]) -> tuple[int, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = baregate_main(args)
    combined = out.getvalue() + err.getvalue()
    return rc, combined.strip()


def main() -> int:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="baregate_demo_") as tmp:
        root = Path(tmp)
        text = bytes(range(0x20))
        data = bytes(range(0xA0, 0xB0))
        ref_bid = bytes.fromhex("11" * 20)
        cand_bid = bytes.fromhex("22" * 20)

        ref_elf = root / "ref.elf"
        cand_elf = root / "cand.elf"
        mut_elf = root / "mutated.elf"

        ref_elf.write_bytes(
            _build_synthetic_elf32(
                text_bytes=text,
                data_bytes=data,
                build_id=ref_bid,
                local_helper_name="calc_crc_v1",
            )
        )
        cand_elf.write_bytes(
            _build_synthetic_elf32(
                text_bytes=text,
                data_bytes=data,
                build_id=cand_bid,
                local_helper_name="calc_crc_v2",
            )
        )
        mutated_text = bytearray(text)
        mutated_text[7] ^= 0xFF
        mut_elf.write_bytes(
            _build_synthetic_elf32(
                text_bytes=bytes(mutated_text),
                data_bytes=data,
                build_id=cand_bid,
                local_helper_name="calc_crc_v2",
            )
        )

        ref_note = struct.pack("<III", 4, len(ref_bid), 3) + b"GNU\x00" + ref_bid
        cand_note = struct.pack("<III", 4, len(cand_bid), 3) + b"GNU\x00" + cand_bid
        ref_hex = root / "ref.hex"
        cand_hex = root / "cand.hex"
        ref_hex.write_text(
            _build_ihex([(0x08000000, text), (0x08000100, ref_note), (0x08000200, data)], 0x08000000),
            encoding="ascii",
        )
        cand_hex.write_text(
            _build_ihex([(0x08000000, text), (0x08000100, cand_note), (0x08000200, data)], 0x08000000),
            encoding="ascii",
        )

        ref_map = root / "ref.map"
        cand_map = root / "cand.map"
        ref_map.write_text(_build_gnu_map(0x120), encoding="utf-8")
        cand_map.write_text(_build_gnu_map(0x148), encoding="utf-8")

        rc1, out1 = _run_cli(
            [
                "parity",
                "--ref-elf", str(ref_elf),
                "--cand-elf", str(cand_elf),
                "--ref-hex", str(ref_hex),
                "--cand-hex", str(cand_hex),
                "--ref-map", str(ref_map),
                "--cand-map", str(cand_map),
            ]
        )
        assert rc1 == 0, f"Expected parity pass (0), got {rc1}:\n{out1}"

        rc2, out2 = _run_cli(
            ["parity", "--allow-partial", "--ref-elf", str(ref_elf), "--cand-elf", str(mut_elf)]
        )
        assert rc2 == 1, f"Expected parity fail (1) on 1-byte mutation, got {rc2}:\n{out2}"

        # Synthetic bare-metal C check: clean vs violating file.
        clean_dir = root / "clean_src"
        clean_dir.mkdir()
        (clean_dir / "memmap.h").write_text(
            '#define RAMFUNC __attribute__((section(".ramfunc")))\n',
            encoding="utf-8",
        )
        (clean_dir / "ctrl.c").write_text(
            "int step_loop(int mode, float x) {\n"
            "    float y = x * 0.5f;\n"
            "    if (mode == 0) {\n"
            "        goto done;\n"
            "    } else if (mode == 1) {\n"
            "        y += 1.0f;\n"
            "    } else {\n"
            "        y = 0.0f;\n"
            "    }\n"
            "    switch (mode) {\n"
            "        case 0: break;\n"
            "        default: break;\n"
            "    }\n"
            "done:\n"
            "    return (int)y;\n"
            "}\n",
            encoding="utf-8",
        )
        config = root / "baregate.json"
        config.write_text(
            '{"paths":["clean_src"],"section_guard":{"allowed_headers":["clean_src/memmap.h"]}}',
            encoding="utf-8",
        )
        rc3, out3 = _run_cli(["check", "--config", str(config), "--fail-on-literals"])
        assert rc3 == 0, f"Expected clean C check pass (0), got {rc3}:\n{out3}"

        bad_file = root / "violations.c"
        bad_file.write_text(
            '__attribute__((section(".ramfunc")))\n'
            "int bad_fn(int mode) {\n"
            "    double acc = 0.25;\n"
            "    if (mode == 1) {\n"
            "        acc += 1.0f;\n"
            "    } else if (mode == 2) {\n"
            "        acc += 2.0f;\n"
            "    }\n"
            "    switch (mode) {\n"
            "        case 1: break;\n"
            "    }\n"
            "    return (int)acc;\n"
            "}\n",
            encoding="utf-8",
        )
        rc4, out4 = _run_cli(["check", str(bad_file), "--fail-on-literals"])
        assert rc4 == 1, f"Expected violation check fail (1), got {rc4}:\n{out4}"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print("=== 1. Parity (refactored build-id + local rename + .debug_info drift) ===")
    print(out1)
    print("\n=== 2. Parity (1-byte flash mutation) ===")
    print(out2)
    print("\n=== 3. Check (clean bare-metal C) ===")
    print(out3)
    print("\n=== 4. Check (policy violations) ===")
    print(out4)
    print(f"\nDemo completed cleanly in {elapsed_ms:.1f} ms (temp dir cleaned).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
