"""Tests for ignoring ELF header section-table locator fields in PT_LOAD parity."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

from baregate.cli import main as baregate_main  # noqa: E402
from baregate.elf import (  # noqa: E402
    PT_LOAD,
    SHF_ALLOC,
    SHF_EXECINSTR,
    SHT_NOTE,
    SHT_PROGBITS,
    STB_GLOBAL,
    STB_LOCAL,
    STT_FUNC,
    STT_OBJECT,
    parse_elf_bytes,
)
from baregate.errors import BinaryFormatError  # noqa: E402
from baregate.parity import run_parity  # noqa: E402


def _invoke_cli(args: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = baregate_main(args)
    return rc, out.getvalue(), err.getvalue()


def _shdr_offsets(bits: int) -> tuple[int, int, int, int]:
    """Return (eh_size, e_shoff_off, e_shnum_off, e_shstrndx_off)."""
    if bits == 32:
        return (52, 32, 48, 50)
    return (64, 40, 60, 62)


class TestElfHeaderLoadParity(unittest.TestCase):
    def _base_sections(
        self,
        *,
        endian: str = "<",
        with_build_id: bool = True,
        bid: bytes = bytes.fromhex("11" * 20),
        extra: list[helpers.SynthSection] | None = None,
    ) -> list[helpers.SynthSection]:
        sections = [
            helpers.SynthSection(
                ".text",
                SHT_PROGBITS,
                SHF_ALLOC | SHF_EXECINSTR,
                0x08000200,
                bytes(range(32)),
                align=16,
            ),
        ]
        if with_build_id:
            note = helpers.build_gnu_build_id_note(bid, endian=endian)
            sections.append(
                helpers.SynthSection(
                    ".note.gnu.build-id",
                    SHT_NOTE,
                    SHF_ALLOC,
                    0x08000300,
                    note,
                    align=8,
                )
            )
        if extra:
            sections.extend(extra)
        return sections

    def test_each_shdr_field_pass_and_info_all_variants(self) -> None:
        """PASS + INFO for e_shoff, e_shnum, e_shstrndx individually and combined."""
        for bits in (32, 64):
            for endian in ("<", ">"):
                for no_build_id in (False, True):
                    with self.subTest(bits=bits, endian=endian, no_build_id=no_build_id):
                        with tempfile.TemporaryDirectory(prefix="bg_ehdr_") as td:
                            tmp = Path(td)
                            ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
                            with_bid = not no_build_id
                            ref_secs = self._base_sections(
                                endian=endian,
                                with_build_id=with_bid,
                                bid=bytes.fromhex("11" * 20),
                            )
                            cand_secs = self._base_sections(
                                endian=endian,
                                with_build_id=with_bid,
                                bid=bytes.fromhex("22" * 20),
                            )
                            ref_syms = [
                                helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000200, 16, ".text"),
                                helpers.SynthSymbol("helper_v1", STB_LOCAL, STT_FUNC, 0x08000210, 16, ".text"),
                            ]
                            cand_syms = [
                                helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000200, 16, ".text"),
                                helpers.SynthSymbol(
                                    "helper_renamed_longer_name_v2",
                                    STB_LOCAL,
                                    STT_FUNC,
                                    0x08000210,
                                    16,
                                    ".text",
                                ),
                            ]

                            # 1. e_shoff only (local symbol rename grows .strtab -> shifts e_shoff).
                            ref_bytes = helpers.build_synthetic_elf(
                                bits=bits,
                                endian=endian,
                                e_entry=0x08000200,
                                sections=ref_secs,
                                symbols=ref_syms,
                                load_header=True,
                            )
                            cand_bytes = helpers.build_synthetic_elf(
                                bits=bits,
                                endian=endian,
                                e_entry=0x08000200,
                                sections=cand_secs,
                                symbols=cand_syms,
                                load_header=True,
                            )
                            ref_p.write_bytes(ref_bytes)
                            cand_p.write_bytes(cand_bytes)
                            rep = run_parity(
                                allow_partial=True,
                                ref_elf_path=ref_p,
                                cand_elf_path=cand_p,
                                no_build_id=no_build_id,
                            )
                            self.assertTrue(rep.passed, rep.format_text())
                            self.assertEqual(rep.exit_code, 0)
                            eh_infos = [
                                f for f in rep.findings if f.code == "LOAD_ELF_HEADER_SHDR_IGNORED"
                            ]
                            self.assertEqual(len(eh_infos), 1, rep.format_text())
                            info = eh_infos[0]
                            self.assertEqual((info.category, info.severity), ("elf", "INFO"))
                            self.assertEqual(list(info.details["fields"]), ["e_shoff"])
                            self.assertEqual(info.details["segments"], [0])
                            ref_shoff = info.details["fields"]["e_shoff"]["ref"]
                            cand_shoff = info.details["fields"]["e_shoff"]["cand"]
                            self.assertNotEqual(ref_shoff, cand_shoff)
                            text = rep.format_text()
                            self.assertIn("[INFO] (elf/LOAD_ELF_HEADER_SHDR_IGNORED)", text)
                            self.assertIn(f"e_shoff 0x{ref_shoff:X} -> 0x{cand_shoff:X}", text)

                            # 2. e_shnum only (same e_shoff and e_shstrndx, trailing null shdr).
                            ref_bytes = helpers.build_synthetic_elf(
                                bits=bits,
                                endian=endian,
                                e_entry=0x08000200,
                                sections=ref_secs,
                                symbols=ref_syms,
                                load_header=True,
                                shoff_override=0x400,
                                trailing_shdrs=0,
                            )
                            cand_bytes = helpers.build_synthetic_elf(
                                bits=bits,
                                endian=endian,
                                e_entry=0x08000200,
                                sections=cand_secs,
                                symbols=ref_syms,
                                load_header=True,
                                shoff_override=0x400,
                                trailing_shdrs=1,
                            )
                            ref_p.write_bytes(ref_bytes)
                            cand_p.write_bytes(cand_bytes)
                            rep = run_parity(
                                allow_partial=True,
                                ref_elf_path=ref_p,
                                cand_elf_path=cand_p,
                                no_build_id=no_build_id,
                            )
                            self.assertTrue(rep.passed, rep.format_text())
                            eh_infos = [
                                f for f in rep.findings if f.code == "LOAD_ELF_HEADER_SHDR_IGNORED"
                            ]
                            self.assertEqual(len(eh_infos), 1)
                            self.assertEqual(list(eh_infos[0].details["fields"]), ["e_shnum"])
                            r_num = eh_infos[0].details["fields"]["e_shnum"]["ref"]
                            c_num = eh_infos[0].details["fields"]["e_shnum"]["cand"]
                            self.assertEqual(c_num, r_num + 1)
                            self.assertIn(f"e_shnum {r_num} -> {c_num}", rep.format_text())

                            # 3. e_shstrndx only (same e_shoff and e_shnum, second .shstrtab).
                            ref_bytes = helpers.build_synthetic_elf(
                                bits=bits,
                                endian=endian,
                                e_entry=0x08000200,
                                sections=ref_secs,
                                symbols=ref_syms,
                                load_header=True,
                                shoff_override=0x480,
                                duplicate_shstrtab=True,
                                use_second_shstrtab=False,
                            )
                            cand_bytes = helpers.build_synthetic_elf(
                                bits=bits,
                                endian=endian,
                                e_entry=0x08000200,
                                sections=cand_secs,
                                symbols=ref_syms,
                                load_header=True,
                                shoff_override=0x480,
                                duplicate_shstrtab=True,
                                use_second_shstrtab=True,
                            )
                            ref_p.write_bytes(ref_bytes)
                            cand_p.write_bytes(cand_bytes)
                            rep = run_parity(
                                allow_partial=True,
                                ref_elf_path=ref_p,
                                cand_elf_path=cand_p,
                                no_build_id=no_build_id,
                            )
                            self.assertTrue(rep.passed, rep.format_text())
                            eh_infos = [
                                f for f in rep.findings if f.code == "LOAD_ELF_HEADER_SHDR_IGNORED"
                            ]
                            self.assertEqual(len(eh_infos), 1)
                            self.assertEqual(list(eh_infos[0].details["fields"]), ["e_shstrndx"])
                            r_idx = eh_infos[0].details["fields"]["e_shstrndx"]["ref"]
                            c_idx = eh_infos[0].details["fields"]["e_shstrndx"]["cand"]
                            self.assertEqual(c_idx, r_idx + 1)
                            self.assertIn(f"e_shstrndx {r_idx} -> {c_idx}", rep.format_text())

                            # 4. All three together (debug section removed -> e_shoff, e_shnum, e_shstrndx).
                            dbg = helpers.SynthSection(
                                ".debug_info", SHT_PROGBITS, 0, 0, b"\x55" * 40, in_load=False, align=1
                            )
                            ref_bytes = helpers.build_synthetic_elf(
                                bits=bits,
                                endian=endian,
                                e_entry=0x08000200,
                                sections=self._base_sections(
                                    endian=endian,
                                    with_build_id=with_bid,
                                    bid=bytes.fromhex("11" * 20),
                                    extra=[dbg],
                                ),
                                symbols=ref_syms,
                                load_header=True,
                            )
                            cand_bytes = helpers.build_synthetic_elf(
                                bits=bits,
                                endian=endian,
                                e_entry=0x08000200,
                                sections=cand_secs,
                                symbols=ref_syms,
                                load_header=True,
                            )
                            ref_p.write_bytes(ref_bytes)
                            cand_p.write_bytes(cand_bytes)
                            cli_args = [
                                "parity",
                                "--allow-partial",
                                "--ref-elf",
                                str(ref_p),
                                "--cand-elf",
                                str(cand_p),
                                "--format",
                                "json",
                            ]
                            if no_build_id:
                                cli_args.append("--no-build-id")
                            rc, out, err = _invoke_cli(cli_args)
                            self.assertEqual(rc, 0, err)
                            payload = json.loads(out)
                            self.assertEqual(payload["status"], "pass")
                            json_infos = [
                                f
                                for f in payload["findings"]
                                if f["code"] == "LOAD_ELF_HEADER_SHDR_IGNORED"
                            ]
                            self.assertEqual(len(json_infos), 1)
                            fjson = json_infos[0]
                            self.assertEqual(fjson["category"], "elf")
                            self.assertEqual(fjson["severity"], "INFO")
                            self.assertEqual(
                                list(fjson["details"]["fields"]),
                                ["e_shoff", "e_shnum", "e_shstrndx"],
                            )
                            for fname in ("e_shoff", "e_shnum", "e_shstrndx"):
                                fpair = fjson["details"]["fields"][fname]
                                self.assertNotEqual(fpair["ref"], fpair["cand"])

    def test_identical_loaded_header_emits_no_info(self) -> None:
        """When loaded ELF header shdr fields do not differ, no INFO finding is emitted."""
        with tempfile.TemporaryDirectory(prefix="bg_ehdr_same_") as td:
            tmp = Path(td)
            ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
            ref_p.write_bytes(
                helpers.build_synthetic_elf(
                    bits=64,
                    e_entry=0x08000200,
                    sections=self._base_sections(bid=bytes.fromhex("11" * 20)),
                    load_header=True,
                )
            )
            cand_p.write_bytes(
                helpers.build_synthetic_elf(
                    bits=64,
                    e_entry=0x08000200,
                    sections=self._base_sections(bid=bytes.fromhex("22" * 20)),
                    load_header=True,
                )
            )
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertTrue(rep.passed, rep.format_text())
            self.assertEqual(rep.findings, ())

    def test_overlapping_full_header_loads_pass_and_partial_loads_fail(self) -> None:
        """Full-header overlapping PT_LOADs pass with one INFO; partial-header loads fail strictly."""
        for bits in (32, 64):
            eh_size, shoff_off, _, _ = _shdr_offsets(bits)
            with self.subTest(bits=bits), tempfile.TemporaryDirectory(prefix="bg_ehdr_ov_") as td:
                tmp = Path(td)
                ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
                secs = self._base_sections(with_build_id=False)

                # A. Two overlapping PT_LOADs that both load the full header from offset 0 -> PASS + 1 INFO.
                ov_ph = helpers.SynthProgramHeader(
                    PT_LOAD, 4, 0, 0x08000000, 0x08000000, eh_size + 16, eh_size + 16, 4
                )
                ref_p.write_bytes(
                    helpers.build_synthetic_elf(
                        bits=bits,
                        e_entry=0x08000200,
                        sections=secs,
                        load_header=True,
                        append_phdrs=[ov_ph],
                        shoff_override=0x400,
                        trailing_shdrs=0,
                    )
                )
                cand_p.write_bytes(
                    helpers.build_synthetic_elf(
                        bits=bits,
                        e_entry=0x08000200,
                        sections=secs,
                        load_header=True,
                        append_phdrs=[ov_ph],
                        shoff_override=0x440,
                        trailing_shdrs=1,
                    )
                )
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertTrue(rep.passed, rep.format_text())
                eh_infos = [f for f in rep.findings if f.code == "LOAD_ELF_HEADER_SHDR_IGNORED"]
                self.assertEqual(len(eh_infos), 1)
                self.assertEqual(eh_infos[0].details["segments"], [0, 1])
                self.assertEqual(list(eh_infos[0].details["fields"]), ["e_shoff", "e_shnum"])
                self.assertIn("PT_LOAD[0], PT_LOAD[1]", eh_infos[0].message)

                # B. PT_LOAD covering only part of the header (0..shoff_off+2) -> FAIL strictly.
                part_ph = helpers.SynthProgramHeader(
                    PT_LOAD, 4, 0, 0x08000000, 0x08000000, shoff_off + 2, shoff_off + 2, 4
                )
                ref_p.write_bytes(
                    helpers.build_synthetic_elf(
                        bits=bits,
                        e_entry=0x08000200,
                        sections=secs,
                        prepend_phdrs=[part_ph],
                        shoff_override=0x400,
                    )
                )
                cand_p.write_bytes(
                    helpers.build_synthetic_elf(
                        bits=bits,
                        e_entry=0x08000200,
                        sections=secs,
                        prepend_phdrs=[part_ph],
                        shoff_override=0x440,
                    )
                )
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed, rep.format_text())
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

                # C. Full-header PT_LOAD[0] plus a second partial-header PT_LOAD[1] -> PT_LOAD[1] fails strictly.
                ref_p.write_bytes(
                    helpers.build_synthetic_elf(
                        bits=bits,
                        e_entry=0x08000200,
                        sections=secs,
                        load_header=True,
                        append_phdrs=[part_ph],
                        shoff_override=0x400,
                    )
                )
                cand_p.write_bytes(
                    helpers.build_synthetic_elf(
                        bits=bits,
                        e_entry=0x08000200,
                        sections=secs,
                        load_header=True,
                        append_phdrs=[part_ph],
                        shoff_override=0x440,
                    )
                )
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed, rep.format_text())
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                self.assertTrue(
                    any("PT_LOAD[1]" in f.message for f in rep.findings if f.code == "LOAD_BYTES_DIFF")
                )

    def test_audit_reproducers_must_fail_or_reject(self) -> None:
        """All audit-reproduced bypasses must fail parity (exit 1) or be rejected (exit 2)."""
        with tempfile.TemporaryDirectory(prefix="bg_audit_") as td:
            tmp = Path(td)
            ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"

            # 1a & 1b. ELF32 LE EM_386, RX PT_LOAD offset 0, vaddr=paddr=0x8048000, filesz 84,
            # e_entry = base + 32, e_shoff 0xC340 -> 0xC348 (both --no-build-id and build-id modes).
            base = 0x08048000
            for no_build_id in (True, False):
                with self.subTest(case="em386_entry_in_ehdr", no_build_id=no_build_id):
                    extra_ref: list[helpers.SynthSection] = []
                    extra_cand: list[helpers.SynthSection] = []
                    if not no_build_id:
                        extra_ref = [
                            helpers.SynthSection(
                                ".note.gnu.build-id",
                                SHT_NOTE,
                                SHF_ALLOC,
                                base + 0x200,
                                helpers.build_gnu_build_id_note(bytes.fromhex("11" * 20)),
                                align=4,
                            )
                        ]
                        extra_cand = [
                            helpers.SynthSection(
                                ".note.gnu.build-id",
                                SHT_NOTE,
                                SHF_ALLOC,
                                base + 0x200,
                                helpers.build_gnu_build_id_note(bytes.fromhex("22" * 20)),
                                align=4,
                            )
                        ]
                    rx_ph = helpers.SynthProgramHeader(PT_LOAD, 5, 0, base, base, 84, 84, 4)
                    ref_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=32,
                            endian="<",
                            e_machine=3,
                            e_entry=base + 32,
                            sections=extra_ref,
                            prepend_phdrs=[rx_ph],
                            shoff_override=0xC340,
                        )
                    )
                    cand_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=32,
                            endian="<",
                            e_machine=3,
                            e_entry=base + 32,
                            sections=extra_cand,
                            prepend_phdrs=[rx_ph],
                            shoff_override=0xC348,
                        )
                    )
                    rep = run_parity(
                        allow_partial=True,
                        ref_elf_path=ref_p,
                        cand_elf_path=cand_p,
                        no_build_id=no_build_id,
                    )
                    self.assertFalse(rep.passed, rep.format_text())
                    self.assertEqual(rep.exit_code, 1)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                    self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

            # 1c. ARM Thumb entry point inside loaded ELF header (e_entry = base + 33) and
            # VMA != LMA entry falling inside p_paddr header mapping.
            for label, p_vaddr, p_paddr, entry in (
                ("thumb_base_plus_33", base, base, base + 33),
                ("paddr_entry_even", 0x20000000, base, base + 32),
                ("paddr_entry_thumb", 0x20000000, base, base + 33),
            ):
                with self.subTest(case=label):
                    rx_ph = helpers.SynthProgramHeader(PT_LOAD, 5, 0, p_vaddr, p_paddr, 84, 84, 4)
                    ref_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=32,
                            endian="<",
                            e_machine=40,
                            e_entry=entry,
                            sections=[],
                            prepend_phdrs=[rx_ph],
                            shoff_override=0x400,
                        )
                    )
                    cand_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=32,
                            endian="<",
                            e_machine=40,
                            e_entry=entry,
                            sections=[],
                            prepend_phdrs=[rx_ph],
                            shoff_override=0x440,
                        )
                    )
                    rep = run_parity(
                        allow_partial=True,
                        ref_elf_path=ref_p,
                        cand_elf_path=cand_p,
                        no_build_id=True,
                    )
                    self.assertFalse(rep.passed, rep.format_text())
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                    self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

            # 2. RW PT_LOAD starting at file offset 32 with 4 bytes, e_shoff changed.
            with self.subTest(case="rw_load_at_offset_32_size_4"):
                rw_ph = helpers.SynthProgramHeader(PT_LOAD, 6, 32, 0x20000000, 0x20000000, 4, 4, 4)
                secs = self._base_sections(with_build_id=False)
                ref_p.write_bytes(
                    helpers.build_synthetic_elf(
                        bits=32,
                        e_entry=0x08000200,
                        sections=secs,
                        prepend_phdrs=[rw_ph],
                        shoff_override=0x400,
                    )
                )
                cand_p.write_bytes(
                    helpers.build_synthetic_elf(
                        bits=32,
                        e_entry=0x08000200,
                        sections=secs,
                        prepend_phdrs=[rw_ph],
                        shoff_override=0x440,
                    )
                )
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed, rep.format_text())
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

            # 3. e_phoff=48, e_phentsize=32, e_phnum=2, e_shnum 4 -> 7 (changes PH[0].p_type),
            # PH[1] loads offset 0.
            with self.subTest(case="phdr_table_overlaps_ehdr_at_48"):
                def build_phoff48(shnum: int) -> bytes:
                    shstrtab = b"\x00.text\x00.shstrtab\x00"
                    shstr_off = 0x120
                    shoff = 0x200
                    buf = bytearray(shoff + shnum * 40)
                    ident = b"\x7fELF\x01\x01\x01" + b"\x00" * 9
                    buf[0:52] = ident + struct.pack(
                        "<HHIIIIIHHHHHH",
                        2, 40, 1, 0x08000080, 48, shoff, 0, 52, 32, 2, 40, shnum, 3,
                    )
                    # PH[0] is at 48..80 (bytes 48..52 alias e_shnum & e_shstrndx -> p_type != PT_LOAD).
                    # PH[1] is at 80..112: PT_LOAD covering offset 0..0x100.
                    buf[80:112] = struct.pack(
                        "<IIIIIIII", PT_LOAD, 0, 0x08000000, 0x08000000, 0x100, 0x100, 5, 4
                    )
                    buf[0x80:0x90] = bytes(range(16))
                    buf[shstr_off : shstr_off + len(shstrtab)] = shstrtab
                    shdrs = [
                        struct.pack("<IIIIIIIIII", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                        struct.pack(
                            "<IIIIIIIIII",
                            1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000080, 0x80, 16, 0, 0, 4, 0,
                        ),
                        struct.pack("<IIIIIIIIII", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                        struct.pack("<IIIIIIIIII", 7, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0),
                    ]
                    while len(shdrs) < shnum:
                        shdrs.append(struct.pack("<IIIIIIIIII", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
                    buf[shoff : shoff + shnum * 40] = b"".join(shdrs)
                    return bytes(buf)

                ref_p.write_bytes(build_phoff48(4))
                cand_p.write_bytes(build_phoff48(7))
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed, rep.format_text())
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

            # 4. ELF32 with e_shoff=e_shnum=0 and e_shstrndx 0 -> 1.
            with self.subTest(case="no_shdr_table_shstrndx_diff"):
                base_noshdr = bytearray(
                    helpers.build_synthetic_elf(
                        bits=32,
                        e_entry=0x08000200,
                        sections=self._base_sections(with_build_id=False),
                        load_header=True,
                    )
                )
                struct.pack_into("<I", base_noshdr, 32, 0)  # e_shoff = 0
                struct.pack_into("<HH", base_noshdr, 48, 0, 0)  # e_shnum = 0, e_shstrndx = 0
                cand_noshdr = bytearray(base_noshdr)
                struct.pack_into("<H", cand_noshdr, 50, 1)  # e_shstrndx = 1
                ref_p.write_bytes(base_noshdr)
                cand_p.write_bytes(cand_noshdr)
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed, rep.format_text())
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

            # 5. e_ehsize = 65535 on both sides with e_shoff changed: must not be ignored.
            with self.subTest(case="nonstandard_ehsize_65535"):
                secs = self._base_sections(with_build_id=False)
                r_raw = bytearray(
                    helpers.build_synthetic_elf(
                        bits=32, e_entry=0x08000200, sections=secs, load_header=True, shoff_override=0x400
                    )
                )
                c_raw = bytearray(
                    helpers.build_synthetic_elf(
                        bits=32, e_entry=0x08000200, sections=secs, load_header=True, shoff_override=0x440
                    )
                )
                struct.pack_into("<H", r_raw, 40, 65535)
                struct.pack_into("<H", c_raw, 40, 65535)
                ref_p.write_bytes(r_raw)
                cand_p.write_bytes(c_raw)
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed, rep.format_text())
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

            # 6. Allocated SHT_NOTE overlapping the header whose digest covers byte 32,
            # e_shoff 0x400 -> 0x440: must never silently PASS without an INFO.
            with self.subTest(case="alloc_sht_note_overlapping_ehdr_byte_32"):
                phoff_gnu = int.from_bytes(b"GNU\x00", "little")  # 0x00554E47

                def build_note_in_ehdr(shoff: int) -> bytes:
                    shstrtab = b"\x00.note.gnu.build-id\x00.text\x00.shstrtab\x00"
                    shstr_off = 0x200
                    buf = bytearray(phoff_gnu + 32)
                    ident = b"\x7fELF\x01\x01\x01" + b"\x00" * 9
                    # Bytes 16..32 form a GNU build-id note header with namesz=4, descsz=1,
                    # type=3 (NT_GNU_BUILD_ID), name="GNU\0"; byte 32 (e_shoff LSB) is the digest.
                    buf[0:52] = ident + struct.pack(
                        "<HHIIIIIHHHHHH",
                        4, 0, 1, 3, phoff_gnu, shoff, 0, 52, 32, 1, 40, 4, 3,
                    )
                    buf[phoff_gnu : phoff_gnu + 32] = struct.pack(
                        "<IIIIIIII", PT_LOAD, 0, 0x08000000, 0x08000000, 0x100, 0x100, 5, 4
                    )
                    buf[0x80:0x90] = bytes(range(16))
                    buf[shstr_off : shstr_off + len(shstrtab)] = shstrtab
                    shdrs = b"".join(
                        [
                            struct.pack("<IIIIIIIIII", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                            struct.pack(
                                "<IIIIIIIIII",
                                1, SHT_NOTE, SHF_ALLOC, 0x08000010, 16, 20, 0, 0, 4, 0,
                            ),
                            struct.pack(
                                "<IIIIIIIIII",
                                20, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000080, 0x80, 16, 0, 0, 4, 0,
                            ),
                            struct.pack(
                                "<IIIIIIIIII",
                                26, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0,
                            ),
                        ]
                    )
                    buf[shoff : shoff + len(shdrs)] = shdrs
                    return bytes(buf)

                ref_p.write_bytes(build_note_in_ehdr(0x400))
                cand_p.write_bytes(build_note_in_ehdr(0x440))

                # Default build-id mode rejects a build-id note overlapping the ELF header (exit 2).
                with self.assertRaisesRegex(BinaryFormatError, "overlaps ELF header"):
                    run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
                rc, _out, err = _invoke_cli(
                    ["parity", "--allow-partial", "--ref-elf", str(ref_p), "--cand-elf", str(cand_p)]
                )
                self.assertEqual(rc, 2)
                self.assertIn("overlaps ELF header", err)

                # With --no-build-id, Condition 6 disables header ignoring -> FAIL (exit 1).
                rep_nobid = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep_nobid.passed, rep_nobid.format_text())
                self.assertEqual(rep_nobid.exit_code, 1)
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep_nobid.findings])
                self.assertIn("SECTION_BYTES_DIFF", [f.code for f in rep_nobid.findings])
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep_nobid.findings])

    def test_neighbouring_header_fields_phdr_and_adjacent_code_fail(self) -> None:
        """One-byte changes in any other header field, phdr, or adjacent code must FAIL."""
        for bits in (32, 64):
            eh_size = 52 if bits == 32 else 64
            ph_size = 32 if bits == 32 else 56
            base_sh_size = 40 if bits == 32 else 64
            for endian in ("<", ">"):
                with self.subTest(bits=bits, endian=endian), tempfile.TemporaryDirectory(
                    prefix="bg_ehdr_neg_"
                ) as td:
                    tmp = Path(td)
                    ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
                    secs = self._base_sections(endian=endian, with_build_id=False)
                    base_elf = helpers.build_synthetic_elf(
                        bits=bits, endian=endian, e_entry=0x08000200, sections=secs, load_header=True
                    )
                    ref_p.write_bytes(base_elf)

                    # 1. e_ident[7] (EI_OSABI)
                    mut = bytearray(base_elf)
                    mut[7] ^= 1
                    cand_p.write_bytes(mut)
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

                    # 2. e_type
                    cand_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=bits,
                            endian=endian,
                            e_type=3,
                            e_entry=0x08000200,
                            sections=secs,
                            load_header=True,
                        )
                    )
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

                    # 3. e_entry
                    cand_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=bits,
                            endian=endian,
                            e_entry=0x08000201,
                            sections=secs,
                            load_header=True,
                        )
                    )
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

                    # 4. e_phoff (neighbour immediately BEFORE e_shoff)
                    ph_raw = base_elf[eh_size : eh_size + ph_size]
                    mut = bytearray(base_elf)
                    mut[eh_size : eh_size + ph_size] = b"\x00" * ph_size
                    mut[eh_size + 1 : eh_size + 1 + ph_size] = ph_raw
                    if bits == 32:
                        struct.pack_into(endian + "I", mut, 28, eh_size + 1)
                    else:
                        struct.pack_into(endian + "Q", mut, 32, eh_size + 1)
                    cand_p.write_bytes(mut)
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

                    # 5. e_flags (neighbour immediately AFTER e_shoff)
                    cand_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=bits,
                            endian=endian,
                            e_entry=0x08000200,
                            e_flags=1,
                            sections=secs,
                            load_header=True,
                        )
                    )
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

                    # 6. e_ehsize (1-byte change: eh_size -> eh_size + 1)
                    mut = bytearray(base_elf)
                    ehsize_off = 40 if bits == 32 else 52
                    struct.pack_into(endian + "H", mut, ehsize_off, eh_size + 1)
                    cand_p.write_bytes(mut)
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

                    # 7. e_phentsize (1-byte change: ph_size -> ph_size + 1)
                    mut = bytearray(base_elf)
                    phentsize_off = 42 if bits == 32 else 54
                    struct.pack_into(endian + "H", mut, phentsize_off, ph_size + 1)
                    cand_p.write_bytes(mut)
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

                    # 8. e_phnum (adding a trailing PT_NULL header in existing padding keeps PT_LOAD layout identical)
                    phnum_off = 44 if bits == 32 else 56
                    aligned_secs = [
                        helpers.SynthSection(
                            ".text",
                            SHT_PROGBITS,
                            SHF_ALLOC | SHF_EXECINSTR,
                            0x08000200,
                            bytes(range(32)),
                            align=0x100,
                        )
                    ]
                    aligned_ref = helpers.build_synthetic_elf(
                        bits=bits, endian=endian, e_entry=0x08000200, sections=aligned_secs, load_header=True
                    )
                    ref_p.write_bytes(aligned_ref)
                    mut_phnum = bytearray(aligned_ref)
                    struct.pack_into(endian + "H", mut_phnum, phnum_off, 2)
                    cand_p.write_bytes(mut_phnum)
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                    ref_p.write_bytes(base_elf)

                    # 9. e_shentsize (neighbour immediately BEFORE e_shnum: test both low & high bytes)
                    for delta in (1, 0x100):
                        cand_p.write_bytes(
                            helpers.build_synthetic_elf(
                                bits=bits,
                                endian=endian,
                                e_entry=0x08000200,
                                sections=secs,
                                load_header=True,
                                shdr_entry_size=base_sh_size + delta,
                            )
                        )
                        rep = run_parity(
                            allow_partial=True,
                            ref_elf_path=ref_p,
                            cand_elf_path=cand_p,
                            no_build_id=True,
                        )
                        self.assertFalse(rep.passed)
                        self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

                    # 10. Program header immediately after e_shstrndx (offset eh_size)
                    ph_ref = helpers.SynthProgramHeader(4, 0, 0, 0, 0, 0, 0, 1)  # PT_NOTE
                    ph_cand = helpers.SynthProgramHeader(0, 0, 0, 0, 0, 0, 0, 1)  # PT_NULL
                    ref_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=bits,
                            endian=endian,
                            e_entry=0x08000200,
                            sections=secs,
                            load_header=True,
                            prepend_phdrs=[ph_ref],
                        )
                    )
                    cand_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=bits,
                            endian=endian,
                            e_entry=0x08000200,
                            sections=secs,
                            load_header=True,
                            prepend_phdrs=[ph_cand],
                        )
                    )
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

                    # 11. Code/data byte immediately after e_shstrndx (offset eh_size) with phdrs placed later.
                    code_ref = bytearray(aligned_ref)
                    ph_raw = bytes(code_ref[eh_size : eh_size + ph_size])
                    new_phoff = 0x80
                    self.assertGreaterEqual(
                        parse_elf_bytes(aligned_ref).sections_by_name(".text")[0].sh_offset,
                        new_phoff + ph_size,
                    )
                    code_ref[eh_size : eh_size + ph_size] = b"\x90" * ph_size
                    code_ref[new_phoff : new_phoff + ph_size] = ph_raw
                    if bits == 32:
                        struct.pack_into(endian + "I", code_ref, 28, new_phoff)
                    else:
                        struct.pack_into(endian + "Q", code_ref, 32, new_phoff)
                    code_cand = bytearray(code_ref)
                    code_cand[eh_size] ^= 0x01  # exact byte right after e_shstrndx
                    ref_p.write_bytes(code_ref)
                    cand_p.write_bytes(code_cand)
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])

    def test_header_at_different_position_or_nonzero_offset_fails(self) -> None:
        """Header fields are ignored only at file offset 0 at the same PT_LOAD offset on both sides."""
        for bits in (32, 64):
            eh_size, shoff_off, _, _ = _shdr_offsets(bits)
            with self.subTest(bits=bits), tempfile.TemporaryDirectory(prefix="bg_ehdr_pos_") as td:
                tmp = Path(td)
                ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
                high_text = [
                    helpers.SynthSection(
                        ".text",
                        SHT_PROGBITS,
                        SHF_ALLOC | SHF_EXECINSTR,
                        0x08000300,
                        bytes(range(32)),
                        align=0x200,
                    )
                ]

                # Case 1: ref loads real header at p_offset=0, cand loads a copy at p_offset=0x100.
                ref_raw = helpers.build_synthetic_elf(
                    bits=bits,
                    e_entry=0x08000300,
                    sections=high_text,
                    prepend_phdrs=[
                        helpers.SynthProgramHeader(PT_LOAD, 4, 0, 0x08000000, 0x08000000, eh_size, eh_size, 4)
                    ],
                    shoff_override=0x400,
                )
                cand_base = bytearray(
                    helpers.build_synthetic_elf(
                        bits=bits,
                        e_entry=0x08000300,
                        sections=high_text,
                        prepend_phdrs=[
                            helpers.SynthProgramHeader(
                                PT_LOAD, 4, 0x100, 0x08000000, 0x08000000, eh_size, eh_size, 4
                            )
                        ],
                        shoff_override=0x440,
                    )
                )
                fake_hdr = bytearray(ref_raw[:eh_size])
                fake_hdr[shoff_off : shoff_off + (4 if bits == 32 else 8)] = cand_base[
                    shoff_off : shoff_off + (4 if bits == 32 else 8)
                ]
                cand_base[0x100 : 0x100 + eh_size] = fake_hdr
                ref_p.write_bytes(ref_raw)
                cand_p.write_bytes(cand_base)
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed)
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

                # Case 2: Both sides load a copy of an ELF header at p_offset=0x100 (NOT offset 0).
                ref_copy = bytearray(cand_base)
                ref_copy[0x100 : 0x100 + eh_size] = ref_raw[:eh_size]
                ref_p.write_bytes(ref_copy)
                cand_p.write_bytes(cand_base)
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed)
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

                # Case 3: Both sides overlap the real header, but at different p_offset (0 vs 4).
                ref_shifted = helpers.build_synthetic_elf(
                    bits=bits,
                    e_entry=0x08000300,
                    sections=high_text,
                    prepend_phdrs=[
                        helpers.SynthProgramHeader(PT_LOAD, 4, 0, 0x08000000, 0x08000000, 64, 64, 4)
                    ],
                    shoff_override=0x400,
                )
                cand_shifted = helpers.build_synthetic_elf(
                    bits=bits,
                    e_entry=0x08000300,
                    sections=high_text,
                    prepend_phdrs=[
                        helpers.SynthProgramHeader(PT_LOAD, 4, 4, 0x08000000, 0x08000000, 64, 64, 4)
                    ],
                    shoff_override=0x440,
                )
                ref_p.write_bytes(ref_shifted)
                cand_p.write_bytes(cand_shifted)
                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed)
                self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

    def test_hex_containing_elf_header_bytes_still_fails(self) -> None:
        """Intel HEX comparison must NOT mask ELF header shdr fields."""
        for no_build_id in (False, True):
            with self.subTest(no_build_id=no_build_id), tempfile.TemporaryDirectory(
                prefix="bg_ehdr_hex_"
            ) as td:
                tmp = Path(td)
                ref_elf_p, cand_elf_p = tmp / "ref.elf", tmp / "cand.elf"
                ref_hex_p, cand_hex_p = tmp / "ref.hex", tmp / "cand.hex"
                ref_map_p, cand_map_p = tmp / "ref.map", tmp / "cand.map"

                with_bid = not no_build_id
                ref_raw = helpers.build_synthetic_elf(
                    bits=64,
                    e_entry=0x08000200,
                    sections=self._base_sections(with_build_id=with_bid, bid=bytes.fromhex("11" * 20)),
                    load_header=True,
                    shoff_override=0x400,
                )
                cand_raw = helpers.build_synthetic_elf(
                    bits=64,
                    e_entry=0x08000200,
                    sections=self._base_sections(with_build_id=with_bid, bid=bytes.fromhex("22" * 20)),
                    load_header=True,
                    shoff_override=0x440,
                )
                ref_elf_p.write_bytes(ref_raw)
                cand_elf_p.write_bytes(cand_raw)

                ref_elf = parse_elf_bytes(ref_raw)
                cand_elf = parse_elf_bytes(cand_raw)
                ph0_ref = ref_elf.load_segments[0]
                ph0_cand = cand_elf.load_segments[0]

                ref_chunks = [
                    (ph.p_paddr, ref_raw[ph.p_offset : ph.p_offset + ph.p_filesz])
                    for ph in ref_elf.load_segments
                    if ph.p_filesz > 0
                ]
                cand_chunks = [
                    (ph.p_paddr, cand_raw[ph.p_offset : ph.p_offset + ph.p_filesz])
                    for ph in cand_elf.load_segments
                    if ph.p_filesz > 0
                ]
                ref_hex_p.write_text(helpers.build_ihex(ref_chunks), encoding="ascii")
                cand_hex_p.write_text(helpers.build_ihex(cand_chunks), encoding="ascii")

                map_text = "Linker script and memory map\n.text 0x08000200 0x20\n"
                ref_map_p.write_text(map_text, encoding="utf-8")
                cand_map_p.write_text(map_text, encoding="utf-8")

                rep = run_parity(
                    ref_elf_path=ref_elf_p,
                    cand_elf_path=cand_elf_p,
                    ref_hex_path=ref_hex_p,
                    cand_hex_path=cand_hex_p,
                    ref_map_path=ref_map_p,
                    cand_map_path=cand_map_p,
                    no_build_id=no_build_id,
                )
                self.assertFalse(rep.passed, rep.format_text())
                self.assertEqual(rep.exit_code, 1)
                self.assertIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])
                hex_fails = [f for f in rep.findings if f.category == "hex" and f.severity == "FAIL"]
                self.assertEqual(len(hex_fails), 1)
                self.assertEqual(hex_fails[0].code, "BYTE_DIFF")
                self.assertEqual(hex_fails[0].details["address"], ph0_ref.p_paddr + 40)
                self.assertEqual(ph0_ref.p_paddr, ph0_cand.p_paddr)

                # When HEX contains only allocated sections (no ELF header), full parity PASSES.
                alloc_ref_chunks = [
                    (ref_elf.section_paddr(s), ref_elf.section_bytes(s))
                    for s in ref_elf.sections
                    if s.is_alloc and not s.is_nobits and s.sh_size > 0
                ]
                alloc_cand_chunks = [
                    (cand_elf.section_paddr(s), cand_elf.section_bytes(s))
                    for s in cand_elf.sections
                    if s.is_alloc and not s.is_nobits and s.sh_size > 0
                ]
                ref_hex_p.write_text(helpers.build_ihex(alloc_ref_chunks), encoding="ascii")
                cand_hex_p.write_text(helpers.build_ihex(alloc_cand_chunks), encoding="ascii")
                rep_ok = run_parity(
                    ref_elf_path=ref_elf_p,
                    cand_elf_path=cand_elf_p,
                    ref_hex_path=ref_hex_p,
                    cand_hex_path=cand_hex_p,
                    ref_map_path=ref_map_p,
                    cand_map_path=cand_map_p,
                    no_build_id=no_build_id,
                )
                self.assertTrue(rep_ok.passed, rep_ok.format_text())
                self.assertEqual([f.code for f in rep_ok.findings], ["LOAD_ELF_HEADER_SHDR_IGNORED"])

    def test_alloc_section_covering_elf_header_stays_strict(self) -> None:
        """If a file-backed SHF_ALLOC section overlaps [0, eh_size), both load and section checks fail."""
        for bits in (32, 64):
            eh_size, shoff_off, _, _ = _shdr_offsets(bits)
            sh_size = 40 if bits == 32 else 64
            with self.subTest(bits=bits), tempfile.TemporaryDirectory(prefix="bg_ehdr_sec_") as td:
                tmp = Path(td)
                ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
                secs = [
                    helpers.SynthSection(
                        ".ehdr", SHT_PROGBITS, SHF_ALLOC, 0x08000000, b"\x00" * eh_size, in_load=False
                    ),
                    helpers.SynthSection(
                        ".text",
                        SHT_PROGBITS,
                        SHF_ALLOC | SHF_EXECINSTR,
                        0x08000200,
                        bytes(range(32)),
                        align=16,
                    ),
                ]
                for path, shoff_val in ((ref_p, 0x400), (cand_p, 0x440)):
                    raw = bytearray(
                        helpers.build_synthetic_elf(
                            bits=bits,
                            e_entry=0x08000200,
                            sections=secs,
                            load_header=True,
                            shoff_override=shoff_val,
                        )
                    )
                    shdr1_off = shoff_val + sh_size
                    if bits == 32:
                        struct.pack_into("<I", raw, shdr1_off + 16, 0)
                    else:
                        struct.pack_into("<Q", raw, shdr1_off + 24, 0)
                    path.write_bytes(raw)

                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertFalse(rep.passed, rep.format_text())
                codes = [f.code for f in rep.findings]
                self.assertIn("LOAD_BYTES_DIFF", codes)
                self.assertIn("SECTION_BYTES_DIFF", codes)
                self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", codes)
                sec_diff = next(f for f in rep.findings if f.code == "SECTION_BYTES_DIFF")
                self.assertEqual(sec_diff.details["section"], ".ehdr")
                self.assertEqual(sec_diff.details["first_offset"], shoff_off)

    def test_entry_through_partial_header_load_fails(self) -> None:
        """An entry point reaching ELF header bytes through a partial PT_LOAD must FAIL."""
        base = 0x08048000
        with tempfile.TemporaryDirectory(prefix="bg_partial_entry_") as td:
            tmp = Path(td)
            ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
            for label, p2_vaddr, p2_paddr, entry in (
                ("repro_vaddr_paddr", base + 88, base + 88, base + 96),
                ("thumb_partial", base + 88, base + 88, base + 97),
                ("paddr_partial", 0x20000000, base + 88, base + 96),
            ):
                with self.subTest(case=label):
                    ph0 = helpers.SynthProgramHeader(PT_LOAD, 5, 0, base, base, 52, 52, 4)
                    ph1 = helpers.SynthProgramHeader(PT_LOAD, 5, 0, p2_vaddr, p2_paddr, 16, 16, 4)
                    ref_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=32,
                            endian="<",
                            e_machine=3,
                            e_entry=entry,
                            sections=[],
                            prepend_phdrs=[ph0, ph1],
                            shoff_override=0xC340,
                        )
                    )
                    cand_p.write_bytes(
                        helpers.build_synthetic_elf(
                            bits=32,
                            endian="<",
                            e_machine=3,
                            e_entry=entry,
                            sections=[],
                            prepend_phdrs=[ph0, ph1],
                            shoff_override=0xC348,
                        )
                    )
                    rep = run_parity(
                        allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                    )
                    self.assertFalse(rep.passed, rep.format_text())
                    self.assertEqual(rep.exit_code, 1)
                    self.assertIn("LOAD_BYTES_DIFF", [f.code for f in rep.findings])
                    self.assertNotIn("LOAD_ELF_HEADER_SHDR_IGNORED", [f.code for f in rep.findings])

    def test_rodata_from_offset_0_with_build_id_at_128_passes(self) -> None:
        """Build-id overlap check applies to digest bytes only, not containing section start."""
        base = 0x08000000
        with tempfile.TemporaryDirectory(prefix="bg_rodata_bid_") as td:
            tmp = Path(td)
            ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"

            def build_rodata_elf(digest: bytes) -> bytes:
                note = helpers.build_gnu_build_id_note(digest, endian="<", align=4)
                assert len(note) == 36
                secs = [
                    helpers.SynthSection(".rodata", SHT_PROGBITS, SHF_ALLOC, base, b"\x00" * 164, in_load=False),
                    helpers.SynthSection(
                        ".text",
                        SHT_PROGBITS,
                        SHF_ALLOC | SHF_EXECINSTR,
                        base + 0x200,
                        bytes(range(16)),
                        align=0x200,
                    ),
                ]
                syms = [
                    helpers.SynthSymbol("__fw_bid", STB_GLOBAL, STT_OBJECT, base + 128, len(note), ".rodata"),
                ]
                ph0 = helpers.SynthProgramHeader(PT_LOAD, 4, 0, base, base, 164, 164, 4)
                raw = bytearray(
                    helpers.build_synthetic_elf(
                        bits=32,
                        endian="<",
                        e_entry=base + 0x200,
                        sections=secs,
                        symbols=syms,
                        prepend_phdrs=[ph0],
                        shoff_override=0x400,
                    )
                )
                # Place the GNU note at file offset 128..164 and point .rodata (section 1) to [0, 164).
                raw[128:164] = note
                struct.pack_into("<II", raw, 0x400 + 40 + 16, 0, 164)
                return bytes(raw)

            elf_same = build_rodata_elf(bytes.fromhex("11" * 20))
            elf_diff_bid = build_rodata_elf(bytes.fromhex("22" * 20))
            ref_p.write_bytes(elf_same)

            for cand_label, cand_bytes in (("identical", elf_same), ("different_digest", elf_diff_bid)):
                cand_p.write_bytes(cand_bytes)
                for locator_args in (
                    ["--build-id-section", ".rodata"],
                    ["--build-id-symbol", "__fw_bid"],
                ):
                    with self.subTest(cand=cand_label, locator=locator_args[0]):
                        rc, _out, err = _invoke_cli(
                            [
                                "parity",
                                "--allow-partial",
                                "--ref-elf",
                                str(ref_p),
                                "--cand-elf",
                                str(cand_p),
                                *locator_args,
                            ]
                        )
                        self.assertEqual(rc, 0, err)

    def test_zero_size_alloc_section_at_offset_0_allows_ehdr_ignore(self) -> None:
        """A zero-size SHF_ALLOC PROGBITS section at sh_offset=0 does not overlap [0, eh_size)."""
        for bits in (32, 64):
            sh_size = 40 if bits == 32 else 64
            with self.subTest(bits=bits), tempfile.TemporaryDirectory(prefix="bg_zero_alloc_") as td:
                tmp = Path(td)
                ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
                secs = [
                    helpers.SynthSection(".empty", SHT_PROGBITS, SHF_ALLOC, 0x08000000, b"", in_load=False),
                    helpers.SynthSection(
                        ".text",
                        SHT_PROGBITS,
                        SHF_ALLOC | SHF_EXECINSTR,
                        0x08000200,
                        bytes(range(32)),
                        align=16,
                    ),
                ]
                for path, shoff_val in ((ref_p, 0x400), (cand_p, 0x440)):
                    raw = bytearray(
                        helpers.build_synthetic_elf(
                            bits=bits,
                            e_entry=0x08000200,
                            sections=secs,
                            load_header=True,
                            shoff_override=shoff_val,
                        )
                    )
                    # Set .empty (section 1) sh_offset=0, sh_size=0.
                    shdr1_off = shoff_val + sh_size
                    if bits == 32:
                        struct.pack_into("<II", raw, shdr1_off + 16, 0, 0)
                    else:
                        struct.pack_into("<QQ", raw, shdr1_off + 24, 0, 0)
                    path.write_bytes(raw)

                rep = run_parity(
                    allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                )
                self.assertTrue(rep.passed, rep.format_text())
                self.assertEqual(rep.exit_code, 0)
                self.assertEqual([f.code for f in rep.findings], ["LOAD_ELF_HEADER_SHDR_IGNORED"])
                self.assertEqual(
                    rep.findings[0].details["fields"],
                    {"e_shoff": {"ref": 0x400, "cand": 0x440}},
                )


if __name__ == "__main__":
    unittest.main()
