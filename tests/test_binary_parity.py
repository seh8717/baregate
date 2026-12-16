"""Tests for ELF32/ELF64, Intel HEX, linker .map parsers and parity engine."""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

from baregate.elf import (  # noqa: E402
    SHF_ALLOC,
    SHF_EXECINSTR,
    SHF_WRITE,
    SHT_NOBITS,
    SHT_NOTE,
    SHT_PROGBITS,
    STB_GLOBAL,
    STB_LOCAL,
    STB_WEAK,
    STT_FUNC,
    STT_OBJECT,
    find_build_id,
    parse_elf_bytes,
)
from baregate.errors import BinaryFormatError, ConfigError  # noqa: E402
from baregate.ihex import compare_hex_images, parse_ihex_text  # noqa: E402
from baregate.ldmap import compare_linker_maps, parse_ldmap_text  # noqa: E402
from baregate.parity import run_parity  # noqa: E402


class TestElfAndParity(unittest.TestCase):
    def _make_pair(
        self,
        tmp: Path,
        *,
        bits: int = 32,
        endian: str = "<",
        note_align: int = 4,
        ref_text: bytes = bytes(range(32)),
        cand_text: bytes | None = None,
        ref_data: bytes = b"\xAA\xBB\xCC\xDD" * 4,
        cand_data: bytes | None = None,
        ref_bid: bytes = bytes.fromhex("11" * 20),
        cand_bid: bytes = bytes.fromhex("22" * 20),
        ref_note_vaddr: int = 0x08000100,
        cand_note_vaddr: int = 0x08000100,
        ref_symbols: list[helpers.SynthSymbol] | None = None,
        cand_symbols: list[helpers.SynthSymbol] | None = None,
        ref_comment: bytes = b"GCC: ref",
        cand_comment: bytes = b"GCC: cand-longer",
    ) -> tuple[Path, Path]:
        if cand_text is None:
            cand_text = ref_text
        if cand_data is None:
            cand_data = ref_data

        default_ref_syms = [
            helpers.SynthSymbol("helper_v1", STB_LOCAL, STT_FUNC, 0x08000010, 16, ".text"),
            helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text"),
            helpers.SynthSymbol("g_cfg", STB_GLOBAL, STT_OBJECT, 0x20000000, 16, ".data"),
        ]
        default_cand_syms = [
            helpers.SynthSymbol("helper_v2", STB_LOCAL, STT_FUNC, 0x08000010, 16, ".text"),
            helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text"),
            helpers.SynthSymbol("g_cfg", STB_GLOBAL, STT_OBJECT, 0x20000000, 16, ".data"),
        ]

        ref_note = helpers.build_gnu_build_id_note(ref_bid, endian=endian, align=note_align)
        cand_note = helpers.build_gnu_build_id_note(cand_bid, endian=endian, align=note_align)

        ref_elf_bytes = helpers.build_synthetic_elf(
            bits=bits,
            endian=endian,
            sections=[
                helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, ref_text),
                helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, ref_note_vaddr, ref_note, align=note_align),
                helpers.SynthSection(".data", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0x20000000, ref_data, lma=0x08000200),
                helpers.SynthSection(".bss", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0x20000020, size_override=32),
                helpers.SynthSection(".comment", SHT_PROGBITS, 0, 0, ref_comment, in_load=False, align=1),
            ],
            symbols=ref_symbols if ref_symbols is not None else default_ref_syms,
        )
        cand_elf_bytes = helpers.build_synthetic_elf(
            bits=bits,
            endian=endian,
            sections=[
                helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, cand_text),
                helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, cand_note_vaddr, cand_note, align=note_align),
                helpers.SynthSection(".data", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0x20000000, cand_data, lma=0x08000200),
                helpers.SynthSection(".bss", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0x20000020, size_override=32),
                helpers.SynthSection(".comment", SHT_PROGBITS, 0, 0, cand_comment, in_load=False, align=1),
            ],
            symbols=cand_symbols if cand_symbols is not None else default_cand_syms,
        )

        ref_path = tmp / "ref.elf"
        cand_path = tmp / "cand.elf"
        ref_path.write_bytes(ref_elf_bytes)
        cand_path.write_bytes(cand_elf_bytes)
        return ref_path, cand_path

    def test_elf32_and_elf64_le_be_parity_pass(self) -> None:
        combos = [
            (32, "<", 4),
            (32, ">", 4),
            (64, "<", 4),
            (64, "<", 8),
            (64, ">", 4),
            (64, ">", 8),
        ]
        for bits, endian, align in combos:
            with self.subTest(bits=bits, endian=endian, align=align):
                with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
                    tmp = Path(td)
                    ref_p, cand_p = self._make_pair(tmp, bits=bits, endian=endian, note_align=align)
                    rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
                    self.assertTrue(rep.passed, rep.format_text())
                    self.assertEqual(rep.exit_code, 0)
                    self.assertEqual(rep.build_id_summary["size"], 20)
                    self.assertEqual(rep.symbol_summary["local_renames"], 1)
                    # Non-allocated .comment diff must not fail parity.
                    self.assertEqual(rep.elf_summary["section_diffs"], 0)

    def test_strict_renames_promotes_local_rename_to_failure(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            ref_p, cand_p = self._make_pair(Path(td))
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, strict_renames=True)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.exit_code, 1)
            codes = [f.code for f in rep.findings if f.severity == "FAIL"]
            self.assertIn("LOCAL_SYMBOL_RENAME", codes)

    def test_one_byte_text_and_data_mutations_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            tmp = Path(td)
            base_text = bytes(range(32))
            mut_text = bytearray(base_text)
            mut_text[19] ^= 0x01
            ref_p, cand_p = self._make_pair(tmp, ref_text=base_text, cand_text=bytes(mut_text))
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.exit_code, 1)
            self.assertTrue(any(f.code == "SECTION_BYTES_DIFF" for f in rep.findings))

            base_data = b"\xAA\xBB\xCC\xDD" * 4
            mut_data = bytearray(base_data)
            mut_data[0] ^= 0x80
            ref_p2, cand_p2 = self._make_pair(tmp, ref_data=base_data, cand_data=bytes(mut_data))
            rep2 = run_parity(allow_partial=True, ref_elf_path=ref_p2, cand_elf_path=cand_p2)
            self.assertFalse(rep2.passed)
            self.assertTrue(
                any(f.code == "SECTION_BYTES_DIFF" and f.details.get("section") == ".data" for f in rep2.findings)
            )

    def test_build_id_moved_and_resized_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            tmp = Path(td)
            ref_p, cand_p = self._make_pair(tmp, ref_note_vaddr=0x08000100, cand_note_vaddr=0x08000120)
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertFalse(rep.passed)
            codes = {f.code for f in rep.findings}
            self.assertIn("BUILD_ID_MOVED", codes)

            ref_p2, cand_p2 = self._make_pair(
                tmp, ref_bid=bytes.fromhex("11" * 20), cand_bid=bytes.fromhex("22" * 16)
            )
            rep2 = run_parity(allow_partial=True, ref_elf_path=ref_p2, cand_elf_path=cand_p2)
            self.assertFalse(rep2.passed)
            codes2 = {f.code for f in rep2.findings}
            self.assertIn("BUILD_ID_RESIZED", codes2)

    def test_merged_build_id_section_and_symbol_and_adjacent_byte_mutation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            tmp = Path(td)
            prefix = b"RODATA_PREFIX_01"  # 16 bytes
            suffix = b"RODATA_SUFFIX_99"  # 16 bytes
            ref_note = helpers.build_gnu_build_id_note(bytes.fromhex("AA" * 20))
            cand_note = helpers.build_gnu_build_id_note(bytes.fromhex("BB" * 20))

            ro_vaddr = 0x08000400
            sym_vaddr = ro_vaddr + len(prefix)
            syms = [
                helpers.SynthSymbol("__fw_build_id", STB_GLOBAL, STT_OBJECT, sym_vaddr, len(ref_note), ".rodata"),
            ]

            ref_elf = tmp / "merged_ref.elf"
            cand_elf = tmp / "merged_cand.elf"
            ref_elf.write_bytes(
                helpers.build_synthetic_elf(
                    sections=[
                        helpers.SynthSection(".rodata", SHT_PROGBITS, SHF_ALLOC, ro_vaddr, prefix + ref_note + suffix)
                    ],
                    symbols=syms,
                )
            )
            cand_elf.write_bytes(
                helpers.build_synthetic_elf(
                    sections=[
                        helpers.SynthSection(".rodata", SHT_PROGBITS, SHF_ALLOC, ro_vaddr, prefix + cand_note + suffix)
                    ],
                    symbols=syms,
                )
            )

            # Works with --build-id-section
            rep_sec = run_parity(
                allow_partial=True,
                ref_elf_path=ref_elf, cand_elf_path=cand_elf, build_id_section=".rodata"
            )
            self.assertTrue(rep_sec.passed, rep_sec.format_text())
            self.assertEqual(rep_sec.build_id_summary["size"], 20)

            # Works with --build-id-symbol
            rep_sym = run_parity(
                allow_partial=True,
                ref_elf_path=ref_elf, cand_elf_path=cand_elf, build_id_symbol="__fw_build_id"
            )
            self.assertTrue(rep_sym.passed, rep_sym.format_text())

            # Mutating 1 byte immediately after build-id digest MUST fail!
            bad_suffix = bytearray(suffix)
            bad_suffix[0] ^= 0x01
            bad_cand = tmp / "merged_bad.elf"
            bad_cand.write_bytes(
                helpers.build_synthetic_elf(
                    sections=[
                        helpers.SynthSection(".rodata", SHT_PROGBITS, SHF_ALLOC, ro_vaddr, prefix + cand_note + bytes(bad_suffix))
                    ],
                    symbols=syms,
                )
            )
            rep_bad = run_parity(
                allow_partial=True,
                ref_elf_path=ref_elf, cand_elf_path=bad_cand, build_id_section=".rodata"
            )
            self.assertFalse(rep_bad.passed)
            self.assertTrue(any(f.code == "SECTION_BYTES_DIFF" for f in rep_bad.findings))

    def test_no_build_id_mode_and_missing_build_id_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            tmp = Path(td)
            img = helpers.build_synthetic_elf(
                sections=[
                    helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, b"\x01\x02\x03\x04")
                ],
                symbols=[],
            )
            ref_p = tmp / "nobid_ref.elf"
            cand_p = tmp / "nobid_cand.elf"
            ref_p.write_bytes(img)
            cand_p.write_bytes(img)

            with self.assertRaises(BinaryFormatError):
                run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)

            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True)
            self.assertTrue(rep.passed)

            with self.assertRaises(ConfigError):
                run_parity(
                    allow_partial=True,
                    ref_elf_path=ref_p,
                    cand_elf_path=cand_p,
                    no_build_id=True,
                    build_id_section=".text",
                )

    def test_no_build_id_compares_loads_without_section_table(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            ref, cand = Path(td) / "ref.elf", Path(td) / "cand.elf"
            for bits in (32, 64):
                for endian in ("<", ">"):
                    with self.subTest(bits=bits, endian=endian):
                        raw = bytearray(helpers.build_synthetic_elf(
                            bits=bits, endian=endian, include_symtab=False,
                            sections=[helpers.SynthSection(
                                ".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR,
                                0x8000000, b"code",
                            )],
                        ))
                        off = parse_elf_bytes(bytes(raw)).load_segments[0].p_offset
                        # Remove e_shoff, e_shnum and e_shstrndx, keeping PT_LOAD.
                        if bits == 32:
                            struct.pack_into(endian + "I", raw, 32, 0)
                            struct.pack_into(endian + "HH", raw, 48, 0, 0)
                        else:
                            struct.pack_into(endian + "Q", raw, 40, 0)
                            struct.pack_into(endian + "HH", raw, 60, 0, 0)
                        ref.write_bytes(raw)
                        cand.write_bytes(raw)
                        args = dict(ref_elf_path=ref, cand_elf_path=cand, no_build_id=True)
                        self.assertTrue(run_parity(allow_partial=True, **args).passed)
                        raw[off] ^= 1
                        cand.write_bytes(raw)
                        report = run_parity(allow_partial=True, **args)
                        self.assertFalse(report.passed)
                        self.assertIn("LOAD_BYTES_DIFF", [f.code for f in report.findings])

    def test_no_build_id_rejects_empty_image_and_detects_load_relocation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            ref, cand = Path(td) / "ref.elf", Path(td) / "cand.elf"
            ref.write_bytes(helpers.build_synthetic_elf(sections=[]))
            with self.assertRaisesRegex(BinaryFormatError, "no file-backed"):
                run_parity(allow_partial=True, ref_elf_path=ref, cand_elf_path=ref, no_build_id=True)
            for path, lma in ((ref, 0x1000), (cand, 0x2000)):
                path.write_bytes(helpers.build_synthetic_elf(sections=[
                    helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC, 0, b"data", lma=lma)
                ]))
            report = run_parity(allow_partial=True, ref_elf_path=ref, cand_elf_path=cand, no_build_id=True)
            self.assertIn("LOAD_LAYOUT_DIFF", [f.code for f in report.findings])

    def test_non_alloc_note_never_masks_code_in_hex(self) -> None:
        note = helpers.build_gnu_build_id_note(b"x" * 20)
        raw = helpers.build_synthetic_elf(sections=[
            helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0, bytes(64)),
            helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, 0, 0, note, in_load=False),
        ])
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            elf = Path(td) / "both.elf"
            ref, cand = Path(td) / "ref.hex", Path(td) / "cand.hex"
            elf.write_bytes(raw)
            ref.write_text(helpers.build_ihex([(16, b"A")]), encoding="ascii")
            cand.write_text(helpers.build_ihex([(16, b"B")]), encoding="ascii")
            report = run_parity(
                allow_partial=True,
                ref_elf_path=elf, cand_elf_path=elf, ref_hex_path=ref, cand_hex_path=cand,
            )
            self.assertFalse(report.passed)
            self.assertEqual(report.build_id_summary["paddr_ranges"], [])
            self.assertIn("BYTE_DIFF", [f.code for f in report.findings])

    def test_build_id_requires_complete_unambiguous_load_mapping(self) -> None:
        note = helpers.build_gnu_build_id_note(b"x" * 20)
        raw = helpers.build_synthetic_elf(sections=[
            helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, 0x2000, note),
            helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC, 0x4000, bytes(64)),
        ])
        for field_offset, value in ((8, 0x3000), (16, len(note) - 1), (12, 0x4000)):
            with self.subTest(ph_field=field_offset):
                # Mismatched VMA, truncated p_filesz, or another load at the same LMA.
                bad = bytearray(raw)
                struct.pack_into("<I", bad, 52 + field_offset, value)
                info = find_build_id(parse_elf_bytes(bytes(bad)))
                self.assertIsNotNone(info)
                self.assertEqual(info.paddr_ranges, ())

    def test_zero_global_definition_becomes_undefined(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            ref, cand = self._make_pair(
                Path(td),
                ref_symbols=[helpers.SynthSymbol("start", STB_GLOBAL, STT_OBJECT, 0, 0, "*ABS*")],
                cand_symbols=[helpers.SynthSymbol("start", STB_GLOBAL, STT_OBJECT, 0, 0, None)],
            )
            rep = run_parity(allow_partial=True, ref_elf_path=ref, cand_elf_path=cand)
            self.assertFalse(rep.passed)
            self.assertTrue(any(f.code == "SYMBOL_CHANGED" and "undefined" in f.message
                                for f in rep.findings))

    def test_symbol_global_rename_move_resize_add_remove_fail(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            tmp = Path(td)
            # Global rename fails
            ref_p, cand_p = self._make_pair(
                tmp,
                ref_symbols=[helpers.SynthSymbol("api_fn", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text")],
                cand_symbols=[helpers.SynthSymbol("api_fn_new", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text")],
            )
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertFalse(rep.passed)
            self.assertTrue(any(f.code == "NONLOCAL_SYMBOL_RENAME" for f in rep.findings))

            # Weak rename fails
            ref_p, cand_p = self._make_pair(
                tmp,
                ref_symbols=[helpers.SynthSymbol("weak_fn", STB_WEAK, STT_FUNC, 0x08000000, 16, ".text")],
                cand_symbols=[helpers.SynthSymbol("weak_fn2", STB_WEAK, STT_FUNC, 0x08000000, 16, ".text")],
            )
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertFalse(rep.passed)
            self.assertTrue(any(f.code == "NONLOCAL_SYMBOL_RENAME" for f in rep.findings))

            # Symbol moved & resized fails
            ref_p, cand_p = self._make_pair(
                tmp,
                ref_symbols=[helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text")],
                cand_symbols=[helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000004, 20, ".text")],
            )
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertFalse(rep.passed)
            self.assertTrue(any(f.code == "SYMBOL_CHANGED" for f in rep.findings))

            # Symbol added / removed fails
            ref_p, cand_p = self._make_pair(
                tmp,
                ref_symbols=[helpers.SynthSymbol("old_fn", STB_LOCAL, STT_FUNC, 0x08000000, 8, ".text")],
                cand_symbols=[helpers.SynthSymbol("new_fn", STB_LOCAL, STT_FUNC, 0x08000008, 12, ".text")],
            )
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertFalse(rep.passed)
            codes = {f.code for f in rep.findings}
            self.assertIn("SYMBOL_REMOVED", codes)
            self.assertIn("SYMBOL_ADDED", codes)

    def test_corrupt_elf_rejected_cleanly(self) -> None:
        bad_blobs = [
            b"",
            b"NOT_AN_ELF_FILE_AT_ALL" * 4,
            b"\x7fELF\x09\x01\x01" + b"\x00" * 60,  # bad class
            b"\x7fELF\x01\x09\x01" + b"\x00" * 60,  # bad endian
            b"\x7fELF\x01\x01\x01" + b"\x00" * 20,  # truncated header
        ]
        for idx, blob in enumerate(bad_blobs):
            with self.subTest(case=idx):
                with self.assertRaises(BinaryFormatError):
                    parse_elf_bytes(blob, source_name=f"bad_{idx}.elf")

        # Out-of-bounds section header table
        valid = helpers.build_synthetic_elf(
            sections=[helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC, 0x08000000, b"\x00" * 16)]
        )
        truncated = valid[:-10]
        with self.assertRaises(BinaryFormatError):
            parse_elf_bytes(truncated, source_name="trunc.elf")

    def test_build_id_vma_neq_lma_maps_to_physical_hex_address(self) -> None:
        """Build-id in a VMA != LMA PT_LOAD segment masks exact LMA range in HEX."""
        with tempfile.TemporaryDirectory(prefix="baregate_t_") as td:
            tmp = Path(td)
            ref_bid = bytes.fromhex("33" * 20)
            cand_bid = bytes.fromhex("44" * 20)
            ref_note = helpers.build_gnu_build_id_note(ref_bid)
            cand_note = helpers.build_gnu_build_id_note(cand_bid)

            note_vaddr = 0x20001000
            note_lma = 0x08001000
            ref_elf_bytes = helpers.build_synthetic_elf(
                sections=[
                    helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, note_vaddr, ref_note, lma=note_lma)
                ],
                symbols=[],
            )
            cand_elf_bytes = helpers.build_synthetic_elf(
                sections=[
                    helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, note_vaddr, cand_note, lma=note_lma)
                ],
                symbols=[],
            )
            ref_elf = tmp / "ref.elf"
            cand_elf = tmp / "cand.elf"
            ref_elf.write_bytes(ref_elf_bytes)
            cand_elf.write_bytes(cand_elf_bytes)

            bid_info = find_build_id(parse_elf_bytes(ref_elf_bytes))
            assert bid_info is not None
            self.assertEqual(bid_info.vaddr, note_vaddr + 16)
            self.assertEqual(bid_info.paddr_ranges, ((note_lma + 16, note_lma + 36),))

            ref_hex = tmp / "ref.hex"
            cand_hex = tmp / "cand.hex"
            ref_hex.write_text(helpers.build_ihex([(note_lma, ref_note)], start_linear=0x08000000), encoding="ascii")
            cand_hex.write_text(helpers.build_ihex([(note_lma, cand_note)], start_linear=0x08000000), encoding="ascii")

            rep = run_parity(
                allow_partial=True,
                ref_elf_path=ref_elf,
                cand_elf_path=cand_elf,
                ref_hex_path=ref_hex,
                cand_hex_path=cand_hex,
            )
            self.assertTrue(rep.passed, rep.format_text())
            assert rep.hex_summary is not None
            self.assertEqual(rep.hex_summary["masked_bytes"], 20)
            self.assertEqual(rep.hex_summary["diff_bytes"], 0)

            # Mutating 1 byte in the note header (before digest) in HEX fails.
            bad_note = bytearray(cand_note)
            bad_note[0] ^= 0x01
            bad_hex = tmp / "bad.hex"
            bad_hex.write_text(helpers.build_ihex([(note_lma, bytes(bad_note))], start_linear=0x08000000), encoding="ascii")
            rep_bad = run_parity(
                allow_partial=True,
                ref_elf_path=ref_elf,
                cand_elf_path=cand_elf,
                ref_hex_path=ref_hex,
                cand_hex_path=bad_hex,
            )
            self.assertFalse(rep_bad.passed)
            self.assertTrue(any(f.category == "hex" and f.code == "BYTE_DIFF" for f in rep_bad.findings))


class TestIntelHex(unittest.TestCase):
    def test_all_record_types_00_to_05_and_comparison(self) -> None:
        seg_hex = helpers.build_ihex(
            [(0x00010010, b"\x01\x02\x03\x04"), (0x00010014, b"\x05\x06")],
            start_segment=(0x1000, 0x0010),
            use_segment_records=True,
        )
        img = parse_ihex_text(seg_hex)
        self.assertEqual(img.start_segment, (0x1000, 0x0010))
        self.assertEqual(img.total_bytes, 6)
        self.assertEqual(img.segments, ((0x00010010, b"\x01\x02\x03\x04\x05\x06"),))

        lin_a = parse_ihex_text(
            helpers.build_ihex([(0x08000000, b"\x10\x20\x30\x40")], start_linear=0x08000000)
        )
        lin_b = parse_ihex_text(
            helpers.build_ihex([(0x08000000, b"\x10\xFF\x30\x40")], start_linear=0x08000000)
        )
        # Masked at 0x08000001..0x08000002 -> matches
        cmp_masked = compare_hex_images(lin_a, lin_b, masked_ranges=((0x08000001, 0x08000002),))
        self.assertTrue(cmp_masked.matched)
        self.assertEqual(cmp_masked.masked_bytes, 1)

        # Unmasked -> fails with exact 1-byte diff
        cmp_raw = compare_hex_images(lin_a, lin_b)
        self.assertFalse(cmp_raw.matched)
        self.assertEqual(cmp_raw.diff_bytes, 1)
        self.assertEqual(cmp_raw.diffs[0].address, 0x08000001)

    def test_linear_and_segment_crossing_and_overlap(self) -> None:
        rec = helpers.ihex_record
        eof = rec(0, 1, b"")
        crossing = rec(0xFFFF, 0, b"ab")
        upper_one = rec(0, 4, b"\x00\x01")
        linear = parse_ihex_text("\n".join([upper_one, crossing, eof]))
        self.assertEqual(linear.segments, ((0x1FFFF, b"ab"),))
        segmented = parse_ihex_text("\n".join([rec(0, 2, b"\x10\x00"), crossing, eof]))
        self.assertEqual(segmented.segments, ((0x10000, b"b"), (0x1FFFF, b"a")))
        wrap = parse_ihex_text("\n".join([rec(0, 4, b"\xff\xff"), crossing, eof]))
        self.assertEqual(wrap.segments, ((0, b"b"), (0xFFFFFFFF, b"a")))
        upper_two = rec(0, 4, b"\x00\x02")
        for first, second in (
            ([upper_one, crossing], [upper_two, rec(0, 0, b"x")]),
            ([upper_two, rec(0, 0, b"x")], [upper_one, crossing]),
        ):
            with self.assertRaisesRegex(BinaryFormatError, "overlapping"):
                parse_ihex_text("\n".join(first + second + [eof]))

    def test_internal_spaces_and_multiple_start_records_rejected(self) -> None:
        rec = helpers.ihex_record
        eof = rec(0, 1, b"")
        seg, lin = rec(0, 3, bytes(4)), rec(0, 5, bytes(4))
        for records in ([":00  000001FF"], [seg, seg, eof], [lin, lin, eof], [seg, lin, eof]):
            with self.subTest(records=records), self.assertRaises(BinaryFormatError):
                parse_ihex_text("\n".join(records))

    def test_ihex_strict_error_conditions(self) -> None:
        # Bad checksum
        with self.assertRaises(BinaryFormatError):
            parse_ihex_text(":01000000AA00\n:00000001FF\n")
        # Missing EOF
        with self.assertRaises(BinaryFormatError):
            parse_ihex_text(helpers.ihex_record(0, 0x00, b"\x01\x02") + "\n")
        # Data after EOF
        with self.assertRaises(BinaryFormatError):
            parse_ihex_text(
                helpers.ihex_record(0, 0x01, b"")
                + "\n"
                + helpers.ihex_record(0, 0x00, b"\x01")
                + "\n"
            )
        # Duplicate / overlapping address
        with self.assertRaises(BinaryFormatError):
            parse_ihex_text(
                "\n".join(
                    [
                        helpers.ihex_record(0x0010, 0x00, b"\x01\x02\x03\x04"),
                        helpers.ihex_record(0x0012, 0x00, b"\x05\x06"),
                        helpers.ihex_record(0, 0x01, b""),
                    ]
                )
            )
        # Out-of-order overlap
        with self.assertRaises(BinaryFormatError):
            parse_ihex_text(
                "\n".join(
                    [
                        helpers.ihex_record(0x0020, 0x00, b"\x01\x02\x03\x04"),
                        helpers.ihex_record(0x001E, 0x00, b"\xAA\xBB\xCC"),
                        helpers.ihex_record(0, 0x01, b""),
                    ]
                )
            )
        # Byte count mismatch
        with self.assertRaises(BinaryFormatError):
            parse_ihex_text(":04000000AA52\n:00000001FF\n")
        # Missing leading colon
        with self.assertRaises(BinaryFormatError):
            parse_ihex_text("00000001FF\n")


class TestLinkerMap(unittest.TestCase):
    def test_gnu_ld_wrapped_and_single_line_and_debug_info_separation(self) -> None:
        ref_txt = (
            "Linker script and memory map\n\n"
            ".text           0x08000000     0x1000\n"
            " .text.main     0x08000000      0x100 main.o\n"
            ".note.gnu.build-id\n"
            "                0x08001000       0x24\n"
            ".data           0x20000000       0x40 load address 0x08001024\n"
            ".debug_info     0x00000000     0x2000\n"
            ".comment        0x00000000       0x30\n"
            "Cross Reference Table\n"
            "foo 0x0 0x0\n"
        )
        cand_txt = (
            "Linker script and memory map\n\n"
            ".text           0x08000000     0x1000\n"
            ".note.gnu.build-id\n"
            "                0x08001000       0x24\n"
            ".data           0x20000000       0x40 load address 0x08001024\n"
            ".debug_info     0x00000000     0x2400\n"
            ".comment        0x00000000       0x44\n"
        )
        m_ref = parse_ldmap_text(ref_txt)
        m_cand = parse_ldmap_text(cand_txt)
        self.assertEqual(m_ref.flavor, "gnu-ld")
        self.assertEqual([s.name for s in m_ref.sections], [".text", ".note.gnu.build-id", ".data", ".debug_info", ".comment"])
        diffs = compare_linker_maps(m_ref, m_cand)
        self.assertEqual(len(diffs), 2)
        self.assertTrue(all(d.severity == "INFO" for d in diffs))

        # Allocated section drift becomes DIFF.
        cand_drift = cand_txt.replace("0x1000", "0x1004", 1)
        diffs2 = compare_linker_maps(m_ref, parse_ldmap_text(cand_drift))
        self.assertTrue(any(d.severity == "DIFF" and d.section == ".text" for d in diffs2))

    def test_lld_map_format(self) -> None:
        lld_ref = (
            "             VMA              LMA     Size Align Out     In      Symbol\n"
            "         8000000          8000000      200     4 .text\n"
            "         8000000          8000000      200     4         main.o:(.text)\n"
            "        20000000          8000200       20     4 .data\n"
            "               0                0      100     1 .debug_line\n"
        )
        lld_cand = lld_ref.replace("      20 ", "      24 ")
        m1 = parse_ldmap_text(lld_ref)
        m2 = parse_ldmap_text(lld_cand)
        self.assertEqual(m1.flavor, "lld")
        self.assertEqual([s.name for s in m1.sections], [".text", ".data", ".debug_line"])
        diffs = compare_linker_maps(m1, m2)
        self.assertEqual(len(diffs), 1)
        self.assertEqual(diffs[0].severity, "DIFF")
        self.assertEqual(diffs[0].section, ".data")

    def test_empty_and_header_only_maps_rejected(self) -> None:
        for text in ("", "Linker script and memory map\n", "VMA LMA Size Align Out In Symbol\n"):
            with self.subTest(text=text), self.assertRaises(BinaryFormatError):
                parse_ldmap_text(text)

    def test_duplicate_output_sections_preserved(self) -> None:
        header = "Linker script and memory map\n"
        first, last = ".text 0x100 0x10\n", ".text 0x200 0x10\n"
        ref = parse_ldmap_text(header + first + last)
        changed = parse_ldmap_text(header + ".text 0x100 0x11\n" + last)
        removed = parse_ldmap_text(header + last)
        self.assertEqual([d.kind for d in compare_linker_maps(ref, changed)], ["MAP_SECTION_CHANGED"])
        self.assertIn("MAP_SECTION_REMOVED", [d.kind for d in compare_linker_maps(ref, removed)])

    def test_unrecognized_map_raises(self) -> None:
        with self.assertRaises(BinaryFormatError):
            parse_ldmap_text("random text without any linker map header\n")


if __name__ == "__main__":
    unittest.main()
