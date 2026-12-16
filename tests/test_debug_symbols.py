"""Tests for excluding non-ALLOC debug-section symbols during .symtab parity."""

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
    SHF_ALLOC,
    SHF_EXECINSTR,
    SHF_WRITE,
    SHN_ABS,
    SHN_COMMON,
    SHN_UNDEF,
    SHN_XINDEX,
    SHT_NOBITS,
    SHT_NOTE,
    SHT_PROGBITS,
    STB_GLOBAL,
    STB_LOCAL,
    STB_WEAK,
    STT_FUNC,
    STT_NOTYPE,
    STT_OBJECT,
    STT_SECTION,
    parse_elf_bytes,
)
from baregate.errors import BinaryFormatError  # noqa: E402
from baregate.parity import ParityReport, run_parity  # noqa: E402


def _invoke_cli(args: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = baregate_main(args)
    return rc, out.getvalue(), err.getvalue()


class TestDebugSectionSymbolFiltering(unittest.TestCase):
    def _base_sections(
        self,
        *,
        endian: str = "<",
        bid: bytes = bytes.fromhex("11" * 20),
        extra: list[helpers.SynthSection] | None = None,
    ) -> list[helpers.SynthSection]:
        note = helpers.build_gnu_build_id_note(bid, endian=endian)
        sections = [
            helpers.SynthSection(
                ".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, bytes(range(32))
            ),
            helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, 0x08000100, note),
            helpers.SynthSection(
                ".data", SHT_PROGBITS, SHF_ALLOC | SHF_WRITE, 0x20000000, b"\xAA\xBB\xCC\xDD" * 4, lma=0x08000200
            ),
        ]
        if extra:
            sections.extend(extra)
        return sections

    def _write_pair(
        self,
        tmp: Path,
        *,
        bits: int = 32,
        endian: str = "<",
        ref_extra_secs: list[helpers.SynthSection] | None = None,
        cand_extra_secs: list[helpers.SynthSection] | None = None,
        ref_symbols: list[helpers.SynthSymbol] | None = None,
        cand_symbols: list[helpers.SynthSymbol] | None = None,
        ref_include_symtab: bool = True,
        cand_include_symtab: bool = True,
    ) -> tuple[Path, Path]:
        ref_bytes = helpers.build_synthetic_elf(
            bits=bits,
            endian=endian,
            sections=self._base_sections(
                endian=endian, bid=bytes.fromhex("11" * 20), extra=ref_extra_secs
            ),
            symbols=ref_symbols,
            include_symtab=ref_include_symtab,
        )
        cand_bytes = helpers.build_synthetic_elf(
            bits=bits,
            endian=endian,
            sections=self._base_sections(
                endian=endian, bid=bytes.fromhex("22" * 20), extra=cand_extra_secs
            ),
            symbols=cand_symbols,
            include_symtab=cand_include_symtab,
        )
        ref_p = tmp / f"ref_{bits}_{endian == '>'}.elf"
        cand_p = tmp / f"cand_{bits}_{endian == '>'}.elf"
        ref_p.write_bytes(ref_bytes)
        cand_p.write_bytes(cand_bytes)
        return ref_p, cand_p

    def test_lto_g3_debug_section_symbols_excluded_elf32_and_elf64(self) -> None:
        """Main regression: GCC LTO + -g3 debug-section symbols must not cause false FAIL."""
        debug_secs_ref = [
            helpers.SynthSection(".debug_info", SHT_PROGBITS, 0, 0, b"\x01" * 64, in_load=False, align=1),
            helpers.SynthSection(".debug_line", SHT_PROGBITS, 0, 0, b"\x02" * 32, in_load=False, align=1),
            helpers.SynthSection(".zdebug_info", SHT_PROGBITS, 0, 0, b"\x03" * 24, in_load=False, align=1),
            helpers.SynthSection(".gnu.debuglto_.debug_info", SHT_PROGBITS, 0, 0, b"\x04" * 24, in_load=False, align=1),
        ]
        debug_secs_cand = [
            helpers.SynthSection(".debug_info", SHT_PROGBITS, 0, 0, b"\x11" * 80, in_load=False, align=1),
            helpers.SynthSection(".debug_line", SHT_PROGBITS, 0, 0, b"\x12" * 40, in_load=False, align=1),
            helpers.SynthSection(".zdebug_info", SHT_PROGBITS, 0, 0, b"\x13" * 28, in_load=False, align=1),
            helpers.SynthSection(".gnu.debuglto_.debug_info", SHT_PROGBITS, 0, 0, b"\x14" * 32, in_load=False, align=1),
        ]

        runtime_syms = [
            helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text"),
            helpers.SynthSymbol("g_cfg", STB_GLOBAL, STT_OBJECT, 0x20000000, 16, ".data"),
        ]
        ref_debug_syms = [
            helpers.SynthSymbol("can.c.e80443b3", STB_WEAK, STT_NOTYPE, 0x10, 0, ".debug_info"),
            helpers.SynthSymbol("", STB_LOCAL, STT_NOTYPE, 0x00, 0, ".debug_info"),
            helpers.SynthSymbol("", STB_LOCAL, STT_NOTYPE, 0x24, 0, ".debug_line"),
            helpers.SynthSymbol("", STB_LOCAL, STT_SECTION, 0x00, 0, ".debug_info"),
            helpers.SynthSymbol("zsym_ref", STB_WEAK, STT_NOTYPE, 0x04, 0, ".zdebug_info"),
            helpers.SynthSymbol("lto_ref", STB_WEAK, STT_NOTYPE, 0x08, 0, ".gnu.debuglto_.debug_info"),
        ]
        cand_debug_syms = [
            helpers.SynthSymbol("can.c.99aabbcc", STB_WEAK, STT_NOTYPE, 0x10, 0, ".debug_info"),
            helpers.SynthSymbol("", STB_LOCAL, STT_NOTYPE, 0x00, 0, ".debug_info"),
            helpers.SynthSymbol("", STB_LOCAL, STT_NOTYPE, 0x28, 0, ".debug_info"),
            helpers.SynthSymbol("", STB_LOCAL, STT_NOTYPE, 0x30, 0, ".debug_line"),
            helpers.SynthSymbol("", STB_LOCAL, STT_SECTION, 0x00, 0, ".debug_info"),
            helpers.SynthSymbol("zsym_cand", STB_WEAK, STT_NOTYPE, 0x0C, 0, ".zdebug_info"),
            helpers.SynthSymbol("lto_cand", STB_WEAK, STT_NOTYPE, 0x10, 0, ".gnu.debuglto_.debug_info"),
            helpers.SynthSymbol("lto_extra", STB_LOCAL, STT_NOTYPE, 0x14, 0, ".gnu.debuglto_.debug_info"),
        ]

        for bits in (32, 64):
            for endian in ("<", ">"):
                with self.subTest(bits=bits, endian=endian):
                    with tempfile.TemporaryDirectory(prefix="baregate_dbg_") as td:
                        ref_p, cand_p = self._write_pair(
                            Path(td),
                            bits=bits,
                            endian=endian,
                            ref_extra_secs=debug_secs_ref,
                            cand_extra_secs=debug_secs_cand,
                            ref_symbols=runtime_syms + ref_debug_syms,
                            cand_symbols=runtime_syms + cand_debug_syms,
                        )
                        rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
                        self.assertTrue(rep.passed, rep.format_text())
                        self.assertEqual(rep.exit_code, 0)
                        self.assertEqual(rep.symbol_summary["ref_count"], 8)
                        self.assertEqual(rep.symbol_summary["cand_count"], 10)
                        self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 6)
                        self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 8)
                        self.assertTrue(rep.symbol_summary["counts_include_debug_excluded"])
                        self.assertEqual(rep.symbol_summary["local_renames"], 0)
                        self.assertEqual(rep.symbol_summary["diffs"], 0)

                        # Verify text and JSON reports expose excluded counts and count semantics.
                        text = rep.format_text()
                        self.assertIn("debug-section symbols excluded: ref=6, cand=8", text)
                        self.assertIn("included in ref/cand counts", text)

                        rc, out, err = _invoke_cli(
                            [
                                "parity",
                                "--allow-partial",
                                "--ref-elf",
                                str(ref_p),
                                "--cand-elf",
                                str(cand_p),
                                "--format",
                                "json",
                            ]
                        )
                        self.assertEqual(rc, 0, err)
                        payload = json.loads(out)
                        syms = payload["symbols"]
                        self.assertEqual(syms["ref_count"], 8)
                        self.assertEqual(syms["cand_count"], 10)
                        self.assertEqual(syms["ref_debug_excluded"], 6)
                        self.assertEqual(syms["cand_debug_excluded"], 8)
                        self.assertIs(syms["counts_include_debug_excluded"], True)
                        self.assertEqual(syms["local_renames"], 0)
                        self.assertEqual(syms["diffs"], 0)

    def test_non_alloc_heap_stack_and_non_debug_sections_still_compared(self) -> None:
        """Non-ALLOC sections like .heap, .stack, .comment, and .gnu.debuglto must still fail on change."""
        cases = [
            (".heap", SHT_NOBITS, "__HeapLimit", 0x20004000, 0x20004100),
            (".stack", SHT_NOBITS, "__StackTop", 0x20008000, 0x20007F00),
            (".comment", SHT_PROGBITS, "comment_sym", 0x0, 0x4),
            (".gnu.debuglto", SHT_PROGBITS, "not_debuglto_prefix", 0x0, 0x4),
            (".gnu_debuglink", SHT_PROGBITS, "not_debug_prefix", 0x0, 0x4),
        ]
        for bits in (32, 64):
            for sec_name, sh_type, sym_name, ref_val, cand_val in cases:
                with self.subTest(bits=bits, section=sec_name, symbol=sym_name):
                    with tempfile.TemporaryDirectory(prefix="baregate_nonalloc_") as td:
                        sec = helpers.SynthSection(
                            sec_name,
                            sh_type,
                            0,  # non-ALLOC
                            0x20004000 if sh_type == SHT_NOBITS else 0,
                            b"" if sh_type == SHT_NOBITS else b"meta",
                            size_override=0x100 if sh_type == SHT_NOBITS else None,
                            in_load=False,
                            align=1,
                        )
                        ref_p, cand_p = self._write_pair(
                            Path(td),
                            bits=bits,
                            ref_extra_secs=[sec],
                            cand_extra_secs=[sec],
                            ref_symbols=[helpers.SynthSymbol(sym_name, STB_GLOBAL, STT_NOTYPE, ref_val, 0, sec_name)],
                            cand_symbols=[helpers.SynthSymbol(sym_name, STB_GLOBAL, STT_NOTYPE, cand_val, 0, sec_name)],
                        )
                        rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
                        self.assertFalse(rep.passed, f"Expected FAIL for {sec_name} symbol change")
                        self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 0)
                        self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 0)
                        self.assertIn("SYMBOL_CHANGED", [f.code for f in rep.findings])

    def test_alloc_debug_named_section_still_compared(self) -> None:
        """A section named .debug_info that has SHF_ALLOC set must NOT be excluded."""
        with tempfile.TemporaryDirectory(prefix="baregate_alloc_dbg_") as td:
            sec = helpers.SynthSection(
                ".debug_info", SHT_PROGBITS, SHF_ALLOC, 0x08000300, b"\x00" * 16, in_load=True
            )
            ref_p, cand_p = self._write_pair(
                Path(td),
                ref_extra_secs=[sec],
                cand_extra_secs=[sec],
                ref_symbols=[helpers.SynthSymbol("alloc_dbg_sym", STB_GLOBAL, STT_OBJECT, 0x08000300, 4, ".debug_info")],
                cand_symbols=[helpers.SynthSymbol("alloc_dbg_sym", STB_GLOBAL, STT_OBJECT, 0x08000304, 4, ".debug_info")],
            )
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 0)
            self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 0)
            self.assertIn("SYMBOL_CHANGED", [f.code for f in rep.findings])

    def test_alloc_flag_alone_keeps_debug_named_section_compared(self) -> None:
        """SHF_ALLOC alone keeps symbols compared, even at address 0 and outside every PT_LOAD."""
        for bits in (32, 64):
            with self.subTest(bits=bits), tempfile.TemporaryDirectory(prefix="baregate_alloc_only_") as td:
                sec = helpers.SynthSection(".debug_info", SHT_PROGBITS, SHF_ALLOC, 0, b"\x00" * 16, in_load=False)
                ref_p, cand_p = self._write_pair(
                    Path(td),
                    bits=bits,
                    ref_extra_secs=[sec],
                    cand_extra_secs=[sec],
                    ref_symbols=[helpers.SynthSymbol("alloc_dbg_sym", STB_GLOBAL, STT_OBJECT, 0, 4, ".debug_info")],
                    cand_symbols=[helpers.SynthSymbol("alloc_dbg_sym", STB_GLOBAL, STT_OBJECT, 4, 4, ".debug_info")],
                )
                rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
                self.assertFalse(rep.passed)
                self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 0)
                self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 0)
                self.assertIn("SYMBOL_CHANGED", [f.code for f in rep.findings])

    def test_runtime_symbol_change_still_fails_with_debug_symbols_present(self) -> None:
        """Runtime symbol mutation still fails while debug-section symbols are excluded."""
        with tempfile.TemporaryDirectory(prefix="baregate_rt_fail_") as td:
            dbg = helpers.SynthSection(".debug_info", SHT_PROGBITS, 0, 0, b"\x00" * 32, in_load=False, align=1)
            ref_p, cand_p = self._write_pair(
                Path(td),
                ref_extra_secs=[dbg],
                cand_extra_secs=[dbg],
                ref_symbols=[
                    helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text"),
                    helpers.SynthSymbol("unit.c.11111111", STB_WEAK, STT_NOTYPE, 0x0, 0, ".debug_info"),
                ],
                cand_symbols=[
                    helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000004, 16, ".text"),
                    helpers.SynthSymbol("unit.c.22222222", STB_WEAK, STT_NOTYPE, 0x4, 0, ".debug_info"),
                ],
            )
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 1)
            self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 1)
            self.assertEqual([f.code for f in rep.findings], ["SYMBOL_CHANGED"])

    def test_special_and_undetermined_section_indices_stay_compared(self) -> None:
        """UNDEF, ABS, COMMON, SHN_XINDEX, out-of-range shndx, and unnamed sections stay compared."""
        special_cases = [
            ("undef", SHN_UNDEF, 0, 4),
            ("abs", SHN_ABS, 0x1000, 0x2000),
            ("common", SHN_COMMON, 4, 8),
            ("xindex", SHN_XINDEX, 0x10, 0x20),
            ("out_of_range", 99, 0x10, 0x20),
        ]
        for label, shndx, ref_val, cand_val in special_cases:
            with self.subTest(case=label, shndx=shndx):
                with tempfile.TemporaryDirectory(prefix="baregate_shn_") as td:
                    ref_p, cand_p = self._write_pair(
                        Path(td),
                        ref_symbols=[
                            helpers.SynthSymbol(
                                f"sym_{label}", STB_GLOBAL, STT_OBJECT, ref_val, 4, shndx_override=shndx
                            )
                        ],
                        cand_symbols=[
                            helpers.SynthSymbol(
                                f"sym_{label}", STB_GLOBAL, STT_OBJECT, cand_val, 4, shndx_override=shndx
                            )
                        ],
                    )
                    rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
                    self.assertFalse(rep.passed, f"Expected FAIL for {label}")
                    self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 0)
                    self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 0)
                    self.assertIn("SYMBOL_CHANGED", [f.code for f in rep.findings])

        # Unnamed section (e_shstrndx == 0) cannot be identified as a debug section -> stays compared.
        with tempfile.TemporaryDirectory(prefix="baregate_noshstr_") as td:
            tmp = Path(td)
            dbg = helpers.SynthSection(".debug_info", SHT_PROGBITS, 0, 0, b"\x00" * 16, in_load=False, align=1)
            ref_raw = bytearray(
                helpers.build_synthetic_elf(
                    bits=32,
                    sections=[
                        helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, b"\x01" * 16),
                        dbg,
                    ],
                    symbols=[helpers.SynthSymbol("anon_sec_sym", STB_GLOBAL, STT_NOTYPE, 0x0, 0, ".debug_info")],
                )
            )
            cand_raw = bytearray(
                helpers.build_synthetic_elf(
                    bits=32,
                    sections=[
                        helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, b"\x01" * 16),
                        dbg,
                    ],
                    symbols=[helpers.SynthSymbol("anon_sec_sym", STB_GLOBAL, STT_NOTYPE, 0x4, 0, ".debug_info")],
                )
            )
            # Clear e_shstrndx (offset 50 in ELF32 header) so section names cannot be determined.
            struct.pack_into("<H", ref_raw, 50, 0)
            struct.pack_into("<H", cand_raw, 50, 0)
            ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
            ref_p.write_bytes(ref_raw)
            cand_p.write_bytes(cand_raw)
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 0)
            self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 0)
            self.assertIn("SYMBOL_CHANGED", [f.code for f in rep.findings])

    def test_debug_to_other_section_or_undef_fails(self) -> None:
        """A symbol in a debug section on one side and non-debug or UNDEF on the other must FAIL."""
        dbg = helpers.SynthSection(".debug_info", SHT_PROGBITS, 0, 0, b"\x00" * 32, in_load=False, align=1)
        heap = helpers.SynthSection(".heap", SHT_NOBITS, 0, 0x20004000, size_override=0x100, in_load=False, align=1)
        alloc_dbg = helpers.SynthSection(".debug_info", SHT_PROGBITS, SHF_ALLOC, 0x08000300, b"\x00" * 16)

        cases = [
            (
                "debug_to_text",
                [dbg],
                [dbg],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".debug_info")],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text")],
                1,
                0,
                "SYMBOL_ADDED",
            ),
            (
                "text_to_debug",
                [dbg],
                [dbg],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text")],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".debug_info")],
                0,
                1,
                "SYMBOL_REMOVED",
            ),
            (
                "debug_to_undef",
                [dbg],
                [dbg],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_NOTYPE, 0, 0, ".debug_info")],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_NOTYPE, 0, 0, None)],
                1,
                0,
                "SYMBOL_ADDED",
            ),
            (
                "debug_to_heap",
                [dbg, heap],
                [dbg, heap],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_NOTYPE, 0x20004000, 0, ".debug_info")],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_NOTYPE, 0x20004000, 0, ".heap")],
                1,
                0,
                "SYMBOL_ADDED",
            ),
            (
                "debug_to_abs",
                [dbg],
                [dbg],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_NOTYPE, 0x10, 0, ".debug_info")],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_NOTYPE, 0x10, 0, "*ABS*")],
                1,
                0,
                "SYMBOL_ADDED",
            ),
            (
                "non_alloc_debug_to_alloc_debug",
                [dbg],
                [alloc_dbg],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_NOTYPE, 0x08000300, 0, ".debug_info")],
                [helpers.SynthSymbol("moved_sym", STB_GLOBAL, STT_NOTYPE, 0x08000300, 0, ".debug_info")],
                1,
                0,
                "SYMBOL_ADDED",
            ),
            (
                "local_debug_to_text",
                [dbg],
                [dbg],
                [helpers.SynthSymbol("moved_local", STB_LOCAL, STT_FUNC, 0x08000010, 16, ".debug_info")],
                [helpers.SynthSymbol("moved_local", STB_LOCAL, STT_FUNC, 0x08000010, 16, ".text")],
                1,
                0,
                "SYMBOL_ADDED",
            ),
        ]
        for bits in (32, 64):
            for label, ref_secs, cand_secs, ref_syms, cand_syms, ref_ex, cand_ex, expected_code in cases:
                with self.subTest(bits=bits, case=label):
                    with tempfile.TemporaryDirectory(prefix="baregate_move_") as td:
                        ref_p, cand_p = self._write_pair(
                            Path(td),
                            bits=bits,
                            ref_extra_secs=ref_secs,
                            cand_extra_secs=cand_secs,
                            ref_symbols=ref_syms,
                            cand_symbols=cand_syms,
                        )
                        rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
                        self.assertFalse(rep.passed, f"Expected FAIL for {label}")
                        self.assertEqual(rep.symbol_summary["ref_debug_excluded"], ref_ex)
                        self.assertEqual(rep.symbol_summary["cand_debug_excluded"], cand_ex)
                        self.assertIn(expected_code, [f.code for f in rep.findings])

    def test_debug_only_symtab_and_missing_symtab_behaviour(self) -> None:
        """Files with only debug-section symbols preserve .symtab presence semantics."""
        dbg = helpers.SynthSection(".debug_info", SHT_PROGBITS, 0, 0, b"\x00" * 32, in_load=False, align=1)
        ref_dbg_only = [
            helpers.SynthSymbol("a.c.1111", STB_WEAK, STT_NOTYPE, 0x0, 0, ".debug_info"),
            helpers.SynthSymbol("", STB_LOCAL, STT_NOTYPE, 0x4, 0, ".debug_info"),
        ]
        cand_dbg_only = [
            helpers.SynthSymbol("a.c.2222", STB_WEAK, STT_NOTYPE, 0x8, 0, ".debug_info"),
        ]

        with tempfile.TemporaryDirectory(prefix="baregate_dbgonly_") as td:
            tmp = Path(td)
            # 1. Both have .symtab with only debug-section symbols -> PASS, no NO_SYMTAB.
            ref_p, cand_p = self._write_pair(
                tmp,
                ref_extra_secs=[dbg],
                cand_extra_secs=[dbg],
                ref_symbols=ref_dbg_only,
                cand_symbols=cand_dbg_only,
            )
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
            self.assertTrue(rep.passed, rep.format_text())
            self.assertEqual(rep.findings, ())
            self.assertEqual(rep.symbol_summary["ref_count"], 2)
            self.assertEqual(rep.symbol_summary["cand_count"], 1)
            self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 2)
            self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 1)
            self.assertTrue(rep.symbol_summary["counts_include_debug_excluded"])

            # 2. One side has debug-only .symtab, other side has empty .symtab -> PASS, no NO_SYMTAB.
            ref_p2, cand_p2 = self._write_pair(
                tmp,
                ref_extra_secs=[dbg],
                cand_extra_secs=[],
                ref_symbols=ref_dbg_only,
                cand_symbols=[],
            )
            rep2 = run_parity(allow_partial=True, ref_elf_path=ref_p2, cand_elf_path=cand_p2)
            self.assertTrue(rep2.passed, rep2.format_text())
            self.assertEqual(rep2.findings, ())
            self.assertEqual(rep2.symbol_summary["ref_debug_excluded"], 2)
            self.assertEqual(rep2.symbol_summary["cand_debug_excluded"], 0)
            self.assertIn(
                "debug-section symbols excluded: ref=2, cand=0 (included in ref/cand counts)",
                rep2.format_text(),
            )

            # 2b. Only candidate side has debug symbols -> text line still shown.
            rep2b = run_parity(allow_partial=True, ref_elf_path=cand_p2, cand_elf_path=ref_p2)
            self.assertTrue(rep2b.passed, rep2b.format_text())
            self.assertEqual(rep2b.symbol_summary["ref_debug_excluded"], 0)
            self.assertEqual(rep2b.symbol_summary["cand_debug_excluded"], 2)
            self.assertIn(
                "debug-section symbols excluded: ref=0, cand=2 (included in ref/cand counts)",
                rep2b.format_text(),
            )

            # 2c. Neither side excludes any debug symbols -> text line omitted, JSON keys kept.
            ref_zero, cand_zero = self._write_pair(
                tmp,
                ref_symbols=[helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text")],
                cand_symbols=[helpers.SynthSymbol("main", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text")],
            )
            rep_zero = run_parity(allow_partial=True, ref_elf_path=ref_zero, cand_elf_path=cand_zero)
            self.assertTrue(rep_zero.passed, rep_zero.format_text())
            self.assertNotIn("debug-section symbols excluded", rep_zero.format_text())
            zero_json = rep_zero.to_dict()["symbols"]
            self.assertEqual(zero_json["ref_debug_excluded"], 0)
            self.assertEqual(zero_json["cand_debug_excluded"], 0)
            self.assertIs(zero_json["counts_include_debug_excluded"], True)

            # 3. One side has debug-only .symtab, other side has NO .symtab -> FAIL (SYMTAB_PRESENCE_DIFF).
            ref_p3, cand_p3 = self._write_pair(
                tmp,
                ref_extra_secs=[dbg],
                cand_extra_secs=[],
                ref_symbols=ref_dbg_only,
                cand_include_symtab=False,
            )
            rep3 = run_parity(allow_partial=True, ref_elf_path=ref_p3, cand_elf_path=cand_p3)
            self.assertFalse(rep3.passed)
            self.assertEqual([f.code for f in rep3.findings], ["SYMTAB_PRESENCE_DIFF"])
            self.assertEqual(rep3.symbol_summary["ref_count"], 2)
            self.assertEqual(rep3.symbol_summary["cand_count"], 0)
            self.assertEqual(rep3.symbol_summary["ref_debug_excluded"], 0)
            self.assertEqual(rep3.symbol_summary["cand_debug_excluded"], 0)

            # 4. Neither side has .symtab -> PASS with NO_SYMTAB INFO and 0 excluded counts.
            ref_p4, cand_p4 = self._write_pair(
                tmp,
                ref_include_symtab=False,
                cand_include_symtab=False,
            )
            rep4 = run_parity(allow_partial=True, ref_elf_path=ref_p4, cand_elf_path=cand_p4)
            self.assertTrue(rep4.passed)
            self.assertEqual([f.code for f in rep4.findings], ["NO_SYMTAB"])
            self.assertEqual(rep4.symbol_summary["ref_debug_excluded"], 0)
            self.assertEqual(rep4.symbol_summary["cand_debug_excluded"], 0)
            self.assertTrue(rep4.symbol_summary["counts_include_debug_excluded"])

            # 5. Debug-only on ref vs debug + runtime symbol on cand -> FAIL (SYMBOL_ADDED).
            ref_p5, cand_p5 = self._write_pair(
                tmp,
                ref_extra_secs=[dbg],
                cand_extra_secs=[dbg],
                ref_symbols=ref_dbg_only,
                cand_symbols=cand_dbg_only
                + [helpers.SynthSymbol("runtime_fn", STB_GLOBAL, STT_FUNC, 0x08000000, 16, ".text")],
            )
            rep5 = run_parity(allow_partial=True, ref_elf_path=ref_p5, cand_elf_path=cand_p5)
            self.assertFalse(rep5.passed)
            self.assertEqual([f.code for f in rep5.findings], ["SYMBOL_ADDED"])

    def test_strict_renames_and_build_id_symbol_unchanged(self) -> None:
        """--strict-renames and --build-id-symbol work identically alongside debug-section symbols."""
        with tempfile.TemporaryDirectory(prefix="baregate_flags_") as td:
            tmp = Path(td)
            dbg = helpers.SynthSection(".debug_info", SHT_PROGBITS, 0, 0, b"\x00" * 32, in_load=False, align=1)
            prefix = b"RO_PREFIX_123456"
            ref_note = helpers.build_gnu_build_id_note(bytes.fromhex("AA" * 20))
            cand_note = helpers.build_gnu_build_id_note(bytes.fromhex("BB" * 20))
            ro_vaddr = 0x08000400
            bid_vaddr = ro_vaddr + len(prefix)

            ref_p = tmp / "ref.elf"
            cand_p = tmp / "cand.elf"
            ref_p.write_bytes(
                helpers.build_synthetic_elf(
                    sections=[
                        helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, b"\x01" * 32),
                        helpers.SynthSection(".rodata", SHT_PROGBITS, SHF_ALLOC, ro_vaddr, prefix + ref_note),
                        dbg,
                    ],
                    symbols=[
                        helpers.SynthSymbol("__fw_bid", STB_GLOBAL, STT_OBJECT, bid_vaddr, len(ref_note), ".rodata"),
                        helpers.SynthSymbol("helper_v1", STB_LOCAL, STT_FUNC, 0x08000010, 16, ".text"),
                        helpers.SynthSymbol("dbg_a", STB_LOCAL, STT_NOTYPE, 0x0, 0, ".debug_info"),
                    ],
                )
            )
            cand_p.write_bytes(
                helpers.build_synthetic_elf(
                    sections=[
                        helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, b"\x01" * 32),
                        helpers.SynthSection(".rodata", SHT_PROGBITS, SHF_ALLOC, ro_vaddr, prefix + cand_note),
                        dbg,
                    ],
                    symbols=[
                        helpers.SynthSymbol("__fw_bid", STB_GLOBAL, STT_OBJECT, bid_vaddr, len(cand_note), ".rodata"),
                        helpers.SynthSymbol("helper_v2", STB_LOCAL, STT_FUNC, 0x08000010, 16, ".text"),
                        helpers.SynthSymbol("dbg_b", STB_LOCAL, STT_NOTYPE, 0x0, 0, ".debug_info"),
                    ],
                )
            )

            # Default mode: build-id resolved by symbol, local runtime rename is RENAME, debug symbol excluded.
            rep = run_parity(
                allow_partial=True,
                ref_elf_path=ref_p,
                cand_elf_path=cand_p,
                build_id_symbol="__fw_bid",
            )
            self.assertTrue(rep.passed, rep.format_text())
            self.assertEqual(rep.build_id_summary["size"], 20)
            self.assertEqual(rep.symbol_summary["local_renames"], 1)
            self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 1)
            self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 1)

            # --strict-renames: only the runtime local rename fails (1 diff, not 2).
            rep_strict = run_parity(
                allow_partial=True,
                ref_elf_path=ref_p,
                cand_elf_path=cand_p,
                build_id_symbol="__fw_bid",
                strict_renames=True,
            )
            self.assertFalse(rep_strict.passed)
            self.assertEqual(rep_strict.symbol_summary["local_renames"], 1)
            self.assertEqual(rep_strict.symbol_summary["diffs"], 1)
            self.assertEqual([f.code for f in rep_strict.findings], ["LOCAL_SYMBOL_RENAME"])

            # --build-id-symbol on a debug-only .symtab still reports missing symbol cleanly.
            dbg_only = tmp / "dbg_only.elf"
            dbg_only.write_bytes(
                helpers.build_synthetic_elf(
                    sections=[
                        helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, b"\x01" * 16),
                        dbg,
                    ],
                    symbols=[helpers.SynthSymbol("only_dbg", STB_WEAK, STT_NOTYPE, 0, 0, ".debug_info")],
                )
            )
            with self.assertRaisesRegex(BinaryFormatError, "not found in .symtab"):
                run_parity(
                    allow_partial=True,
                    ref_elf_path=dbg_only,
                    cand_elf_path=dbg_only,
                    build_id_symbol="__missing_bid",
                )

    def _build_elf_with_pt_load_overlap(
        self,
        *,
        bits: int,
        sym_value: int,
        debug_addr: int,
        debug_size: int = 16,
    ) -> bytes:
        """Build an ELF whose non-ALLOC .debug_info file range lies inside PT_LOAD."""
        load_off = 0x100
        load_vaddr = 0x1000
        load_size = 32
        dbg_off = 0x110

        shstrtab = b"\x00.text\x00.debug_info\x00.symtab\x00.strtab\x00.shstrtab\x00"
        strtab = b"\x00obj_in_load\x00"
        st_info = (STB_GLOBAL << 4) | STT_OBJECT
        if bits == 32:
            eh_size, ph_size, sh_size, sym_size = 52, 32, 40, 16
            symtab = struct.pack("<IIIBBH", 0, 0, 0, 0, 0, 0) + struct.pack(
                "<IIIBBH", 1, sym_value, 4, st_info, 0, 2
            )
            phdr = struct.pack("<IIIIIIII", 1, load_off, load_vaddr, load_vaddr, load_size, load_size, 5, 4)
            sh_fmt = "<IIIIIIIIII"
            eh_fmt = "<HHIIIIIHHHHHH"
        else:
            eh_size, ph_size, sh_size, sym_size = 64, 56, 64, 24
            symtab = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0) + struct.pack(
                "<IBBHQQ", 1, st_info, 0, 2, sym_value, 4
            )
            phdr = struct.pack("<IIQQQQQQ", 1, 5, load_off, load_vaddr, load_vaddr, load_size, load_size, 4)
            sh_fmt = "<IIQQQQIIQQ"
            eh_fmt = "<HHIQQQIHHHHHH"

        symtab_off = load_off + load_size
        strtab_off = symtab_off + len(symtab)
        shstrtab_off = strtab_off + len(strtab)
        shoff = (shstrtab_off + len(shstrtab) + 7) & ~7

        shdrs = b"".join(
            [
                struct.pack(sh_fmt, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                struct.pack(sh_fmt, 1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, load_vaddr, load_off, load_size, 0, 0, 4, 0),
                struct.pack(sh_fmt, 7, SHT_PROGBITS, 0, debug_addr, dbg_off, debug_size, 0, 0, 1, 0),
                struct.pack(sh_fmt, 19, 2, 0, 0, symtab_off, len(symtab), 4, 1, 8, sym_size),
                struct.pack(sh_fmt, 27, 3, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0),
                struct.pack(sh_fmt, 35, 3, 0, 0, shstrtab_off, len(shstrtab), 0, 0, 1, 0),
            ]
        )

        buf = bytearray(shoff + len(shdrs))
        ident = b"\x7fELF" + bytes([1 if bits == 32 else 2, 1, 1]) + b"\x00" * 9
        buf[0:eh_size] = ident + struct.pack(
            eh_fmt, 2, 40, 1, load_vaddr, eh_size, shoff, 0, eh_size, ph_size, 1, sh_size, 6, 5
        )
        buf[eh_size : eh_size + ph_size] = phdr
        buf[load_off : load_off + load_size] = bytes(range(load_size))
        buf[symtab_off : symtab_off + len(symtab)] = symtab
        buf[strtab_off : strtab_off + len(strtab)] = strtab
        buf[shstrtab_off : shstrtab_off + len(shstrtab)] = shstrtab
        buf[shoff : shoff + len(shdrs)] = shdrs
        return bytes(buf)

    def test_non_alloc_debug_overlapping_pt_load_stays_compared_elf32_and_elf64(self) -> None:
        """Non-ALLOC .debug_info overlapping PT_LOAD file bytes must remain compared."""
        cases = [
            ("nonzero_addr_and_overlap", 0x1010, 16),
            ("zero_addr_and_overlap", 0, 16),
            ("zero_addr_zero_size_inside_load", 0, 0),
        ]
        for bits in (32, 64):
            for label, debug_addr, debug_size in cases:
                with self.subTest(bits=bits, case=label):
                    with tempfile.TemporaryDirectory(prefix="baregate_loadov_") as td:
                        tmp = Path(td)
                        ref_p = tmp / "ref.elf"
                        cand_p = tmp / "cand.elf"
                        ref_p.write_bytes(
                            self._build_elf_with_pt_load_overlap(
                                bits=bits, sym_value=0x1010, debug_addr=debug_addr, debug_size=debug_size
                            )
                        )
                        cand_p.write_bytes(
                            self._build_elf_with_pt_load_overlap(
                                bits=bits, sym_value=0x1014, debug_addr=debug_addr, debug_size=debug_size
                            )
                        )
                        rep = run_parity(
                            allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True
                        )
                        self.assertFalse(rep.passed, rep.format_text())
                        self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 0)
                        self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 0)
                        self.assertEqual([f.code for f in rep.findings], ["SYMBOL_CHANGED"])

    def test_non_alloc_nobits_and_nonzero_addr_debug_sections_stay_compared_elf32_and_elf64(self) -> None:
        """Non-ALLOC SHT_NOBITS debug sections and nonzero-sh_addr debug sections must remain compared."""
        cases = [
            ("nobits_nonzero_addr", ".debug_mailbox", SHT_NOBITS, 0x20000000, b"", 32, 0x20000000, 0x20000004),
            ("nobits_zero_addr", ".debug_mailbox", SHT_NOBITS, 0, b"", 32, 0x0, 0x4),
            ("progbits_nonzero_addr_no_overlap", ".debug_info", SHT_PROGBITS, 0x20001000, b"\x00" * 16, None, 0x20001000, 0x20001004),
        ]
        for bits in (32, 64):
            for label, sec_name, sh_type, sec_addr, sec_data, size_override, ref_val, cand_val in cases:
                with self.subTest(bits=bits, case=label):
                    with tempfile.TemporaryDirectory(prefix="baregate_narrow_") as td:
                        sec = helpers.SynthSection(
                            sec_name,
                            sh_type,
                            0,
                            sec_addr,
                            sec_data,
                            size_override=size_override,
                            in_load=False,
                            align=1,
                        )
                        ref_p, cand_p = self._write_pair(
                            Path(td),
                            bits=bits,
                            ref_extra_secs=[sec],
                            cand_extra_secs=[sec],
                            ref_symbols=[helpers.SynthSymbol("dbg_obj", STB_GLOBAL, STT_OBJECT, ref_val, 4, sec_name)],
                            cand_symbols=[helpers.SynthSymbol("dbg_obj", STB_GLOBAL, STT_OBJECT, cand_val, 4, sec_name)],
                        )
                        rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p)
                        self.assertFalse(rep.passed, f"Expected FAIL for {label}")
                        self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 0)
                        self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 0)
                        self.assertIn("SYMBOL_CHANGED", [f.code for f in rep.findings])

    def test_reserved_shndx_bounds_with_over_ff00_sections(self) -> None:
        """Reserved st_shndx values stay special even when section count exceeds SHN_LORESERVE."""
        total_sections = 0x10002  # > SHN_XINDEX (0xFFFF)
        shstr_idx = 4
        shstrtab = b"\x00.text\x00.symtab\x00.strtab\x00.shstrtab\x00.debug_info\x00"
        strtab = b"\x00abs_sym\x00com_sym\x00xidx_sym\x00"

        def build_large_shnum_elf(abs_val: int, com_val: int, xidx_val: int) -> bytes:
            text_off = 0x100
            text_bytes = b"\x01" * 16
            dbg_off = 0x110
            dbg_bytes = b"\x02" * 16
            st_info = (STB_GLOBAL << 4) | STT_OBJECT
            symtab = b"".join(
                [
                    struct.pack("<IIIBBH", 0, 0, 0, 0, 0, 0),
                    struct.pack("<IIIBBH", 1, abs_val, 4, st_info, 0, SHN_ABS),
                    struct.pack("<IIIBBH", 9, com_val, 4, st_info, 0, SHN_COMMON),
                    struct.pack("<IIIBBH", 17, xidx_val, 4, st_info, 0, SHN_XINDEX),
                ]
            )
            symtab_off = dbg_off + len(dbg_bytes)
            strtab_off = symtab_off + len(symtab)
            shstrtab_off = strtab_off + len(strtab)
            shoff = (shstrtab_off + len(shstrtab) + 3) & ~3

            phdr = struct.pack("<IIIIIIII", 1, text_off, 0x08000000, 0x08000000, len(text_bytes), len(text_bytes), 5, 4)
            sec0 = struct.pack("<IIIIIIIIII", 0, 0, 0, 0, 0, total_sections, shstr_idx, 0, 0, 0)
            sec_text = struct.pack("<IIIIIIIIII", 1, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x08000000, text_off, len(text_bytes), 0, 0, 4, 0)
            sec_symtab = struct.pack("<IIIIIIIIII", 7, 2, 0, 0, symtab_off, len(symtab), 3, 1, 4, 16)
            sec_strtab = struct.pack("<IIIIIIIIII", 15, 3, 0, 0, strtab_off, len(strtab), 0, 0, 1, 0)
            sec_shstrtab = struct.pack("<IIIIIIIIII", 23, 3, 0, 0, shstrtab_off, len(shstrtab), 0, 0, 1, 0)
            # Every section at index >= 5 (including 0xFFF1, 0xFFF2, 0xFFFF) is an unloaded
            # non-ALLOC SHT_PROGBITS .debug_info section at sh_addr == 0.
            sec_debug = struct.pack("<IIIIIIIIII", 33, SHT_PROGBITS, 0, 0, dbg_off, len(dbg_bytes), 0, 0, 1, 0)

            prefix_size = shoff
            header = bytearray(prefix_size)
            ident = b"\x7fELF\x01\x01\x01" + b"\x00" * 9
            header[0:52] = ident + struct.pack(
                "<HHIIIIIHHHHHH", 2, 40, 1, 0x08000000, 52, shoff, 0, 52, 32, 1, 40, 0, SHN_XINDEX
            )
            header[52:84] = phdr
            header[text_off : text_off + len(text_bytes)] = text_bytes
            header[dbg_off : dbg_off + len(dbg_bytes)] = dbg_bytes
            header[symtab_off : symtab_off + len(symtab)] = symtab
            header[strtab_off : strtab_off + len(strtab)] = strtab
            header[shstrtab_off : shstrtab_off + len(shstrtab)] = shstrtab

            sh_table = b"".join(
                [sec0, sec_text, sec_symtab, sec_strtab, sec_shstrtab, sec_debug * (total_sections - 5)]
            )
            return bytes(header) + sh_table

        ref_raw = build_large_shnum_elf(0x1000, 4, 0x10)
        cand_raw = build_large_shnum_elf(0x2000, 8, 0x20)

        # Verify elf.py SHN_LORESERVE bound: section_name must not resolve into sections[0xFFF1..0xFFFF].
        parsed = parse_elf_bytes(ref_raw, source_name="large.elf")
        self.assertEqual(len(parsed.sections), total_sections)
        self.assertEqual(parsed.sections[SHN_ABS].name, ".debug_info")
        by_name = {sym.name: sym for sym in parsed.symbols}
        self.assertEqual(by_name["abs_sym"].section_name, "*ABS*")
        self.assertEqual(by_name["com_sym"].section_name, "*COM*")
        self.assertEqual(by_name["xidx_sym"].section_name, f"*SHN_{SHN_XINDEX}*")

        # Verify parity.py SHN_LORESERVE bound: symbols must stay compared and fail when moved.
        with tempfile.TemporaryDirectory(prefix="baregate_ff00_") as td:
            tmp = Path(td)
            ref_p, cand_p = tmp / "ref.elf", tmp / "cand.elf"
            ref_p.write_bytes(ref_raw)
            cand_p.write_bytes(cand_raw)
            rep = run_parity(allow_partial=True, ref_elf_path=ref_p, cand_elf_path=cand_p, no_build_id=True)
            self.assertFalse(rep.passed)
            self.assertEqual(rep.symbol_summary["ref_debug_excluded"], 0)
            self.assertEqual(rep.symbol_summary["cand_debug_excluded"], 0)
            self.assertEqual(rep.symbol_summary["diffs"], 3)
            changed_names = {f.details["name"] for f in rep.findings if f.code == "SYMBOL_CHANGED"}
            self.assertEqual(changed_names, {"abs_sym", "com_sym", "xidx_sym"})

    def test_format_text_handles_legacy_symbol_summary_without_debug_keys(self) -> None:
        """ParityReport.format_text() defaults missing debug-excluded keys to 0."""
        rep = ParityReport(
            passed=True,
            exit_code=0,
            ref_elf="ref.elf",
            cand_elf="cand.elf",
            build_id_summary={"mode": "disabled", "status": "disabled"},
            elf_summary={"ref_alloc_sections": 1, "cand_alloc_sections": 1, "section_diffs": 0},
            symbol_summary={"ref_count": 3, "cand_count": 3, "local_renames": 0, "diffs": 0},
            hex_summary=None,
            map_summary=None,
            findings=(),
        )
        text = rep.format_text()
        self.assertIn("symbols (.symtab): ref=3, cand=3, local_renames=0, diffs=0", text)
        self.assertNotIn("debug-section symbols excluded", text)


if __name__ == "__main__":
    unittest.main()
