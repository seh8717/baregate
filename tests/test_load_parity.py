"""Load image, build-id, HEX coverage and memory-region regression tests."""

from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers

from baregate.elf import (
    SHF_ALLOC, SHF_EXECINSTR, SHN_COMMON, SHN_XINDEX, SHT_NOTE, SHT_PROGBITS,
    STB_GLOBAL, STT_OBJECT, find_build_id, parse_elf_bytes,
)
from baregate.errors import BinaryFormatError
from baregate.ihex import compare_hex_images, parse_ihex_text
from baregate.parity import run_parity


class TestLoadParity(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(prefix="loads_")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.ref, self.cand = root / "ref.elf", root / "cand.elf"
        self.ref_hex, self.cand_hex = root / "ref.hex", root / "cand.hex"
        self.ref_map, self.cand_map = root / "ref.map", root / "cand.map"
        self.code = helpers.SynthSection(
            ".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0, b"ABCD"
        )
        self.note = helpers.build_gnu_build_id_note(b"x" * 20)
        self.note_sec = helpers.SynthSection(
            ".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, 0x100, self.note, align=8
        )
        self.image = helpers.build_synthetic_elf(sections=[self.code, self.note_sec])
        self.map_text = "Linker script and memory map\n.text 0x0 0x4\n"
        for path in (self.ref, self.cand):
            path.write_bytes(self.image)
        for path in (self.ref_map, self.cand_map):
            path.write_text(self.map_text, encoding="utf-8")
        for path in (self.ref_hex, self.cand_hex):
            path.write_text(helpers.build_ihex([(0, b"ABCD"), (0x100, self.note)]), encoding="ascii")

    def _full(self, **kwargs):
        return run_parity(
            ref_elf_path=self.ref, cand_elf_path=self.cand,
            ref_hex_path=self.ref_hex, cand_hex_path=self.cand_hex,
            ref_map_path=self.ref_map, cand_map_path=self.cand_map, **kwargs,
        )

    def _elf(self, no_build_id=False):
        return run_parity(
            ref_elf_path=self.ref, cand_elf_path=self.cand, allow_partial=True,
            no_build_id=no_build_id,
        )

    def test_default_load_content(self) -> None:
        for field, value, code in ((16, 0, "LOAD_LAYOUT_DIFF"), (4, len(self.image), "LOAD_BYTES_DIFF")):
            with self.subTest(field=field):
                # ELF32 first program header at 52. Leave section bytes untouched.
                mutated = bytearray(self.image + b"WXYZ")
                struct.pack_into("<I", mutated, 52 + field, value)
                self.cand.write_bytes(mutated)
                report = self._elf()
                self.assertEqual(report.exit_code, 1)
                self.assertIn(code, [f.code for f in report.findings])

    def test_note_only_rejected(self) -> None:
        raw = helpers.build_synthetic_elf(sections=[
            helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, 0, 0, self.note, in_load=False)
        ])
        self.ref.write_bytes(raw)
        self.cand.write_bytes(raw)
        with self.assertRaisesRegex(BinaryFormatError, "no file-backed"):
            self._elf()

    def test_ordered_loads(self) -> None:
        # Keep the same file offsets and data, swapping the headers only.
        raw = bytearray(helpers.build_synthetic_elf(sections=[
            self.code, helpers.SynthSection(".other", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0, b"WXYZ")
        ]))
        struct.pack_into("<I", raw, 32, 0)
        struct.pack_into("<HH", raw, 48, 0, 0)
        self.ref.write_bytes(raw)
        raw[52:84], raw[84:116] = raw[84:116], raw[52:84]
        self.cand.write_bytes(raw)
        self.assertIn("LOAD_BYTES_DIFF", [f.code for f in self._elf(True).findings])

    def test_load_metadata(self) -> None:
        for field, value in ((20, 8), (24, 4), (28, 8)):
            for disabled in (False, True):
                with self.subTest(field=field, no_build_id=disabled):
                    mutated = bytearray(self.image)
                    struct.pack_into("<I", mutated, 52 + field, value)
                    self.cand.write_bytes(mutated)
                    self.assertIn("LOAD_LAYOUT_DIFF", [f.code for f in self._elf(disabled).findings])

    def test_undefined_symbol_full(self) -> None:
        sym = helpers.SynthSymbol("bid", STB_GLOBAL, STT_OBJECT, 0, 4, None)
        for elf, ihex, payload in (
            (self.ref, self.ref_hex, b"ABCD"), (self.cand, self.cand_hex, b"WXYZ")
        ):
            section = helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0, payload)
            elf.write_bytes(helpers.build_synthetic_elf(sections=[section], symbols=[sym]))
            ihex.write_text(helpers.build_ihex([(0, payload)]), encoding="ascii")
        with self.assertRaises(BinaryFormatError):
            self._full(build_id_symbol="bid")

    def test_symbol_indices(self) -> None:
        raw = helpers.build_synthetic_elf(sections=[self.note_sec], symbols=[
            helpers.SynthSymbol("bid", STB_GLOBAL, STT_OBJECT, 0x100, 0, "*ABS*")
        ])
        elf = parse_elf_bytes(raw)
        self.assertEqual(find_build_id(elf, symbol_name="bid").digest, b"x" * 20)
        symtab = elf.sections_by_name(".symtab")[0]
        for invalid in (0, SHN_COMMON, SHN_XINDEX, 99):
            with self.subTest(shndx=invalid):
                bad = bytearray(raw)
                struct.pack_into("<H", bad, symtab.sh_offset + symtab.sh_entsize + 14, invalid)
                with self.assertRaises(BinaryFormatError):
                    find_build_id(parse_elf_bytes(bytes(bad)), symbol_name="bid")

    def test_symbol_requires_note(self) -> None:
        for section in (".rodata", "*ABS*"):
            with self.subTest(section=section):
                raw = helpers.build_synthetic_elf(
                    sections=[helpers.SynthSection(".rodata", SHT_PROGBITS, SHF_ALLOC, 0, bytes(20))],
                    symbols=[helpers.SynthSymbol("bid", STB_GLOBAL, STT_OBJECT, 0, 20, section)],
                )
                with self.assertRaises(BinaryFormatError):
                    find_build_id(parse_elf_bytes(raw), symbol_name="bid")
        for size in (20, 19):
            raw = helpers.build_synthetic_elf(sections=[self.note_sec], symbols=[
                helpers.SynthSymbol("bid", STB_GLOBAL, STT_OBJECT, 0x110, size, self.note_sec.name)
            ])
            if size == 20:
                self.assertEqual(find_build_id(parse_elf_bytes(raw), symbol_name="bid").size, 20)
            else:
                with self.assertRaises(BinaryFormatError):
                    find_build_id(parse_elf_bytes(raw), symbol_name="bid")

    def test_symbol_ambiguous_or_executable(self) -> None:
        executable = helpers.SynthSection(
            ".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 0x100, self.note
        )
        for target, sections in ((".text", [executable]), ("*ABS*", [self.note_sec, executable])):
            with self.subTest(target=target):
                raw = helpers.build_synthetic_elf(
                    sections=sections,
                    symbols=[helpers.SynthSymbol("bid", STB_GLOBAL, STT_OBJECT, 0x100, 0, target)],
                )
                with self.assertRaises(BinaryFormatError):
                    find_build_id(parse_elf_bytes(raw), symbol_name="bid")

    def test_memory_regions(self) -> None:
        for template in (
            "Memory Configuration\n\nName Origin Length Attributes\nFLASH {addr} {size} xr\n\n" + self.map_text,
            self.map_text + "MEMORY {addr} {size}\n",
        ):
            self.ref_map.write_text(template.format(addr="0x100", size="0x100"), encoding="utf-8")
            for addr, size in (("0x200", "0x100"), ("0x100", "0x200")):
                with self.subTest(template=template, addr=addr, size=size):
                    self.cand_map.write_text(template.format(addr=addr, size=size), encoding="utf-8")
                    report = self._full()
                    self.assertEqual(report.exit_code, 1)
                    self.assertTrue(any(f.category == "map" and f.severity == "FAIL" for f in report.findings))

    def test_region_membership(self) -> None:
        header = "Memory Configuration\nName Origin Length Attributes\n"
        for src, dst in ((self.ref_map, self.cand_map), (self.cand_map, self.ref_map)):
            src.write_text(header + "RAM 0x0 0x100 rw\n\n" + self.map_text, encoding="utf-8")
            dst.write_text(self.map_text, encoding="utf-8")
            report = self._full()
            self.assertEqual(report.exit_code, 1)
            self.assertEqual(report.findings[0].details, {"region": "RAM"})

    def test_load_mask_boundaries(self) -> None:
        elf = parse_elf_bytes(self.image)
        start = elf.load_segments[1].p_offset
        self.assertLess(start + 36, elf.sections_by_name(".symtab")[0].sh_offset)
        raw = bytearray(self.image)
        raw[start + 16 : start + 36] = b"y" * 20
        self.cand.write_bytes(raw)
        self.assertTrue(self._elf().passed)
        self.assertIn("LOAD_BYTES_DIFF", [f.code for f in self._elf(True).findings])
        # Extend both loads into a padding byte that belongs to no section.
        for path, data in ((self.ref, bytearray(self.image)), (self.cand, raw)):
            struct.pack_into("<II", data, 52 + 32 + 16, 37, 37)
            if path == self.cand:
                data[start + 36] ^= 1
            path.write_bytes(data)
        self.assertIn("LOAD_BYTES_DIFF", [f.code for f in self._elf().findings])

    def test_hex_digest_presence(self) -> None:
        self.cand_hex.write_text(helpers.build_ihex([(0, b"ABCD"), (0x100, self.note[:16])]), encoding="ascii")
        report = self._full()
        self.assertEqual(report.exit_code, 1)
        self.assertIn("MISSING_RANGE", [f.code for f in report.findings])
        self.assertEqual(report.hex_summary["diff_bytes"], 20)
        self.assertEqual(report.hex_summary["masked_bytes"], 0)

    def test_hex_masked_holes(self) -> None:
        ref = parse_ihex_text(helpers.build_ihex([(1, b"123")]))
        cand = parse_ihex_text(helpers.build_ihex([(2, b"abc")]))
        result = compare_hex_images(ref, cand, masked_ranges=((1, 5),))
        self.assertFalse(result.matched)
        self.assertEqual((result.masked_bytes, result.diff_bytes), (2, 2))
        self.assertEqual([d.kind for d in result.diffs], ["MISSING_RANGE", "EXTRA_RANGE"])
