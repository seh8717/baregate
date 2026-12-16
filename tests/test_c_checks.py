"""Tests for c_scan tokenizer/FunctionSpan and bare-metal C safety checks."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402, F401

from baregate.c_scan import (  # noqa: E402
    is_float_literal,
    is_unsuffixed_float_literal,
    scan_c_source,
)
from baregate.checks import CheckConfig, load_check_config, run_checks  # noqa: E402
from baregate.errors import ConfigError  # noqa: E402


class TestCScan(unittest.TestCase):
    def test_line_continuations_preserve_physical_line_numbers(self) -> None:
        src = (
            "/* comment\n"
            "   spanning lines */\n"
            "// line comment \\\n"
            "double commented_out = 0.5;\n"
            "int alpha = 1;\n"
            "dou\\\n"
            "ble beta = 0.25;\n"
        )
        res = scan_c_source(src)
        toks = [(t.kind, t.text, t.line) for t in res.tokens]
        # Line 4 is part of the continued // comment and must not appear.
        self.assertNotIn(("IDENT", "commented_out", 4), toks)
        self.assertIn(("IDENT", "alpha", 5), toks)
        # Spliced identifier 'double' starts on physical line 6; 'beta' is on line 7.
        self.assertIn(("IDENT", "double", 6), toks)
        self.assertIn(("IDENT", "beta", 7), toks)
        self.assertIn(("NUMBER", "0.25", 7), toks)

    def test_float_literals_hex_and_leading_dot(self) -> None:
        src = "float a = .5f; float b = .5; float c = 0x1.fp3; float d = 0x1.fp-3f; int e = 0x1e-3;"
        res = scan_c_source(src)
        nums = [t.text for t in res.tokens if t.kind == "NUMBER"]
        self.assertEqual(nums, [".5f", ".5", "0x1.fp3", "0x1.fp-3f", "0x1e", "3"])

        self.assertTrue(is_float_literal(".5f"))
        self.assertFalse(is_unsuffixed_float_literal(".5f"))
        self.assertTrue(is_unsuffixed_float_literal(".5"))
        self.assertTrue(is_unsuffixed_float_literal("0x1.fp3"))
        self.assertFalse(is_unsuffixed_float_literal("0x1.fp-3f"))
        self.assertFalse(is_float_literal("0x1e"))
        self.assertFalse(is_float_literal("0x1f"))
        self.assertTrue(is_unsuffixed_float_literal("1e-3"))
        self.assertFalse(is_unsuffixed_float_literal("1e-3F"))
        self.assertFalse(is_unsuffixed_float_literal("1.0L"))

    def test_compound_literals_distinguished_from_functions(self) -> None:
        src = (
            "typedef struct { int x; int y; } Point;\n"
            "static const Point *k_pt = &(const Point){ .x = 1, .y = 2 };\n"
            "static const Point k_arr[] = { (Point){ 1, 2 }, (Point){ 3, 4 } };\n"
            "Point make_point(int a) {\n"
            "    return (Point){ .x = a, .y = 0 };\n"
            "}\n"
            'extern "C" {\n'
            "void isr_tick(void) __attribute__((used)) {\n"
            "    (void)k_pt;\n"
            "}\n"
            "}\n"
        )
        res = scan_c_source(src)
        self.assertEqual([f.name for f in res.functions], ["make_point", "isr_tick"])


class TestBareMetalChecks(unittest.TestCase):
    def _run_on_files(self, files: dict[str, str], cfg: CheckConfig | None = None):
        with tempfile.TemporaryDirectory(prefix="baregate_chk_") as td:
            root = Path(td)
            for rel, content in files.items():
                p = root / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(content, encoding="utf-8")
            c = cfg if cfg is not None else CheckConfig()
            c.paths = [str(root)]
            return run_checks(c, base_dir=root)

    def test_fpu_double_types_literals_and_allowlist(self) -> None:
        files = {
            "src/ctrl.c": (
                "#define SCALE 0.1\n"
                'const char *msg = "double 0.25";\n'
                "/* double 1e-3 */\n"
                "void bad(void) {\n"
                "    double a = 0.5;\n"
                "    long double b = 1.0L;\n"
                "    float64 c = .25;\n"
                "    float64_t d = 0x1.fp3;\n"
                "    float ok = 0.5f + .25F + 0x1.fp3f;\n"
                "}\n"
                "double allowed_fn(double x) {\n"
                "    return x * 0.5;\n"
                "}\n"
            ),
            "src/calib.c": (
                "double calib_step(double x) {\n"
                "    return x + 1e-6;\n"
                "}\n"
            ),
        }
        cfg = CheckConfig(
            only=["fpu-double"],
            fpu_allowlist=["src/calib.c", "src/ctrl.c:allowed_fn"],
            fail_on_literals=False,
        )
        rep = self._run_on_files(files, cfg)
        self.assertFalse(rep.passed)
        type_fails = [f for f in rep.findings if f.code == "FPU_DOUBLE_TYPE"]
        lit_infos = [f for f in rep.findings if f.code == "FPU_UNSUFFIXED_LITERAL"]
        # 4 double types in bad(): double, long double (single!), float64, float64_t
        self.assertEqual(len(type_fails), 4)
        self.assertEqual(all(f.file == "src/ctrl.c" and f.function == "bad" for f in type_fails), True)
        # 4 unsuffixed literals: 0.1 (#define), 0.5, .25, 0x1.fp3
        self.assertEqual(rep.unsuffixed_literal_count, 4)
        self.assertEqual(len(lit_infos), 4)
        self.assertTrue(all(f.severity == "INFO" for f in lit_infos))

        # Now enable fail_on_literals on a file with only unsuffixed literals.
        lit_only = {"src/lit.c": "float f(float x) { return x * 0.5 + .25 + 1e-3 + 0x1.fp2; }\n"}
        rep_info = self._run_on_files(lit_only, CheckConfig(only=["fpu-double"], fail_on_literals=False))
        self.assertTrue(rep_info.passed)
        self.assertEqual(rep_info.unsuffixed_literal_count, 4)

        rep_fail = self._run_on_files(lit_only, CheckConfig(only=["fpu-double"], fail_on_literals=True))
        self.assertFalse(rep_fail.passed)
        self.assertEqual(rep_fail.fail_count, 4)

    def test_section_guard_directives_and_allowed_headers(self) -> None:
        files = {
            "include/memmap.h": (
                "#pragma section \".ramfunc\"\n"
                "#define RAMFUNC __attribute__((section(\".ramfunc\")))\n"
                "int ok_var __section__(\".fast\");\n"
            ),
            "src/driver.c": (
                "/* #pragma section ignored in comment */\n"
                'const char *s = "__attribute__((section(\\"x\\")))";\n'
                "#pragma \\\n"
                "section \".bad\"\n"
                "int a __section__(\".bad\");\n"
                "void fn(void) __attribute__((aligned(4), section(\".ramfunc\"))) {}\n"
            ),
        }
        cfg = CheckConfig(only=["section-guard"], allowed_headers=["include/memmap.h"])
        rep = self._run_on_files(files, cfg)
        self.assertFalse(rep.passed)
        self.assertEqual(len(rep.findings), 3)
        self.assertTrue(all(f.file == "src/driver.c" for f in rep.findings))
        codes = [f.code for f in rep.findings]
        self.assertEqual(codes.count("SECTION_PRAGMA"), 1)
        self.assertEqual(codes.count("SECTION_ATTRIBUTE"), 2)

    def test_control_flow_switch_else_if_and_structured_goto(self) -> None:
        clean_src = (
            "typedef struct { unsigned a : 3; } Bits;\n"
            "int ok_fn(int x, int y) {\n"
            "    int t = (x > 0) ? 1 : 2;\n"
            "    if (x == 0) { goto cleanup; }\n"
            "    if (y == 1) {\n"
            "        t += 1;\n"
            "    } else if (y == 2) {\n"
            "        t += 2;\n"
            "    } else {\n"
            "        goto cleanup;\n"
            "    }\n"
            "    switch (x) {\n"
            "        case 1:\n"
            "            switch (y) {\n"
            "                case 0: break;\n"
            "                default: goto cleanup;\n"
            "            }\n"
            "            break;\n"
            "        default:\n"
            "            break;\n"
            "    }\n"
            "cleanup:\n"
            "    return t;\n"
            "}\n"
        )
        rep_clean = self._run_on_files(
            {"clean.c": clean_src}, CheckConfig(only=["control-flow"])
        )
        self.assertTrue(rep_clean.passed, rep_clean.format_text())

        bad_src = (
            "int bad_switches_and_if(int x, int y) {\n"
            "    switch (x) {\n"  # outer missing default despite inner having default!
            "        case 1:\n"
            "            switch (y) {\n"
            "                case 0: break;\n"
            "                default: break;\n"
            "            }\n"
            "            break;\n"
            "    }\n"
            "    if (x == 1) {\n"
            "        y = 1;\n"
            "    } else if (x == 2) {\n"
            "        y = 2;\n"
            "    }\n"
            "    return y;\n"
            "}\n"
            "int bad_gotos(int x, void *ptr) {\n"
            "retry:\n"
            "    if (x < 0) { goto retry; }\n"  # backward jump
            "    if (x == 1) { goto into_inner; }\n"  # inner block jump
            "    if (x == 2) {\n"
            "into_inner:\n"
            "        x = 3;\n"
            "    }\n"
            "    if (x == 4) {\n"
            "        goto sibling_lbl;\n"  # sibling block jump
            "    }\n"
            "    if (x == 5) {\n"
            "sibling_lbl:\n"
            "        x = 6;\n"
            "    }\n"
            "    if (x == 7) { goto missing_lbl; }\n"  # undefined label
            "    goto *ptr;\n"  # computed goto
            "    return x;\n"
            "}\n"
        )
        rep_bad = self._run_on_files(
            {"bad.c": bad_src}, CheckConfig(only=["control-flow"])
        )
        self.assertFalse(rep_bad.passed)
        codes = [f.code for f in rep_bad.findings]
        self.assertIn("SWITCH_NO_DEFAULT", codes)
        self.assertIn("ELSE_IF_NO_FINAL_ELSE", codes)
        self.assertIn("GOTO_BACKWARD", codes)
        self.assertEqual(codes.count("GOTO_NON_ENCLOSING_BLOCK"), 2)
        self.assertIn("GOTO_UNDEFINED_LABEL", codes)
        self.assertIn("GOTO_COMPUTED", codes)

    def test_parenthesized_declarator_control_flow(self) -> None:
        src = (
            "void (f)(void) { L: goto L; }\n"
            "void ((g))(int n) { switch (n) { case 1: break; } }\n"
            "void (*get_cb(int id))(void) { return 0; }\n"
        )
        self.assertEqual([f.name for f in scan_c_source(src).functions], ["f", "g", "get_cb"])
        report = self._run_on_files({"flow.c": src}, CheckConfig(only=["control-flow"]))
        self.assertEqual(
            [(f.function, f.code) for f in report.findings],
            [("f", "GOTO_BACKWARD"), ("g", "SWITCH_NO_DEFAULT")],
        )

    def test_complex_goto(self) -> None:
        src = (
            "int (*table(void))[4] { L: goto L; }\n"
            "void (*(get_cb)(void))(void) { L: goto L; }\n"
        )
        report = self._run_on_files({"flow.c": src}, CheckConfig(only=["control-flow"]))
        self.assertEqual(
            [(f.function, f.code) for f in report.findings],
            [("table", "GOTO_BACKWARD"), ("get_cb", "GOTO_BACKWARD")],
        )

    def test_complex_allowlist(self) -> None:
        for header in ("int (*table(void))[4]", "void (*(get_cb)(void))(void)", "void unknown(void) ATTR"):
            with self.subTest(header=header):
                src = header + " { double bad; return 0; }\nvoid safe(void) { double allowed; }\n"
                cfg = CheckConfig(only=["fpu-double"], fpu_allowlist=["flow.c:safe"])
                report = self._run_on_files({"flow.c": src}, cfg)
                self.assertEqual([(f.line, f.code) for f in report.findings], [(1, "FPU_DOUBLE_TYPE")])

    def test_allowed_headers_are_root_relative(self) -> None:
        files = {
            path: '#pragma section ".fast"\n'
            for path in (
                "include/memmap.h", "vendor/include/memmap.h", "memmap.h",
                "vendor/memmap.h", "include/fast1.h", "include/sub/fast1.h",
            )
        }
        cfg = CheckConfig(
            only=["section-guard"],
            allowed_headers=[r".\include\memmap.h", "memmap.h", "include/fast*.h"],
        )
        report = self._run_on_files(files, cfg)
        self.assertEqual(
            [f.file for f in report.findings],
            ["include/sub/fast1.h", "vendor/include/memmap.h", "vendor/memmap.h"],
        )

    def test_config_validation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_cfg_") as td:
            root = Path(td)
            good = root / "baregate.json"
            good.write_text(
                json.dumps(
                    {
                        "paths": ["src"],
                        "only": ["fpu-double", "control-flow"],
                        "fpu_double": {"allowlist": ["calib.c"], "fail_on_literals": True},
                        "section_guard": {"allowed_headers": ["memmap.h"]},
                        "control_flow": {"check_goto": True},
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_check_config(good)
            self.assertTrue(cfg.fail_on_literals)
            self.assertEqual(cfg.only, ["fpu-double", "control-flow"])

            bad_key = root / "bad_key.json"
            bad_key.write_text('{"unknown_key": 1}', encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_check_config(bad_key)

            bad_type = root / "bad_type.json"
            bad_type.write_text('{"fpu_double": {"fail_on_literals": "yes"}}', encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_check_config(bad_type)

            bad_json = root / "bad_json.json"
            bad_json.write_text("{invalid", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_check_config(bad_json)


if __name__ == "__main__":
    unittest.main()
