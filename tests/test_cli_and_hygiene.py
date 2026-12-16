"""Tests for CLI exit codes, JSON output, synthetic demo, and zero-network AST hygiene."""

from __future__ import annotations

import ast
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import helpers  # noqa: E402

from baregate import __version__  # noqa: E402
from baregate.cli import main as baregate_main  # noqa: E402
from baregate.elf import SHF_ALLOC, SHT_NOTE, SHT_PROGBITS  # noqa: E402

FORBIDDEN_NETWORK_MODULES = frozenset(
    {
        "socket",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "ssl",
        "xmlrpc",
        "requests",
        "httpx",
        "aiohttp",
        "asyncio",
        "socketserver",
        "poplib",
        "imaplib",
        "nntplib",
        "telnetlib",
        "websocket",
        "websockets",
    }
)


def _invoke_cli(args: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = baregate_main(args)
    return rc, out.getvalue(), err.getvalue()


class TestGateInputs(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="baregate_inputs_")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.elf = self.root / "a.elf"
        self.elf.write_bytes(helpers.build_synthetic_elf(sections=[
            helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC, 0, b"code"),
        ]))
        self.hex = self.root / "a.hex"
        self.hex.write_text(helpers.build_ihex([(0, b"code")]), encoding="ascii")
        self.map = self.root / "a.map"
        self.map.write_text("Linker script and memory map\n.text 0x0 0x4\n", encoding="utf-8")
        self.elf_args = ["parity", "--ref-elf", str(self.elf), "--cand-elf", str(self.elf)]
        self.hex_args = ["--ref-hex", str(self.hex), "--cand-hex", str(self.hex)]
        self.map_args = ["--ref-map", str(self.map), "--cand-map", str(self.map)]
        self.config = self.root / "baregate.json"

    def assert_input_error(self, args: list[str], message: str) -> None:
        rc, out, err = _invoke_cli(args)
        self.assertEqual((rc, out), (2, ""), err)
        self.assertTrue(err.startswith("ERROR: "), err)
        self.assertIn(message, err)
        self.assertNotIn("Traceback", err)

    def test_full_gate_requires_all_pairs_and_build_id_by_default(self) -> None:
        for extra in ([], self.hex_args, self.map_args):
            with self.subTest(extra=extra):
                self.assert_input_error(self.elf_args + ["--no-build-id"] + extra, "--allow-partial")
        args = self.elf_args + self.hex_args + self.map_args
        self.assert_input_error(args, "build-id")
        rc, out, err = _invoke_cli(args + ["--no-build-id", "--format", "json"])
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["coverage"], {"mode": "full", "skipped": []})

    def test_explicit_partial_gate_reports_omissions_and_still_requires_pairs(self) -> None:
        args = self.elf_args + ["--no-build-id", "--allow-partial"]
        self.assert_input_error(args + self.hex_args[:2], "--cand-hex")
        self.assert_input_error(args + self.map_args[:2], "--cand-map")
        for extra, missing in (([], ["hex", "map"]), (self.hex_args, ["map"]), (self.map_args, ["hex"])):
            with self.subTest(missing=missing):
                rc, out, err = _invoke_cli(args + extra)
                self.assertEqual(rc, 0, err)
                self.assertIn("PARTIAL", out)
                self.assertIn("skipped=" + ",".join(missing), out)
                rc, out, err = _invoke_cli(args + extra + ["--format", "json"])
                self.assertEqual(rc, 0, err)
                self.assertEqual(json.loads(out)["coverage"], {"mode": "partial", "skipped": missing})

    def test_no_inputs_after_filtering_and_unknown_direct_extension(self) -> None:
        self.assert_input_error(["check", str(self.root)], "No source files")
        src = self.root / "test.c"
        src.write_text("int x;", encoding="utf-8")
        self.assert_input_error(["check", str(self.root), "--exclude", "*.c"], "No source files")
        self.assert_input_error(["check", str(self.elf)], "extension")
        inc = self.root / "test.inc"
        inc.write_text("double x;", encoding="utf-8")
        rc, out, err = _invoke_cli(["check", str(inc), "--extensions", "inc"])
        self.assertEqual(rc, 1, err)
        self.assertIn("FPU_DOUBLE_TYPE", out)

    def test_invalid_utf8_rejected_cleanly(self) -> None:
        src = self.root / "test.c"
        src.write_bytes(b"//\xff\ndouble x;")
        self.config.write_bytes(b'{"paths":["\xff"]}')
        self.map.write_bytes(b"Linker script and memory map\n.text 0x0 0x4\n\xff")
        self.assert_input_error(["check", str(src)], "UTF-8")
        self.assert_input_error(["check", "--config", str(self.config)], "UTF-8")
        args = self.elf_args + self.hex_args + self.map_args + ["--no-build-id"]
        self.assert_input_error(args, "UTF-8")
        self.elf.write_bytes(self.elf.read_bytes().replace(b".text", b".tex\xff"))
        self.assert_input_error(self.elf_args + ["--allow-partial", "--no-build-id"], "UTF-8")

    def test_cli_lists_replace_config_and_repeated_flags_accumulate(self) -> None:
        for name in ("first.h", "second.h", "third.h"):
            (self.root / name).write_text('#pragma section ".fast"\ndouble x;\n', encoding="utf-8")
        self.config.write_text(json.dumps({
            "paths": ["."], "exclude": ["first.h"],
            "section_guard": {"allowed_headers": ["first.h"]},
            "fpu_double": {"allowlist": ["first.h"], "fail_on_literals": True},
        }), encoding="utf-8")
        args = [
            "check", "--config", str(self.config), "--format", "json",
            "--exclude", "third.h", "--allowed-headers", "second.h",
            "--allowed-headers", "unused.h", "--fpu-allow", "second.h", "--fpu-allow", "unused.h",
        ]
        rc, out, err = _invoke_cli(args)
        self.assertEqual(rc, 1, err)
        payload = json.loads(out)
        self.assertEqual(payload["files_scanned"], 2)
        self.assertEqual([f["file"] for f in payload["findings"]], ["first.h", "first.h"])
        (self.root / "first.h").write_text("float y = 0.1;", encoding="utf-8")
        self.assertEqual(_invoke_cli(args)[0], 1)
        rc, out, err = _invoke_cli(args + ["--no-fail-on-literals"])
        self.assertEqual(rc, 0, err)
        self.assertEqual(json.loads(out)["findings"][0]["severity"], "INFO")

    def test_case_sensitive_allow_and_exclude_patterns_and_nested_exclude(self) -> None:
        for name in ("src/Api.h", "src/third_party/nested/bad.h"):
            header = self.root / name
            header.parent.mkdir(parents=True, exist_ok=True)
            header.write_text('#pragma section ".fast"\ndouble a;', encoding="utf-8")
        self.config.write_text(json.dumps({
            "paths": ["src"], "exclude": ["src/api.h", "src/third_party/*"],
            "section_guard": {"allowed_headers": ["src/api.h"]},
            "fpu_double": {"allowlist": ["src/api.h"]},
        }), encoding="utf-8")
        rc, out, err = _invoke_cli(["check", "--config", str(self.config), "--format", "json"])
        self.assertEqual(rc, 1, err)
        payload = json.loads(out)
        self.assertEqual(payload["files_scanned"], 1)
        self.assertEqual([f["file"] for f in payload["findings"]], ["src/Api.h", "src/Api.h"])


class TestCliAndHygiene(unittest.TestCase):
    def test_replacement_help(self) -> None:
        rc, out, err = _invoke_cli(["check", "--help"])
        self.assertEqual(rc, 0, err)
        help_text = " ".join(out.split())
        for field in ("exclude", "fpu_double.allowlist", "section_guard.allowed_headers"):
            with self.subTest(field=field):
                self.assertIn(f"replace the configured {field} list", help_text)

    def test_version_and_error_exit_codes(self) -> None:
        rc, out, err = _invoke_cli(["--version"])
        self.assertEqual(rc, 0)
        self.assertEqual(out.strip(), f"baregate {__version__}")
        self.assertEqual(err, "")

        # Missing input ELF -> exit code 2, clean ERROR: prefix, no traceback
        rc2, out2, err2 = _invoke_cli(
            ["parity", "--allow-partial", "--ref-elf", "nonexistent_a.elf", "--cand-elf", "nonexistent_b.elf"]
        )
        self.assertEqual(rc2, 2)
        self.assertEqual(out2, "")
        self.assertTrue(err2.startswith("ERROR: "), err2)
        self.assertNotIn("Traceback", err2)

        # Invalid check name -> exit code 2
        rc3, _, err3 = _invoke_cli(["check", ".", "--only", "unknown-check"])
        self.assertEqual(rc3, 2)
        self.assertTrue(err3.startswith("ERROR: "), err3)

        # Unpaired --ref-hex without --cand-hex -> exit code 2
        with tempfile.TemporaryDirectory(prefix="baregate_cli_") as td:
            tmp = Path(td)
            note = helpers.build_gnu_build_id_note(bytes.fromhex("AA" * 20))
            elf_bytes = helpers.build_synthetic_elf(
                sections=[helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, 0x08000000, note)]
            )
            e1 = tmp / "a.elf"
            e2 = tmp / "b.elf"
            e1.write_bytes(elf_bytes)
            e2.write_bytes(elf_bytes)
            rc4, _, err4 = _invoke_cli(
                ["parity", "--ref-elf", str(e1), "--cand-elf", str(e2), "--ref-hex", str(tmp / "a.hex")]
            )
            self.assertEqual(rc4, 2)
            self.assertTrue(err4.startswith("ERROR: "), err4)

    def test_json_output_parity_and_check(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_json_") as td:
            tmp = Path(td)
            n1 = helpers.build_gnu_build_id_note(bytes.fromhex("11" * 20))
            n2 = helpers.build_gnu_build_id_note(bytes.fromhex("22" * 20))
            e1 = tmp / "r.elf"
            e2 = tmp / "c.elf"
            e1.write_bytes(
                helpers.build_synthetic_elf(
                    sections=[
                        helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC, 0x08000000, b"\x01\x02\x03\x04"),
                        helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, 0x08000100, n1),
                    ]
                )
            )
            e2.write_bytes(
                helpers.build_synthetic_elf(
                    sections=[
                        helpers.SynthSection(".text", SHT_PROGBITS, SHF_ALLOC, 0x08000000, b"\x01\x02\x03\x04"),
                        helpers.SynthSection(".note.gnu.build-id", SHT_NOTE, SHF_ALLOC, 0x08000100, n2),
                    ]
                )
            )
            rc, out, err = _invoke_cli(
                ["parity", "--allow-partial", "--ref-elf", str(e1), "--cand-elf", str(e2), "--format", "json"]
            )
            self.assertEqual(rc, 0, err)
            payload = json.loads(out)
            self.assertEqual(payload["command"], "parity")
            self.assertEqual(payload["status"], "pass")
            self.assertEqual(payload["build_id"]["size"], 20)

            cfile = tmp / "sample.c"
            cfile.write_text("void f(void) { double x = 0.5; }\n", encoding="utf-8")
            rc_c, out_c, err_c = _invoke_cli(
                ["check", str(cfile), "--fail-on-literals", "--format", "json"]
            )
            self.assertEqual(rc_c, 1, err_c)
            cpayload = json.loads(out_c)
            self.assertEqual(cpayload["command"], "check")
            self.assertEqual(cpayload["status"], "fail")
            self.assertEqual(cpayload["summary"]["fail_count"], 2)
            self.assertEqual(cpayload["summary"]["unsuffixed_literal_count"], 1)

    def test_config_header_root_survives_positional_paths(self) -> None:
        with tempfile.TemporaryDirectory(prefix="baregate_headers_") as td:
            root = Path(td)
            config = root / "baregate.json"
            config.write_text(
                '{"section_guard":{"allowed_headers":["include/memmap.h"]}}', encoding="utf-8"
            )
            for directory in (root, root / "vendor"):
                header = directory / "include" / "memmap.h"
                header.parent.mkdir(parents=True)
                header.write_text('#pragma section ".fast"\n', encoding="utf-8")
            rc, out, err = _invoke_cli(
                ["check", str(root), "--config", str(config), "--format", "json"]
            )
            self.assertEqual(rc, 1, err)
            self.assertEqual(
                [f["file"] for f in json.loads(out)["findings"]], ["vendor/include/memmap.h"]
            )

    def test_synthetic_demo_script_runs_cleanly(self) -> None:
        demo_path = REPO_ROOT / "examples" / "demo_synthetic.py"
        proc = subprocess.run(
            [sys.executable, "-I", "-B", str(demo_path)],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertEqual(
            [line for line in proc.stdout.splitlines() if line.startswith("baregate ")],
            [
                "baregate parity: PASS (FULL)",
                "baregate parity: FAIL (PARTIAL, skipped=hex,map)",
                "baregate check: PASS",
                "baregate check: FAIL",
            ],
        )
        self.assertIn("SECTION_BYTES_DIFF", proc.stdout)
        self.assertIn("files=1 fails=5", proc.stdout)

    def test_ast_zero_network_and_stdlib_only_imports(self) -> None:
        """Enforce zero network module imports and Python stdlib-only runtime."""
        pkg_dir = SRC_DIR / "baregate"
        py_files = sorted(pkg_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 8)

        stdlib_names = set(sys.stdlib_module_names)
        for py_file in py_files:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".", 1)[0]
                        self.assertNotIn(
                            top,
                            FORBIDDEN_NETWORK_MODULES,
                            f"Forbidden network import '{alias.name}' in {py_file}",
                        )
                        self.assertTrue(
                            top == "baregate" or top in stdlib_names,
                            f"Non-stdlib import '{alias.name}' in {py_file}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    if node.level > 0 or node.module is None:
                        continue
                    top = node.module.split(".", 1)[0]
                    self.assertNotIn(
                        top,
                        FORBIDDEN_NETWORK_MODULES,
                        f"Forbidden network import '{node.module}' in {py_file}",
                    )
                    self.assertTrue(
                        top == "baregate" or top in stdlib_names,
                        f"Non-stdlib import '{node.module}' in {py_file}",
                    )


if __name__ == "__main__":
    unittest.main()
