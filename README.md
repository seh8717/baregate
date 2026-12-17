# baregate

Verify firmware binary equivalence across ELF32/ELF64, Intel HEX, and linker `.map` files with GNU `build-id` masking, plus deterministic bare-metal C safety checks.

[![CI](https://github.com/seh8717/baregate/actions/workflows/ci.yml/badge.svg)](https://github.com/seh8717/baregate/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Zero Runtime Dependencies](https://img.shields.io/badge/Dependencies-zero%20runtime-2ea44f.svg)](pyproject.toml)

![baregate demo](docs/demo.svg)

## Why `baregate`?

- **Prove a refactor did not change the flashed image**: Compare `PT_LOAD` segments (including `VMA != LMA` `.data`), allocated ELF32/ELF64 sections, `.symtab` symbols, Intel HEX physical bytes, and GNU ld/LLD `.map` layouts across builds.
- **Mask the verified GNU `build-id` digest**: Instead of stripping sections or ignoring whole regions, `baregate` masks the exact `build-id` digest bytes and fails if the note moves or resizes. In ELF `PT_LOAD` comparisons, it also ignores `e_shoff`, `e_shnum`, and `e_shstrndx` when a segment loads the whole ELF header from file offset 0 in the usual linker layout and the entry point, program headers, and allocated sections do not overlap the header, reporting any difference as `INFO`. Intel HEX comparisons mask only the `build-id` digest, so any header difference in a HEX file still fails.
- **Catch bare-metal C hazards without a compiler**: Run deterministic lexical/structural checks for forbidden `double` types (`fpu-double`), stray linker section attributes (`section-guard`), and missing `switch` `default:`, terminating `else`, or backward `goto` (`control-flow`).
- **Run anywhere with Python 3.10+**: Zero runtime dependencies (`dependencies = []`) and no cross-toolchain binaries required in CI.

## Compared with Existing Tools

| Tool | Inputs | Pass/fail gate | Code bytes must match | Notes |
| --- | --- | --- | --- | --- |
| [`eu-elfcmp`](https://sourceware.org/elfutils/) (elfutils) | ELF | Yes (exit status) | Yes | Has `--ignore-build-id`; tested with `0.194` on small x86-64 ELFs (see below); does not read Intel HEX or linker maps. |
| [`cverif`](https://github.com/KarpelesLab/cverif) (`--compare`) | ARM Thumb binaries | Yes | No (behavioural analysis) | From its documentation only (not tested); analyses whether binaries behave the same even when code bytes differ. |
| [`elf_diff`](https://github.com/noseglasses/elf_diff) | ELF | No (diff report) | N/A | From its README only (not tested); reports size and symbol differences. |
| `baregate` | ELF, Intel HEX, linker `.map` | Yes (exit status) | Yes | Reports diff addresses and byte values for sections and HEX (and physical ranges for `PT_LOAD` diffs), plus local symbol renames; Python stdlib only. |

- If you only need a yes/no answer on two ELF files, `eu-elfcmp` may be all you need. Tested with `eu-elfcmp 0.194` on small x86-64 ELFs, it reported equal after a static function rename (without mentioning the rename), reported a difference (`section count`) when only debug info was removed unless both files were stripped first, and reported code and load-address changes by section or program header name.
- `baregate` does not analyse behavioural equivalence like `cverif --compare`: it compares bytes, so code that changed but behaves the same still fails. It adds ELF, Intel HEX, and linker map checks in one Python stdlib-only gate, with exact diff addresses and byte values on section and HEX mismatches, physical ranges on `PT_LOAD` mismatches, and reported local renames.

## Quickstart

Install directly from the GitHub release tag:

```bash
python -m pip install "git+https://github.com/seh8717/baregate.git@v0.1.2"
baregate --version
```

Run binary equivalence or bare-metal C safety checks:

```bash
# Compare ELF + Intel HEX + linker .map (GNU build-id masked automatically)
baregate parity \
  --ref-elf build_ref/firmware.elf --cand-elf build_cand/firmware.elf \
  --ref-hex build_ref/firmware.hex --cand-hex build_cand/firmware.hex \
  --ref-map build_ref/firmware.map --cand-map build_cand/firmware.map

# Run all three C guards (fpu-double, section-guard, control-flow)
baregate check src/ include/
```

Or try the self-contained synthetic demo from a clone (no real firmware artifacts needed):

```bash
git clone https://github.com/seh8717/baregate.git
cd baregate
python -I -B examples/demo_synthetic.py
```

## Example Output

The terminal preview at the top is rendered from [`docs/demo.txt`](docs/demo.txt), captured from `python -I -B examples/demo_synthetic.py` (trimmed to the two parity checks; temp paths shown as `<tmp>/`).

<details>
<summary>Copyable text output (parity checks)</summary>

```text
=== 1. Parity (refactored build-id + local rename + .debug_info drift) ===
baregate parity: PASS (FULL)
  ref ELF:  <tmp>/ref.elf
  cand ELF: <tmp>/cand.elf
  build-id: masked 20 bytes in .note.gnu.build-id (vaddr=0x08000110, paddr=0x08000110..0x08000124)
    ref:  1111111111111111111111111111111111111111
    cand: 2222222222222222222222222222222222222222
  ELF alloc sections: ref=4, cand=4, diffs=0
  symbols (.symtab): ref=3, cand=3, local_renames=1, diffs=0
  Intel HEX: ref=84B, cand=84B, masked=20B, diff_bytes=0
  linker map: ref=5, cand=5, diffs=0, info=1
  findings:
    [RENAME] (symtab/LOCAL_SYMBOL_RENAME) Local symbol renamed at 0x08000010 (size=0x10, type=FUNC): 'calc_crc_v1' -> 'calc_crc_v2'
    [INFO] (map/MAP_SECTION_CHANGED) Linker map section '.debug_info' changed: size 0x120 -> 0x148

=== 2. Parity (1-byte flash mutation) ===
baregate parity: FAIL (PARTIAL, skipped=hex,map)
  ...
  findings:
    [FAIL] (elf/LOAD_BYTES_DIFF) PT_LOAD[0] bytes differ in physical range 0x8000000..0x8000020
    [FAIL] (elf/SECTION_BYTES_DIFF) ELF section '.text' differs by 1 byte(s); first diff at offset 0x7 (vaddr 0x08000007): ref=0x07, cand=0xF8
    [RENAME] (symtab/LOCAL_SYMBOL_RENAME) Local symbol renamed at 0x08000010 (size=0x10, type=FUNC): 'calc_crc_v1' -> 'calc_crc_v2'
```

</details>

## Real firmware example

These are two commits from [TinyUSB](https://github.com/hathach/tinyusb), an open-source USB stack. Each was built before and after the change, then compared by ELF, Intel HEX and linker map.

**The function name changed, the firmware did not.** [`148fabb96`](https://github.com/hathach/tinyusb/commit/148fabb96b16fe0899004ba71d6447ec3995cf55) renames a static function. On the TI `ek_tm4c123gxl` board, all 22,344 data bytes in the HEX file stay the same, and `baregate` reports the new name.

```text
baregate parity: PASS (FULL)
  ...
  Intel HEX: ref=22344B, cand=22344B, masked=0B, diff_bytes=0
  linker map: ref=21, cand=21, diffs=0, info=1
  findings:
    [RENAME] (symtab/LOCAL_SYMBOL_RENAME) Local symbol renamed at 0x00002AED (size=0xA8, type=FUNC): 'pipe0_process_status_isr.constprop.0' -> 'pipe0_process_xfer_state_isr.constprop.0'
    ...
```

**The rename came with a code change.** [`8849515a0`](https://github.com/hathach/tinyusb/commit/8849515a0e1d1179d20a42b7b92c0e0a4d1aa131) renames a field and, as its message says, changes the unit from bytes to words. On the `stm32f407disco` board, the HEX data grows by 20 bytes.

```text
baregate parity: FAIL (FULL)
  ...
  Intel HEX: ref=27416B, cand=27436B, masked=0B, diff_bytes=7791
  linker map: ref=27, cand=27, diffs=12, info=7
  findings:
    ...
    [FAIL] (elf/SECTION_META_DIFF) ELF section '.text' metadata differs: size 0x4700 -> 0x4724
    ...
```

`PASS` means the firmware data, load layout and compared symbols match under the rules below. The files themselves can differ, for example in debug information. It is not a hardware test. This project is not affiliated with TinyUSB.

<details>
<summary>Build and compare both commits yourself</summary>

You need `baregate`, Git, CMake, Ninja, Python and [xPack `arm-none-eabi-gcc` 14.2.1-1.1](https://github.com/xpack-dev-tools/arm-none-eabi-gcc-xpack/releases/tag/v14.2.1-1.1) on `PATH`. Other compiler versions can give different sizes. On Windows, run this in Git Bash.

```bash
git clone --filter=blob:none https://github.com/hathach/tinyusb.git
cd tinyusb

compare() {  # chip family, board, commit before, commit after
  for rev in "$3" "$4"; do
    git checkout "$rev"
    python tools/get_deps.py "$1"
    rm -rf build
    cmake -S examples/device/cdc_msc -B build -G Ninja -DBOARD="$2" -DCMAKE_BUILD_TYPE=MinSizeRel
    cmake --build build
    mkdir -p "../out/$rev"
    cp build/cdc_msc.elf build/cdc_msc.hex build/cdc_msc.elf.map "../out/$rev/"
  done
  baregate parity --no-build-id \
    --ref-elf "../out/$3/cdc_msc.elf" --cand-elf "../out/$4/cdc_msc.elf" \
    --ref-hex "../out/$3/cdc_msc.hex" --cand-hex "../out/$4/cdc_msc.hex" \
    --ref-map "../out/$3/cdc_msc.elf.map" --cand-map "../out/$4/cdc_msc.elf.map"
}

compare tm4c ek_tm4c123gxl f1080e158 148fabb96
compare stm32f4 stm32f407disco a39e9cdf2 8849515a0
```

</details>

## Features

- **Zero runtime dependencies**: Python 3.10+ standard library only (`dependencies = []`), zero network module imports.
- **ELF32 & ELF64 parity** (little-endian and big-endian):
  - Bounds-checked header, `PT_LOAD` (`p_vaddr` -> `p_paddr`, including `VMA != LMA` `.data` sections), `SHF_ALLOC` section, and `.symtab` parsers.
  - Exact GNU `build-id` note (`NT_GNU_BUILD_ID = 3`, `GNU\0`) parsing with 4-byte and 8-byte ELF note alignment, plus `--build-id-section`, `--build-id-symbol`, and `--no-build-id`.
  - Masks the exact `build-id` digest bytes and fails if the `build-id` moves or changes size. A `build-id` digest inside the ELF header is an input error. HEX masking skips only an allocated digest with a complete, unambiguous mapping from file offsets and virtual addresses to physical load addresses.
  - Both modes compare `PT_LOAD` segments in program-header order, including overlapping loads and zero-fill segments. Changes to `p_vaddr`, `p_paddr`, `p_filesz`, `p_memsz`, `p_flags` or `p_align` fail. Each file's `p_offset` selects the bytes to compare. Moving identical bytes within a file is allowed when the load layout stays the same.
  - In both build-id modes, ELF `PT_LOAD` checks ignore differences in `e_shoff`, `e_shnum`, and `e_shstrndx` (which locate the section header table, which linkers normally do not load) and report them in one `INFO` finding (`LOAD_ELF_HEADER_SHDR_IGNORED`), only when all of these hold in both files:
    - The matching `PT_LOAD` loads the whole standard ELF header from file offset `0` (`p_offset == 0`, `p_filesz >= 52` for ELF32 or `>= 64` for ELF64), and `e_ehsize` equals that standard size.
    - A section header table exists (`e_shoff != 0`, with at least one parsed section).
    - The program header table, the entry point (`e_entry` and `e_entry & ~1` across any `PT_LOAD` covering header bytes), and non-empty file-backed `SHF_ALLOC` sections do not overlap the ELF header.
  - Every other ELF header byte, every program header byte, allocated section checks, and Intel HEX checks remain strict.
  - Images with neither file-backed load bytes nor file-backed allocated sections are rejected. Use `--no-build-id` for images without section headers.
  - For the symbols it compares, reports local symbol renames at identical binding, type, address, size and definition status as `RENAME` by default or `FAIL` with `--strict-renames`. Global and weak renames, moves, size changes, additions, removals and changes in definition status fail.
  - Leaves out symbols that exist only in debug sections, such as those GCC adds with LTO and `-g3`. This applies only to non-allocated `SHT_PROGBITS` sections named `.debug*`, `.zdebug*` or `.gnu.debuglto_*`, at address `0` and outside every `PT_LOAD` file range. All other symbols are compared. The `.symtab` totals include the symbols left out, and text output shows their number when it is not zero.
- **Strict Intel HEX parity**:
  - Supports record types `00`, `01`, `02`, `03`, `04`, `05`.
  - Rejects internal whitespace, checksum and byte-count mismatches, overlapping addresses, multiple start records, missing EOF and records after EOF. Linear addresses carry across 64 KiB boundaries. Segment offsets wrap at 64 KiB.
  - Compares physical memory bytes with exact `PT_LOAD`-mapped `build-id` range masking. The mask ignores values only at addresses present in both HEX files. An address missing from just one file fails, even inside the digest.
- **GNU ld & LLD `.map` parity**:
  - Parses single-line and wrapped two-line GNU ld output sections as well as LLD tabular output sections.
  - Compares repeated section names in occurrence order. Allocated section changes fail. Non-allocated debug/metadata drift is `INFO`. A map with no recognized output rows is an input error.
  - For GNU ld, regions in the optional `Memory Configuration` table are compared by name. Added or removed regions and changes to origin or length fail. Region attributes are ignored. An output section named `MEMORY` is compared like other output sections.
- **Three deterministic C guards**:
  - `fpu-double`: blocks `double`, `long double`, `float64`, and `float64_t` outside configured file/function allowlists; counts and reports unsuffixed floating-point literals (`0.1`, `1e-3`, `.5`, `0x1.fp3`), failing on them when `--fail-on-literals` is enabled.
  - `section-guard`: blocks `#pragma section`, `__section__(...)`, and `__attribute__((...section(...)))` outside configured `allowed_headers`.
  - `control-flow`: enforces direct `default:` in every `switch` (tracking nested switches), terminating `else` on `if ... else if` chains (standalone `if` permitted), and forward-only `goto` targeting labels in the same or an enclosing block (blocking backward jumps, inner/sibling block entries, undefined labels, and computed `goto *expr`).

## Local Checkout Installation

Use Python 3.10+ from a local checkout to install into your active environment and verify the module entry point:

```bash
python -m pip install .
python -m baregate --version
python -m baregate parity --help
```

After installation, `python -m baregate` and the `baregate` console command accept the same arguments. For an uninstalled checkout, run `python -m baregate --help` from the `src` directory. The demo below runs from the checkout root without installation.

## CLI Usage

### Binary Equivalence Gate (`baregate parity`)

Full parity requires reference and candidate files for **all three** artifact types. For a narrower check, pass `--allow-partial` (Python API `allow_partial=True`). The ELF pair remains required. Supply both sides of each additional pair. Text output shows `FULL` or `PARTIAL` and names omitted pairs. JSON reports `coverage.mode` and `coverage.skipped`.

GNU build-id lookup is enabled by default. It checks `.note.gnu.build-id` first, then other `SHT_NOTE` sections. With automatic lookup, a missing build-id in both files is an input error. A missing build-id on one side is a comparison failure. When neither image carries a build-id, pass `--no-build-id` without either locator option.

Use `--build-id-section` for a merged note. With `--build-id-symbol`, a defined symbol must point exactly to a GNU build-id note header or its descriptor in a non-executable `SHT_NOTE` or `SHT_PROGBITS` section. A descriptor symbol must have size zero or the exact digest length. Raw bytes without a verified GNU note, undefined or common symbols, and unsupported section indices are input errors. Only `SHN_ABS` symbols use address-based lookup, which requires exactly one containing allocated, file-backed section.

```bash
# Compare ELF + Intel HEX + linker .map with GNU build-id masking
baregate parity \
  --ref-elf build_ref/firmware.elf \
  --cand-elf build_cand/firmware.elf \
  --ref-hex build_ref/firmware.hex \
  --cand-hex build_cand/firmware.hex \
  --ref-map build_ref/firmware.map \
  --cand-map build_cand/firmware.map

# ELF-only comparison with a merged build-id and JSON output
baregate parity --allow-partial \
  --ref-elf ref.elf \
  --cand-elf cand.elf \
  --build-id-section .rodata \
  --build-id-symbol __firmware_build_id \
  --strict-renames \
  --format json

# ELF-only comparison of firmware without a build-id
baregate parity --allow-partial --ref-elf ref.elf --cand-elf cand.elf --no-build-id
```

### Bare-Metal C Safety Checks (`baregate check`)

```bash
# Run all three guards with a config file
baregate check --config baregate.json

# Run selected guards directly from CLI flags
baregate check src/ include/ \
  --only fpu-double,section-guard,control-flow \
  --fpu-allow src/calib.c:reference_model \
  --allowed-headers include/memmap.h \
  --fail-on-literals \
  --format text
```

## Configuration (`baregate.json`)

```json
{
  "paths": ["src", "include"],
  "extensions": [".c", ".h"],
  "exclude": ["src/third_party/*", "src/build/*"],
  "only": ["fpu-double", "section-guard", "control-flow"],
  "fpu_double": {
    "allowlist": ["src/calib.c", "src/math_ref.c:compute_ref"],
    "fail_on_literals": false
  },
  "section_guard": {
    "allowed_headers": ["include/memmap.h"]
  },
  "control_flow": {
    "check_switch_default": true,
    "check_else_if_else": true,
    "check_goto": true
  }
}
```

Config paths and patterns are relative to the config directory. Without a config, the working directory is the root. Positional paths replace configured inputs and are resolved from the working directory. They leave the policy root unchanged.

Each supplied CLI option replaces its configured field. Repeated `--exclude`, `--allowed-headers` or `--fpu-allow` values form the replacement list. Use `--no-fail-on-literals` to override a configured `true`. Unspecified fields retain their configured values.

Allowlist and exclusion patterns are case-sensitive on every platform. For exclusions and FPU file patterns, a bare name matches a basename and `*` can span directories in a path pattern. The sample excludes the entire `src/third_party` subtree.

`allowed_headers` matches from the policy root. Each glob component matches one path component. For example, `include/*.h` permits `include/memmap.h` and excludes `vendor/include/memmap.h` and `include/sub/memmap.h`.

Extension filtering is case-insensitive. A directory scan skips unsupported extensions. An explicitly named file must have a supported extension (default `.c` or `.h`). Use `--extensions .c,.h,.inc` to include another suffix. A scan selecting zero files is an input error.

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Requested comparisons or enabled checks passed. A partial pass covers only the supplied pairs. |
| `1` | One or more `FAIL` findings |
| `2` | Input, binary format, CLI, or configuration error (`ERROR: ...` on stderr) |

`INFO` and `RENAME` findings permit exit 0. Unsuffixed floating-point literals are `INFO` unless `--fail-on-literals` is enabled. Missing symbol tables on both sides produce `INFO` and skip symbol comparison. A missing table on only one side produces `FAIL`. Use `--format json` for a report on exits 0 and 1. Input errors go to stderr even in JSON mode.

Use UTF-8 for C sources, headers, config files, linker maps and ELF section/symbol names. Intel HEX files must be ASCII. Invalid encodings cause exit 2.

## Synthetic Demo

From the checkout root, run the self-contained demo. It creates temporary synthetic ELF32, Intel HEX, `.map`, and C files and cleans them up automatically. The `-I` flag runs Python in isolated mode, excluding user site-packages and `PYTHONPATH`, and the script adds the checkout's `src` directory to `sys.path` itself.

```bash
python -I -B examples/demo_synthetic.py
```

The demo exits 0 when all four outcomes match expectations. Look for these status lines in order.

```text
baregate parity: PASS (FULL)
baregate parity: FAIL (PARTIAL, skipped=hex,map)
baregate check: PASS
baregate check: FAIL
```

The two deliberate failures demonstrate detection of a one-byte code mutation and five C policy violations.

### Regenerating the demo image

After updating `docs/demo.txt` from real demo output (with temporary directory paths replaced by `<tmp>/`), re-render `docs/demo.svg` with:

```bash
python -I -B tools/render_terminal_svg.py docs/demo.txt docs/demo.svg --title "baregate - synthetic demo" --max-cols 112
```

## Scope and Non-Goals

- `baregate check` is a fast, deterministic lexical/structural guard for bare-metal C hygiene; it is **not** a full C preprocessor, type checker, or compiler front end, and it does not expand `#include` trees or complex conditional `#if` branches.
- `baregate parity` compares each supplied pair independently. Full coverage describes which artifacts were compared. It does not establish that the HEX and map were produced from the supplied ELF or prove semantic equivalence after code generation changes.
- Non-allocated ELF sections such as `.debug_*` and `.comment` are excluded from section byte comparisons. Symbols in unloaded debug sections are left out of the symbol comparison. Load comparisons include embedded headers and padding in both modes, except `e_shoff`, `e_shnum`, and `e_shstrndx` when a segment loads the whole ELF header from file offset 0 in the usual linker layout and the entry point, program headers, and allocated sections do not overlap the header. Code that reads or runs its own loaded ELF header bytes can see the difference, and `baregate` only reports it as `INFO`. An Intel HEX file that contains those bytes still fails. Outside that header exception, the default mode skips only verified `build-id` digest bytes with an unambiguous physical mapping.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).
