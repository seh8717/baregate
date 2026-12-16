"""Strict Intel HEX parser and masked memory-image comparator.

Supports record types 00 (Data), 01 (EOF), 02 (Extended Segment Address),
03 (Start Segment Address), 04 (Extended Linear Address), and
05 (Start Linear Address).
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from pathlib import Path

from baregate._ranges import unmasked_spans
from baregate.errors import BinaryFormatError


@dataclass(frozen=True)
class HexImage:
    segments: tuple[tuple[int, bytes], ...]
    start_segment: tuple[int, int] | None = None
    start_linear: int | None = None

    @property
    def total_bytes(self) -> int:
        return sum(len(chunk) for _, chunk in self.segments)


@dataclass(frozen=True)
class HexDiffDetail:
    kind: str
    address: int
    end_address: int
    ref_byte: int | None = None
    cand_byte: int | None = None
    message: str = ""


@dataclass(frozen=True)
class HexComparison:
    matched: bool
    ref_bytes: int
    cand_bytes: int
    masked_bytes: int
    diff_bytes: int
    diffs: tuple[HexDiffDetail, ...]


def parse_ihex_file(path: str | Path) -> HexImage:
    """Read and strictly parse an Intel HEX file from disk."""
    p = Path(path)
    try:
        text = p.read_text(encoding="ascii")
    except UnicodeDecodeError as exc:
        raise BinaryFormatError(f"Intel HEX file '{p}' contains non-ASCII bytes") from exc
    except OSError as exc:
        raise BinaryFormatError(f"Cannot read Intel HEX file '{p}': {exc}") from exc
    return parse_ihex_text(text, source_name=str(p))


def parse_ihex_text(text: str, source_name: str = "<memory>") -> HexImage:
    """Strictly parse Intel HEX text into sorted contiguous segments."""
    lines = text.splitlines()
    if not lines:
        raise BinaryFormatError(f"Intel HEX '{source_name}' is empty")

    # Sorted non-overlapping segments stored as parallel arrays for O(log N) checks.
    starts: list[int] = []
    chunks: list[bytearray] = []

    base_addr = 0
    segmented = False
    eof_seen = False
    start_segment: tuple[int, int] | None = None
    start_linear: int | None = None

    for line_no, raw_line in enumerate(lines, start=1):
        line = raw_line.strip()
        if not line:
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: unexpected blank line"
            )
        if eof_seen:
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: unexpected record after EOF"
            )
        if not line.startswith(":"):
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: missing leading ':'"
            )

        hex_part = line[1:]
        if any(ch.isspace() for ch in hex_part):
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: whitespace inside record"
            )
        if len(hex_part) < 10 or (len(hex_part) % 2) != 0:
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: invalid record length"
            )
        try:
            record = bytes.fromhex(hex_part)
        except ValueError as exc:
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: invalid hexadecimal digits"
            ) from exc

        byte_count = record[0]
        if len(record) != byte_count + 5:
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: byte count mismatch "
                f"(declared {byte_count}, actual {len(record) - 5})"
            )

        if (sum(record) & 0xFF) != 0:
            expected = (-sum(record[:-1])) & 0xFF
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: checksum mismatch "
                f"(expected 0x{expected:02X}, got 0x{record[-1]:02X})"
            )

        address = (record[1] << 8) | record[2]
        rec_type = record[3]
        payload = record[4:-1]
        if rec_type in (0x03, 0x05) and (start_segment is not None or start_linear is not None):
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: duplicate start address record"
            )

        if rec_type == 0x00:
            if byte_count == 0:
                continue
            # Type 02 wraps the offset within the segment. Type 04 carries
            # across 64 KiB boundaries and wraps only at the end of 32-bit space.
            start = base_addr + address
            limit = base_addr + 0x10000 if segmented else 0x100000000
            first_len = min(byte_count, limit - start)
            _insert_segment(starts, chunks, start, payload[:first_len], source_name, line_no)
            if first_len < byte_count:
                _insert_segment(
                    starts,
                    chunks,
                    base_addr if segmented else 0,
                    payload[first_len:],
                    source_name,
                    line_no,
                )
        elif rec_type == 0x01:
            if byte_count != 0:
                raise BinaryFormatError(
                    f"Intel HEX '{source_name}' line {line_no}: EOF record must have byte count 0"
                )
            eof_seen = True
        elif rec_type == 0x02:
            if byte_count != 2 or address != 0:
                raise BinaryFormatError(
                    f"Intel HEX '{source_name}' line {line_no}: invalid Extended Segment record"
                )
            base_addr = ((payload[0] << 8) | payload[1]) << 4
            segmented = True
        elif rec_type == 0x03:
            if byte_count != 4 or address != 0:
                raise BinaryFormatError(
                    f"Intel HEX '{source_name}' line {line_no}: invalid Start Segment record"
                )
            cs = (payload[0] << 8) | payload[1]
            ip = (payload[2] << 8) | payload[3]
            start_segment = (cs, ip)
        elif rec_type == 0x04:
            if byte_count != 2 or address != 0:
                raise BinaryFormatError(
                    f"Intel HEX '{source_name}' line {line_no}: invalid Extended Linear record"
                )
            base_addr = ((payload[0] << 8) | payload[1]) << 16
            segmented = False
        elif rec_type == 0x05:
            if byte_count != 4 or address != 0:
                raise BinaryFormatError(
                    f"Intel HEX '{source_name}' line {line_no}: invalid Start Linear record"
                )
            start_linear = int.from_bytes(payload, "big")
        else:
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: unsupported record type 0x{rec_type:02X}"
            )

    if not eof_seen:
        raise BinaryFormatError(f"Intel HEX '{source_name}': missing EOF record (type 01)")

    segments = tuple((s, bytes(c)) for s, c in zip(starts, chunks))
    return HexImage(
        segments=segments,
        start_segment=start_segment,
        start_linear=start_linear,
    )


def _insert_segment(
    starts: list[int],
    chunks: list[bytearray],
    addr: int,
    payload: bytes,
    source_name: str,
    line_no: int,
) -> None:
    end = addr + len(payload)
    # Fast path for ascending sequential records.
    if starts:
        last_start = starts[-1]
        last_end = last_start + len(chunks[-1])
        if addr == last_end:
            chunks[-1].extend(payload)
            return
        if addr > last_end:
            starts.append(addr)
            chunks.append(bytearray(payload))
            return

    idx = bisect_right(starts, addr)
    if idx > 0:
        prev_start = starts[idx - 1]
        prev_end = prev_start + len(chunks[idx - 1])
        if addr < prev_end:
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: overlapping/duplicate address "
                f"at 0x{addr:08X}"
            )
    if idx < len(starts):
        next_start = starts[idx]
        if end > next_start:
            raise BinaryFormatError(
                f"Intel HEX '{source_name}' line {line_no}: overlapping/duplicate address "
                f"at 0x{next_start:08X}"
            )

    # Merge with predecessor and/or successor when contiguous.
    merge_prev = idx > 0 and (starts[idx - 1] + len(chunks[idx - 1]) == addr)
    merge_next = idx < len(starts) and (end == starts[idx])

    if merge_prev and merge_next:
        chunks[idx - 1].extend(payload)
        chunks[idx - 1].extend(chunks[idx])
        del starts[idx]
        del chunks[idx]
    elif merge_prev:
        chunks[idx - 1].extend(payload)
    elif merge_next:
        starts[idx] = addr
        chunks[idx] = bytearray(payload) + chunks[idx]
    else:
        starts.insert(idx, addr)
        chunks.insert(idx, bytearray(payload))


def compare_hex_images(
    ref: HexImage,
    cand: HexImage,
    masked_ranges: tuple[tuple[int, int], ...] = (),
    max_diffs: int = 32,
) -> HexComparison:
    """Compare two Intel HEX images byte-for-byte outside masked physical ranges."""
    ref_segs, cand_segs = ref.segments, cand.segments
    masks = tuple(sorted(masked_ranges))
    masked_bytes = 0

    diffs: list[HexDiffDetail] = []
    diff_bytes = 0

    if ref.start_linear != cand.start_linear:
        diffs.append(
            HexDiffDetail(
                kind="START_LINEAR_DIFF",
                address=ref.start_linear or 0,
                end_address=cand.start_linear or 0,
                message=(
                    f"Intel HEX start linear address differs: "
                    f"ref={_fmt_opt_hex(ref.start_linear)}, cand={_fmt_opt_hex(cand.start_linear)}"
                ),
            )
        )
    if ref.start_segment != cand.start_segment:
        diffs.append(
            HexDiffDetail(
                kind="START_SEGMENT_DIFF",
                address=0,
                end_address=0,
                message=(
                    f"Intel HEX start segment address differs: "
                    f"ref={ref.start_segment}, cand={cand.start_segment}"
                ),
            )
        )

    i = 0
    j = 0
    off_i = 0
    off_j = 0

    while i < len(ref_segs) or j < len(cand_segs):
        if i >= len(ref_segs):
            c_start, c_data = cand_segs[j]
            rem_start = c_start + off_j
            rem_len = len(c_data) - off_j
            diff_bytes += rem_len
            if len(diffs) < max_diffs:
                diffs.append(
                    HexDiffDetail(
                        kind="EXTRA_RANGE",
                        address=rem_start,
                        end_address=rem_start + rem_len,
                        message=(
                            f"Candidate HEX has extra {rem_len} bytes at "
                            f"0x{rem_start:08X}..0x{rem_start + rem_len:08X}"
                        ),
                    )
                )
            j += 1
            off_j = 0
            continue

        if j >= len(cand_segs):
            r_start, r_data = ref_segs[i]
            rem_start = r_start + off_i
            rem_len = len(r_data) - off_i
            diff_bytes += rem_len
            if len(diffs) < max_diffs:
                diffs.append(
                    HexDiffDetail(
                        kind="MISSING_RANGE",
                        address=rem_start,
                        end_address=rem_start + rem_len,
                        message=(
                            f"Candidate HEX is missing {rem_len} bytes at "
                            f"0x{rem_start:08X}..0x{rem_start + rem_len:08X}"
                        ),
                    )
                )
            i += 1
            off_i = 0
            continue

        r_start, r_data = ref_segs[i]
        c_start, c_data = cand_segs[j]
        r_addr = r_start + off_i
        c_addr = c_start + off_j
        r_end = r_start + len(r_data)
        c_end = c_start + len(c_data)

        if r_addr < c_addr:
            gap_end = min(r_end, c_addr)
            gap_len = gap_end - r_addr
            diff_bytes += gap_len
            if len(diffs) < max_diffs:
                diffs.append(
                    HexDiffDetail(
                        kind="MISSING_RANGE",
                        address=r_addr,
                        end_address=gap_end,
                        message=(
                            f"Candidate HEX is missing {gap_len} bytes at "
                            f"0x{r_addr:08X}..0x{gap_end:08X}"
                        ),
                    )
                )
            off_i += gap_len
            if r_start + off_i >= r_end:
                i += 1
                off_i = 0
            continue

        if c_addr < r_addr:
            gap_end = min(c_end, r_addr)
            gap_len = gap_end - c_addr
            diff_bytes += gap_len
            if len(diffs) < max_diffs:
                diffs.append(
                    HexDiffDetail(
                        kind="EXTRA_RANGE",
                        address=c_addr,
                        end_address=gap_end,
                        message=(
                            f"Candidate HEX has extra {gap_len} bytes at "
                            f"0x{c_addr:08X}..0x{gap_end:08X}"
                        ),
                    )
                )
            off_j += gap_len
            if c_start + off_j >= c_end:
                j += 1
                off_j = 0
            continue

        # Overlapping region starting at r_addr == c_addr.
        ov_len = min(r_end - r_addr, c_end - c_addr)
        # Only mask values at addresses present on both sides. Gaps remain diffs.
        masked_bytes += ov_len
        for start, stop in unmasked_spans(r_addr, ov_len, masks):
            masked_bytes -= stop - start
            r_slice = r_data[off_i + start : off_i + stop]
            c_slice = c_data[off_j + start : off_j + stop]
            if r_slice == c_slice:
                continue
            for k in range(stop - start):
                rb = r_slice[k]
                cb = c_slice[k]
                if rb != cb:
                    diff_bytes += 1
                    if len(diffs) < max_diffs:
                        addr = r_addr + start + k
                        diffs.append(
                            HexDiffDetail(
                                kind="BYTE_DIFF",
                                address=addr,
                                end_address=addr + 1,
                                ref_byte=rb,
                                cand_byte=cb,
                                message=(
                                    f"HEX byte mismatch at 0x{addr:08X}: "
                                    f"ref=0x{rb:02X}, cand=0x{cb:02X}"
                                ),
                            )
                        )
        off_i += ov_len
        off_j += ov_len
        if r_start + off_i >= r_end:
            i += 1
            off_i = 0
        if c_start + off_j >= c_end:
            j += 1
            off_j = 0

    return HexComparison(
        matched=(len(diffs) == 0 and diff_bytes == 0),
        ref_bytes=ref.total_bytes,
        cand_bytes=cand.total_bytes,
        masked_bytes=masked_bytes,
        diff_bytes=diff_bytes,
        diffs=tuple(diffs),
    )


def _fmt_opt_hex(val: int | None) -> str:
    return "none" if val is None else f"0x{val:08X}"
