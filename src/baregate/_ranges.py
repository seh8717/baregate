"""Shared address range operations for ELF loads and Intel HEX images."""

from collections.abc import Iterator


def unmasked_spans(
    address: int, size: int, masks: tuple[tuple[int, int], ...]
) -> Iterator[tuple[int, int]]:
    """Yield relative slices outside sorted, half-open physical masks."""
    cursor = 0
    for start, end in masks:
        if start >= address + size:
            break
        if end <= address + cursor or end <= start:
            continue
        if start > address + cursor:
            yield cursor, start - address
        cursor = end - address
        if cursor >= size:
            return
    if cursor < size:
        yield cursor, size
