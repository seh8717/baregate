"""Domain exception hierarchy for baregate."""

from __future__ import annotations


class BaregateError(Exception):
    """Base error for user-facing input, format, and configuration failures."""


class BinaryFormatError(BaregateError):
    """Raised when an ELF, Intel HEX, or linker map file is malformed."""


class ConfigError(BaregateError):
    """Raised when CLI arguments or baregate.json configuration are invalid."""


class SourceInputError(BaregateError):
    """Raised when a target source file or directory cannot be read."""
