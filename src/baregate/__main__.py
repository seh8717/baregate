"""Module entry point for ``python -m baregate``."""

from __future__ import annotations

import sys

from baregate.cli import main

if __name__ == "__main__":
    sys.exit(main())
