"""Small file helpers shared by the commands that write a file."""

from __future__ import annotations

import os
from pathlib import Path


def ensure_parent(path: str | os.PathLike[str]) -> None:
    """Create the missing parent folders of an output file. Raises OSError naming the file."""
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise OSError(exc.errno, exc.strerror, os.fspath(path)) from exc
