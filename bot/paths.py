"""Resource paths that work from source and from a frozen exe."""
from __future__ import annotations

import sys
from pathlib import Path


def base_dir() -> Path:
    """Folder holding bundled resources (models, data, config)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent))
    return Path(__file__).resolve().parent.parent


def resource(*parts: str) -> Path:
    return base_dir().joinpath(*parts)


def writable_dir() -> Path:
    """Where the exe may write logs/state: next to the exe when frozen."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent
