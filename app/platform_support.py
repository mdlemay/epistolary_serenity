"""Platform-neutral defaults for fonts and save locations."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def preferred_font_families() -> list[str]:
    """Return UI and export font families, most preferred first."""
    if sys.platform == "win32":
        return ["Segoe UI", "Calibri", "Arial"]
    if sys.platform == "darwin":
        return ["Helvetica Neue", "Arial"]
    return ["Noto Sans", "DejaVu Sans", "Liberation Sans", "Arial"]


def default_export_font() -> str:
    """Font name written into exported PowerPoint files."""
    return preferred_font_families()[0]


def _qt_app_ready() -> bool:
    try:
        from PySide6.QtWidgets import QApplication

        return QApplication.instance() is not None
    except Exception:
        return False


def ui_font_family() -> str:
    """Pick the first installed preferred family, or the platform default."""
    preferred = preferred_font_families()
    if not _qt_app_ready():
        return preferred[0]
    try:
        from PySide6.QtGui import QFontDatabase

        installed = set(QFontDatabase.families())
    except Exception:
        return preferred[0]
    for family in preferred:
        if family in installed:
            return family
    return preferred[0]


def default_save_dir() -> Path:
    """Return a folder that exists for save and restore dialogs."""
    candidates: list[Path] = []
    if _qt_app_ready():
        try:
            from PySide6.QtCore import QStandardPaths

            for location in (
                QStandardPaths.StandardLocation.DesktopLocation,
                QStandardPaths.StandardLocation.DocumentsLocation,
                QStandardPaths.StandardLocation.HomeLocation,
            ):
                value = QStandardPaths.writableLocation(location)
                if value:
                    candidates.append(Path(value))
        except Exception:
            pass

    desktop_override = os.environ.get("XDG_DESKTOP_DIR")
    if desktop_override:
        candidates.append(Path(desktop_override).expanduser())
    candidates.extend((Path.home() / "Desktop", Path.home()))

    for path in candidates:
        if path.is_dir():
            return path
    return Path.home()
