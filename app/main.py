"""Entry point for the Year-in-Review Photo Collage desktop application."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

from app.ui.main_window import MainWindow


def _build_light_palette() -> QPalette:
    """Explicit light palette so a dark system theme never produces white-on-white text."""
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#f4f6f9"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#1e293b"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#f8fafc"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#1e293b"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#1e293b"))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor("#94a3b8"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor("#1e293b"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#2563eb"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    return pal


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a year-in-review collage.")
    parser.add_argument("folders", nargs="*", type=Path, help="Photo folders to load")
    args = parser.parse_args()

    app = QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    app.setPalette(_build_light_palette())
    app.setApplicationName("Year-in-Review Photo Collage")

    window = MainWindow(initial_folders=args.folders)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
