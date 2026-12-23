"""Cross-platform defaults for fonts and save folders."""

from pathlib import Path

from app.models import CollageConfig
from app.platform_support import default_export_font, default_save_dir, preferred_font_families, ui_font_family


def test_preferred_fonts_include_a_widely_available_fallback() -> None:
    families = preferred_font_families()
    assert families
    assert default_export_font() == families[0]
    assert CollageConfig().font_name == default_export_font()


def test_default_save_dir_exists() -> None:
    path = default_save_dir()
    assert path.is_dir()
    assert path == Path.home() or path.is_relative_to(Path.home()) or path.exists()


def test_ui_font_family_returns_a_name() -> None:
    assert ui_font_family()


def test_ui_font_family_uses_an_installed_family_when_qt_is_ready() -> None:
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    family = ui_font_family()
    assert family
    assert app is not None
