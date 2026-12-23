from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pytest
from PIL import Image
from pptx import Presentation
from pptx.util import Inches
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from app.collage_project import CollageProject
from app.layout_engine import compute_two_page_layout
from app.models import ActivityCluster, ClusterSettings, CollageConfig, PhotoItem
from app.ui.main_window import MainWindow


@pytest.fixture
def project(tmp_path):
    def photo(name, day, **state):
        path = tmp_path / name
        Image.new("RGB", (240, 160), "blue").save(path)
        return PhotoItem(str(path), path, datetime(2026, 8, day), width=240, height=160, **state)

    custom = photo("custom.jpg", 4, selected=True, custom_caption="My caption", ai_caption="AI caption",
                   ai_score=93.5, ai_reason="Sharp composition")
    blank = photo("blank.jpg", 5, selected=True, custom_caption="", ai_caption="Must not show", ai_score=81)
    inherited = photo("default.jpg", 6, selected=True)
    unselected = photo("unselected.jpg", 7, ai_score=24, ai_caption="Still worth saving")
    older_path = tmp_path / "older.jpg"
    Image.new("RGB", (240, 160), "blue").save(older_path)
    other_year = PhotoItem("older", older_path, datetime(2025, 1, 1), custom_caption="Older edit")
    cluster = ActivityCluster(
        5, "Automatic label", "Activity caption", "Beach", custom.taken_at, unselected.taken_at,
        photos=[custom, blank, inherited, unselected], suggested_count=0, included=False, score=96.2,
        ai_name="AI activity title", ai_importance=94.5, ai_summary="A memorable outing.",
    )
    for item in cluster.photos:
        item.cluster_id = cluster.cluster_id
    config = CollageConfig(
        target_total_photos=12, orientation="landscape", title="Our year", include_title=True, margin_in=0.5,
        gutter_in=0.15, crop_to_fill=True,
    )
    selected = [(item, item.effective_caption(cluster.default_caption)) for item in cluster.selected_photos]
    layout = compute_two_page_layout(selected, config)
    # A non-default placement proves that restore/export use the persisted geometry.
    layout[0] = replace(
        layout[0], left_in=layout[0].left_in + 0.25,
        width_in=layout[0].width_in * 0.9, height_in=layout[0].height_in * 0.9,
    )
    return CollageProject(
        [tmp_path], 2026, [*cluster.photos, other_year], [cluster],
        ClusterSettings(max_top_activities=5), config, layout,
    )


def test_project_round_trip_keeps_model_state_and_layout(project, tmp_path):
    saved = tmp_path / "project.collage.json"
    project.save(saved)
    restored = CollageProject.load(saved)

    assert restored == project
    assert restored.clusters[0].photos[0] is restored.photos[0]
    assert restored.layout[0].photo is restored.photos[0]
    assert [item.caption for item in restored.layout] == ["My caption", "", "Activity caption"]


def test_project_save_replaces_existing_file_only_after_a_complete_write(project, tmp_path, monkeypatch):
    path = tmp_path / "project.collage.json"
    project.save(path)
    before = path.read_bytes()

    def broken_write(_contents, file, **_kwargs):
        file.write("partial")
        raise OSError("write failed")

    monkeypatch.setattr("app.collage_project.json.dump", broken_write)
    with pytest.raises(OSError, match="write failed"):
        project.save(path)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".collage-*.tmp"))


def test_project_buttons_restore_saved_layout_and_export_it(project, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    first = MainWindow()
    reopened = MainWindow()
    saved = tmp_path / "roundtrip.collage.json"
    export = tmp_path / "collage.pptx"

    try:
        first._apply_project(project, tmp_path / "initial.collage.json")
        first.title_edit.setText("Title edited before saving")
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args, **_kwargs: (str(saved), ""))
        first.btn_save_project.click()
        assert saved.exists()

        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args, **_kwargs: (str(saved), ""))
        reopened.btn_restore_project.click()
        assert reopened.year_combo.currentData() == 2026
        assert reopened.target_spin.value() == 12
        assert reopened.orient_combo.currentData() == "landscape"
        assert reopened.title_edit.text() == "Title edited before saving"
        assert reopened.chk_title.isChecked()
        assert reopened.photo_tabs.currentWidget() is reopened.review_grid
        assert reopened.photo_tabs.tabText(1) == "Selected Photos (3)"
        assert reopened._active_cluster.ai_name == "AI activity title"
        assert reopened.photo_grid._cards[project.photos[0].id].ai_badge.text() == "★94"
        assert [caption for _, caption in reopened._gather_selected_items()] == [
            "My caption", "", "Activity caption",
        ]

        # Caption edits should use the same positions, but export the current text.
        reopened.photo_caption_edit.setPlainText("New caption")
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_args, **_kwargs: (str(export), ""))
        monkeypatch.setattr(QMessageBox, "question", lambda *_args, **_kwargs: QMessageBox.StandardButton.No)
        reopened.btn_export.click()
        assert reopened._export_worker.wait(5000)
        app.processEvents()
        presentation = Presentation(str(export))
        picture = next(s for s in presentation.slides[0].shapes if s.shape_type == 13)
        assert abs(picture.left - Inches(project.layout[0].left_in)) <= 1
        assert abs(picture.width - Inches(project.layout[0].width_in)) <= 1
        assert any(shape.has_text_frame and shape.text == "New caption" for shape in presentation.slides[0].shapes)

        assert reopened.chk_title.text() == "Include title"
        reopened.chk_title.click()
        assert not reopened.title_edit.isEnabled()
        selected = reopened._gather_selected_items()
        config = reopened._current_collage_config()
        assert not config.has_title and config.title == "Title edited before saving"
        assert reopened._reusable_layout(selected, config) is None
        assert min(p.top_in for p in reopened._collage_layout(selected, config) if p.slide_index == 0) == pytest.approx(
            config.margin_in
        )
        reopened.chk_title.click()
        assert reopened.title_edit.isEnabled()

        reopened.orient_combo.setCurrentIndex(reopened.orient_combo.findData("portrait"))
        selected = reopened._gather_selected_items()
        config = reopened._current_collage_config()
        assert reopened._collage_layout(selected, config) == compute_two_page_layout(selected, config)
    finally:
        first.deleteLater()
        reopened.deleteLater()
        app.processEvents()


def test_invalid_project_does_not_replace_open_work(project, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    broken = tmp_path / "broken.collage.json"
    broken.write_text('{"version":2,"photos":[]}', encoding="utf-8")
    errors = []
    try:
        window._apply_project(project, Path("open.collage.json"))
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_args: (str(broken), ""))
        monkeypatch.setattr(QMessageBox, "critical", lambda _window, title, _error: errors.append(title))
        window.btn_restore_project.click()
        assert errors == ["Could Not Restore Project"]
        assert len(window._gather_selected_items()) == 3
        assert window.title_edit.text() == "Our year"
    finally:
        window.close()
        app.processEvents()


def test_restored_thumbnail_can_finish_after_window_shutdown(project):
    from shiboken6 import delete

    from app.ui.photo_grid import _ThumbTask

    photo = project.photos[0]
    task = _ThumbTask(photo.id, photo.path)
    delete(task.signals)
    task.run()


def test_legacy_crop_layout_is_replanned_without_losing_project_state(project, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    project.layout[0] = replace(project.layout[0], width_in=project.layout[0].width_in / 2)
    path = tmp_path / "legacy.collage.json"
    project.save(path)
    try:
        window._apply_project(CollageProject.load(path), path)
        selected = window._gather_selected_items()
        config = window._current_collage_config()
        assert window._reusable_layout(selected, config) is None
        assert [caption for _, caption in selected] == ["My caption", "", "Activity caption"]
        assert window._collage_layout(selected, config) == compute_two_page_layout(selected, config)
    finally:
        window.close()
        app.processEvents()


@pytest.fixture
def project_window(project, tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window._ollama_settings = replace(window._ollama_settings, model="configured")
    window._apply_project(project, tmp_path / "initial.collage.json")
    window.show()
    yield window, app
    window.deleteLater()
    app.processEvents()


def test_clean_project_closes_without_prompt(project_window, monkeypatch):
    window, _ = project_window
    monkeypatch.setattr(QMessageBox, "question", lambda *args: pytest.fail("A clean project should not prompt"))
    assert window.close()


def test_close_can_cancel_or_discard_caption_edit(project_window, monkeypatch):
    window, _ = project_window
    buttons = QMessageBox.StandardButton
    window.photo_caption_edit.setPlainText("Unsaved caption")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: buttons.Cancel)
    assert not window.close()
    assert window.isVisible()
    monkeypatch.setattr(QMessageBox, "question", lambda *args: buttons.Discard)
    assert window.close()


def test_close_save_stays_open_until_write_succeeds(project_window, tmp_path, monkeypatch):
    window, _ = project_window
    window.title_edit.setText("Unsaved title")
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    assert not window.close()
    errors = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *args: errors.append(args[-1]))
    missing_parent = tmp_path / "missing" / "project.collage.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(missing_parent), ""))
    assert not window.close()
    assert window.isVisible()
    assert errors

    saved = tmp_path / "saved.collage.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(saved), ""))
    assert window.close()
    assert CollageProject.load(saved).config.title == "Unsaved title"


def test_refined_layout_is_used_for_export_and_save_on_close(project_window, tmp_path, monkeypatch):
    window, app = project_window
    selected = window._gather_selected_items()
    estimates = iter([("face", .48), ("text", .04), ("object", .18)])
    monkeypatch.setattr("app.layout_refinement.estimate_photo_subject_size", lambda *args: next(estimates))
    window.btn_refine_layout.click()
    assert not window.btn_export.isEnabled()
    assert not window.close()
    assert window._refinement_worker.wait(5000)
    app.processEvents()
    assert window.btn_export.isEnabled()
    assert "Balanced 3 photos" in window.statusBar().currentMessage()
    assert "AI Layout" in window.btn_export.text()
    expected = window._reusable_layout(selected, window._current_collage_config())
    assert expected is not None
    window.photo_caption_edit.setPlainText("Caption edited after refinement")

    export = tmp_path / "refined.pptx"
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(export), ""))
    window.btn_export.click()
    assert window._export_worker.wait(5000)
    app.processEvents()
    assert "using the subject-balanced layout" in window.statusBar().currentMessage()
    for index, slide in enumerate(Presentation(str(export)).slides):
        pictures = [s for s in slide.shapes if s.shape_type == 13]
        placements = [p for p in expected if p.slide_index == index]
        assert len(pictures) == len(placements)
        for pic, p in zip(pictures, placements):
            assert (pic.left, pic.top, pic.width, pic.height) == pytest.approx(
                tuple(Inches(v) for v in (p.left_in, p.top_in, p.width_in, p.height_in)), abs=1,
            )

    saved = tmp_path / "refined.collage.json"
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Save)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(saved), ""))
    assert window.close()
    assert CollageProject.load(saved).layout == window._reusable_layout(
        window._gather_selected_items(), window._current_collage_config(),
    )


def test_export_reuses_scored_baseline_without_replanning(project_window, tmp_path, monkeypatch):
    window, app = project_window
    window._remember_layout(None, window._gather_selected_items(), window._current_collage_config())
    monkeypatch.setattr("app.layout_refinement.estimate_photo_subject_size", lambda *args: ("face", .25))
    monkeypatch.setattr("app.layout_refinement.equalize_subject_sizes", lambda baseline, *args, **kwargs: baseline)
    window.btn_refine_layout.click()
    assert window._refinement_worker.wait(5000)
    app.processEvents()
    assert "Balanced 3 photos" in window.statusBar().currentMessage()
    assert "AI Layout" in window.btn_export.text()

    def unexpected_replan(*args):
        pytest.fail("Export must use the exact baseline that won AI scoring")

    monkeypatch.setattr("app.pptx_exporter.compute_two_page_layout", unexpected_replan)
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.No)
    output = tmp_path / "baseline.pptx"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(output), ""))
    window.btn_export.click()
    assert window._export_worker.wait(5000)
    app.processEvents()
    assert output.exists()


def test_export_warns_if_geometry_no_longer_matches_ai_layout(project_window, tmp_path, monkeypatch):
    window, app = project_window
    monkeypatch.setattr("app.layout_refinement.estimate_photo_subject_size", lambda *args: ("face", .25))
    window.btn_refine_layout.click()
    assert window._refinement_worker.wait(5000)
    app.processEvents()

    window.chk_title.click()
    assert "AI Layout" not in window.btn_export.text()
    prompts = []

    def cancel(*args):
        prompts.append(args[1])
        return QMessageBox.StandardButton.Cancel

    monkeypatch.setattr(QMessageBox, "question", cancel)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: pytest.fail("Cancelled before file picker"))
    window.btn_export.click()
    assert prompts == ["AI Layout No Longer Matches"]
    assert window._export_worker is None

    export = tmp_path / "without_title.pptx"
    answers = iter([QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No])
    monkeypatch.setattr(QMessageBox, "question", lambda *args: next(answers))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(export), ""))
    window.btn_export.click()
    assert window._export_worker.wait(5000)
    app.processEvents()
    assert "using a new layout" in window.statusBar().currentMessage()
    assert export.exists()

    window.chk_title.click()
    assert "AI Layout" in window.btn_export.text()


def test_refinement_does_not_apply_to_changed_collage(project_window, monkeypatch):
    from app.layout_refinement import RefinementResult

    window, app = project_window
    previous = window._restored_layout
    monkeypatch.setattr(
        "app.ui.main_window.refine_collage_layout",
        lambda *args, **kwargs: RefinementResult(previous, 3, 0.4, 0.2),
    )
    window.btn_refine_layout.click()
    window.chk_title.click()
    assert window._refinement_worker.wait(5000)
    app.processEvents()
    assert window._restored_layout is previous
    assert window._scored_layout is None
    assert "collage changed" in window.statusBar().currentMessage()
