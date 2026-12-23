"""Interaction tests for reviewing and editing the collage selection."""

import json
from datetime import datetime
from urllib.error import URLError

import pytest
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, QThreadPool, Qt, QUrl
from PySide6.QtGui import QHelpEvent, QTextDocument
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QMessageBox, QToolTip

from app.clustering import compute_uniform_quotas
from app.models import ActivityCluster, OllamaSettings, PhotoItem
from app.ui.main_window import MainWindow


@pytest.fixture
def gallery(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    clusters = []
    # Rank order intentionally differs from chronological order.
    for cluster_id, (label, month, score) in enumerate(
        [("Beach", 8, 90), ("Museum", 2, 70), ("Picnic", 5, 50)], start=1
    ):
        photos = []
        for day in (4, 5):
            date = datetime(2026, month, day)
            path = tmp_path / f"{label}_{day}.jpg"
            Image.new("RGB", (480, 320), (80, 120, 160)).save(path)
            photos.append(PhotoItem(path.stem, path, date, cluster_id=cluster_id))
        clusters.append(
            ActivityCluster(
                cluster_id, label, label, "", photos[0].taken_at, photos[-1].taken_at,
                photos=photos, score=score,
            )
        )

    window._clusters = clusters
    compute_uniform_quotas(clusters, window.target_spin.value())
    window._populate_cluster_list()
    window.cluster_list.setCurrentRow(0)
    window.show()
    app.processEvents()
    yield window, clusters
    QToolTip.hideText()
    QThreadPool.globalInstance().waitForDone(3000)
    window.deleteLater()
    app.processEvents()


def _click(widget):
    if isinstance(widget, QCheckBox):
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton, pos=QPoint(7, widget.height() // 2))
    else:
        QTest.mouseClick(widget, Qt.MouseButton.LeftButton)


def test_preview_selection_and_review_are_separate(gallery):
    window, (beach, museum, _) = gallery
    beach_photo = beach.photos[1]
    museum_photo = museum.photos[0]
    beach_card = window.photo_grid._cards[beach_photo.id]

    _click(beach_card.thumb_label)
    assert window._focused_photo is beach_photo
    assert not beach_photo.selected
    assert not window._gather_selected_items()

    _click(beach_card.include_checkbox)
    _click(beach_card.thumb_label)
    assert beach_photo.selected
    assert window.chk_photo_selected.isChecked()
    assert window._cluster_items[beach.cluster_id].text().startswith("✓ Beach")

    window.cluster_list.setCurrentRow(1)
    _click(window.chk_photo_selected)
    assert museum_photo.selected
    assert window.photo_grid._cards[museum_photo.id].include_checkbox.isChecked()
    assert window._cluster_items[beach.cluster_id].background().color().name() == "#dcfce7"
    assert window.photo_tabs.tabText(1) == "Selected Photos (2)"

    window.photo_tabs.setCurrentWidget(window.review_grid)
    assert [card.photo for card in window.review_grid._ordered_cards] == [museum_photo, beach_photo]
    _click(window.review_grid._cards[beach_photo.id].thumb_label)
    assert window.photo_tabs.currentWidget() is window.review_grid
    assert window._active_cluster is beach
    assert window._focused_photo is beach_photo
    assert window.photo_caption_edit.toPlainText() == beach.default_caption
    assert beach_photo.selected

    _click(window.review_grid._cards[museum_photo.id].remove_button)
    assert window._focused_photo is beach_photo
    assert not museum_photo.selected
    assert not window._cluster_items[museum.cluster_id].text().startswith("✓")
    assert window._gather_selected_items() == [(beach_photo, beach.default_caption)]

    _click(window.review_grid._cards[beach_photo.id].remove_button)
    assert not window.chk_photo_selected.isChecked()
    assert not window.photo_grid._cards[beach_photo.id].include_checkbox.isChecked()
    assert not window.btn_export.isEnabled()
    assert window.review_grid.empty_label.isVisible()


def test_activity_sorting_keeps_current_activity_and_selection(gallery):
    window, (beach, museum, picnic) = gallery
    window._auto_pick_all()
    assert len(window.review_grid._cards) == 6
    window.cluster_list.setCurrentRow(1)
    focused = window._focused_photo

    def displayed_ids():
        return [
            window.cluster_list.item(row).data(Qt.ItemDataRole.UserRole)
            for row in range(window.cluster_list.count())
        ]

    assert displayed_ids() == [beach.cluster_id, museum.cluster_id, picnic.cluster_id]
    for mode, expected in (
        ("rank_low", [picnic, museum, beach]),
        ("date_old", [museum, picnic, beach]),
        ("date_new", [beach, picnic, museum]),
        ("rank_high", [beach, museum, picnic]),
    ):
        window.activity_sort_combo.setCurrentIndex(window.activity_sort_combo.findData(mode))
        assert displayed_ids() == [cluster.cluster_id for cluster in expected]
        assert window.cluster_list.currentItem() is window._cluster_items[museum.cluster_id]
        assert window._active_cluster is museum
        assert window._focused_photo is focused
        assert len(window.review_grid._cards) == 6
        assert all(window._cluster_items[c.cluster_id].text().startswith("✓") for c in expected)

    # A row's checkbox and bulk actions must use the activity ID, not its visible row.
    window.activity_sort_combo.setCurrentIndex(window.activity_sort_combo.findData("date_old"))
    window.cluster_list.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert not museum.included and beach.included
    assert len(window._gather_selected_items()) == 6  # inclusion only controls suggested picks
    window._clear_active_cluster()
    assert len(window.review_grid._cards) == 4
    assert not window._cluster_items[museum.cluster_id].text().startswith("✓")
    assert window._cluster_items[beach.cluster_id].text().startswith("✓")

    # Live scoring changes the ranked view, but must not override a chronological sort.
    picnic.score = 95
    window._on_ai_cluster_updated(picnic)
    assert displayed_ids() == [museum.cluster_id, picnic.cluster_id, beach.cluster_id]
    window.activity_sort_combo.setCurrentIndex(window.activity_sort_combo.findData("rank_high"))
    assert displayed_ids() == [picnic.cluster_id, beach.cluster_id, museum.cluster_id]
    assert window._focused_photo is focused


def test_hover_preview_uses_current_caption_and_uncropped_image(gallery):
    window, (beach, _, _) = gallery
    photo = beach.photos[0]
    card = window.photo_grid._cards[photo.id]
    assert QThreadPool.globalInstance().waitForDone(3000)
    QApplication.processEvents()

    def hover(widget):
        pos = widget.rect().center()
        QApplication.sendEvent(widget, QHelpEvent(QEvent.Type.ToolTip, pos, widget.mapToGlobal(pos)))
        return QToolTip.text()

    html = hover(card)
    assert "<b>Beach</b>" in html
    url = html.split('<img src="', 1)[1].split('"', 1)[0]
    document = QTextDocument()
    document.setHtml(html)
    image = document.resource(QTextDocument.ResourceType.ImageResource, QUrl(url))
    assert image.width() == 280
    assert image.height() < 220

    photo.ai_caption = "A day at the beach"
    window._on_ai_photo_scored(beach, photo)
    assert "<b>A day at the beach</b>" in hover(card)

    _click(card.include_checkbox)
    window.photo_tabs.setCurrentWidget(window.review_grid)
    review_card = window.review_grid._cards[photo.id]
    window.photo_caption_edit.setPlainText("Sun & <sand>")
    assert "<b>Sun &amp; &lt;sand&gt;</b>" in hover(review_card)
    _click(window.btn_clear_caption)
    assert "<i>No caption</i>" in hover(review_card)
    assert window._gather_selected_items() == [(photo, "")]


def test_review_follows_year_filter_without_losing_selections(gallery):
    window, (beach, museum, picnic) = gallery
    beach_photo = beach.photos[0]
    beach_photo.selected = True
    previous_year = PhotoItem("previous_year", beach_photo.path, datetime(2025, 6, 1), selected=True)
    window._on_scan_finished([*beach.photos, *museum.photos, *picnic.photos, previous_year])
    window.photo_tabs.setCurrentWidget(window.review_grid)
    assert window.year_combo.currentData() is None
    assert set(window.review_grid._cards) == {beach_photo.id, previous_year.id}

    window.year_combo.setCurrentIndex(window.year_combo.findData(2025))
    assert set(window.review_grid._cards) == {previous_year.id}
    assert window.photo_tabs.currentWidget() is window.review_grid
    assert window._gather_selected_items()[0][0] is previous_year

    window.year_combo.setCurrentIndex(window.year_combo.findData(2026))
    assert set(window.review_grid._cards) == {beach_photo.id}
    assert window._gather_selected_items()[0][0] is beach_photo


def test_ollama_worker_updates_rank_and_both_caption_views(gallery, monkeypatch):
    window, (beach, museum, picnic) = gallery
    window._ollama_settings = OllamaSettings(model="configured", enable_local_prefilter=False)
    for cluster in (beach, museum, picnic):
        cluster.location_name = cluster.auto_label
    beach.ai_name = beach.default_caption = "Previous AI beach title"
    museum.default_caption = "My museum title"
    first, second = beach.photos
    second.custom_caption = "My photo caption"
    window._set_photo_selected(first, True)
    window.photo_tabs.setCurrentWidget(window.review_grid)
    window.photo_caption_edit.setFocus()
    photo_scores = iter([32, 96, 40, 82, 71, 91])
    errors = []

    def fake_http(url, payload, timeout_sec):
        prompt = payload["messages"][0]["content"]
        if "Sample photo notes:" in prompt:
            name, importance = next(
                (name, importance)
                for name, importance in (("Beach", 10), ("Museum", 45), ("Picnic", 98))
                if f"Location: {name}\n" in prompt
            )
            result = {"name": f"New {name} activity", "importance": importance}
        else:
            score = next(photo_scores)
            result = {"score": score, "caption": f"New photo caption {score}", "reason": "Sharp photo"}
        return {"message": {"content": json.dumps(result)}}

    monkeypatch.setattr("app.ollama_ai._http_json", fake_http)
    monkeypatch.setattr(QMessageBox, "critical", lambda _window, _title, error: errors.append(error))
    window._start_ai_analysis()
    assert not window.year_combo.isEnabled()
    assert window._ollama_worker.wait(5000)
    QApplication.processEvents()

    assert not errors
    assert window.statusBar().currentMessage().startswith("AI analysis complete")
    assert window.year_combo.isEnabled()
    assert [cluster.cluster_id for cluster in window._clusters] == [3, 2, 1]
    assert window.cluster_list.item(0).text().startswith("New Picnic activity")
    assert window._active_cluster is beach
    assert window._focused_photo is first
    assert window.photo_tabs.currentWidget() is window.review_grid
    assert window.cluster_caption_edit.text() == "New Beach activity"
    assert window.photo_caption_edit.toPlainText() == "New photo caption 32"
    assert "New photo caption 32" in window.review_grid._cards[first.id]._hover_html()
    assert window.review_grid._cards[first.id].ai_badge.text() == "★32"
    assert [card.photo for card in window.photo_grid._ordered_cards] == [second, first]
    assert museum.default_caption == "My museum title"
    assert second.ai_caption == "New photo caption 96"
    assert second.effective_caption(beach.default_caption) == "My photo caption"
    assert window._gather_selected_items() == [(first, "New photo caption 32")]


def test_unreachable_ollama_reports_error_without_changing_rankings(gallery, monkeypatch):
    window, clusters = gallery
    window._ollama_settings = OllamaSettings(model="configured")
    calls = []
    errors = []

    def unreachable(request, timeout):
        calls.append(request.full_url)
        raise URLError("hostname could not be resolved")

    monkeypatch.setattr("app.ollama_ai.urllib.request.urlopen", unreachable)
    monkeypatch.setattr(QMessageBox, "critical", lambda _window, _title, error: errors.append(error))
    window._start_ai_analysis()
    assert window._ollama_worker.wait(5000)
    QApplication.processEvents()

    assert len(calls) == 1
    assert len(errors) == 1 and "hostname could not be resolved" in errors[0]
    assert window.statusBar().currentMessage().startswith("AI analysis failed")
    assert window.btn_ai.isEnabled() and window.year_combo.isEnabled()
    assert [cluster.score for cluster in clusters] == [90, 70, 50]
    assert all(photo.ai_score is None for cluster in clusters for photo in cluster.photos)
