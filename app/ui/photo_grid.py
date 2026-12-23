"""Scrollable thumbnail grids for browsing activities and reviewing selections."""

from __future__ import annotations

from base64 import b64encode
from collections import OrderedDict
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Optional

from PIL import ImageOps
from PySide6.QtCore import QEvent, QObject, QRunnable, QSignalBlocker, QSize, Qt, QThreadPool, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from app.models import ActivityCluster, PhotoItem
from app.scanner import load_oriented_image

THUMB_SIZE = 156
CARD_WIDTH = 176
CARD_HEIGHT = 232
MAX_CACHE_ITEMS = 600


class _ThumbSignals(QObject):
    loaded = Signal(str, QImage, str)


class _ThumbTask(QRunnable):
    """Decode a square thumbnail and a larger, uncropped hover preview off-thread."""

    def __init__(self, photo_id: str, path: Path, size: int = THUMB_SIZE) -> None:
        super().__init__()
        self.photo_id = photo_id
        self.path = path
        self.size = size
        self.signals = _ThumbSignals()

    def run(self) -> None:
        try:
            img = load_oriented_image(self.path, max_size=(self.size * 2, self.size * 2))
            thumb = ImageOps.fit(img, (self.size, self.size), centering=(0.5, 0.5))
            img.thumbnail((280, 220))
            preview = BytesIO()
            img.save(preview, format="JPEG", quality=80)
            data = thumb.tobytes("raw", "RGB")
            qimg = QImage(data, thumb.width, thumb.height, thumb.width * 3, QImage.Format.Format_RGB888)
            image, hover = qimg.copy(), b64encode(preview.getvalue()).decode("ascii")
        except Exception:
            image, hover = QImage(), ""
        try:
            self.signals.loaded.emit(self.photo_id, image, hover)
        except RuntimeError:
            # Qt may destroy the sender while thumbnail work is still finishing on exit.
            pass


class ThumbnailStore(QObject):
    """Share decoded images and pending requests between the browse and review grids."""

    loaded = Signal(str, QPixmap, str)

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self._cache: OrderedDict[str, tuple[QPixmap, str]] = OrderedDict()
        self._pending_ids: set[str] = set()

    def request(self, photo: PhotoItem) -> Optional[tuple[QPixmap, str]]:
        cached = self._cache.get(photo.id)
        if cached is not None:
            self._cache.move_to_end(photo.id)
        elif photo.id not in self._pending_ids:
            self._pending_ids.add(photo.id)
            task = _ThumbTask(photo.id, photo.path)
            task.signals.loaded.connect(self._on_loaded)
            QThreadPool.globalInstance().start(task)
        return cached

    def _on_loaded(self, photo_id: str, image: QImage, preview: str) -> None:
        self._pending_ids.discard(photo_id)
        pixmap = QPixmap.fromImage(image)
        if not pixmap.isNull():
            self._cache[photo_id] = (pixmap, preview)
            if len(self._cache) > MAX_CACHE_ITEMS:
                self._cache.popitem(last=False)
        self.loaded.emit(photo_id, pixmap, preview)


class PhotoCard(QFrame):
    """Previewable thumbnail with a separate selection control."""

    preview_requested = Signal()
    selection_changed = Signal(bool)

    def __init__(self, photo: PhotoItem, cluster: ActivityCluster, review: bool, parent: QWidget) -> None:
        super().__init__(parent)
        self.photo = photo
        self.cluster = cluster
        self._focused = False
        self._hover_image = ""
        self.include_checkbox: Optional[QCheckBox] = None

        self.setFixedSize(CARD_WIDTH, CARD_HEIGHT)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName(f"Preview {photo.path.name}")
        self.setFrameShape(QFrame.Shape.StyledPanel)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 6)
        layout.setSpacing(4)

        self.thumb_label = QLabel("Loading...")
        self.thumb_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.thumb_label.setFixedSize(THUMB_SIZE, THUMB_SIZE)
        self.thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.thumb_label.setStyleSheet(
            "background-color: #eceff4; border-radius: 4px; color: #7a869a; font-size: 11px;"
        )
        layout.addWidget(self.thumb_label, alignment=Qt.AlignmentFlag.AlignCenter)

        footer = QHBoxLayout()
        footer.setContentsMargins(0, 0, 0, 0)
        footer.setSpacing(4)

        date_text = photo.taken_at.strftime("%b %d, %I:%M %p").replace(" 0", " ")
        self.date_label = QLabel(date_text)
        self.date_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.date_label.setStyleSheet("color: #4a5568; font-size: 11px;")
        footer.addWidget(self.date_label, stretch=1)

        self.ai_badge = QLabel("")
        self.ai_badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.ai_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ai_badge.setVisible(False)
        footer.addWidget(self.ai_badge)

        layout.addLayout(footer)

        if review:
            self.remove_button = QPushButton("Remove")
            self.remove_button.setAccessibleName(f"Remove {photo.path.name} from the collage")
            self.remove_button.setToolTip("Remove this photo from the collage")
            self.remove_button.clicked.connect(lambda: self.selection_changed.emit(False))
            layout.addWidget(self.remove_button)
        else:
            self.include_checkbox = QCheckBox("Include in collage")
            self.include_checkbox.setAccessibleName(f"Include {photo.path.name} in the collage")
            self.include_checkbox.setToolTip("Select or deselect this photo for the collage")
            self.include_checkbox.toggled.connect(self.selection_changed.emit)
            layout.addWidget(self.include_checkbox)

        self.refresh_style()

    def set_images(self, pixmap: QPixmap, hover_image: str) -> None:
        self._hover_image = hover_image
        if pixmap.isNull():
            self.thumb_label.setText("Image unavailable")
        else:
            self.thumb_label.setPixmap(pixmap)

    def set_focused(self, focused: bool) -> None:
        if self._focused != focused:
            self._focused = focused
            self.refresh_style()

    def refresh_style(self) -> None:
        selected = self.photo.selected
        if selected and self._focused:
            border = "2px solid #1d4ed8"
            bg = "#dbeafe"
        elif selected:
            border = "2px solid #2563eb"
            bg = "#eff6ff"
        elif self._focused:
            border = "2px solid #64748b"
            bg = "#f8fafc"
        else:
            border = "1px solid #d5dce6"
            bg = "#ffffff"

        self.setStyleSheet(
            f"PhotoCard {{ background-color: {bg}; border: {border}; border-radius: 8px; }}"
            "PhotoCard:focus { border: 2px solid #1d4ed8; }"
        )
        if self.include_checkbox is not None:
            with QSignalBlocker(self.include_checkbox):
                self.include_checkbox.setChecked(selected)

        if self.photo.ai_score is not None:
            sc = int(round(self.photo.ai_score))
            self.ai_badge.setVisible(True)
            self.ai_badge.setText(f"★{sc}")
            if sc >= 75:
                ai_bg, ai_fg = "#dcfce7", "#166534"
            elif sc >= 50:
                ai_bg, ai_fg = "#fef3c7", "#92400e"
            else:
                ai_bg, ai_fg = "#e2e8f0", "#475569"
            self.ai_badge.setStyleSheet(
                f"background-color: {ai_bg}; color: {ai_fg}; border-radius: 8px; "
                "font-weight: 600; font-size: 10px; padding: 1px 5px;"
            )
        else:
            self.ai_badge.setVisible(False)

    def mousePressEvent(self, event) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self.preview_requested.emit()
            event.accept()
        else:
            super().mousePressEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.preview_requested.emit()
            event.accept()
        else:
            super().keyPressEvent(event)

    def event(self, event) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            QToolTip.showText(event.globalPos(), self._hover_html(), self, self.rect())
            return True
        return super().event(event)

    def _hover_html(self) -> str:
        activity = escape(self.cluster.default_caption or self.cluster.auto_label)
        caption = escape(self.photo.effective_caption(self.cluster.default_caption)).replace("\n", "<br>")
        preview = (
            f'<img src="data:image/jpeg;base64,{self._hover_image}"><br>' if self._hover_image else ""
        )
        details = f"<b>{caption}</b>" if caption else "<i>No caption</i>"
        details += f"<br>Activity: {activity}"
        if self.photo.ai_score is not None:
            details += f"<br>AI Family Engagement: {int(round(self.photo.ai_score))}/100"
            if self.photo.ai_reason:
                details += f"<br>{escape(self.photo.ai_reason)}"
        return f'<table width="290"><tr><td>{preview}{details}</td></tr></table>'


class PhotoGridWidget(QWidget):
    """Responsive photo grid for one activity or the full collage selection."""

    photo_selection_changed = Signal(object, bool)  # PhotoItem, selected
    photo_focused = Signal(object, object)  # PhotoItem, ActivityCluster
    auto_select_cluster_requested = Signal()
    clear_cluster_requested = Signal()

    def __init__(self, thumbnails: ThumbnailStore, *, review: bool = False) -> None:
        super().__init__()
        self._thumbnails = thumbnails
        self._thumbnails.loaded.connect(self._on_thumb_loaded)
        self._review = review
        self._cluster: Optional[ActivityCluster] = None
        self._total_selected: int = 0
        self._target_total: int = 20
        self._cards: dict[str, PhotoCard] = {}
        self._ordered_cards: list[PhotoCard] = []
        self._focused_photo_id: Optional[str] = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)

        header = QFrame()
        header.setStyleSheet(
            "QFrame { background-color: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; }"
        )
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(10, 8, 10, 8)
        header_layout.setSpacing(8)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.header_title = QLabel("Selected Photos" if review else "No activity selected")
        self.header_title.setTextFormat(Qt.TextFormat.PlainText)
        self.header_title.setWordWrap(True)
        self.header_title.setStyleSheet("font-size: 14px; font-weight: 600; color: #1e293b; border: none;")
        self.header_subtitle = QLabel(
            "Click a photo to preview it, or use Remove to take it out of the collage."
            if review else "Open a photo folder to discover activities."
        )
        self.header_subtitle.setTextFormat(Qt.TextFormat.PlainText)
        self.header_subtitle.setWordWrap(True)
        self.header_subtitle.setStyleSheet("font-size: 11px; color: #64748b; border: none;")
        title_col.addWidget(self.header_title)
        title_col.addWidget(self.header_subtitle)
        header_layout.addLayout(title_col, stretch=1)

        if not review:
            self.sort_combo = QComboBox()
            self.sort_combo.addItem("Sort: Best Ranked", "rank")
            self.sort_combo.addItem("Sort: Date Taken", "date")
            self.sort_combo.setToolTip("Order photos by AI engagement ranking or chronologically")
            self.sort_combo.currentIndexChanged.connect(self._on_sort_changed)
            header_layout.addWidget(self.sort_combo)

            self.btn_auto_cluster = QPushButton("Pick Suggested")
            self.btn_auto_cluster.setToolTip(
                "Auto-select top-ranked or evenly spaced photos up to this activity's suggested quota"
            )
            self.btn_auto_cluster.clicked.connect(self.auto_select_cluster_requested.emit)
            self.btn_auto_cluster.setEnabled(False)
            header_layout.addWidget(self.btn_auto_cluster)

            self.btn_clear_cluster = QPushButton("Clear")
            self.btn_clear_cluster.setToolTip("Deselect all photos in this activity")
            self.btn_clear_cluster.clicked.connect(self.clear_cluster_requested.emit)
            self.btn_clear_cluster.setEnabled(False)
            header_layout.addWidget(self.btn_clear_cluster)

        root.addWidget(header)

        if review:
            self.empty_label = QLabel("No photos selected yet. Use “Include in collage” in Browse Photos to add some.")
            self.empty_label.setWordWrap(True)
            self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.empty_label.setStyleSheet("color: #475569; padding: 18px;")
            root.addWidget(self.empty_label, stretch=1)

        # Scroll area hosting the grid
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        self.scroll_area.setFrameShape(QFrame.Shape.NoFrame)

        self.grid_container = QWidget()
        self.grid_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.grid_layout = QGridLayout(self.grid_container)
        self.grid_layout.setContentsMargins(6, 6, 6, 6)
        self.grid_layout.setSpacing(10)
        self.grid_layout.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        self.scroll_area.setWidget(self.grid_container)
        root.addWidget(self.scroll_area, stretch=1)
        self.scroll_area.setVisible(not review)

        self._last_cols = 0

    def set_cluster(self, cluster: Optional[ActivityCluster]) -> None:
        changed = cluster is not self._cluster
        self._cluster = cluster
        self.btn_auto_cluster.setEnabled(cluster is not None)
        self.btn_clear_cluster.setEnabled(cluster is not None)
        if cluster is None:
            self.header_title.setText("No activity selected")
            self.header_subtitle.setText("Open a photo folder to discover activities.")
            self._sync_cards([])
        else:
            self.refresh_header()
            self._sync_cards([(photo, cluster) for photo in self._sorted_cluster_photos(cluster)])
        if changed:
            self.scroll_area.verticalScrollBar().setValue(0)

    def set_selected_photos(self, entries: list[tuple[PhotoItem, ActivityCluster]], target_total: int) -> None:
        entries = sorted(entries, key=lambda entry: (entry[0].taken_at, entry[0].id))
        self.header_title.setText(f"Selected Photos: {len(entries)} / {target_total}")
        self.empty_label.setVisible(not entries)
        self.scroll_area.setVisible(bool(entries))
        self._sync_cards(entries)

    def _sync_cards(self, entries: list[tuple[PhotoItem, ActivityCluster]]) -> None:
        old_cards = self._cards.copy()
        cards = []
        for photo, cluster in entries:
            card = old_cards.pop(photo.id, None)
            if card is not None and (card.photo is not photo or card.cluster is not cluster):
                self._remove_card(card)
                card = None
            if card is None:
                card = PhotoCard(photo, cluster, self._review, self.grid_container)
                card.preview_requested.connect(lambda p=photo, c=cluster: self.photo_focused.emit(p, c))
                card.selection_changed.connect(lambda checked, p=photo: self.photo_selection_changed.emit(p, checked))
                card.set_focused(photo.id == self._focused_photo_id)
                cached = self._thumbnails.request(photo)
                if cached is not None:
                    card.set_images(*cached)
            cards.append(card)
        for card in old_cards.values():
            self._remove_card(card)
        if cards != self._ordered_cards:
            self._ordered_cards = cards
            self._cards = {card.photo.id: card for card in cards}
            self._reflow_grid(force=True)

    def _remove_card(self, card: PhotoCard) -> None:
        self.grid_layout.removeWidget(card)
        card.hide()
        card.deleteLater()

    def set_total_selected(self, total_selected: int, target_total: int) -> None:
        self._total_selected = total_selected
        self._target_total = target_total
        self.refresh_header()

    def refresh_header(self) -> None:
        if self._cluster is None:
            return
        c = self._cluster
        self.header_title.setText(c.default_caption or c.auto_label)
        subtitle = (
            f"{c.date_range_str}  |  {c.location_name}  |  "
            f"Activity: {c.selected_count}/{c.suggested_count} (of {len(c.photos)})  |  "
            f"Total Selected: {self._total_selected}/{self._target_total}"
        )
        if c.ai_importance is not None:
            subtitle += f"  |  AI Rank: {int(round(c.ai_importance))}/100"
        if c.ai_summary:
            subtitle += f"\n{c.ai_summary}"
        subtitle += "\nClick a photo to preview it; use its checkbox to select it."
        self.header_subtitle.setText(subtitle)

    def refresh_selection(self, photo_id: Optional[str] = None) -> None:
        if photo_id is None:
            for card in self._cards.values():
                card.refresh_style()
        else:
            card = self._cards.get(photo_id)
            if card is not None:
                card.refresh_style()

    def update_photo_live(self, photo: PhotoItem) -> None:
        """Update a single photo's badge and re-sort existing cards in place without flicker."""
        card = self._cards.get(photo.id)
        if card is None:
            return
        card.refresh_style()
        if self._cluster is not None and self.sort_combo.currentData() == "rank":
            self._ordered_cards.sort(
                key=lambda c: (
                    -(c.photo.ai_score if c.photo.ai_score is not None else -1.0),
                    c.photo.taken_at,
                )
            )
            self._reflow_grid(force=True)

    def set_focused_photo(self, photo_id: Optional[str]) -> None:
        self._focused_photo_id = photo_id
        for pid, card in self._cards.items():
            card.set_focused(pid == photo_id)

    def _sorted_cluster_photos(self, cluster: ActivityCluster) -> list[PhotoItem]:
        mode = self.sort_combo.currentData()
        if mode == "rank":
            return sorted(
                cluster.photos,
                key=lambda p: (-(p.ai_score if p.ai_score is not None else -1.0), p.taken_at),
            )
        return sorted(cluster.photos, key=lambda p: p.taken_at)

    def _on_sort_changed(self) -> None:
        if self._cluster is not None:
            self.set_cluster(self._cluster)

    def _on_thumb_loaded(self, photo_id: str, pixmap: QPixmap, hover_image: str) -> None:
        card = self._cards.get(photo_id)
        if card is not None:
            card.set_images(pixmap, hover_image)

    def _compute_columns(self) -> int:
        viewport_w = max(200, self.scroll_area.viewport().width() - 16)
        return max(1, viewport_w // (CARD_WIDTH + 10))

    def _reflow_grid(self, force: bool = False) -> None:
        cols = self._compute_columns()
        if not force and cols == self._last_cols:
            return
        self._last_cols = cols
        while self.grid_layout.count():
            self.grid_layout.takeAt(0)
        for idx, card in enumerate(self._ordered_cards):
            row = idx // cols
            col = idx % cols
            self.grid_layout.addWidget(card, row, col)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._ordered_cards:
            self._reflow_grid()

    def sizeHint(self) -> QSize:
        return QSize(620, 600)
