"""Live photo preview widget that visualizes the background-aware caption overlay."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PIL import Image
from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QWidget

from app.caption_placement import find_best_caption_box
from app.models import CaptionBox
from app.platform_support import ui_font_family
from app.scanner import load_oriented_image


class CaptionPreviewWidget(QWidget):
    """Renders the focused photo with the computed background-aware caption overlay."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(260, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._photo_path: Optional[Path] = None
        self._pil_image: Optional[Image.Image] = None
        self._pixmap: Optional[QPixmap] = None
        self._caption: str = ""
        self._caption_box: Optional[CaptionBox] = None

    def set_photo_and_caption(self, path: Optional[Path], caption: str) -> None:
        if path != self._photo_path:
            self._photo_path = path
            self._pil_image = None
            self._pixmap = None
            if path is not None:
                try:
                    img = load_oriented_image(path, max_size=(720, 720))
                    self._pil_image = img
                    data = img.tobytes("raw", "RGB")
                    qimg = QImage(
                        data,
                        img.width,
                        img.height,
                        img.width * 3,
                        QImage.Format.Format_RGB888,
                    )
                    self._pixmap = QPixmap.fromImage(qimg.copy())
                except Exception:
                    self._pil_image = None
                    self._pixmap = None

        self._caption = caption.strip()
        if self._pil_image is not None and self._caption:
            self._caption_box = find_best_caption_box(self._pil_image, self._caption)
        else:
            self._caption_box = None
        self.update()

    def update_caption(self, caption: str) -> None:
        self._caption = caption.strip()
        if self._pil_image is not None and self._caption:
            self._caption_box = find_best_caption_box(self._pil_image, self._caption)
        else:
            self._caption_box = None
        self.update()

    @property
    def caption_box(self) -> Optional[CaptionBox]:
        return self._caption_box

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        outer = QRectF(0, 0, self.width(), self.height())
        painter.fillRect(outer, QColor("#f1f5f9"))

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#64748b"))
            painter.drawText(
                outer.adjusted(12, 12, -12, -12),
                Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap,
                "Click a photo in the grid to preview its smart background caption placement.",
            )
            return

        pad = 8.0
        avail_w = max(10.0, self.width() - 2.0 * pad)
        avail_h = max(10.0, self.height() - 2.0 * pad)
        pm_w = float(self._pixmap.width())
        pm_h = float(self._pixmap.height())
        scale = min(avail_w / pm_w, avail_h / pm_h)
        draw_w = pm_w * scale
        draw_h = pm_h * scale
        draw_x = (self.width() - draw_w) * 0.5
        draw_y = (self.height() - draw_h) * 0.5

        img_rect = QRectF(draw_x, draw_y, draw_w, draw_h)
        painter.drawPixmap(img_rect, self._pixmap, QRectF(0, 0, pm_w, pm_h))

        # Subtle frame around image
        painter.setPen(QPen(QColor("#cbd5e1"), 1.0))
        painter.drawRect(img_rect)

        if self._caption and self._caption_box is not None:
            box = self._caption_box
            cap_x = draw_x + box.rel_x * draw_w
            cap_y = draw_y + box.rel_y * draw_h
            cap_w = max(48.0, box.rel_w * draw_w)
            cap_h = max(22.0, box.rel_h * draw_h)
            if cap_x + cap_w > draw_x + draw_w - 4.0:
                cap_x = max(draw_x + 4.0, draw_x + draw_w - cap_w - 4.0)
            if cap_y + cap_h > draw_y + draw_h - 4.0:
                cap_y = max(draw_y + 4.0, draw_y + draw_h - cap_h - 4.0)

            cap_rect = QRectF(cap_x, cap_y, cap_w, cap_h)
            path = QPainterPath()
            path.addRoundedRect(cap_rect, 6.0, 6.0)

            bg_r, bg_g, bg_b = box.bg_color
            painter.fillPath(path, QColor(bg_r, bg_g, bg_b, int(round(box.bg_alpha * 255))))

            # Dashed highlight outline in preview to show editable text box boundary
            painter.setPen(QPen(QColor(255, 255, 255, 110), 1.0, Qt.PenStyle.DashLine))
            painter.drawPath(path)

            txt_r, txt_g, txt_b = box.text_color
            painter.setPen(QColor(txt_r, txt_g, txt_b))
            font = QFont(ui_font_family(), max(8, int(round(min(draw_w, draw_h) * 0.038))))
            font.setBold(True)
            painter.setFont(font)

            align = Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextWordWrap
            if box.alignment == "right":
                align |= Qt.AlignmentFlag.AlignRight
            elif box.alignment == "center":
                align |= Qt.AlignmentFlag.AlignHCenter
            else:
                align |= Qt.AlignmentFlag.AlignLeft

            painter.drawText(cap_rect.adjusted(6, 2, -6, -2), align, self._caption)
