from __future__ import annotations

import time

from PyQt5.QtCore import QPointF, QRectF, QTimer, Qt
from PyQt5.QtGui import QColor, QImage, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import QLabel, QWidget


class CameraPreviewWidget(QWidget):
    """Displays the newest frame and a short-lived vector detection overlay."""

    overlay_lifetime_seconds = 0.35

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(500, 340)
        self.image = QImage()
        self.frame_id = -1
        self.overlay = None
        self.overlay_received_at = 0.0
        self.overlay_groups = {}
        self.overlay_mirrored = False
        self.guidance_text = ""
        self.guidance_label = QLabel(self)
        self.guidance_label.setAlignment(Qt.AlignCenter)
        self.guidance_label.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.guidance_label.setStyleSheet(
            "QLabel {"
            "color: #f4fff8;"
            "background: rgba(7, 14, 21, 205);"
            "border: 1px solid rgba(79, 220, 145, 220);"
            "border-radius: 10px;"
            "padding: 9px 20px;"
            "font-size: 17px;"
            "font-weight: 700;"
            "}"
        )
        self.guidance_label.hide()
        self.placeholder = "点击“开始识别”后显示实时画面"
        self.expiry_timer = QTimer(self)
        self.expiry_timer.setInterval(50)
        self.expiry_timer.timeout.connect(self._expire_overlay)
        self.expiry_timer.start()

    def clear_preview(self):
        self.image = QImage()
        self.frame_id = -1
        self.set_guidance("")
        self.clear_overlay()
        self.update()

    def set_frame(self, frame_id, image):
        if int(frame_id) < self.frame_id:
            return
        self.frame_id = int(frame_id)
        self.image = image
        self._position_guidance()
        self.update()

    def set_overlay(self, overlay):
        if overlay.get("tracking_state") == "LOST":
            self.clear_overlay()
            return
        now = time.monotonic()
        grouped = {}
        for item in overlay.get("polygons", []):
            grouped.setdefault(
                item.get("source", item.get("kind", "face")), []
            ).append(dict(item))
        for source, polygons in grouped.items():
            self.overlay_groups[source] = (polygons, now)
        self.overlay_mirrored = bool(overlay.get("mirrored", False))
        self.overlay_received_at = now
        self._refresh_overlay(now)
        self.update()

    def clear_overlay(self):
        self.overlay = None
        self.overlay_received_at = 0.0
        self.overlay_groups = {}
        self.update()

    def set_guidance(self, text):
        text = str(text or "").strip()
        if text == self.guidance_text:
            return
        self.guidance_text = text
        self.guidance_label.setText(text)
        self.guidance_label.setVisible(bool(text))
        self._position_guidance()
        self.update()

    def _expire_overlay(self):
        self._refresh_overlay(time.monotonic())
        self.update()

    def _refresh_overlay(self, now):
        self.overlay_groups = {
            source: value
            for source, value in self.overlay_groups.items()
            if now - value[1] <= self.overlay_lifetime_seconds
        }
        polygons = [
            item
            for items, _ in self.overlay_groups.values()
            for item in items
        ]
        self.overlay = (
            {
                "mirrored": self.overlay_mirrored,
                "polygons": polygons,
            }
            if polygons
            else None
        )

    def _image_rect(self):
        if self.image.isNull():
            return QRectF()
        scale = min(
            self.width() / self.image.width(),
            self.height() / self.image.height(),
        )
        width = self.image.width() * scale
        height = self.image.height() * scale
        return QRectF(
            (self.width() - width) * 0.5,
            (self.height() - height) * 0.5,
            width,
            height,
        )

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._position_guidance()

    def _position_guidance(self):
        if not self.guidance_text or self.image.isNull():
            return
        image_rect = self._image_rect()
        maximum_width = max(180, int(image_rect.width() - 80))
        self.guidance_label.setMaximumWidth(maximum_width)
        self.guidance_label.adjustSize()
        label_width = min(self.guidance_label.width(), maximum_width)
        label_height = self.guidance_label.height()
        self.guidance_label.setGeometry(
            int(image_rect.center().x() - label_width * 0.5),
            int(image_rect.top() + 18),
            label_width,
            label_height,
        )
        self.guidance_label.raise_()

    def paintEvent(self, event):
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#080b0f"))
        if self.image.isNull():
            painter.setPen(QColor("#6f7c8c"))
            painter.drawText(self.rect(), Qt.AlignCenter, self.placeholder)
            return
        image_rect = self._image_rect()
        painter.drawImage(image_rect, self.image)
        if self.overlay is None:
            return
        mirrored = bool(self.overlay.get("mirrored", False))
        styles = {
            "detected": (QColor(35, 235, 95, 255), 2.4, Qt.SolidLine),
            "tracking": (QColor(35, 235, 95, 155), 2.0, Qt.DashLine),
            "partial": (QColor(45, 225, 235, 220), 2.0, Qt.SolidLine),
        }
        for item in self.overlay.get("polygons", []):
            color, width, line_style = styles.get(
                item.get("kind"), styles["detected"]
            )
            painter.setPen(QPen(color, width, line_style))
            points = []
            for x, y in item.get("points", []):
                normalized_x = 1.0 - x if mirrored else x
                points.append(
                    QPointF(
                        image_rect.left() + normalized_x * image_rect.width(),
                        image_rect.top() + y * image_rect.height(),
                    )
                )
            if len(points) >= 3:
                painter.drawPolygon(QPolygonF(points))
