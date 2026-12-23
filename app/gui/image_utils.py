"""图像加载 / 缩略图辅助：用 QImageReader 按目标尺寸解码，避免大图（3D 截图 / 引用图像）一次性全尺寸解码卡顿。"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImageReader, QPainter, QPixmap
from PySide6.QtWidgets import QLabel


def load_scaled_pixmap(path: str | Path, max_width: int = 340, max_height: int | None = None, dpr: float = 2.0) -> QPixmap:
    """按显示宽度上限解码 PNG/JPG 等并返回带 devicePixelRatio 的 QPixmap；失败返回空 QPixmap。"""
    p = Path(str(path))
    if not p.is_file():
        return QPixmap()
    try:
        reader = QImageReader(str(p))
        reader.setAutoTransform(True)
        size = reader.size()
        if size.isValid() and size.width() > 0 and size.height() > 0:
            scale = min(1.0, float(max_width) / float(size.width()))
            if max_height and size.height() * scale > float(max_height):
                scale = min(scale, float(max_height) / float(size.height()))
            if scale < 0.999:
                reader.setScaledSize(QSize(max(1, int(round(size.width() * scale * dpr))), max(1, int(round(size.height() * scale * dpr)))))
        image = reader.read()
        if image.isNull():
            # 兜底：SVG 等 QImageReader 不支持的格式
            pix = QPixmap(str(p))
            if pix.isNull():
                return QPixmap()
            if pix.width() > int(max_width * dpr):
                pix = pix.scaledToWidth(int(max_width * dpr), Qt.TransformationMode.SmoothTransformation)
            pix.setDevicePixelRatio(dpr)
            return pix
        pix = QPixmap.fromImage(image)
        if pix.width() > int(max_width * dpr) + 2:
            pix = pix.scaled(int(max_width * dpr), max(1, int(pix.height() * (max_width * dpr) / max(1, pix.width()))),
                             Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        if max_height and pix.height() > int(max_height * dpr) + 2:
            pix = pix.scaled(max(1, int(pix.width() * (max_height * dpr) / max(1, pix.height()))), int(max_height * dpr),
                             Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        pix.setDevicePixelRatio(dpr)
        return pix
    except Exception:
        return QPixmap()


class ClickableImageLabel(QLabel):
    """可点击放大的图像缩略图 QLabel。

    不使用原生 QToolTip（长路径黑框既丑又会盖在图上拦截点击）；改为悬停时在右上角
    自绘一个半透明小胶囊「⤢ 放大」作为提示，鼠标始终直接命中图像本身。
    """

    clicked = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self._hover = False
        self._press_pos = None
        self.setToolTip("")

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hover = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position().toPoint()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            press = self._press_pos
            self._press_pos = None
            pos = event.position().toPoint()
            if press is not None and self.rect().contains(pos):
                rel = pos - press
                if abs(rel.x()) <= 8 and abs(rel.y()) <= 8:
                    self.clicked.emit()
        super().mouseReleaseEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._hover or self.pixmap() is None or self.pixmap().isNull():
            return
        if self.width() < 120 or self.height() < 80:
            return
        try:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            font = QFont(self.font())
            font.setPointSizeF(9.0)
            font.setWeight(QFont.Weight.DemiBold)
            painter.setFont(font)
            text = "⤢ 放大"
            fm = painter.fontMetrics()
            tw, th = fm.horizontalAdvance(text), fm.height()
            w = float(tw + 18)
            h = float(th + 8)
            # 将提示胶囊画在缩略图图像本身的右上角（QLabel 可能被布局拉宽，不能按控件宽度定位）
            pm = self.pixmap()
            dpr = float(pm.devicePixelRatio() or 1.0) or 1.0
            iw, ih = float(pm.width()) / dpr, float(pm.height()) / dpr
            cr = self.contentsRect()
            align = self.alignment()
            if align & Qt.AlignmentFlag.AlignHCenter:
                ix = cr.x() + (cr.width() - iw) / 2.0
            elif align & Qt.AlignmentFlag.AlignRight:
                ix = cr.x() + cr.width() - iw
            else:
                ix = float(cr.x())
            if align & Qt.AlignmentFlag.AlignVCenter:
                iy = cr.y() + (cr.height() - ih) / 2.0
            elif align & Qt.AlignmentFlag.AlignBottom:
                iy = cr.y() + cr.height() - ih
            else:
                iy = float(cr.y())
            right = min(float(self.width()) - 4.0, ix + iw - 8.0)
            top = max(4.0, iy + 8.0)
            rect = QRectF(max(4.0, right - w), top, w, h)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(15, 18, 25, 185))
            painter.drawRoundedRect(rect, h / 2.0, h / 2.0)
            painter.setPen(QColor("#F5F5F7"))
            painter.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), text)
            painter.end()
        except Exception:
            pass
