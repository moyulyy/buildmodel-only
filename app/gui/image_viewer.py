"""图片放大查看器（圆角弹窗：滚轮缩放 / 拖拽平移 / 适应窗口 / 100%）。

用于聊天中图片缩略图（如 3D 结构截图）与用户引用的图像附件：
- 点击缩略图打开；
- 滚轮以鼠标为中心缩放，按住拖动平移，双击切换 适应窗口 / 100%；
- 支持 +/- 缩放、0 适应窗口、1 原始大小、Esc 关闭。
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QPainter, QPixmap
from PySide6.QtWidgets import (
    QFrame, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QWidget,
)

from . import icons
from .frame import DragArea, SheetDialog, make_passthrough
from .theme import COLORS


class _ImageView(QGraphicsView):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._on_double_click = None

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._on_double_click is not None:
            self._on_double_click()
        super().mouseDoubleClickEvent(event)


class ImageViewDialog(SheetDialog):
    """图片放大查看器（滚轮缩放 / 拖拽平移 / 适应窗口 / 100%）。"""

    def __init__(self, image_path: str | Path, parent: QWidget | None = None, *, title: str = "") -> None:
        super().__init__(parent, margins=14, radius=22)
        self.image_path = str(image_path)
        self.setWindowTitle(f"图片查看 · {title or Path(self.image_path).name}")
        self.resize(1080, 780)
        self.setMinimumSize(720, 520)
        self._pixmap = QPixmap(self.image_path)
        self._scale = 1.0
        root = self.root
        root.setSpacing(9)

        # ---------------- 头部工具条
        header = DragArea(self)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(7)
        badge = QLabel()
        badge.setPixmap(icons.pixmap("image", COLORS["accent_hover"], 19))
        badge.setFixedSize(32, 32)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(f"background: {COLORS['accent_soft']}; border-radius: 10px;")
        hl.addWidget(badge)
        title_label = QLabel(title or Path(self.image_path).name)
        title_label.setObjectName("DialogTitle")
        title_label.setMinimumWidth(0)
        title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        title_label.setToolTip(self.image_path)
        hl.addWidget(title_label, 1)
        self._zoom_label = QLabel("100%")
        self._zoom_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
        hl.addWidget(self._zoom_label)
        for text, tip, slot in (
            ("−", "缩小（鼠标滚轮也可缩放）", lambda: self.zoom_by(1 / 1.25)),
            ("＋", "放大", lambda: self.zoom_by(1.25)),
            ("适应窗口", "适应窗口（双击图片切换 适应/100%）", self.fit_view),
            ("100%", "原始像素大小", self.actual_size),
        ):
            btn = QPushButton(text)
            btn.setProperty("variant", "chip")
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            hl.addWidget(btn)
        close_btn = QPushButton("关闭")
        close_btn.setProperty("variant", "chip")
        close_btn.clicked.connect(self.accept)
        hl.addWidget(close_btn)
        make_passthrough(badge, title_label)
        root.addWidget(header)

        # ---------------- 图像视图
        self.view = _ImageView(self)
        self.view._on_double_click = self._toggle_fit_actual
        self.view.setFrameShape(QFrame.Shape.NoFrame)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.view.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        self.view.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.view.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.view.setBackgroundBrush(QColor(COLORS["surface_sunken"]))
        self.view.setStyleSheet(
            f"QGraphicsView {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border']}; border-radius: 14px; }}"
        )
        self.scene = QGraphicsScene(self)
        self._item = QGraphicsPixmapItem(self._pixmap)
        self._item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self.scene.addItem(self._item)
        self.scene.setSceneRect(QRectF(0, 0, max(1, self._pixmap.width()), max(1, self._pixmap.height())))
        self.view.setScene(self.scene)
        root.addWidget(self.view, 1)

        hint = QLabel("滚轮缩放 · 拖拽平移 · 双击切换 适应窗口/100% · Esc 关闭")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10.5px;")
        root.addWidget(hint)
        QTimer.singleShot(0, self.fit_view)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        QTimer.singleShot(0, self.fit_view)

    # ------------------------------------------------------------------ 缩放 / 视图
    def _update_zoom_label(self) -> None:
        try:
            self._zoom_label.setText(f"{int(round(self._scale * 100))}%")
        except Exception:
            pass

    def fit_view(self) -> None:
        if self._pixmap.isNull():
            return
        self.view.resetTransform()
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        try:
            self._scale = float(self.view.transform().m11())
        except Exception:
            self._scale = 1.0
        self._update_zoom_label()

    def actual_size(self) -> None:
        self.view.resetTransform()
        self._scale = 1.0
        self.view.centerOn(self.scene.sceneRect().center())
        self._update_zoom_label()

    def zoom_by(self, factor: float) -> None:
        new_scale = max(0.02, min(30.0, self._scale * float(factor)))
        real = new_scale / max(1e-9, self._scale)
        self.view.scale(real, real)
        self._scale = new_scale
        self._update_zoom_label()

    def _toggle_fit_actual(self) -> None:
        if abs(self._scale - 1.0) < 0.03:
            self.fit_view()
        else:
            self.actual_size()

    def wheelEvent(self, event) -> None:  # noqa: N802
        if self._pixmap.isNull():
            return super().wheelEvent(event)
        delta = event.angleDelta().y()
        if delta:
            self.zoom_by(1.15 if delta > 0 else 1 / 1.15)
            event.accept()
            return
        super().wheelEvent(event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_by(1.25)
            return
        if key == Qt.Key.Key_Minus:
            self.zoom_by(1 / 1.25)
            return
        if key == Qt.Key.Key_0:
            self.fit_view()
            return
        if key == Qt.Key.Key_1:
            self.actual_size()
            return
        super().keyPressEvent(event)


def open_image_viewer(parent: QWidget | None, image_path: str | Path, title: str = "") -> None:
    """以模态圆角弹窗打开图片放大查看器；文件不存在时静默忽略。"""
    if not Path(str(image_path)).is_file():
        return
    try:
        dlg = ImageViewDialog(image_path, parent, title=title)
    except Exception:
        import sys  # noqa: PLC0415
        import traceback  # noqa: PLC0415

        traceback.print_exc(file=sys.stderr)
        return
    try:
        dlg.exec()
    except Exception:
        import sys  # noqa: PLC0415
        import traceback  # noqa: PLC0415

        traceback.print_exc(file=sys.stderr)
