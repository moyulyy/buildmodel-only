"""iOS 风格无边框窗口基础组件：圆角渐变主窗口背景、可拖动顶栏、红绿灯窗口按钮、圆角 Sheet 对话框与提示弹窗。"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QPoint, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor, QCursor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QRadialGradient,
)
from PySide6.QtWidgets import (
    QAbstractButton, QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from . import icons
from .theme import COLORS

WINDOW_MARGIN = 12
WINDOW_RADIUS = 22


# --------------------------------------------------------------------------- #
# 主窗口：圆角渐变背景 + 阴影 + 边缘缩放 + 空白拖动
# --------------------------------------------------------------------------- #
class RootBackground(QWidget):
    """自绘 iOS 风格深色渐变 + 光斑的圆角窗口背景；边缘可拖拽缩放，空白处可拖动窗口。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Root")
        self._floating = True
        self._drag_offset: QPoint | None = None
        self._edge_cursor: Qt.CursorShape | None = None
        self.setMouseTracking(True)
        # 全局应用级事件过滤器：鼠标在任意子控件上移动时都按窗口坐标刷新边缘缩放光标，
        # 解决从窗口边缘移入右侧聊天区等子控件后垂直缩放光标“卡住”的 bug。
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)

    def set_floating(self, floating: bool) -> None:
        self._floating = floating
        self.update()

    def _margin(self) -> int:
        window = self.window()
        if window is not None and window.isMaximized():
            return 0
        return WINDOW_MARGIN if self._floating else 0

    def _resize_edges(self, position: QPoint) -> Qt.Edge:
        margin = self._margin()
        if margin <= 0:
            return Qt.Edge(0)
        edges = Qt.Edge(0)
        if position.x() <= margin:
            edges |= Qt.Edge.LeftEdge
        if position.x() >= self.width() - margin - 1:
            edges |= Qt.Edge.RightEdge
        if position.y() <= margin:
            edges |= Qt.Edge.TopEdge
        if position.y() >= self.height() - margin - 1:
            edges |= Qt.Edge.BottomEdge
        return edges

    def _apply_edge_cursor(self, edges: Qt.Edge) -> None:
        if edges in (Qt.Edge.LeftEdge, Qt.Edge.RightEdge):
            shape = Qt.CursorShape.SizeHorCursor
        elif edges in (Qt.Edge.TopEdge, Qt.Edge.BottomEdge):
            shape = Qt.CursorShape.SizeVerCursor
        elif edges in (Qt.Edge.TopEdge | Qt.Edge.LeftEdge, Qt.Edge.BottomEdge | Qt.Edge.RightEdge):
            shape = Qt.CursorShape.SizeFDiagCursor
        elif edges in (Qt.Edge.TopEdge | Qt.Edge.RightEdge, Qt.Edge.BottomEdge | Qt.Edge.LeftEdge):
            shape = Qt.CursorShape.SizeBDiagCursor
        else:
            shape = None
        if shape == self._edge_cursor:
            return
        self._edge_cursor = shape
        if shape is None:
            self.unsetCursor()
        else:
            self.setCursor(shape)

    def _update_edge_cursor_from_global(self, global_pos: QPoint) -> None:
        pos = self.mapFromGlobal(global_pos)
        if not self.rect().contains(pos):
            self.unsetCursor()
            return
        self._apply_edge_cursor(self._resize_edges(pos))

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        try:
            etype = event.type()
            if etype == QEvent.Type.MouseMove:
                if (isinstance(obj, QWidget) and obj.window() is self.window()
                        and hasattr(event, "globalPosition")
                        and event.buttons() == Qt.MouseButton.NoButton):
                    # 仅在未按键拖动时更新边缘缩放光标；子控件显式设置的 I 型/手型光标仍由 Qt 优先使用
                    self._update_edge_cursor_from_global(event.globalPosition().toPoint())
            elif etype in (QEvent.Type.Leave, QEvent.Type.WindowLeave, QEvent.Type.Hide):
                if isinstance(obj, QWidget) and obj.window() is self.window():
                    if etype != QEvent.Type.Leave or not self.rect().contains(self.mapFromGlobal(QCursor.pos())):
                        self._apply_edge_cursor(Qt.Edge(0))
        except Exception:
            pass
        return super().eventFilter(obj, event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton) and not self.window().isMaximized():
            self.window().move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        self._update_edge_cursor_from_global(event.globalPosition().toPoint())
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            edges = self._resize_edges(event.position().toPoint())
            handle = self.window().windowHandle()
            if edges and handle is not None and handle.startSystemResize(edges):
                event.accept()
                return
            if self._margin() > 0 and handle is not None and handle.startSystemMove():
                event.accept()
                return
            if self._margin() > 0:
                self._drag_offset = event.globalPosition().toPoint() - self.window().frameGeometry().topLeft()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and hasattr(self.window(), "toggle_maximize"):
            self.window().toggle_maximize()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        full = QRectF(self.rect())
        window = self.window()
        maximized = bool(window and window.isMaximized())
        margin = 0.0 if maximized else float(WINDOW_MARGIN)
        radius = 0.0 if maximized else float(WINDOW_RADIUS)
        rect = full.adjusted(margin + 0.5, margin + 0.5, -margin - 0.5, -margin - 0.5)

        if margin > 0:
            for step in range(int(margin), 0, -1):
                alpha = max(3, int(20 * (1 - step / (margin + 1))))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(0, 0, 0, alpha))
                painter.drawRoundedRect(rect.adjusted(-step, -step, step, step + 1), radius + step, radius + step)

        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
        gradient.setColorAt(0.0, QColor("#0B0C10"))
        gradient.setColorAt(0.55, QColor("#0E1016"))
        gradient.setColorAt(1.0, QColor("#151823"))
        painter.fillPath(path, gradient)
        painter.save()
        painter.setClipPath(path)

        blob = QRadialGradient(rect.width() * 0.16, rect.height() * 0.04, rect.width() * 0.55)
        accent = QColor(COLORS["accent"])
        accent.setAlpha(38)
        blob.setColorAt(0.0, accent)
        end = QColor(accent)
        end.setAlpha(0)
        blob.setColorAt(1.0, end)
        painter.fillRect(rect, blob)

        blob2 = QRadialGradient(rect.width() * 0.94, rect.height() * 0.90, rect.width() * 0.46)
        violet = QColor("#5E5CE6")
        violet.setAlpha(34)
        blob2.setColorAt(0.0, violet)
        end2 = QColor(violet)
        end2.setAlpha(0)
        blob2.setColorAt(1.0, end2)
        painter.fillRect(rect, blob2)

        blob3 = QRadialGradient(rect.width() * 0.72, rect.height() * 0.08, rect.width() * 0.30)
        teal = QColor("#64D2FF")
        teal.setAlpha(14)
        blob3.setColorAt(0.0, teal)
        end3 = QColor(teal)
        end3.setAlpha(0)
        blob3.setColorAt(1.0, end3)
        painter.fillRect(rect, blob3)
        painter.restore()

        if not maximized:
            pen = QPen(QColor(COLORS["border_strong"]))
            pen.setWidthF(1.0)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
        painter.end()


class WindowBar(QWidget):
    """无边框窗口顶栏：按住拖动窗口，双击切换最大化/还原。"""

    def __init__(self, window: QWidget) -> None:
        super().__init__(window)
        self._window = window
        self._drag_offset: QPoint | None = None
        self.setMouseTracking(True)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        handle = self._window.windowHandle()
        if handle is not None and handle.startSystemMove():
            event.accept()
            return
        self._drag_offset = event.globalPosition().toPoint() - self._window.frameGeometry().topLeft()
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton) and not self._window.isMaximized():
            self._window.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_offset = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and hasattr(self._window, "toggle_maximize"):
            self._window.toggle_maximize()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


# --------------------------------------------------------------------------- #
# macOS / iOS 风格红绿灯窗口按钮
# --------------------------------------------------------------------------- #
class TrafficButton(QAbstractButton):
    """红 / 黄 / 绿三色圆形窗口按钮；悬停时显示符号（− / ⤢ / ✕）。"""

    _COLORS = {
        "close": ("#FF5F57", "#FF6961", "#B3261E"),
        "min": ("#FEBC2E", "#FFCB4A", "#9A6400"),
        "max": ("#28C840", "#3FD657", "#0E6B1E"),
    }

    def __init__(self, kind: str, tooltip: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._kind = kind if kind in self._COLORS else "close"
        self._active_window = True
        self.setFixedSize(22, 26)
        self.setToolTip(tooltip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def enterEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        base, hover, glyph = self._COLORS[self._kind]
        circle = QRectF((self.width() - 13) / 2.0, (self.height() - 13) / 2.0, 13.0, 13.0)
        window = self.window()
        active = bool(window and window.isActiveWindow())
        color = QColor(base if (self.underMouse() or not active) else base)
        if not active:
            color = QColor("#4B4E58")
        painter.setPen(QPen(QColor(0, 0, 0, 70), 0.8))
        painter.setBrush(QColor(hover) if (self.underMouse() and active) else color)
        painter.drawEllipse(circle)

        if self.underMouse() and active:
            pen = QPen(QColor(glyph if active else "#8E8E93"))
            pen.setWidthF(1.6)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            cx, cy = circle.center().x(), circle.center().y()
            if self._kind == "close":
                d = 2.6
                painter.drawLine(QRectF(cx - d, cy - d, 2 * d, 2 * d).topLeft(), QRectF(cx - d, cy - d, 2 * d, 2 * d).bottomRight())
                painter.drawLine(QRectF(cx - d, cy - d, 2 * d, 2 * d).bottomLeft(), QRectF(cx - d, cy - d, 2 * d, 2 * d).topRight())
            elif self._kind == "min":
                painter.drawLine(cx - 3, cy, cx + 3, cy)
            else:
                d = 2.8
                painter.drawLine(cx - d, cy, cx + d, cy)
                painter.drawLine(cx, cy - d, cx, cy + d)
        painter.end()


# --------------------------------------------------------------------------- #
# 拖动区域 & 圆角 Sheet 对话框
# --------------------------------------------------------------------------- #
class DragArea(QWidget):
    """对话框头部拖动区域：按住拖动整个无边框窗口。"""

    def __init__(self, window: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._window = window
        self._drag_offset: QPoint | None = None
        self.setMouseTracking(True)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        handle = self._window.windowHandle()
        if handle is not None and handle.startSystemMove():
            event.accept()
            return
        self._drag_offset = event.globalPosition().toPoint() - self._window.frameGeometry().topLeft()
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self._window.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._drag_offset = None
        super().mouseReleaseEvent(event)


def make_passthrough(*widgets: QWidget) -> None:
    """让标签等静态子控件不拦截鼠标事件，使头部拖动区域整片可拖。"""
    for widget in widgets:
        widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)


class SheetDialog(QDialog):
    """iOS 风格无边框圆角弹窗：自绘阴影 / 圆角渐变面板 / 细边框，居中于父窗口，Esc 关闭。"""

    def __init__(self, parent: QWidget | None = None, *, margins: int = 14, radius: int = 22) -> None:
        super().__init__(parent)
        self.setObjectName("SheetDialog")
        self.setWindowFlags(Qt.WindowType.Dialog | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setModal(True)
        self._sheet_margin = margins
        self._sheet_radius = radius
        self._centered_once = False
        outer = QVBoxLayout(self)
        outer.setContentsMargins(margins, margins, margins, margins)
        outer.setSpacing(0)
        self._content = QWidget(self)
        self._content.setObjectName("SheetContent")
        self._content.setStyleSheet("QWidget#SheetContent { background: transparent; }")
        outer.addWidget(self._content)
        self.root = QVBoxLayout(self._content)
        self.root.setContentsMargins(20, 18, 20, 18)
        self.root.setSpacing(12)
        self._manual_drag: QPoint | None = None

    # ---------------- 拖动（按住面板空白处也可拖动）
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            handle = self.windowHandle()
            if handle is not None and handle.startSystemMove():
                event.accept()
                return
            self._manual_drag = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._manual_drag is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._manual_drag)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        self._manual_drag = None
        super().mouseReleaseEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._centered_once:
            self._centered_once = True
            parent = self.parentWidget().window() if self.parentWidget() is not None else None
            if parent is not None and parent.isVisible():
                geo = parent.frameGeometry()
                self.move(geo.center().x() - self.width() // 2, geo.center().y() - self.height() // 2)

    # ---------------- 自绘阴影 + 圆角渐变面板
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        margin = float(self._sheet_margin)
        rect = QRectF(self.rect()).adjusted(margin + 0.5, margin + 0.5, -margin - 0.5, -margin - 0.5)
        radius = float(self._sheet_radius)
        for step in range(int(margin), 0, -1):
            alpha = max(3, int(26 * (1 - step / (margin + 1))))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, alpha))
            painter.drawRoundedRect(rect.adjusted(-step, -step, step, step + 1), radius + step, radius + step)
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
        gradient.setColorAt(0.0, QColor("#1B1E27"))
        gradient.setColorAt(0.6, QColor("#15171E"))
        gradient.setColorAt(1.0, QColor("#111319"))
        painter.fillPath(path, gradient)
        painter.save()
        painter.setClipPath(path)
        blob = QRadialGradient(rect.width() * 0.12, rect.top() + 10, rect.width() * 0.62)
        accent = QColor(COLORS["accent"])
        accent.setAlpha(30)
        blob.setColorAt(0.0, accent)
        end = QColor(accent)
        end.setAlpha(0)
        blob.setColorAt(1.0, end)
        painter.fillRect(rect, blob)
        painter.restore()
        pen = QPen(QColor(COLORS["border_strong"]))
        pen.setWidthF(1.0)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(path)
        painter.end()


# --------------------------------------------------------------------------- #
# 圆角系统提示 / 确认弹窗（替代 QMessageBox）
# --------------------------------------------------------------------------- #
class AlertSheet(SheetDialog):
    """iOS 风格 Alert：图标徽章 + 标题 + 正文 + 取消 / 确认按钮（危险操作红色）。"""

    def __init__(
        self, parent: QWidget | None, title: str, message: str, *,
        confirm_text: str = "确定", cancel_text: str | None = "取消",
        danger: bool = False, icon_name: str = "info", single_button: bool = False,
        detail: str = "",
    ) -> None:
        super().__init__(parent, margins=16, radius=22)
        self.setMinimumWidth(430)
        self.setMaximumWidth(560)
        self._confirmed = False

        body = QHBoxLayout()
        body.setSpacing(12)
        badge = QLabel()
        badge.setFixedSize(40, 40)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        tint = COLORS["danger"] if danger else COLORS["accent_hover"]
        bg = COLORS["danger_soft"] if danger else COLORS["accent_soft"]
        badge.setStyleSheet(f"background: {bg}; border-radius: 20px;")
        badge.setPixmap(icons.pixmap(icon_name, tint, 20))
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        body.addWidget(badge, 0, Qt.AlignmentFlag.AlignTop)
        text_col = QVBoxLayout()
        text_col.setSpacing(5)
        title_label = QLabel(title)
        title_label.setStyleSheet(f"color: {COLORS['text']}; font-size: 15px; font-weight: 700;")
        title_label.setWordWrap(True)
        text_col.addWidget(title_label)
        msg = QLabel(message)
        msg.setWordWrap(True)
        msg.setMinimumWidth(0)
        msg.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        msg.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        msg.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12.5px; line-height: 150%;")
        text_col.addWidget(msg)
        if detail:
            det = QLabel(detail)
            det.setWordWrap(True)
            det.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            det.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px;")
            text_col.addWidget(det)
        body.addLayout(text_col, 1)
        self.root.addLayout(body)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer.addStretch(1)
        if not single_button and cancel_text:
            cancel = QPushButton(cancel_text)
            cancel.setMinimumWidth(84)
            cancel.setCursor(Qt.CursorShape.PointingHandCursor)
            cancel.clicked.connect(self.reject)
            footer.addWidget(cancel)
        confirm = QPushButton(confirm_text)
        confirm.setMinimumWidth(92)
        confirm.setCursor(Qt.CursorShape.PointingHandCursor)
        if danger:
            confirm.setStyleSheet(
                f"QPushButton {{ background: {COLORS['danger']}; color: white; border: none; border-radius: 11px;"
                f" padding: 7px 16px; font-weight: 600; font-size: 12.5px; }}"
                f"QPushButton:hover {{ background: #FF5F55; }}"
            )
        else:
            confirm.setProperty("variant", "primary")
        confirm.setDefault(True)
        confirm.clicked.connect(self._accept)
        footer.addWidget(confirm)
        self.root.addLayout(footer)
        self._confirm_button = confirm

    def _accept(self) -> None:
        self._confirmed = True
        self.accept()

    def enable_drag(self, widget: QWidget) -> "AlertSheet":
        """可选：把某个头部控件设为可拖动窗口。"""
        widget.installEventFilter(_DragFilter(self, widget))
        return self

    @classmethod
    def ask(cls, parent, title: str, message: str, *, confirm_text: str = "确定", cancel_text: str = "取消",
            danger: bool = False, icon_name: str = "info", detail: str = "") -> bool:
        sheet = cls(parent, title, message, confirm_text=confirm_text, cancel_text=cancel_text, danger=danger,
                    icon_name=icon_name, detail=detail)
        sheet.exec()
        return sheet._confirmed

    @classmethod
    def inform(cls, parent, title: str, message: str, *, detail: str = "", icon_name: str = "info") -> None:
        sheet = cls(parent, title, message, confirm_text="好", cancel_text=None, single_button=True,
                    icon_name=icon_name, detail=detail)
        sheet.exec()


class InputSheet(SheetDialog):
    """iOS 风格输入弹窗（重命名会话等）：圆角面板 + 文本输入 + 取消 / 保存。"""

    def __init__(self, parent: QWidget | None, title: str, message: str = "", default: str = "",
                 placeholder: str = "", confirm_text: str = "保存") -> None:
        super().__init__(parent, margins=16, radius=22)
        from PySide6.QtWidgets import QLineEdit

        self.setMinimumWidth(430)
        self._value: str | None = None
        title_label = QLabel(title)
        title_label.setStyleSheet(f"color: {COLORS['text']}; font-size: 15px; font-weight: 700;")
        self.root.addWidget(title_label)
        if message:
            msg = QLabel(message)
            msg.setWordWrap(True)
            msg.setStyleSheet(f"color: {COLORS['muted']}; font-size: 12px;")
            self.root.addWidget(msg)
        self.edit = QLineEdit(default)
        self.edit.setPlaceholderText(placeholder)
        self.edit.setMinimumHeight(34)
        self.edit.selectAll()
        self.edit.returnPressed.connect(self._accept)
        self.root.addWidget(self.edit)
        footer = QHBoxLayout()
        footer.setSpacing(8)
        footer.addStretch(1)
        cancel = QPushButton("取消")
        cancel.setMinimumWidth(84)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        ok = QPushButton(confirm_text)
        ok.setProperty("variant", "primary")
        ok.setMinimumWidth(92)
        ok.setDefault(True)
        ok.clicked.connect(self._accept)
        footer.addWidget(ok)
        self.root.addLayout(footer)

    def _accept(self) -> None:
        self._value = self.edit.text().strip()
        if not self._value:
            return
        self.accept()

    @classmethod
    def get_text(cls, parent, title: str, message: str = "", default: str = "", placeholder: str = "",
                 confirm_text: str = "保存") -> str | None:
        sheet = cls(parent, title, message, default=default, placeholder=placeholder, confirm_text=confirm_text)
        sheet.exec()
        return sheet._value


class _DragFilter(QObject):
    def __init__(self, window: QWidget, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._window = window

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            handle = self._window.windowHandle()
            if handle is not None and handle.startSystemMove():
                return True
        return False


def polish_round_menu(menu: QMenu) -> QMenu:
    """把 QMenu 变成无系统边框、透明背景的圆角悬浮菜单（配合主题 QSS 的圆角样式）。"""
    menu.setWindowFlags(menu.windowFlags() | Qt.WindowType.FramelessWindowHint | Qt.WindowType.NoDropShadowWindowHint)
    menu.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
    return menu
