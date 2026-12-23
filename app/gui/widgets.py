"""通用界面小部件：Toast、通用表单对话框 FormDialog、原子选择条件 SelectorPanel。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable

from PySide6.QtCore import QEvent, QPoint, QSize, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton, QScrollArea, QSizePolicy, QSpinBox,
    QVBoxLayout, QWidget, QFileDialog,
)

from . import icons
from .frame import DragArea, SheetDialog, make_passthrough
from .theme import COLORS


# --------------------------------------------------------------------------- #
# Toast
# --------------------------------------------------------------------------- #
class Toast(QLabel):
    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("Toast")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setWordWrap(True)
        self.setVisible(False)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self._kind = "info"
        self._anchor: QWidget | None = None
        self._anchor_margin = 38

    def set_anchor_widget(self, widget: QWidget | None, bottom_margin: int = 38) -> None:
        """把提示定位到指定控件（如 3D 可视化面板）底部居中，而不是窗口顶部。"""
        self._anchor = widget
        self._anchor_margin = int(bottom_margin)

    def show_message(self, text: str, kind: str = "info", msec: int = 3600) -> None:
        self._kind = kind
        color = {"success": COLORS["success"], "error": COLORS["danger"], "warning": COLORS["warning"]}.get(kind, COLORS["accent_hover"])
        border = {"success": "#1F5A33", "error": "#5A2A27", "warning": "#5A4E1E"}.get(kind, "#1F4E7A")
        self.setStyleSheet(
            f"#Toast {{ background: {COLORS['surface_alt']}; color: {COLORS['text']}; border: 1px solid {border};"
            f" border-left: 4px solid {color}; border-radius: 10px; padding: 9px 16px; font-size: 12.5px; }}"
        )
        parent = self.parentWidget()
        if self._anchor is not None and self._anchor.width() > 80:
            max_width = max(200, min(640, self._anchor.width() - 36))
        else:
            max_width = min(640, max(280, (parent.width() - 220) if parent is not None else 640))
        display = " ".join(str(text).split())
        self.setText(display)
        fm = self.fontMetrics()
        ideal = fm.horizontalAdvance(display) + 44
        self.setFixedWidth(int(min(max_width, max(160, ideal))))
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self._timer.start(msec)

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.adjustSize()
        if self._anchor is not None:
            try:
                top_left = self._anchor.mapTo(parent, QPoint(0, 0))
                x = top_left.x() + (self._anchor.width() - self.width()) // 2
                y = top_left.y() + self._anchor.height() - self.height() - self._anchor_margin
                x = max(12, min(x, max(12, parent.width() - self.width() - 12)))
                y = max(12, min(y, max(12, parent.height() - self.height() - 12)))
                self.move(x, y)
                return
            except Exception:
                pass
        x = max(12, (parent.width() - self.width()) // 2)
        self.move(x, 68)


# --------------------------------------------------------------------------- #
# 表单字段
# --------------------------------------------------------------------------- #
@dataclass
class Field:
    key: str
    label: str
    kind: str = "text"          # float / int / text / textarea / combo / check / matrix / path / color
    default: Any = None
    minimum: float = -1e9
    maximum: float = 1e9
    step: float = 0.1
    decimals: int = 3
    suffix: str = ""
    options: list[Any] | None = None   # combo: [(label, data)] 或 [str]
    tip: str = ""
    placeholder: str = ""
    editable: bool = False
    height: int = 70
    browse: str = ""            # path: "file" / "dir"


def parse_matrix(text: str) -> list[list[float]]:
    """解析 '1 0 0; 0 1 0; 0 0 1' / 换行 / 9 个数字 为 3×3 矩阵。"""
    nums = [float(v) for v in re.findall(r"[+-]?\d+(?:\.\d+)?", str(text or ""))]
    if len(nums) != 9:
        raise ValueError(f"需要 9 个数字组成 3×3 矩阵（当前 {len(nums)} 个）")
    return [nums[0:3], nums[3:6], nums[6:9]]


def format_matrix(matrix: Any) -> str:
    try:
        rows = [[float(v) for v in row] for row in matrix]
        return "; ".join(" ".join(f"{int(v) if float(v).is_integer() else f'{v:g}'}" for v in row) for row in rows)
    except Exception:
        return "1 0 0; 0 1 0; 0 0 1"


class FormDialog(SheetDialog):
    """按 Field 列表生成的表单对话框，可被各类构建工具复用。"""

    def __init__(
        self,
        parent: QWidget | None,
        title: str,
        description: str = "",
        fields: list[Field] | None = None,
        *,
        apply_callback: Callable[[dict[str, Any]], Any] | None = None,
        apply_text: str = "应用",
        width: int = 470,
        icon_name: str = "sparkles",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(width)
        self._fields: dict[str, Field] = {}
        self._widgets: dict[str, QWidget] = {}
        self._getters: dict[str, Callable[[], Any]] = {}
        self._apply_callback = apply_callback
        self._on_change_callback: Callable[[dict[str, Any]], None] | None = None
        self._change_timer = QTimer(self)
        self._change_timer.setSingleShot(True)
        self._change_timer.setInterval(120)
        self._change_timer.timeout.connect(self._fire_changed)
        self._extra_buttons: list[QPushButton] = []
        self._apply_button: QPushButton | None = None
        self._status: QLabel | None = None
        self._form: QFormLayout | None = None
        self._root = self.root
        self._root.setSpacing(12)

        header_widget = DragArea(self)
        header = QHBoxLayout(header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        badge = QLabel()
        badge.setPixmap(icons.pixmap(icon_name, COLORS["accent_hover"], 22))
        badge.setFixedSize(38, 38)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(f"background: {COLORS['accent_soft']}; border-radius: 12px;")
        header.addWidget(badge)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        title_label = QLabel(title)
        title_label.setObjectName("DialogTitle")
        titles.addWidget(title_label)
        desc = None
        if description:
            desc = QLabel(description)
            desc.setObjectName("DialogDesc")
            desc.setWordWrap(True)
            titles.addWidget(desc)
        header.addLayout(titles, 1)
        make_passthrough(*([badge, title_label] + ([desc] if desc is not None else [])))
        self._root.addWidget(header_widget)

        body = QFrame()
        body.setObjectName("DialogBody")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(16, 14, 16, 14)
        body_layout.setSpacing(10)
        self._body_layout = body_layout
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._form_host = QWidget()
        self._form = QFormLayout(self._form_host)
        self._form.setContentsMargins(0, 0, 4, 0)
        self._form.setHorizontalSpacing(12)
        self._form.setVerticalSpacing(9)
        self._form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._scroll.setWidget(self._form_host)
        body_layout.addWidget(self._scroll)
        self._root.addWidget(body, 1)
        for spec in fields or []:
            self.add_field(spec)
        self._log = QLabel("")
        self._log.setWordWrap(True)
        self._log.setObjectName("Hint")
        self._log.setVisible(False)
        self._root.addWidget(self._log)

        footer = QHBoxLayout()
        footer.setSpacing(8)
        self._extra_layout = QHBoxLayout()
        self._extra_layout.setSpacing(6)
        footer.addLayout(self._extra_layout)
        footer.addStretch(1)
        cancel = QPushButton("关闭")
        cancel.clicked.connect(self.reject)
        self._apply_button = QPushButton(apply_text)
        self._apply_button.setProperty("variant", "primary")
        self._apply_button.setMinimumWidth(96)
        self._apply_button.clicked.connect(self._on_apply)
        footer.addWidget(cancel)
        footer.addWidget(self._apply_button)
        self._root.addLayout(footer)

    def showEvent(self, event) -> None:  # noqa: N802
        # 让圆角 Sheet 的高度尽量贴合表单内容（超过屏幕可用高度时内部滚动）
        try:
            self._form_host.adjustSize()
            content_h = self._form_host.sizeHint().height() + 28
            screen = QGuiApplication.primaryScreen()
            max_scroll = int(screen.availableGeometry().height() * 0.52) if screen is not None else 420
            self._scroll.setMinimumHeight(int(min(max(110, content_h), max(110, max_scroll))))
            self.adjustSize()
        except Exception:
            pass
        super().showEvent(event)

    # ------------------------------------------------------------------ 构建字段
    def add_section(self, title: str) -> None:
        label = QLabel(title)
        label.setObjectName("SectionTitle")
        label.setStyleSheet(f"color: {COLORS['accent_hover']}; font-size: 11.5px; font-weight: 700; padding-top: 4px;")
        self._form.addRow(label)

    def add_field(self, spec: Field) -> QWidget:
        widget = self._build_widget(spec)
        self._fields[spec.key] = spec
        self._widgets[spec.key] = widget
        label = QLabel(spec.label)
        label.setToolTip(spec.tip)
        if spec.tip:
            widget.setToolTip(spec.tip)
        self._form.addRow(label, widget)
        return widget

    def add_widget_row(self, label_text: str, widget: QWidget, tip: str = "", row: int | None = None) -> None:
        label = QLabel(label_text)
        if tip:
            label.setToolTip(tip)
            widget.setToolTip(tip)
        if row is not None:
            self._form.insertRow(row, label, widget)
        else:
            self._form.addRow(label, widget)

    def add_extra_button(self, text: str, callback: Callable[[], Any], variant: str = "") -> QPushButton:
        button = QPushButton(text)
        if variant:
            button.setProperty("variant", variant)
        button.clicked.connect(callback)
        self._extra_layout.addWidget(button)
        self._extra_buttons.append(button)
        return button

    def replace_field_options(self, key: str, options: list[Any], select: int = 0) -> None:
        widget = self._widgets.get(key)
        if not isinstance(widget, QComboBox):
            return
        widget.blockSignals(True)
        widget.clear()
        for option in options:
            if isinstance(option, (tuple, list)) and len(option) == 2:
                widget.addItem(str(option[0]), option[1])
            else:
                widget.addItem(str(option), option)
        if options:
            widget.setCurrentIndex(max(0, min(select, len(options) - 1)))
        widget.blockSignals(False)

    def _build_widget(self, spec: Field) -> QWidget:
        kind = spec.kind
        if kind == "float":
            box = QDoubleSpinBox()
            box.setRange(spec.minimum, spec.maximum)
            box.setDecimals(spec.decimals)
            box.setSingleStep(spec.step)
            box.setSuffix(spec.suffix)
            box.setValue(float(spec.default if spec.default is not None else 0.0))
            box.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
            box.valueChanged.connect(self._schedule_change)
            self._getters[spec.key] = box.value
            return box
        if kind == "int":
            box = QSpinBox()
            box.setRange(int(max(spec.minimum, -10 ** 9)), int(min(spec.maximum, 10 ** 9)))
            box.setSingleStep(max(1, int(spec.step)))
            box.setSuffix(spec.suffix)
            box.setValue(int(spec.default if spec.default is not None else 0))
            box.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
            box.valueChanged.connect(self._schedule_change)
            self._getters[spec.key] = box.value
            return box
        if kind == "check":
            box = QCheckBox(spec.label if not spec.label else "")
            box.setChecked(bool(spec.default))
            box.toggled.connect(self._schedule_change)
            getter = box.isChecked
            self._getters[spec.key] = getter
            if spec.label:
                box.setText("")
            return box
        if kind == "combo":
            box = QComboBox()
            box.setEditable(bool(spec.editable))
            for option in spec.options or []:
                if isinstance(option, (tuple, list)) and len(option) == 2:
                    box.addItem(str(option[0]), option[1])
                else:
                    box.addItem(str(option), option)
            if spec.default is not None:
                if box.isEditable():
                    box.setCurrentText(str(spec.default))
                else:
                    idx = box.findData(spec.default)
                    if idx < 0:
                        idx = box.findText(str(spec.default))
                    if idx >= 0:
                        box.setCurrentIndex(idx)
            box.currentIndexChanged.connect(self._schedule_change)
            if box.isEditable():
                box.editTextChanged.connect(self._schedule_change)
                self._getters[spec.key] = box.currentText
            else:
                self._getters[spec.key] = lambda b=box: b.currentData()
            return box
        if kind == "textarea":
            box = QPlainTextEdit()
            box.setPlaceholderText(spec.placeholder)
            box.setPlainText(str(spec.default or ""))
            box.setFixedHeight(spec.height)
            box.textChanged.connect(self._schedule_change)
            self._getters[spec.key] = lambda b=box: b.toPlainText().strip()
            return box
        if kind == "path":
            host = QWidget()
            row = QHBoxLayout(host)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(6)
            edit = QLineEdit(str(spec.default or ""))
            edit.setPlaceholderText(spec.placeholder)
            edit.textChanged.connect(self._schedule_change)
            row.addWidget(edit, 1)
            button = QPushButton("浏览…")
            button.setFixedWidth(62)

            def browse():
                if spec.browse == "dir":
                    chosen = QFileDialog.getExistingDirectory(self, "选择目录", edit.text() or "")
                else:
                    chosen, _ = QFileDialog.getOpenFileName(self, "选择文件", edit.text() or "", "结构文件 (*.vasp *.cif *.poscar *.xyz);;所有文件 (*)")
                if chosen:
                    edit.setText(chosen)

            button.clicked.connect(browse)
            row.addWidget(button)
            self._getters[spec.key] = edit.text
            return host
        # text / matrix
        edit = QLineEdit(str(spec.default if spec.default is not None else ""))
        edit.setPlaceholderText(spec.placeholder)
        edit.textChanged.connect(self._schedule_change)
        self._getters[spec.key] = lambda e=edit: e.text().strip()
        return edit

    # ------------------------------------------------------------------ 值
    def values(self) -> dict[str, Any]:
        return {key: getter() for key, getter in self._getters.items()}

    def value(self, key: str) -> Any:
        return self._getters[key]()

    def set_value(self, key: str, value: Any) -> None:
        widget = self._widgets.get(key)
        if widget is None:
            return
        widget.blockSignals(True)
        spec = self._fields[key]
        try:
            if isinstance(widget, QDoubleSpinBox):
                widget.setValue(float(value))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(value))
            elif isinstance(widget, QCheckBox):
                widget.setChecked(bool(value))
            elif isinstance(widget, QComboBox):
                idx = widget.findData(value)
                if idx < 0:
                    idx = widget.findText(str(value))
                if idx >= 0:
                    widget.setCurrentIndex(idx)
                elif widget.isEditable():
                    widget.setCurrentText(str(value))
            elif isinstance(widget, QPlainTextEdit):
                widget.setPlainText(str(value))
            elif isinstance(widget, QLineEdit):
                widget.setText(str(value))
            elif spec.kind == "path":
                line = widget.findChild(QLineEdit)
                if line:
                    line.setText(str(value))
        except Exception:
            pass
        widget.blockSignals(False)

    def widget(self, key: str) -> QWidget | None:
        return self._widgets.get(key)

    def set_on_change(self, callback: Callable[[dict[str, Any]], None]) -> None:
        self._on_change_callback = callback

    def _schedule_change(self, *args: Any) -> None:
        if self._on_change_callback is not None:
            self._change_timer.start()

    def _fire_changed(self) -> None:
        if self._on_change_callback is None:
            return
        try:
            self._on_change_callback(self.values())
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"{type(exc).__name__}: {exc}", "error")

    def set_status(self, text: str, kind: str = "info") -> None:
        color = {"success": COLORS["success"], "error": COLORS["danger"], "warning": COLORS["warning"]}.get(kind, COLORS["accent_hover"])
        self._log.setStyleSheet(f"color: {color};")
        self._log.setText(text)
        self._log.setVisible(bool(text))

    def set_busy(self, busy: bool) -> None:
        if self._apply_button is not None:
            self._apply_button.setEnabled(not busy)
        for button in self._extra_buttons:
            button.setEnabled(not busy)
        if busy:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        else:
            QApplication.restoreOverrideCursor()

    def _on_apply(self) -> None:
        if self._apply_callback is None:
            self.accept()
            return
        try:
            values = self.values()
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"参数错误：{exc}", "error")
            return
        self._apply_button.setEnabled(False)
        self.set_status("正在执行…", "info")
        QApplication.processEvents()
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        keep_open = False
        try:
            result = self._apply_callback(values)
            if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], bool):
                message, keep_open = result
            else:
                message = result
            if message:
                self.set_status(str(message), "success")
            if not keep_open:
                QApplication.restoreOverrideCursor()
                self.accept()
                return
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"❌ {exc}", "error")
            keep_open = True
        finally:
            QApplication.restoreOverrideCursor()
            if self._apply_button is not None:
                self._apply_button.setEnabled(True)


# --------------------------------------------------------------------------- #
# 原子选择条件面板
# --------------------------------------------------------------------------- #
class SelectorPanel(QFrame):
    """原子选择条件面板（全部可选条件求交）。"""

    changed = Signal()

    def __init__(self, parent: QWidget | None = None, *, show_fixed: bool = True) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        grid = QGridLayout(self)
        grid.setContentsMargins(10, 9, 10, 9)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(7)

        self.indices_edit = QLineEdit()
        self.indices_edit.setPlaceholderText("如 1-5,8（1-based）")
        self.elements_edit = QLineEdit()
        self.elements_edit.setPlaceholderText("如 H,O")
        self.fixed_combo = QComboBox()
        self.fixed_combo.addItem("不限", None)
        self.fixed_combo.addItem("仅固定 (F)", True)
        self.fixed_combo.addItem("仅自由 (T)", False)
        self.zmin_edit = QLineEdit()
        self.zmin_edit.setPlaceholderText("可选，Å")
        self.zmax_edit = QLineEdit()
        self.zmax_edit.setPlaceholderText("可选，Å")
        self.bottom_spin = QSpinBox()
        self.bottom_spin.setRange(0, 99)
        self.bottom_spin.setSpecialValueText("不限")
        self.bottom_spin.setValue(0)
        self.top_spin = QSpinBox()
        self.top_spin.setRange(0, 99)
        self.top_spin.setSpecialValueText("不限")
        self.top_spin.setValue(0)
        self.invert_check = QCheckBox("反选其余原子")

        grid.addWidget(QLabel("序号"), 0, 0)
        grid.addWidget(self.indices_edit, 0, 1, 1, 3)
        grid.addWidget(QLabel("元素"), 1, 0)
        grid.addWidget(self.elements_edit, 1, 1)
        if show_fixed:
            grid.addWidget(QLabel("固定状态"), 1, 2)
            grid.addWidget(self.fixed_combo, 1, 3)
        grid.addWidget(QLabel("z 范围"), 2, 0)
        row_z = QHBoxLayout()
        row_z.setSpacing(5)
        row_z.addWidget(self.zmin_edit)
        row_z.addWidget(QLabel("–"))
        row_z.addWidget(self.zmax_edit)
        grid.addLayout(row_z, 2, 1, 1, 3)
        grid.addWidget(QLabel("原子层"), 3, 0)
        row_layers = QHBoxLayout()
        row_layers.setSpacing(5)
        row_layers.addWidget(QLabel("底部"))
        row_layers.addWidget(self.bottom_spin)
        row_layers.addWidget(QLabel("顶层"))
        row_layers.addWidget(self.top_spin)
        row_layers.addWidget(self.invert_check)
        grid.addLayout(row_layers, 3, 1, 1, 3)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        def _emit(*_args) -> None:
            self.changed.emit()

        for widget in (self.indices_edit, self.elements_edit, self.zmin_edit, self.zmax_edit):
            widget.textChanged.connect(_emit)
        for widget in (self.bottom_spin, self.top_spin):
            widget.valueChanged.connect(_emit)
        self.fixed_combo.currentIndexChanged.connect(_emit)
        self.invert_check.toggled.connect(_emit)

    def spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = {}
        if self.indices_edit.text().strip():
            spec["indices"] = self.indices_edit.text().strip()
        if self.elements_edit.text().strip():
            spec["elements"] = self.elements_edit.text().strip()
        fixed = self.fixed_combo.currentData()
        if fixed is not None:
            spec["fixed"] = bool(fixed)
        if self.zmin_edit.text().strip():
            try:
                spec["z_min"] = float(self.zmin_edit.text().strip())
            except ValueError:
                raise ValueError("z 下限必须是数值")
        if self.zmax_edit.text().strip():
            try:
                spec["z_max"] = float(self.zmax_edit.text().strip())
            except ValueError:
                raise ValueError("z 上限必须是数值")
        if self.bottom_spin.value() > 0:
            spec["layers_from_bottom"] = self.bottom_spin.value()
        if self.top_spin.value() > 0:
            spec["layers_from_top"] = self.top_spin.value()
        if self.invert_check.isChecked():
            spec["invert"] = True
        return spec

    def has_any(self) -> bool:
        try:
            spec = self.spec()
        except ValueError:
            return True
        return bool({k: v for k, v in spec.items() if k != "invert"})

    def describe(self) -> str:
        try:
            spec = self.spec()
        except ValueError as exc:
            return str(exc)
        parts = []
        if "indices" in spec:
            parts.append(f"序号 {spec['indices']}")
        if "elements" in spec:
            parts.append(f"元素 {spec['elements']}")
        if "fixed" in spec:
            parts.append("固定原子" if spec["fixed"] else "自由原子")
        if "z_min" in spec:
            parts.append(f"z≥{spec['z_min']:g}")
        if "z_max" in spec:
            parts.append(f"z≤{spec['z_max']:g}")
        if "layers_from_bottom" in spec:
            parts.append(f"底部 {spec['layers_from_bottom']} 层")
        if "layers_from_top" in spec:
            parts.append(f"顶部 {spec['layers_from_top']} 层")
        if spec.get("invert"):
            parts.append("反选")
        return "，".join(parts) if parts else "（无条件）"
