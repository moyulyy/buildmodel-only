"""左侧「会话」面板：搜索、选择、新建、重命名、删除历史会话（iOS 分组列表风格）。"""
from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QVBoxLayout, QWidget,
)

from . import icons
from .theme import COLORS


def _format_time(ts: float) -> str:
    if not ts:
        return ""
    try:
        dt = datetime.fromtimestamp(float(ts))
    except Exception:
        return ""
    now = datetime.now()
    if dt.date() == now.date():
        return "今天 " + dt.strftime("%H:%M")
    if (now.date() - dt.date()).days == 1:
        return "昨天 " + dt.strftime("%H:%M")
    if dt.year == now.year:
        return dt.strftime("%m-%d %H:%M")
    return dt.strftime("%Y-%m-%d")


class SessionRow(QWidget):
    """会话列表项：标题 + 时间/轮数/预览。"""

    def __init__(self, title: str, meta: str, preview: str, active: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setStyleSheet("background: transparent;")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 6, 8, 6)
        layout.setSpacing(2)
        title_label = QLabel(title)
        title_label.setStyleSheet(
            f"color: {COLORS['text'] if active else COLORS['text_soft']}; font-size: 12.5px; font-weight: 700; background: transparent;"
        )
        title_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(title_label)
        sub_text = meta + ((" · " + preview) if preview else "")
        sub = QLabel(sub_text)
        sub.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10.5px; background: transparent;")
        sub.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        layout.addWidget(sub)


class SessionPanel(QWidget):
    selected = Signal(str)
    new_requested = Signal()
    rename_requested = Signal(str)
    delete_requested = Signal(str)
    search_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SessionPanelInner")
        self.setStyleSheet("QWidget#SessionPanelInner { background: transparent; border: none; }")
        self._all: list[dict[str, Any]] = []
        self._current_id = ""
        self._query = ""
        self._updating = False

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 0)
        layout.setSpacing(7)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("搜索会话标题或消息内容…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self.search_changed.emit)
        layout.addWidget(self.search_edit)

        self.list = QListWidget()
        self.list.setObjectName("SessionList")
        self.list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setStyleSheet(
            f"QListWidget#SessionList {{ background: transparent; border: none; padding: 0px; }}"
            f"QListWidget#SessionList::item {{ border-radius: 11px; margin: 1px 0px; padding: 0px; color: {COLORS['text']}; }}"
            f"QListWidget#SessionList::item:hover {{ background: {COLORS['surface_alt']}; }}"
            f"QListWidget#SessionList::item:selected {{ background: {COLORS['accent_soft']}; }}"
        )
        self.list.itemClicked.connect(self._on_clicked)
        self.list.itemDoubleClicked.connect(self._on_double_clicked)
        layout.addWidget(self.list, 1)

        self._hint = QLabel("")
        self._hint.setObjectName("Hint")
        self._hint.setWordWrap(True)
        layout.addWidget(self._hint)

        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.new_btn = QPushButton(" 新建")
        self.new_btn.setProperty("variant", "primary")
        self.new_btn.setIcon(icons.icon("plus", "#FFFFFF", 14))
        self.new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_btn.setToolTip("新建会话")
        self.new_btn.clicked.connect(lambda checked=False: self.new_requested.emit())
        buttons.addWidget(self.new_btn)
        buttons.addStretch(1)
        self.rename_btn = QPushButton("重命名")
        self.rename_btn.setProperty("variant", "ghost")
        self.rename_btn.setToolTip("重命名选中的会话")
        self.rename_btn.clicked.connect(lambda: self._emit_for_current(self.rename_requested))
        buttons.addWidget(self.rename_btn)
        self.delete_btn = QPushButton("删除")
        self.delete_btn.setProperty("variant", "ghost")
        self.delete_btn.setToolTip("删除选中的会话")
        self.delete_btn.setStyleSheet(f"QPushButton {{ color: {COLORS['danger']}; }}")
        self.delete_btn.clicked.connect(lambda: self._emit_for_current(self.delete_requested))
        buttons.addWidget(self.delete_btn)
        layout.addLayout(buttons)

    # ------------------------------------------------------------------ 对外
    def set_sessions(self, sessions: list[dict[str, Any]], current_id: str = "", query: str = "") -> None:
        """由主窗口传入（已按全文搜索过滤好的）会话摘要列表并刷新显示。"""
        self._all = list(sessions)
        self._current_id = current_id or self._current_id
        self._query = (query or "").strip()
        self._render()

    def current_id(self) -> str:
        return self._current_id

    def focus_search(self) -> None:
        self.search_edit.setFocus()
        self.search_edit.selectAll()

    # ------------------------------------------------------------------ 内部
    def _render(self) -> None:
        query = getattr(self, "_query", "")
        sessions = list(self._all)
        self._updating = True
        self.list.clear()
        for item in sessions:
            sid = str(item.get("id") or "")
            title = str(item.get("title") or "新会话")
            meta_parts = [_format_time(float(item.get("updated_at") or 0.0))]
            turns = int(item.get("turns") or 0)
            if turns:
                meta_parts.append(f"{turns} 轮")
            meta = " · ".join(p for p in meta_parts if p)
            preview = str(item.get("match_preview") or item.get("preview") or "")
            row = SessionRow(title, meta, preview, active=(sid == self._current_id))
            entry = QListWidgetItem()
            entry.setData(Qt.ItemDataRole.UserRole, sid)
            entry.setSizeHint(QSize(160, 58))
            self.list.addItem(entry)
            self.list.setItemWidget(entry, row)
            if sid == self._current_id:
                self.list.setCurrentItem(entry)
        if not sessions:
            empty = QListWidgetItem("  没有匹配的会话" if query else "  还没有会话，点击「新建」开始")
            empty.setFlags(Qt.ItemFlag.NoItemFlags)
            empty.setSizeHint(QSize(160, 40))
            self.list.addItem(empty)
        self._updating = False
        has_selection = bool(self._selected_id())
        self.rename_btn.setEnabled(has_selection)
        self.delete_btn.setEnabled(has_selection)
        if not has_selection and self._current_id:
            # 搜索过滤后当前会话不在列表中时仍允许操作当前会话
            self.rename_btn.setEnabled(bool(self._current_id))
            self.delete_btn.setEnabled(bool(self._current_id))

    def set_hint(self, text: str) -> None:
        self._hint.setText(text)

    def update_hint(self, total: int, shown: int) -> None:
        if self._query:
            self._hint.setText(f"全文搜索到 {shown} / {total} 个会话（匹配标题与全部消息）；双击可重命名。")
        else:
            self._hint.setText(f"共 {total} 个会话，已自动保存在 data/sessions/。点击切换，双击重命名。")

    def _selected_id(self) -> str:
        item = self.list.currentItem()
        if item is None:
            return ""
        return str(item.data(Qt.ItemDataRole.UserRole) or "")

    def _on_clicked(self, item: QListWidgetItem) -> None:
        if self._updating:
            return
        sid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not sid:
            return
        if sid == self._current_id:
            return
        self._current_id = sid
        self.selected.emit(sid)

    def _on_double_clicked(self, item: QListWidgetItem) -> None:
        sid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if sid:
            self.rename_requested.emit(sid)

    def _emit_for_current(self, signal) -> None:
        sid = self._selected_id() or self._current_id
        if sid:
            signal.emit(sid)
