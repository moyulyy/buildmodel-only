"""主窗口：文档管理、建模操作控制器、菜单/工具栏与各面板装配。"""
from __future__ import annotations

import base64
import copy
import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from ase import Atoms
from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QCloseEvent, QDragEnterEvent, QDropEvent, QGuiApplication, QIcon, QImage, QKeySequence
from PySide6.QtWidgets import (
    QApplication, QDialog, QFileDialog, QFrame, QHBoxLayout, QLabel, QMainWindow, QMenu,
    QPlainTextEdit, QPushButton, QSizePolicy, QSplitter, QStackedWidget, QTabBar, QTextBrowser, QVBoxLayout, QWidget,
)

from .. import __app_name__, __version__
from ..agent import tools as agent_tools
from ..core import adsorb, audit as model_audit, candidate_meta, hetero, molecules, neb, ops, structure, surface, water
from ..core.io import (
    atoms_to_cif, atoms_to_xyz, copy_atoms, fixed_mask, full_formula, read_structure,
    short_formula, write_structure,
)
from ..core.structure import has_valid_cell
from ..paths import DEFAULT_WORKSPACE, ensure_dirs
from .. import sessions
from ..settings import agent_llm as settings_agent_llm, load_settings, save_settings
from . import dialogs as D
from . import icons
from .chat_panel import ChatPanel
from .chat_widgets import md_to_html
from .file_panel import FilePanel
from .session_panel import SessionPanel
from .frame import (
    WINDOW_MARGIN, AlertSheet, DragArea, InputSheet, RootBackground, SheetDialog, TrafficButton, WindowBar,
    make_passthrough, polish_round_menu,
)
from .settings_dialog import SettingsDialog
from .theme import COLORS, font_family
from .viewer import ViewerPanel
from .widgets import Toast


@dataclass
class Document:
    title: str
    atoms: Atoms
    path: str | None = None
    dirty: bool = True
    kind: str = "structure"
    undo: list[tuple[Atoms, str]] = field(default_factory=list)
    redo: list[tuple[Atoms, str]] = field(default_factory=list)
    frames: list[Atoms] = field(default_factory=list)
    frame_index: int = 0
    meta: dict[str, Any] = field(default_factory=dict)


class CompactTabBar(QTabBar):
    """可缩略的文档标签栏：页面较少时保持正常宽度；页面变多或空间不足时自动压缩标签宽度、省略标题（悬停显示完整标题）。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setElideMode(Qt.TextElideMode.ElideRight)
        self.setExpanding(False)
        self.setUsesScrollButtons(True)
        self.setDrawBase(False)

    def tabSizeHint(self, index: int):  # noqa: N802
        hint = super().tabSizeHint(index)
        n = self.count()
        if n <= 4:
            if hint.width() > 196:
                hint.setWidth(196)
            return hint
        if n <= 7:
            max_w = 148
        elif n <= 10:
            max_w = 118
        elif n <= 16:
            max_w = 94
        else:
            max_w = 72
        avail = self.width() if self.width() > 80 else 900
        budget = max(60, int((avail - 10) / max(1, n)) - 2)
        width = max(60, min(int(hint.width()), max_w, budget))
        hint.setWidth(int(width))
        return hint

    def minimumTabSizeHint(self, index: int):  # noqa: N802
        return self.tabSizeHint(index)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.updateGeometry()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        ensure_dirs()
        self.settings = load_settings()
        ws = self.settings.get("workspace") or str(DEFAULT_WORKSPACE)
        try:
            ws_path = Path(ws)
            if not ws_path.is_dir():
                ws_path = DEFAULT_WORKSPACE
        except Exception:
            ws_path = DEFAULT_WORKSPACE
        self.workspace_dir = ws_path.resolve()
        self.docs: list[Document] = []
        self._active = -1
        self.selection: list[int] = []
        self.last_matches: dict[str, Any] | None = None
        self.last_suggested_matrix: list[list[int]] | None = None
        self._last_view_doc_id: int | None = None
        self._match_dialog: D.LatticeMatchDialog | None = None
        self._context_menu_pos = None

        self.setWindowTitle(__app_name__)
        self.setWindowIcon(QIcon(icons.pixmap("atom", "#0A84FF", 64, 1.8)))
        # 隐藏系统标题栏：无边框 + 透明背景 + 自绘 iOS 风格圆角渐变窗口（阴影、拖拽、边缘缩放、红绿灯按钮）
        self.setWindowFlags(Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(1180, 720)
        self.resize(1480, 920)
        self.setAcceptDrops(True)
        self._restore_geometry()

        self._session_query = ""
        self._current_session_id = ""
        # 先构建菜单（顶部菜单栏按钮在 _build_ui 中引用），再装配界面
        self._build_menus()
        self._build_ui()
        self._wire()
        self._apply_initial_state()
        self._init_sessions()

    # ======================================================================
    # UI 构建
    # ======================================================================
    def _build_ui(self) -> None:
        central = RootBackground()
        self._root_bg = central
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(WINDOW_MARGIN, WINDOW_MARGIN, WINDOW_MARGIN, WINDOW_MARGIN)
        outer.setSpacing(0)
        self._outer_layout = outer

        # ---------------- 顶栏：Logo/标题 + 顶部菜单栏（文件 编辑 构建 视图 帮助）+ 右侧工作区/设置/红绿灯
        topbar = WindowBar(self)
        self._topbar = topbar
        topbar.setObjectName("TopBar")
        topbar.setFixedHeight(56)
        bar = QHBoxLayout(topbar)
        bar.setContentsMargins(16, 5, 10, 1)
        bar.setSpacing(4)

        logo = QLabel()
        logo.setPixmap(icons.pixmap("atom", "#FFFFFF", 22, 1.8))
        logo.setFixedSize(34, 34)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        logo.setStyleSheet(
            "background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #0A84FF, stop:1 #5E5CE6);"
            " border-radius: 11px;"
        )
        bar.addWidget(logo)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        app_title = QLabel(__app_name__)
        app_title.setObjectName("AppTitle")
        app_sub = QLabel("表面催化建模助手")
        app_sub.setObjectName("AppSubtitle")
        titles.addWidget(app_title)
        titles.addWidget(app_sub)
        bar.addLayout(titles)
        make_passthrough(logo, app_title, app_sub)
        bar.addSpacing(10)

        sep0 = QFrame()
        sep0.setFixedSize(1, 22)
        sep0.setStyleSheet(f"background: {COLORS['border_strong']}; border: none;")
        bar.addWidget(sep0)
        bar.addSpacing(4)

        # 顶部一级菜单按钮（“构建”等入口已全部收入菜单栏）
        self._menu_buttons: list[QPushButton] = []
        for title in ("文件", "编辑", "构建", "智能体", "视图", "帮助"):
            btn = QPushButton(title)
            btn.setProperty("variant", "menubar")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(f"{title}菜单")
            btn.clicked.connect(lambda checked=False, t=title, b=btn: self._popup_submenu(t, b))
            bar.addWidget(btn)
            self._menu_buttons.append(btn)
        bar.addStretch(1)

        self._ws_btn = QPushButton()
        self._ws_btn.setProperty("variant", "chip")
        self._ws_btn.setIcon(icons.icon("folder", COLORS["warning"], 14))
        self._ws_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ws_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._ws_btn.setToolTip("当前工作区目录（点击切换）")
        self._ws_btn.clicked.connect(self._choose_workspace)
        bar.addWidget(self._ws_btn)
        self._btn_settings = QPushButton()
        self._btn_settings.setProperty("variant", "tool")
        self._btn_settings.setIcon(icons.icon("settings", COLORS["text_soft"], 17))
        self._btn_settings.setFixedSize(32, 32)
        self._btn_settings.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_settings.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._btn_settings.setToolTip("设置（模型服务 / 智能体 / 工作区与外观）")
        self._btn_settings.clicked.connect(self.open_settings)
        bar.addWidget(self._btn_settings)

        sep = QFrame()
        sep.setFixedSize(1, 22)
        sep.setStyleSheet(f"background: {COLORS['border_strong']}; border: none;")
        bar.addSpacing(4)
        bar.addWidget(sep)
        bar.addSpacing(2)

        lights = QHBoxLayout()
        lights.setSpacing(0)
        self._min_btn = TrafficButton("min", "最小化")
        self._max_btn = TrafficButton("max", "最大化")
        self._close_btn = TrafficButton("close", "关闭")
        self._min_btn.clicked.connect(self.showMinimized)
        self._max_btn.clicked.connect(self.toggle_maximize)
        self._close_btn.clicked.connect(self.close)
        for button in (self._min_btn, self._max_btn, self._close_btn):
            lights.addWidget(button)
        bar.addLayout(lights)
        outer.addWidget(topbar)

        # ---------------- 主体三栏
        body = QWidget()
        body.setObjectName("Body")
        body.setStyleSheet("QWidget#Body { background: transparent; }")
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(14, 2, 14, 8)
        body_layout.setSpacing(10)
        outer.addWidget(body, 1)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.setHandleWidth(10)
        body_layout.addWidget(self.splitter)

        # 左：工作区文件 / 会话（iOS 分段控件切换）
        self._left_card = QFrame()
        self._left_card.setObjectName("Card")
        self._left_card.setMinimumWidth(220)
        self._left_card.setMaximumWidth(620)
        left_layout = QVBoxLayout(self._left_card)
        left_layout.setContentsMargins(8, 8, 8, 8)
        left_layout.setSpacing(6)
        seg = QFrame()
        seg.setObjectName("Segmented")
        seg_layout = QHBoxLayout(seg)
        seg_layout.setContentsMargins(3, 3, 3, 3)
        seg_layout.setSpacing(2)
        self._btn_seg_files = QPushButton(" 文件")
        self._btn_seg_sessions = QPushButton(" 会话")
        self._btn_seg_files.setIcon(icons.icon("folder", COLORS["text_soft"], 14))
        self._btn_seg_sessions.setIcon(icons.icon("message", COLORS["text_soft"], 14))
        for i, (btn, tip) in enumerate(((self._btn_seg_files, "工作区结构文件"), (self._btn_seg_sessions, "会话管理：新建 / 切换 / 搜索 / 重命名 / 删除"))):
            btn.setProperty("variant", "seg")
            btn.setCheckable(True)
            btn.setAutoExclusive(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked=False, idx=i: self._switch_left_page(idx))
            seg_layout.addWidget(btn, 1)
        self._btn_seg_files.setChecked(True)
        left_layout.addWidget(seg)
        self._left_stack = QStackedWidget()
        self.file_panel = FilePanel()
        self.file_panel.set_workspace(self.workspace_dir)
        self.session_panel = SessionPanel()
        self._left_stack.addWidget(self.file_panel)
        self._left_stack.addWidget(self.session_panel)
        left_layout.addWidget(self._left_stack, 1)
        self.splitter.addWidget(self._left_card)

        # 中：文档标签 + 3D 视图
        center = QWidget()
        center.setObjectName("CenterPane")
        center.setMinimumWidth(380)
        center.setStyleSheet("QWidget#CenterPane { background: transparent; }")
        center_layout = QVBoxLayout(center)
        center_layout.setContentsMargins(0, 2, 0, 0)
        center_layout.setSpacing(7)
        self._tabs_collapsed = False
        self.doc_tabs = CompactTabBar()
        self.doc_tabs.setObjectName("DocTabs")
        self.doc_tabs.setTabsClosable(True)
        self.doc_tabs.setMovable(False)
        self.doc_tabs.setVisible(False)

        self._tab_row = QWidget()
        self._tab_row.setObjectName("DocTabRow")
        self._tab_row.setStyleSheet("QWidget#DocTabRow { background: transparent; }")
        self._tab_row.setVisible(False)
        tab_row_layout = QHBoxLayout(self._tab_row)
        tab_row_layout.setContentsMargins(0, 0, 0, 0)
        tab_row_layout.setSpacing(4)
        tab_row_layout.addWidget(self.doc_tabs, 1)
        self._tabs_collapsed_chip = QPushButton("▾ 当前页面")
        self._tabs_collapsed_chip.setProperty("variant", "chip")
        self._tabs_collapsed_chip.setToolTip("标签栏已折叠：点击选择 / 关闭页面")
        self._tabs_collapsed_chip.setMinimumWidth(0)
        self._tabs_collapsed_chip.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._tabs_collapsed_chip.setStyleSheet(
            f"QPushButton {{ text-align: left; padding: 5px 10px; font-size: 11.5px; }}"
        )
        self._tabs_collapsed_chip.setVisible(False)
        self._tabs_collapsed_chip.clicked.connect(self._show_pages_menu)
        tab_row_layout.addWidget(self._tabs_collapsed_chip, 1)
        self._tabs_menu_btn = QPushButton(" 页面 ▾")
        self._tabs_menu_btn.setProperty("variant", "chip")
        self._tabs_menu_btn.setToolTip("查看全部打开的页面（选择 / 关闭页面）")
        self._tabs_menu_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._tabs_menu_btn.clicked.connect(self._show_pages_menu)
        tab_row_layout.addWidget(self._tabs_menu_btn)
        self._tabs_fold_btn = QPushButton("折叠")
        self._tabs_fold_btn.setProperty("variant", "chip")
        self._tabs_fold_btn.setToolTip("折叠 / 展开文档标签栏（页面很多时可折叠为当前页面入口）")
        self._tabs_fold_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._tabs_fold_btn.clicked.connect(self._toggle_tabs_collapsed)
        tab_row_layout.addWidget(self._tabs_fold_btn)
        center_layout.addWidget(self._tab_row)
        self.viewer = ViewerPanel()
        center_layout.addWidget(self.viewer, 1)
        self.splitter.addWidget(center)

        # 右：仅保留「智能体」会话卡片（构建 / 属性页面已移除，构建功能在顶部菜单栏）
        self._right_card = QFrame()
        self._right_card.setObjectName("Card")
        self._right_card.setMinimumWidth(380)
        self._right_card.setMaximumWidth(1000)
        right_layout = QVBoxLayout(self._right_card)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(0)
        self.chat_panel = ChatPanel(self)
        right_layout.addWidget(self.chat_panel)
        self.splitter.addWidget(self._right_card)
        # 默认三栏占比 ≈ 左 20% / 中 44% / 右 36%（接近示例布局），支持拖动分隔条调整并保存
        self._splitter_applied = False
        self._applying_layout = False
        self._splitter_save_timer = QTimer(self)
        self._splitter_save_timer.setSingleShot(True)
        self._splitter_save_timer.setInterval(320)
        self._splitter_save_timer.timeout.connect(self._save_splitter_ratios)
        self.splitter.splitterMoved.connect(self._on_splitter_moved)
        self.splitter.setStretchFactor(0, 200)
        self.splitter.setStretchFactor(1, 440)
        self.splitter.setStretchFactor(2, 360)
        self.splitter.setSizes([300, 660, 540])

        # 底部状态行（透明，位于圆角窗口内部）
        status_host = QWidget()
        status_host.setObjectName("StatusHost")
        status_host.setStyleSheet("QWidget#StatusHost { background: transparent; }")
        status_layout = QHBoxLayout(status_host)
        status_layout.setContentsMargins(22, 0, 22, 9)
        status_layout.setSpacing(12)
        self._status_info = QLabel("就绪：从顶部菜单「文件 → 打开结构」开始，或在右侧智能体输入建模指令")
        self._status_info.setObjectName("Hint")
        self._status_model = QLabel("")
        self._status_model.setObjectName("Hint")
        status_layout.addWidget(self._status_info, 1)
        status_layout.addWidget(self._status_model)
        outer.addWidget(status_host)

        self.toast = Toast(central)
        # 提示消息定位在 3D 交互可视化面板的下方（底部居中），不再遮挡顶部标签栏
        self.toast.set_anchor_widget(self.viewer, bottom_margin=42)

    # ======================================================================
    # 无边框窗口行为（最大化 / 还原 / 居中 / 左侧页面切换 / 顶部子菜单）
    # ======================================================================
    def toggle_maximize(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def changeEvent(self, event) -> None:  # noqa: N802
        if event.type() == QEvent.Type.WindowStateChange and hasattr(self, "_outer_layout"):
            maximized = self.isMaximized()
            margin = 0 if maximized else WINDOW_MARGIN
            self._outer_layout.setContentsMargins(margin, margin, margin, margin)
            self._root_bg.set_floating(not maximized)
            self._root_bg.update()
            if hasattr(self, "_max_btn"):
                self._max_btn.setToolTip("还原" if maximized else "最大化")
            QTimer.singleShot(0, self._reposition_chrome)
        super().changeEvent(event)

    def _reposition_chrome(self) -> None:
        if hasattr(self, "toast") and self.toast.isVisible():
            self.toast.reposition()

    def _restore_geometry(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            self.resize(1480, 920)
            return
        available = screen.availableGeometry()
        width = min(1560, int(available.width() * 0.92))
        height = min(980, int(available.height() * 0.90))
        self.resize(max(1180, width), max(720, height))
        self.move(
            available.x() + (available.width() - self.width()) // 2,
            available.y() + (available.height() - self.height()) // 2,
        )

    def _switch_left_page(self, index: int) -> None:
        self._left_stack.setCurrentIndex(0 if index == 0 else 1)
        self._btn_seg_files.setChecked(index == 0)
        self._btn_seg_sessions.setChecked(index != 0)
        if index == 1:
            self._refresh_sessions()

    # ======================================================================
    # 三栏布局比例（默认 20% / 44% / 36%，支持拖动并保存到 config.ini）
    # ======================================================================
    DEFAULT_SPLITTER_RATIOS = (0.20, 0.44, 0.36)

    def _splitter_ratios_from_settings(self) -> list[float]:
        ui = self.settings.get("ui") or {}
        raw = ui.get("splitter_ratios")
        ratios: list[float] = []
        if isinstance(raw, (list, tuple)) and len(raw) == 3:
            try:
                ratios = [float(v) for v in raw]
            except (TypeError, ValueError):
                ratios = []
        if len(ratios) != 3 or any((not np.isfinite(v)) or v <= 0.02 for v in ratios):
            ratios = list(self.DEFAULT_SPLITTER_RATIOS)
        total = sum(ratios)
        if total <= 0:
            ratios = list(self.DEFAULT_SPLITTER_RATIOS)
            total = sum(ratios)
        return [r / total for r in ratios]

    def _apply_splitter_ratios(self, ratios: list[float] | None = None, *, save: bool = False) -> None:
        ratios = list(ratios or self.DEFAULT_SPLITTER_RATIOS)
        total = sum(ratios)
        if total <= 0:
            ratios = list(self.DEFAULT_SPLITTER_RATIOS)
            total = sum(ratios)
        ratios = [r / total for r in ratios]
        width = self.splitter.width()
        if width < 300:
            width = max(1000, self.width() - 60)
        usable = max(300, width - 20)  # 两个分隔条宽度
        sizes = [max(1, int(round(usable * ratio))) for ratio in ratios]
        sizes[1] = max(1, usable - sizes[0] - sizes[2]) if usable - sizes[0] - sizes[2] > 0 else sizes[1]
        self._applying_layout = True
        try:
            self.splitter.setSizes(sizes)
            for index, ratio in enumerate(ratios):
                self.splitter.setStretchFactor(index, max(1, int(round(ratio * 1000))))
            if save:
                self.settings.setdefault("ui", {})["splitter_ratios"] = [round(r, 4) for r in ratios]
                try:
                    save_settings(self.settings)
                except Exception:
                    pass
        finally:
            QTimer.singleShot(0, self._clear_applying_layout)

    def _clear_applying_layout(self) -> None:
        self._applying_layout = False

    def _apply_saved_splitter(self) -> None:
        self._apply_splitter_ratios(self._splitter_ratios_from_settings())

    def _on_splitter_moved(self, pos: int, index: int) -> None:
        if hasattr(self, "toast") and self.toast.isVisible():
            self.toast.reposition()
        if self._applying_layout:
            return
        self._splitter_save_timer.start()

    def _current_splitter_ratios(self) -> list[float] | None:
        try:
            sizes = [int(s) for s in self.splitter.sizes()]
        except Exception:
            return None
        total = sum(sizes)
        if len(sizes) != 3 or total <= 0 or min(sizes) <= 0:
            return None
        return [round(s / total, 4) for s in sizes]

    def _save_splitter_ratios(self) -> None:
        if self._applying_layout:
            return
        ratios = self._current_splitter_ratios()
        if not ratios:
            return
        self.settings.setdefault("ui", {})["splitter_ratios"] = ratios
        try:
            for index, ratio in enumerate(ratios):
                self.splitter.setStretchFactor(index, max(1, int(round(ratio * 1000))))
            save_settings(self.settings)
        except Exception:
            pass

    def _reset_splitter_layout(self) -> None:
        self._apply_splitter_ratios(list(self.DEFAULT_SPLITTER_RATIOS), save=True)
        self.toast.show_message("已重置页面布局比例为 左 20% · 中 44% · 右 36%", "success", 2400)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._splitter_applied:
            self._splitter_applied = True
            QTimer.singleShot(0, self._apply_saved_splitter)

    def _popup_submenu(self, title: str, button: QPushButton) -> None:
        menu = getattr(self, "_submenus_map", {}).get(title)
        if menu is None:
            return
        button.setProperty("open", True)
        button.style().unpolish(button)
        button.style().polish(button)
        try:
            menu.exec(button.mapToGlobal(QPoint(0, button.height() + 5)))
        finally:
            button.setProperty("open", False)
            button.style().unpolish(button)
            button.style().polish(button)

    def _menu_action(self, menu: QMenu, text: str, slot: Callable, shortcut: str | None = None, icon_name: str | None = None) -> QAction:
        action = QAction(text, self)
        if icon_name:
            action.setIcon(icons.icon(icon_name, COLORS["text_soft"], 15))
        if shortcut:
            action.setShortcut(QKeySequence(shortcut))
        action.triggered.connect(lambda checked=False: slot())
        menu.addAction(action)
        # 菜单栏已隐藏：把动作同时挂到窗口上，保证快捷键在窗口范围内始终生效
        self.addAction(action)
        return action

    def _build_menus(self) -> None:
        self._submenus: list[tuple[str, QMenu]] = []

        def _submenu(title: str) -> QMenu:
            menu = polish_round_menu(QMenu(title, self))
            self._submenus.append((title, menu))
            return menu

        m_file = _submenu("文件")
        self._menu_action(m_file, "新建会话", self._on_new_session, "Ctrl+N", "message")
        m_file.addSeparator()
        self._menu_action(m_file, "打开结构…", self.action_open, "Ctrl+O", "folder-open")
        self._menu_action(m_file, "保存", self.action_save, "Ctrl+S", "save")
        self._menu_action(m_file, "另存为…", self.action_save_as, "Ctrl+Shift+S")
        self._menu_action(m_file, "导出当前会话（Markdown / JSON）…", self.action_export_session, "Ctrl+E", "download")
        m_file.addSeparator()
        self._menu_action(m_file, "关闭当前文档", self.action_close_doc, "Ctrl+W")
        m_file.addSeparator()
        self._menu_action(m_file, "切换工作区目录…", self._choose_workspace, icon_name="folder")
        self._menu_action(m_file, "退出", self.close)

        m_edit = _submenu("编辑")
        self._menu_action(m_edit, "撤销", self.action_undo, "Ctrl+Z", "undo")
        self._menu_action(m_edit, "重做", self.action_redo, "Ctrl+Y", "redo")
        m_edit.addSeparator()
        self._menu_action(m_edit, "选择原子…", lambda: self._open_dialog(D.SelectDialog, require_doc=True), icon_name="eye")
        self._menu_action(m_edit, "清除选择", lambda: self.op_select([]))
        m_edit.addSeparator()
        self._menu_action(m_edit, "添加原子…", lambda: self._open_dialog(D.AddAtomDialog, require_doc=True), icon_name="plus")
        self._menu_action(m_edit, "修改原子 / 元素…", lambda: self._open_dialog(D.ModifyAtomsDialog, require_doc=True), icon_name="pencil")
        self._menu_action(m_edit, "删除原子…", lambda: self._open_dialog(D.DeleteAtomsDialog, require_doc=True), icon_name="trash")
        m_edit.addSeparator()
        self._menu_action(m_edit, "固定 / 取消固定原子…", lambda: self._open_dialog(D.FixDialog, require_doc=True), icon_name="pin")
        self._menu_action(m_edit, "切分原子…", lambda: self._open_dialog(D.SplitDialog, require_doc=True), icon_name="scissors")
        m_edit.addSeparator()
        self._menu_action(m_edit, "平移结构 / 原子…", lambda: self._open_dialog(D.TranslateDialog, require_doc=True), icon_name="move")
        self._menu_action(m_edit, "旋转结构 / 原子…", lambda: self._open_dialog(D.RotateDialog, require_doc=True), icon_name="rotate")

        m_build = _submenu("构建")
        self._menu_action(m_build, "切晶面（Cleave Surface）…", lambda: self._open_dialog(D.SurfaceDialog, require_doc=True), icon_name="layers")
        self._menu_action(m_build, "构建超胞…", lambda: self._open_dialog(D.SupercellDialog, require_doc=True), icon_name="grid")
        m_build.addSeparator()
        self._menu_action(m_build, "修改晶格参数…", lambda: self._open_dialog(D.LatticeParamsDialog, require_doc=True), icon_name="sliders")
        self._menu_action(m_build, "重定义晶格矢量…", lambda: self._open_dialog(D.RedefineLatticeDialog, require_doc=True), icon_name="hexagon")
        self._menu_action(m_build, "翻转真空层…", lambda: self._open_dialog(D.FlipVacuumDialog, require_doc=True), icon_name="flip")
        self._menu_action(m_build, "居中 / 设置真空层…", lambda: self._open_dialog(D.CenterSlabDialog, require_doc=True), icon_name="move")
        self._menu_action(m_build, "标准表面取向（c→+Z，b→+Y）", self.action_orient_standard, icon_name="rotate")
        m_build.addSeparator()
        self._menu_action(m_build, "生成分子…", lambda: self._open_dialog(D.MoleculeDialog, require_doc=False), icon_name="flask")
        self._menu_action(m_build, "添加吸附物…", lambda: self._open_dialog(D.AdsorbDialog, require_doc=True), icon_name="molecule")
        self._menu_action(m_build, "查看吸附位点…", self.action_show_sites, icon_name="eye")
        m_build.addSeparator()
        self._menu_action(m_build, "构建异质结（直接堆叠）…", lambda: self._open_dialog(D.HeteroStackDialog, require_doc=False), icon_name="layers")
        self._menu_action(m_build, "晶格匹配与异质结构建…", self.action_lattice_match, icon_name="search")
        m_build.addSeparator()
        self._menu_action(m_build, "NEB 插点…", lambda: self._open_dialog(D.NebDialog, require_doc=False), icon_name="transition")
        self._menu_action(m_build, "写出 NEB 图像…", self.action_write_neb, icon_name="download")
        m_build.addSeparator()
        self._menu_action(m_build, "显式水盒子…", lambda: self._open_dialog(D.WaterDialog, require_doc=False), icon_name="water")
        m_build.addSeparator()
        self._menu_action(m_build, "模型审查（成键 / 位点 / 间距）…", self.action_audit_model, icon_name="circle-dot")

        m_agent = _submenu("智能体")
        self._menu_action(m_agent, "构建路径结构（路径智能体）…", self.action_path_agent, icon_name="folder-open")
        self._menu_action(m_agent, "模型审查（成键 / 位点 / 间距）…", self.action_audit_model, icon_name="circle-dot")
        m_agent.addSeparator()
        self._menu_action(m_agent, "计划模式（只读规划 + 流程图；确认后自动执行）", lambda: self._set_chat_mode("plan"), icon_name="layers")
        self._menu_action(m_agent, "执行模式（建模 / 模型审查 / 路径构建）", lambda: self._set_chat_mode("execute"), icon_name="play")

        m_view = _submenu("视图")
        self._menu_action(m_view, "重置视角", lambda: self.viewer._run("window.CatViewer && CatViewer.reset()"), icon_name="rotate")
        self._menu_action(m_view, "保存 3D 截图", lambda: self.viewer._on_screenshot(), icon_name="camera")
        m_view.addSeparator()
        self._menu_action(m_view, "显示 / 隐藏晶胞", lambda: self._toggle_viewer_button(self.viewer._cell_btn), icon_name="cube")
        self._menu_action(m_view, "显示元素标签", lambda: self._toggle_viewer_button(self.viewer._labels_btn), icon_name="tag")
        self._menu_action(m_view, "高亮固定原子", lambda: self._toggle_viewer_button(self.viewer._fixed_btn), icon_name="pin")
        self._menu_action(m_view, "显示周期镜像原子", lambda: self._toggle_viewer_button(self.viewer._periodic_btn), icon_name="eye")
        self._menu_action(m_view, "测距模式", lambda: self._toggle_viewer_button(self.viewer._measure_btn), icon_name="ruler")
        m_view.addSeparator()
        self._menu_action(m_view, "重置页面布局比例（左 20% / 中 44% / 右 36%）", self._reset_splitter_layout, icon_name="grid")
        self._menu_action(m_view, "展开 / 收起左侧面板（文件 / 会话）", self._toggle_file_panel)
        self._menu_action(m_view, "展开 / 收起右侧面板", self._toggle_right_panel)

        m_help = _submenu("帮助")
        self._menu_action(m_help, "快速上手 / 离线命令示例", self.action_help, icon_name="circle-help")
        self._menu_action(m_help, "模型服务设置…", self.open_settings, icon_name="settings")
        self._menu_action(m_help, "关于", self.action_about, icon_name="info")
        self._submenus_map = {title: submenu for title, submenu in self._submenus}

    def _wire(self) -> None:
        self.file_panel.open_requested.connect(self._open_path_safe)
        self.file_panel.file_activated.connect(self._handle_workspace_file)
        self.file_panel.workspace_changed.connect(self.set_workspace)
        self.viewer.picked.connect(self._on_viewer_picked)
        self.viewer.notify.connect(lambda text, kind: self.toast.show_message(text, kind))
        self.viewer.frame_changed.connect(self._on_frame_changed)
        self.doc_tabs.currentChanged.connect(self._on_tab_changed)
        self.doc_tabs.tabCloseRequested.connect(self._on_tab_close)
        self.session_panel.selected.connect(self._on_session_selected)
        self.session_panel.new_requested.connect(self._on_new_session)
        self.session_panel.rename_requested.connect(self._on_rename_session)
        self.session_panel.delete_requested.connect(self._on_delete_session)
        self.session_panel.search_changed.connect(self._on_session_search)

    def _apply_initial_state(self) -> None:
        ui = self.settings.get("ui") or {}
        self.viewer.apply_preferences(
            ui.get("style", "ballstick"), bool(ui.get("show_cell", True)), bool(ui.get("show_labels", False)),
            bool(ui.get("periodic_images", True)),
        )
        self._ws_btn.setText(" " + self.workspace_dir.name + " ")
        self._ws_btn.setToolTip(f"当前工作区：{self.workspace_dir}\n点击切换工作区目录")
        self._status_model.setText(self._model_status_text())
        self.chat_panel.refresh_model_status()
        self.refresh_all(force=True)

    def _toggle_viewer_button(self, button: QPushButton) -> None:
        button.setChecked(not button.isChecked())

    def _toggle_file_panel(self) -> None:
        self._left_card.setVisible(not self._left_card.isVisible())

    def _toggle_right_panel(self) -> None:
        self._right_card.setVisible(not self._right_card.isVisible())

    # ======================================================================
    # 文档与刷新
    # ======================================================================
    def active_doc(self) -> Document | None:
        if 0 <= self._active < len(self.docs):
            return self.docs[self._active]
        return None

    def require_doc(self) -> Document:
        doc = self.active_doc()
        if doc is None:
            raise ValueError("当前没有打开的结构文档，请先打开文件或构建结构")
        return doc

    def require_atoms(self) -> Atoms:
        return self.displayed_atoms(self.require_doc())

    @staticmethod
    def displayed_atoms(doc: Document) -> Atoms:
        if doc.frames and 0 <= doc.frame_index < len(doc.frames):
            return doc.frames[doc.frame_index]
        return doc.atoms

    def _unique_title(self, base: str) -> str:
        base = (base or "未命名").strip()
        existing = {doc.title for doc in self.docs}
        if base not in existing:
            return base
        for i in range(2, 999):
            candidate = f"{base} ({i})"
            if candidate not in existing:
                return candidate
        return base + " *"

    @staticmethod
    def _adsorbate_meta_snapshot(doc: Document) -> dict[str, Any]:
        """记录当前文档吸附物元数据（用于撤销/重做时与被替换的旧元数据同步恢复）。"""
        snap: dict[str, Any] = {}
        for key in ("adsorbate", "adsorbates"):
            if key in doc.meta:
                snap[key] = copy.deepcopy(doc.meta.get(key))
        return snap

    @staticmethod
    def _restore_adsorbate_meta(doc: Document, snap: dict[str, Any] | None) -> None:
        doc.meta.pop("adsorbate", None)
        doc.meta.pop("adsorbates", None)
        for key, value in (snap or {}).items():
            if key in ("adsorbate", "adsorbates"):
                doc.meta[key] = copy.deepcopy(value)

    def push_undo(self, doc: Document, label: str) -> None:
        doc.undo.append((copy_atoms(self.displayed_atoms(doc)), label, self._adsorbate_meta_snapshot(doc)))
        if len(doc.undo) > 60:
            doc.undo = doc.undo[-60:]
        doc.redo.clear()

    def replace_active_atoms(self, atoms: Atoms, label: str = "", undo: bool = True, keep_view: bool = True,
                             clear_selection: bool = True, keep_adsorbate_meta: bool = False) -> None:
        doc = self.require_doc()
        if undo:
            self.push_undo(doc, label or "编辑")
        doc.atoms = copy_atoms(atoms)
        doc.frames = []
        doc.frame_index = 0
        doc.dirty = True
        if not keep_adsorbate_meta:
            # 原子数/序号/几何发生变化后，旧的吸附物元数据可能失效（审查时仍可按连通性推断）
            doc.meta.pop("adsorbate", None)
            doc.meta.pop("adsorbates", None)
        if clear_selection:
            self.selection = []
        self.refresh_all(keep_view=keep_view)

    def new_document(self, atoms: Atoms, title: str, path: str | None = None, dirty: bool = True,
                     kind: str = "structure", frames: list[Atoms] | None = None,
                     meta: dict[str, Any] | None = None, switch: bool = True) -> Document:
        doc = Document(
            title=self._unique_title(title), atoms=copy_atoms(atoms), path=path, dirty=dirty, kind=kind,
            frames=list(frames) if frames else [], frame_index=0, meta=dict(meta or {}),
        )
        self.docs.append(doc)
        if switch:
            self._active = len(self.docs) - 1
            self.selection = []
            self.refresh_all(force=True, keep_view=False)
        else:
            self._refresh_tabs()
        return doc

    def _add_document_silent(self, doc: Document) -> None:
        self.docs.append(doc)

    def set_active(self, index: int) -> None:
        if not (0 <= index < len(self.docs)):
            return
        self._active = index
        self.selection = []
        self.refresh_all(force=True, keep_view=False)
        if self.doc_tabs.currentIndex() != index:
            self.doc_tabs.blockSignals(True)
            self.doc_tabs.setCurrentIndex(index)
            self.doc_tabs.blockSignals(False)

    def _on_tab_changed(self, index: int) -> None:
        if 0 <= index < len(self.docs) and index != self._active:
            self.set_active(index)

    def _on_tab_close(self, index: int) -> None:
        self.close_doc(index)

    def close_doc(self, index: int) -> None:
        if not (0 <= index < len(self.docs)):
            return
        doc = self.docs[index]
        if doc.dirty:
            if not AlertSheet.ask(
                self, "关闭文档", f"文档「{doc.title}」尚未保存，确定要关闭吗？",
                confirm_text="关闭", cancel_text="取消", danger=True, icon_name="trash",
            ):
                return
        self.docs.pop(index)
        if not self.docs:
            self._active = -1
            self.selection = []
            self.refresh_all(force=True)
            return
        if index < self._active:
            self._active -= 1
        elif index == self._active:
            self._active = min(index, len(self.docs) - 1)
        self.selection = []
        self.refresh_all(force=True, keep_view=False)

    def _remove_docs(self, indices: list[int]) -> list[str]:
        """按 0-based 下标关闭文档标签页（无确认弹窗，供智能体工具与界面确认后调用），返回被关闭的标题列表。"""
        targets = sorted({int(i) for i in indices if 0 <= int(i) < len(self.docs)}, reverse=True)
        if not targets:
            return []
        active_doc_obj = self.active_doc()
        old_active = self._active
        removed = [self.docs[i].title for i in sorted(targets)]
        closed_active = old_active in targets
        for i in targets:
            self.docs.pop(i)
        if not self.docs:
            self._active = -1
        elif closed_active:
            self._active = min(old_active, len(self.docs) - 1)
        else:
            new_active = next((i for i, d in enumerate(self.docs) if d is active_doc_obj), None)
            self._active = new_active if new_active is not None else min(old_active, len(self.docs) - 1)
        self.selection = []
        self.last_matches = None
        self._refresh_tabs()
        self.refresh_all(force=True, keep_view=False)
        return removed

    def op_close_documents(
        self,
        indices: Any = None,
        titles: Any = None,
        keep_current: bool = False,
        close_current: bool = False,
        close_all: bool = False,
    ) -> str:
        """关闭一个或多个文档标签页（智能体工具 close_document 的后端实现）。"""
        docs = list(self.docs)
        if not docs:
            return "当前没有打开的文档标签页"
        n = len(docs)
        targets: set[int] = set()
        unmatched: list[str] = []
        if close_all:
            targets.update(range(n))
        elif keep_current:
            targets.update(i for i in range(n) if i != self._active)
        else:
            index_list = indices if isinstance(indices, (list, tuple)) else ([indices] if indices is not None else [])
            for value in index_list:
                try:
                    idx = int(value) - 1
                except (TypeError, ValueError):
                    unmatched.append(str(value))
                    continue
                if 0 <= idx < n:
                    targets.add(idx)
                else:
                    unmatched.append(f"序号 {value}")
            title_list = titles if isinstance(titles, (list, tuple)) else ([titles] if titles is not None else [])
            for raw_title in title_list:
                text = str(raw_title or "").strip()
                if not text:
                    continue
                matches = [i for i, d in enumerate(docs) if d.title == text]
                if not matches:
                    matches = [i for i, d in enumerate(docs) if d.title.lower().startswith(text.lower())]
                if matches:
                    targets.add(matches[0])
                else:
                    unmatched.append(text)
            if close_current or (not targets and not index_list and not title_list):
                if 0 <= self._active < n:
                    targets.add(self._active)
        if not targets:
            msg = "没有匹配到要关闭的文档标签页"
            if unmatched:
                msg += f"（未匹配：{'、'.join(unmatched[:8])}）"
            raise ValueError(msg + "；可用 list_docs 查看当前打开的文档序号与标题")
        removed = self._remove_docs(sorted(targets))
        active = self.active_doc()
        msg = f"已关闭 {len(removed)} 个文档标签页：{'、'.join(removed[:10])}" + ("…" if len(removed) > 10 else "")
        msg += f"；剩余 {len(self.docs)} 个文档"
        if active is not None:
            msg += f"，当前活动：{active.title}"
        else:
            msg += "，当前没有活动文档"
        if unmatched:
            msg += f"（未匹配：{'、'.join(unmatched[:6])}）"
        return msg

    def _refresh_tabs(self) -> None:
        self.doc_tabs.blockSignals(True)
        while self.doc_tabs.count() > 0:
            self.doc_tabs.removeTab(0)
        doc_count = len(self.docs)
        many_docs = doc_count > 4
        for i, doc in enumerate(self.docs):
            prefix = "● " if doc.dirty else ""
            suffix = f"  [{len(doc.frames)}帧]" if doc.frames else ""
            if doc_count > 7:
                # 页面很多时高度缩略为“序号 (+ 未保存标记)”，完整标题见悬停提示与「页面 ▾」菜单
                label = f"{i + 1}{'●' if doc.dirty else ''}"
            elif many_docs:
                label = f"{i + 1}· {prefix}{doc.title}{suffix}"
            else:
                label = f"{prefix}{doc.title}{suffix}"
            self.doc_tabs.addTab(label)
            self.doc_tabs.setTabToolTip(
                i, f"{doc.title}{'（未保存）' if doc.dirty else ''}" + (f" [{len(doc.frames)}帧]" if doc.frames else "")
                + f"\n第 {i + 1} / {doc_count} 个页面 · 点击切换；可用右侧「页面 ▾」选择 / 关闭页面"
            )
        if 0 <= self._active < self.doc_tabs.count():
            self.doc_tabs.setCurrentIndex(self._active)
        self.doc_tabs.blockSignals(False)
        self.doc_tabs.updateGeometry()
        has_docs = bool(self.docs)
        if hasattr(self, "_tab_row"):
            self._tab_row.setVisible(has_docs)
        if has_docs:
            self.doc_tabs.setVisible(not self._tabs_collapsed)
            self._tabs_menu_btn.setVisible(not self._tabs_collapsed)
            self._tabs_collapsed_chip.setVisible(self._tabs_collapsed)
            active = self.active_doc()
            title = active.title if active is not None else "未命名"
            if len(title) > 26:
                title = title[:24] + "…"
            self._tabs_collapsed_chip.setText(f"▾ {self._active + 1}/{len(self.docs)} · {title}")
            self._tabs_collapsed_chip.setToolTip(f"当前页面：{active.title if active else ''}\n点击选择页面或关闭页面（标签栏已折叠）")
            self._tabs_menu_btn.setText(f" 页面 {len(self.docs)} ▾")
            self._tabs_fold_btn.setText("展开" if self._tabs_collapsed else "折叠")
            self._tabs_fold_btn.setToolTip("展开文档标签栏" if self._tabs_collapsed else "折叠文档标签栏（只保留当前页面入口）")
        else:
            self.doc_tabs.setVisible(False)

    def _toggle_tabs_collapsed(self) -> None:
        if not self.docs:
            return
        self._tabs_collapsed = not self._tabs_collapsed
        self._refresh_tabs()

    def _activate_doc_index(self, index: int) -> None:
        if 0 <= index < len(self.docs) and index != self._active:
            self.set_active(index)

    def _close_indices_ui(self, indices: list[int]) -> None:
        targets = sorted({int(i) for i in indices if 0 <= int(i) < len(self.docs)}, reverse=True)
        if not targets:
            return
        dirty = sum(1 for i in targets if self.docs[i].dirty)
        if dirty:
            if not AlertSheet.ask(
                self, "关闭页面",
                f"将关闭 {len(targets)} 个页面，其中 {dirty} 个尚未保存，确定要关闭吗？",
                confirm_text="关闭", cancel_text="取消", danger=True, icon_name="trash",
            ):
                return
        self._remove_docs(targets)

    def _on_pages_menu_action(self, action) -> None:
        if action is None:
            return
        kind = str(action.data() or "")
        if kind == "close_current":
            if 0 <= self._active < len(self.docs):
                self._close_indices_ui([self._active])
        elif kind == "close_others":
            self._close_indices_ui([i for i in range(len(self.docs)) if i != self._active])
        elif kind == "close_all":
            self._close_indices_ui(list(range(len(self.docs))))
        elif kind == "activate":
            pass

    def _show_pages_menu(self) -> None:
        if not self.docs:
            return
        menu = polish_round_menu(QMenu(self))
        for i, doc in enumerate(self.docs):
            prefix = "● " if doc.dirty else ""
            suffix = f"  [{len(doc.frames)}帧]" if doc.frames else ""
            action = QAction(f"{i + 1}. {prefix}{doc.title}{suffix}", menu)
            action.setCheckable(True)
            action.setChecked(i == self._active)
            action.setToolTip(doc.path or doc.title)
            action.triggered.connect(lambda checked=False, idx=i: self._activate_doc_index(idx))
            menu.addAction(action)
        menu.addSeparator()
        act_cur = QAction("关闭当前页面", menu)
        act_cur.setEnabled(0 <= self._active < len(self.docs))
        act_cur.triggered.connect(lambda: self._close_indices_ui([self._active]))
        menu.addAction(act_cur)
        act_others = QAction("关闭其他全部页面", menu)
        act_others.setEnabled(len(self.docs) > 1)
        act_others.triggered.connect(lambda: self._close_indices_ui([i for i in range(len(self.docs)) if i != self._active]))
        menu.addAction(act_others)
        act_all = QAction("关闭全部页面", menu)
        act_all.setEnabled(bool(self.docs))
        act_all.triggered.connect(lambda: self._close_indices_ui(list(range(len(self.docs)))))
        menu.addAction(act_all)
        anchor = self._tabs_collapsed_chip if self._tabs_collapsed else self._tabs_menu_btn
        menu.exec(anchor.mapToGlobal(QPoint(0, anchor.height() + 5)))

    def _viewer_payload(self, doc: Document) -> dict[str, Any]:
        atoms = self.displayed_atoms(doc)
        symbols = atoms.get_chemical_symbols()
        elements: dict[str, int] = {}
        for s in symbols:
            elements[s] = elements.get(s, 0) + 1
        mask = fixed_mask(atoms)
        fixed = [int(i) for i in np.flatnonzero(mask)]
        valid = has_valid_cell(atoms)
        cif = atoms_to_cif(atoms) if valid else ""
        xyz = atoms_to_xyz(atoms)
        meta_parts = [f"{len(atoms)} 原子 · {full_formula(symbols)}"]
        if valid:
            lat = structure.lattice_parameters(atoms)
            meta_parts.append(f"a={lat['a']:.2f} b={lat['b']:.2f} c={lat['c']:.2f} Å")
        if fixed:
            meta_parts.append(f"固定 {len(fixed)}")
        if doc.frames:
            meta_parts.append(f"NEB 帧 {doc.frame_index + 1}/{len(doc.frames)}")
        if doc.path:
            path_obj = Path(doc.path)
            try:
                meta_parts.append(str(path_obj.relative_to(self.workspace_dir)).replace("\\", "/"))
            except Exception:
                meta_parts.append(path_obj.name)
        else:
            meta_parts.append("未保存")
        return {
            "name": doc.title + (" ●" if doc.dirty else ""),
            "meta": " · ".join(meta_parts),
            "cif": cif,
            "xyz": xyz,
            "hasCell": valid,
            "atoms": len(atoms),
            "elements": elements,
            "pbc": bool(any(atoms.pbc)),
            "fixed": fixed,
        }

    def refresh_all(self, keep_view: bool = False, force: bool = False) -> None:
        doc = self.active_doc()
        self._refresh_tabs()
        if doc is None:
            self.viewer.clear()
            self.viewer.set_frames(0, 0)
            self._last_view_doc_id = None
            self._status_info.setText("就绪：从顶部「构建」菜单或右侧智能体开始建模，也可在左侧打开工作区结构文件")
            self.setWindowTitle(__app_name__)
            return
        atoms = self.displayed_atoms(doc)
        payload = self._viewer_payload(doc)
        keep = bool(keep_view and self._last_view_doc_id == id(doc) and not force)
        self.viewer.set_structure(payload, keep_view=keep)
        self._last_view_doc_id = id(doc)
        self.viewer.set_frames(len(doc.frames), doc.frame_index)
        self.viewer.set_selection(self.selection)
        self._status_info.setText(self._doc_summary_text(doc))
        self._status_model.setText(self._model_status_text())
        self.setWindowTitle(f"{doc.title}{' ●' if doc.dirty else ''} — {__app_name__}")

    def _doc_summary_text(self, doc: Document) -> str:
        atoms = self.displayed_atoms(doc)
        symbols = atoms.get_chemical_symbols()
        parts = [doc.title, f"{len(atoms)} 原子", short_formula(symbols) or "-"]
        if has_valid_cell(atoms):
            lat = structure.lattice_parameters(atoms)
            parts.append(f"a={lat['a']:.3f} b={lat['b']:.3f} c={lat['c']:.3f} Å")
        fixed = int(fixed_mask(atoms).sum())
        if fixed:
            parts.append(f"固定 {fixed}")
        if not doc.path:
            parts.append("未保存")
        if self.selection:
            parts.append(f"选中 {len(self.selection)}")
        return "  ·  ".join(parts)

    def _model_status_text(self) -> str:
        llm = self.settings.get("llm") or {}
        if llm.get("base_url") and llm.get("model"):
            return f"LLM: {llm.get('model')}  ·  工作区: {self.workspace_dir}"
        return f"离线命令模式  ·  工作区: {self.workspace_dir}"

    def _done(self, message: str, kind: str = "success") -> str:
        self.toast.show_message(message, kind)
        return message

    # ======================================================================
    # 菜单/工具栏动作
    # ======================================================================
    def action_open(self) -> None:
        start = str(self.workspace_dir)
        if self.active_doc() and self.active_doc().path:
            start = str(Path(self.active_doc().path).parent)
        paths, _ = QFileDialog.getOpenFileNames(
            self, "打开结构文件", start,
            "结构文件 (*.vasp *.cif *.mcif *.poscar *.xyz *.extxyz *.xsd *.xsf *.pdb POSCAR* CONTCAR*);;所有文件 (*)",
        )
        for path in paths:
            self._open_path_safe(path)

    def _open_path_safe(self, path: str) -> None:
        try:
            self.op_open(path)
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"打开失败：{exc}", "error", 5200)

    def _handle_workspace_file(self, path: str) -> None:
        """文件树双击/右键非结构文件：图像打开图片查看器，文本结果在应用内预览，其它文件在资源管理器中定位。"""
        try:
            target = Path(str(path))
            if not target.is_file():
                self.toast.show_message(f"文件不存在：{path}", "warning")
                return
            suffix = target.suffix.lower()
            name_u = target.name.upper()
            if suffix in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".svg"):
                from .image_viewer import open_image_viewer  # noqa: PLC0415

                open_image_viewer(self, str(target), title=target.name)
                return
            text_names = {
                "OSZICAR", "OUTCAR", "XDATCAR", "FREQ_RESULTS", "ZPE-TS.DAT", "VIB_SUMMARY.TXT",
                "NEB_RESULTS", "INCAR", "KPOINTS", "README", "README.MD", "README.TXT",
            }
            text_exts = {
                ".log", ".txt", ".md", ".dat", ".out", ".csv", ".tsv", ".json", ".py",
                ".ini", ".sh", ".bat", ".yaml", ".yml", ".cfg", ".conf",
            }
            if name_u in text_names or suffix in text_exts:
                self._preview_text_file(target)
                return
            self._reveal_in_explorer(target)
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"打开文件失败：{exc}", "error", 4800)

    def _preview_text_file(self, target: Path) -> None:
        try:
            size = int(target.stat().st_size)
        except OSError:
            size = 0
        limit = 200_000
        if size <= limit * 4:
            text = target.read_text(encoding="utf-8", errors="replace")
        else:
            try:
                with target.open("rb") as f:
                    head = f.read(limit * 2).decode("utf-8", errors="replace")
                    f.seek(max(0, size - limit * 2))
                    tail = f.read(limit * 2).decode("utf-8", errors="replace")
                text = head[:limit] + "\n\n…（文件较大，中间部分已截断；完整内容请查看原文件）…\n\n" + tail[-limit:]
            except Exception:
                text = target.read_text(encoding="utf-8", errors="replace")
        if len(text) > int(limit * 1.2):
            keep_head = int(limit * 0.6)
            keep_tail = int(limit * 0.4)
            text = text[:keep_head] + "\n\n…（预览已截断，完整内容请查看原文件）…\n\n" + text[-keep_tail:]
        size_text = (f"{size / (1024 * 1024):.1f} MB" if size >= 1024 * 1024 else
                     (f"{size / 1024:.1f} KB" if size >= 1024 else f"{size} B"))
        self._show_text_dialog(f"{target.name} · 文本预览（{size_text}）", text, width=920, height=660)

    def _reveal_in_explorer(self, target: Path) -> None:
        try:
            import os as _os  # noqa: PLC0415
            import subprocess as _subprocess  # noqa: PLC0415

            if _os.name == "nt":
                _subprocess.Popen(["explorer", "/select,", str(target)])
            else:
                from PySide6.QtCore import QUrl  # noqa: PLC0415
                from PySide6.QtGui import QDesktopServices  # noqa: PLC0415

                QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.parent)))
            self.toast.show_message(f"已定位文件：{target.name}", "info", 2200)
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"无法打开该文件：{target}（{exc}）", "error", 4500)

    def action_save(self) -> None:
        try:
            self.op_save()
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"保存失败：{exc}", "error", 5200)

    def action_save_as(self) -> None:
        doc = self.active_doc()
        if doc is None:
            self.toast.show_message("当前没有打开的文档", "warning")
            return
        start_dir = str(Path(doc.path).parent) if doc.path else str(self.workspace_dir)
        suggested = str(Path(start_dir) / (doc.title.replace("/", "_").replace(":", "_") + ".vasp"))
        path, selected_filter = QFileDialog.getSaveFileName(
            self, "另存为", suggested,
            "VASP POSCAR (*.vasp);;CIF 结构 (*.cif);;XYZ 坐标 (*.xyz);;所有文件 (*)",
        )
        if not path:
            return
        try:
            fmt = None
            if selected_filter.startswith("CIF") and not path.lower().endswith((".cif", ".mcif")):
                path += ".cif"
            elif selected_filter.startswith("XYZ") and not path.lower().endswith(".xyz"):
                path += ".xyz"
            elif selected_filter.startswith("VASP") and not path.lower().endswith((".vasp", ".poscar", ".contcar")):
                path += ".vasp"
            self.op_save(path)
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"保存失败：{exc}", "error", 5200)

    def action_undo(self) -> None:
        try:
            self.undo()
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(str(exc), "warning")

    def action_redo(self) -> None:
        try:
            self.redo()
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(str(exc), "warning")

    def action_close_doc(self) -> None:
        if self.active_doc() is not None:
            self.close_doc(self._active)

    def action_orient(self) -> None:
        try:
            self.op_orient_standard()
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"取向失败：{exc}", "error", 5000)

    def action_show_sites(self) -> None:
        try:
            atoms = self.require_atoms()
            sites = self.op_find_sites("all")
            lines = [f"当前表面共识别 {len(sites)} 个高对称吸附位点（位点序号按类型分别从 1 开始）："]
            counts: dict[str, int] = {}
            for s in sites:
                counts[s["label"]] = counts.get(s["label"], 0) + 1
            lines.append("统计：" + "，".join(f"{k} × {v}" for k, v in counts.items()))
            lines.append("")
            counter: dict[str, int] = {}
            for s in sites:
                counter[s["label"]] = counter.get(s["label"], 0) + 1
                pos = s["position"]
                lines.append(
                    f"  {s['label']:<8} #{counter[s['label']]:<3} frac=({s['frac'][0]:.4f}, {s['frac'][1]:.4f})  "
                    f"pos=({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})  配位 {s['coordination']}"
                )
            self._show_text_dialog("吸附位点（Adsorption Sites）", "\n".join(lines))
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"无法识别吸附位点：{exc}", "error", 5000)

    def action_write_neb(self) -> None:
        doc = self.active_doc()
        if doc is None or not doc.frames:
            self.toast.show_message("当前文档不包含 NEB 插点帧，请先生成 NEB 插点", "warning")
            return
        try:
            paths = self.op_write_neb("NEB_images")
            self.toast.show_message(f"已写出 {len(paths)} 帧到 {paths[0].parent.parent}", "success", 5000)
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"写出失败：{exc}", "error", 5000)

    def action_lattice_match(self) -> None:
        try:
            dialog = D.LatticeMatchDialog(self)
            dialog.exec()
            self.refresh_all(keep_view=True)
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"无法打开晶格匹配：{exc}", "error", 5000)

    def action_orient_standard(self) -> None:
        if self.active_doc() is None:
            self.toast.show_message("请先打开结构文件或生成结构文档", "warning")
            return
        try:
            msg = self.op_orient_standard()
            self.toast.show_message(msg or "已旋转到标准表面取向", "success")
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"标准取向失败：{exc}", "error", 5000)

    def audit_current_model(self) -> dict[str, Any]:
        """对当前活动文档执行模型合理性审查（成键 / 位点 / 间距 / 约束 / 真空 / 固定原子）。"""
        doc = self.active_doc()
        if doc is None:
            raise ValueError("当前没有打开的结构文档，请先打开文件或构建结构")
        atoms = self.displayed_atoms(doc)
        meta = dict(doc.meta or {})
        meta.setdefault("kind", doc.kind)
        return model_audit.audit_structure(atoms, meta=meta)

    def action_audit_model(self) -> None:
        if self.active_doc() is None:
            self.toast.show_message("请先打开结构文件或生成结构文档", "warning")
            return
        try:
            report = self.audit_current_model()
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"模型审查失败：{exc}", "error", 5000)
            return
        verdict = report.get("verdict")
        kind = "success" if verdict == "ok" else ("warning" if verdict == "warn" else "error")
        summary = {"ok": "审查通过，未发现明显问题", "warn": f"审查完成：{len(report.get('warnings') or [])} 项提示", "fail": f"审查发现问题：{len(report.get('errors') or [])} 项"}.get(verdict, "审查完成")
        self.toast.show_message(summary, kind, 2400)
        self._show_markdown_dialog("模型审查（合理性检查）", report.get("markdown") or "", width=800, height=700)

    def action_path_agent(self) -> None:
        """构建路径结构（路径智能体）：参考 Sci-Circle「创建路径结构」，在根目录生成 task-files/ 计算路径（不创建 0.model/，不使用 1.job/）。"""
        from .path_agent_dialog import PathAgentDialog

        dialog = PathAgentDialog(self, self)
        # 弹窗运行期间每创建一个目录就立即刷新左侧目录树（无需等弹窗关闭或手动刷新）
        dialog.workspace_changed.connect(self.refresh_workspace_files)
        dialog.exec()
        self.refresh_workspace_files()
        info = dialog.result_info or {}
        created = info.get("created") or []
        if created:
            self.toast.show_message(f"构建路径结构：已创建 {len(created)} 个新目录（{info.get('root', '')}）", "success", 3500)

    def _set_chat_mode(self, mode: str) -> None:
        """切换执行 / 计划模式并聚焦输入框。"""
        if not self._right_card.isVisible():
            self._right_card.setVisible(True)
        self.chat_panel.set_mode(mode, announce=True)
        self.chat_panel.input.setFocus()

    def _show_markdown_dialog(self, title: str, markdown: str, width: int = 800, height: int = 620, icon_name: str = "circle-dot") -> None:
        dialog = SheetDialog(self, margins=14, radius=22)
        dialog.setWindowTitle(title)
        dialog.setMinimumWidth(680)
        dialog.resize(width, height)
        header = DragArea(dialog)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(10)
        badge = QLabel()
        badge.setPixmap(icons.pixmap(icon_name, COLORS["accent_hover"], 20))
        badge.setFixedSize(34, 34)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(f"background: {COLORS['accent_soft']}; border-radius: 11px;")
        hl.addWidget(badge)
        label = QLabel(title)
        label.setObjectName("DialogTitle")
        hl.addWidget(label, 1)
        make_passthrough(badge, label)
        dialog.root.addWidget(header)
        view = QTextBrowser()
        view.setOpenExternalLinks(True)
        view.setFrameShape(QFrame.Shape.NoFrame)
        view.setHtml(
            f"<html><body style='color:{COLORS['text']}; font-family:\'{font_family()}\'; font-size:12.5px; line-height:150%;'>"
            + md_to_html(markdown) + "</body></html>"
        )
        view.setStyleSheet(
            f"QTextBrowser {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border']};"
            f" border-radius: 14px; padding: 10px 12px; color: {COLORS['text']}; font-size: 12.5px; }}"
        )
        dialog.root.addWidget(view, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        close_btn = QPushButton("关闭")
        close_btn.setProperty("variant", "primary")
        close_btn.setMinimumWidth(92)
        close_btn.clicked.connect(dialog.accept)
        row.addWidget(close_btn)
        dialog.root.addLayout(row)
        dialog.exec()

    def action_export_session(self) -> None:
        """导出当前会话为可读 Markdown 报告或 JSON 数据（含用户/助手消息、流程图、工具调用结果、思考过程）。"""
        try:
            data = self.chat_panel.export_session()
            cid = str(data.get("id") or self._current_session_id or "")
            existing = sessions.load_session(cid) if cid else {}
            existing = existing if isinstance(existing, dict) else {}
            now = time.time()
            export_data = {**existing, **data, "id": cid or data.get("id"), "created_at": existing.get("created_at") or now, "updated_at": now}
            title = str(export_data.get("title") or "会话").strip() or "会话"
            safe = re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_")[:40] or "session"
            start_dir = str((self.settings.get("ui") or {}).get("last_dir") or self.workspace_dir)
            default = Path(start_dir) / f"{safe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            path, selected = QFileDialog.getSaveFileName(
                self, "导出当前会话", str(default), "Markdown 文档 (*.md);;JSON 会话数据 (*.json)",
            )
            if not path:
                return
            target = Path(path)
            if "JSON" in (selected or ""):
                if target.suffix.lower() != ".json":
                    target = target.with_suffix(".json")
                text = sessions.export_session_json(export_data)
            else:
                if target.suffix.lower() not in (".md", ".markdown"):
                    target = target.with_suffix(".md")
                text = sessions.export_session_markdown(export_data)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
            self.settings.setdefault("ui", {})["last_dir"] = str(target.parent)
            save_settings(self.settings)
            self.toast.show_message(f"会话已导出：{target}", "success", 4200)
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"导出会话失败：{exc}", "error", 5200)

    def action_help(self) -> None:
        text = (
            "【自然语言建模智能体】\n在右侧「智能体」输入框直接用中文描述建模目标，例如：\n"
            "  · 从 MP-CIF 取 Cu 体相，切 Cu(111) 面，厚度 8 Å，真空 18 Å，4×4 超胞，固定底部 2 层\n"
            "  · 在 fcc 第 1 个位点加 CO，高度 1.8 Å，然后审查模型并保存到 task-files/Cu111/ads_CO/relax/POSCAR\n"
            "  · 测量第 1、2 个原子距离或第 1–3 个原子键角；分析当前结构成键/配位数/对称性\n"
            "  · 枚举当前 Cu(111) 表面的不等效吸附位点（top/bridge/fcc/hcp），对 COOH 遍历单位点与多位点吸附构型并去重\n"
            "  · 对候选吸附结构做空间拓扑校验，查找键长/键角/成键/穿入表面等问题并归并近似重复构型\n"
            "  · 晶格匹配 UP.vasp DN.vasp，再用第 1 个匹配构建异质结\n"
            "  · 计算路径：Cu111 表面吸附 CO、COOH，创建 relax 与 freq 目录并核验\n\n"
            "【建模与审查工具（专注建模 + 数据检索/格式转换 + CHGNet 弛豫/单点能 + 非晶构建 + 吸附构型构建）】\n"
            "右侧对话由统一主控建模智能体处理全部任务：MP-CIF 本地离线库检索与导入晶体 CIF、COD 在线检索（qiserver.ugr.es/cod，cod_search → cod_import_cif，"
            "用于寻找 MP 库找不到的 CIF）、本地补充结构库（data/CoRE-COFs_1242-v7.0 与 data/Crystal_structures-master：local_structure_search / local_structure_import）、"
            "结构格式互转（convert_structure：CIF / POSCAR / XSD / CAR / ARC / XYZ / PDB 互转，可转换当前文档或工作区文件）；\n"
            "切面/超胞/晶格编辑/固定/吸附、异质结堆叠与 UP-DN 晶格匹配、NEB 插点、水盒子、分子生成（MK-MOLE 式流式生成）、"
            "原子增删改查/切分/平移旋转/折回晶胞/移除吸附物；\n"
            "吸附构型构建智能体：find_inequivalent_adsorption_sites（spglib 对称性/局部配位环境不等效吸附位点类：ontop/bridge/fcc/hcp/hollow4，倍数/配位顶层原子/近邻环境）、"
            "enumerate_adsorption_configurations（遍历不等效位点 × 单位点（全部非等价重原子锚定环境 + 绕表面法向方位角采样 azimuth_angles）/多位点双齿（重原子锚定对 × 对称不等效位点对、双向分配、roll 取向），"
            "高度自适应，两锚定原子均须成键；自动进行吸附约束与空间拓扑校验、chemistry_score/priority 优先级排序、WL 拓扑哈希+局部几何描述符快速筛选 + 基底对称性空间匹配精确去重、分组交错多样性选取；保存 POSCAR + .meta.json + summary.json/md 并打开首个候选）、"
            "deduplicate_adsorption_configurations（候选库近似重复归并，同距离分布但取向不同不误合并）、list_adsorption_candidates（只读浏览/筛选候选库，仅列模型，不启动计算）；"
            "重新打开候选文件会自动恢复侧车吸附物元数据；\n"
            "交互式提问组件：ask_user 在会话中弹出单选/多选/自定义输入问题卡片，关键参数不确定时先确认；提交后自动继续后续执行（可用「停止」取消）。\n"
            "模型审查工具：audit_model（全面审查，可用 doc 指定文档）、inspect_slab（a/b、厚度、真空、底部间距、分层、吸附约束）、"
            "analyze_bonds（成键/键长/配位数/孤立原子/重叠）、analyze_structure_topology（空间拓扑：键长/键角/配位/连通分量/环秩/孤立原子/重叠与 WL 图哈希；"
            "吸附物内部成键模板图同构、键长/键角、表面接触过短、穿入顶层校验；多吸附物自动分组联合校验与吸附物间碰撞检查）、analyze_symmetry（spglib 空间群/点群）、measure_geometry（距离/键角/二面角）、"
            "compare_structures（结构对比：晶格差异与位移 RMSD）；\n"
            "CHGNet 计算器（项目内置运行器，不引用外部路径，严格串行后台队列；仅在用户明确要求使用 CHGNet 计算时才启动，否则只生成/检查/保存模型）：chgnet_relax（固定晶胞弛豫，保留 Selective dynamics 固定原子，默认 fmax=0.05 eV/Å）、"
            "chgnet_bulk（变胞体相优化，默认 fmax=0.05）、chgnet_single_point（固定结构单点能/受力/应力）；输出写入输入结构所在目录；\n"
            "非晶构建智能体：plan_amorphous_protocol（只读规划/严格校验五段首尾连接协议；温度、步长、每段步数/时长均可自由修改，不要求与示意图一致）与 build_amorphous_structure"
            "（Preparation → Melting → Melting plateau → Quenching → Equilibration 五段熔融-淬火 AIMD，段间温度/时间/位置/速度首尾连接，支持 dry_run）；"
            "calculate_rdf（径向分布函数 g(r) 与配位数，支持立方/非立方任意周期晶胞 PBC，可算总 RDF 与元素对偏 RDF，输出 CSV/PNG 并给出非晶状态评估提示）；\n"
            "计算路径目录：build_calculation_paths（首选：按体系列表一次性创建并核验 task-files/ 规范目录）、"
            "create_directories / create_directory / check_path_exists / get_directory_tree（不创建 0.model/，不使用 1.job/）。\n"
            "默认进入计划模式（只读）：智能体先调用 present_workflow 输出泳道流程图卡片（横轴=操作次序，纵轴=智能体/工具；点击任意步骤格子弹出详情，支持放大与全屏 F11），"
            "并将会话中最后一个流程图悬浮在会话框右上角追踪当前项目进度（可收起/展开）。"
            "计划确定后直接回复「确认执行」（或点输入区左下角「执行」），系统会自动切到执行模式并按最终确认的方案连续执行；若模型中途停下询问是否继续，系统会自动续跑剩余步骤。\n\n"
            "【构建路径结构（路径智能体）】\n"
            "顶部菜单「智能体 → 构建路径结构（路径智能体）…」：读取根目录 readme（自动识别 UTF-8 / GBK 编码）或直接输入计算需求，"
            "调用目录工具创建规范化的 task-files/ 计算路径结构（如 task-files/Pt111/relax、task-files/Pt111/ads_CO/relax、task-files/Pt111/ads_CO/freq；"
            "不创建 0.model/，不使用 1.job/；创建过程实时刷新左侧目录树，完成后逐一核验）。\n\n"
            + off_help()
            + "\n\n【模型审查与 3D 视角】\n"
            "构建 → 模型审查（成键 / 位点 / 间距）…（离线命令：模型审查）；智能体建完模型后会自动审查并报告结论。\n"
            "3D 视图工具条：视角（正视 / 后视 / 俯视 / 仰视 / 左视 / 右视）与投影（正交默认 / 透视）。\n"
            "切面后的 slab 自动放在晶胞底部（slab 底部距晶胞底约 2 Å，真空位于上方）。\n\n"
            "【常用快捷键】\nCtrl+O 打开 · Ctrl+S 保存 · Ctrl+E 导出当前会话 · Ctrl+Z 撤销 · Ctrl+Y 重做 · Ctrl+W 关闭文档\n"
            "3D 视图：左键旋转 · 滚轮缩放 · 右键平移 · 点击原子查看信息（Shift 点击多选）"
        )
        self._show_text_dialog("快速上手", text)

    def action_about(self) -> None:
        AlertSheet.inform(
            self, f"关于 {__app_name__}",
            f"{__app_name__} v{__version__}\n面向计算化学表面催化的本地建模助手（PySide6 原生无边框圆角窗口 + 内嵌 3Dmol，无 Web 服务器）。\n"
            "专注结构建模、模型审查、吸附构型构建智能体（不等效位点识别/单多位点遍历/空间拓扑校验/近似重复去重）、交互式提问确认组件（ask_user 单选/多选/填写后继续执行）、计算路径构建、COD 在线/本地补充结构检索、格式互转、CHGNet 按需弛豫/体相优化/单点能、非晶 AIMD 构建与 RDF 非晶状态评估；"
            "不包含频率/NEB 能垒后处理、能量台阶图、结构出图或报告生成功能。",
            detail=("核心算法参考：Sci-Circle 构建菜单（cleave-surface 切面、水盒子、晶格参数、异质结堆叠、NEB IDPP）、"
                    "Binary-heterojunction（UP/DN 晶格矢量匹配）、sc 系列工具（fixatom / split-POSCAR / idpp_win / MK-MOLE 等）、"
                    "Vasper 与 vasp-agent（界面、计划模式与 3D 周期显示思路）、3Dmol.js、Crystallography Open Database（COD 在线检索）、"
                    "CoRE-COFs 与 Crystal_structures 本地结构集、CHGNet（内置弛豫/单点能/AIMD 运行器）。\n"
                    "所有设置仅保存在本机应用根目录 config.ini；会话保存在 data/sessions/。"),
            icon_name="atom",
        )

    def _show_text_dialog(self, title: str, text: str, width: int = 800, height: int = 580) -> None:
        dialog = SheetDialog(self, margins=14, radius=22)
        dialog.setWindowTitle(title)
        dialog.setMinimumWidth(680)
        dialog.resize(width, height)
        header = DragArea(dialog)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(10)
        badge = QLabel()
        badge.setPixmap(icons.pixmap("info", COLORS["accent_hover"], 20))
        badge.setFixedSize(34, 34)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(f"background: {COLORS['accent_soft']}; border-radius: 11px;")
        hl.addWidget(badge)
        label = QLabel(title)
        label.setObjectName("DialogTitle")
        hl.addWidget(label, 1)
        make_passthrough(badge, label)
        dialog.root.addWidget(header)
        view = QPlainTextEdit()
        view.setReadOnly(True)
        view.setPlainText(text)
        view.setStyleSheet(f"font-family: Consolas, 'Cascadia Code', monospace; font-size: 12px; border-radius: 13px;")
        dialog.root.addWidget(view, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        close_btn = QPushButton("关闭")
        close_btn.setProperty("variant", "primary")
        close_btn.setMinimumWidth(92)
        close_btn.clicked.connect(dialog.accept)
        row.addWidget(close_btn)
        dialog.root.addLayout(row)
        dialog.exec()

    def _open_dialog(self, dialog_cls, require_doc: bool = True) -> None:
        if require_doc and self.active_doc() is None:
            self.toast.show_message("请先打开结构文件或生成结构文档", "warning")
            return
        try:
            dialog = dialog_cls(self, self)
        except Exception as exc:  # noqa: BLE001
            self.toast.show_message(f"无法打开对话框：{exc}", "error", 5000)
            return
        result = dialog.exec()
        if result == QDialog.DialogCode.Accepted:
            self.refresh_all(keep_view=True)

    def open_settings(self) -> None:
        dialog = SettingsDialog(self, self)
        dialog.exec()
        self._ws_btn.setText(" " + self.workspace_dir.name + " ")
        self._ws_btn.setToolTip(f"当前工作区：{self.workspace_dir}\n点击切换工作区目录")
        self._status_model.setText(self._model_status_text())
        self.chat_panel.refresh_model_status()
        self.file_panel.set_workspace(self.workspace_dir)

    def _choose_workspace(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择工作区目录", str(self.workspace_dir))
        if chosen:
            try:
                self.set_workspace(chosen)
            except Exception as exc:  # noqa: BLE001
                self.toast.show_message(f"切换工作区失败：{exc}", "error")

    def set_workspace(self, path: str) -> None:
        target = Path(path).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        self.workspace_dir = target.resolve()
        self.settings["workspace"] = str(self.workspace_dir)
        save_settings(self.settings)
        self.file_panel.set_workspace(self.workspace_dir)
        self._ws_btn.setText(" " + self.workspace_dir.name + " ")
        self._ws_btn.setToolTip(f"当前工作区：{self.workspace_dir}\n点击切换工作区目录")
        self._status_model.setText(self._model_status_text())
        self.toast.show_message(f"工作区已切换到：{self.workspace_dir}", "success")

    def refresh_workspace_files(self) -> None:
        """立即刷新左侧工作区目录树（智能体/路径弹窗/外部文件变化均可调用；文件系统监听会自动同步）。"""
        try:
            self.file_panel.request_refresh(0)
        except Exception:
            pass

    def update_settings(self, **kwargs: Any) -> None:
        for key, value in kwargs.items():
            if key == "agents":
                self.settings[key] = value
            elif isinstance(value, dict) and isinstance(self.settings.get(key), dict):
                self.settings[key].update(value)
            else:
                self.settings[key] = value
        save_settings(self.settings)
        self._status_model.setText(self._model_status_text())
        self.chat_panel.refresh_model_status()
        self.toast.show_message("设置已保存", "success")

    def agent_llm(self, key: str = "orchestrator") -> dict[str, Any]:
        """主 LLM 配置 + 指定智能体的覆盖参数。"""
        return settings_agent_llm(self.settings, key)

    def apply_settings(
        self, llm: dict[str, Any], agents: dict[str, Any], ui: dict[str, Any], workspace: str | None = None,
    ) -> None:
        """设置对话框保存：更新 LLM、各智能体、界面外观与工作区设置，并立即生效。"""
        self.settings["llm"] = dict(llm)
        self.settings["agents"] = agents
        self.settings.setdefault("ui", {}).update(ui or {})
        save_settings(self.settings)
        if workspace:
            target = Path(workspace).expanduser()
            if target.resolve() != self.workspace_dir:
                self.set_workspace(str(target))
        self.viewer.apply_preferences(
            str(ui.get("style") or "ballstick"), bool(ui.get("show_cell", True)),
            bool(ui.get("show_labels", False)), bool(ui.get("periodic_images", True)), live=True,
        )
        self._ws_btn.setText(" " + self.workspace_dir.name + " ")
        self._ws_btn.setToolTip(f"当前工作区：{self.workspace_dir}\n点击切换工作区目录")
        self._status_model.setText(self._model_status_text())
        self.chat_panel.refresh_model_status()
        self.toast.show_message("设置已保存并生效", "success")

    # ======================================================================
    # 会话管理（新建 / 切换 / 搜索 / 重命名 / 删除 / 自动保存）
    # ======================================================================
    def _init_sessions(self) -> None:
        items = sessions.list_sessions()
        data = None
        if items:
            data = sessions.load_session(str(items[0]["id"]))
        if data is None:
            data = sessions.create_session("新会话")
        self._current_session_id = str(data["id"])
        self.chat_panel.load_session(data)
        # 程序启动始终默认回到计划模式（只读安全），即使用户上次会话停在执行模式；
        # 之后手动切换的会话模式仍按会话记录恢复。
        if self.chat_panel.current_mode() != "plan":
            self.chat_panel.set_mode("plan", announce=False)
        self._refresh_sessions()

    def _refresh_sessions(self) -> None:
        try:
            query = self._session_query or ""
            total = len(sessions.list_sessions())
            items = sessions.search_sessions(query) if query.strip() else sessions.list_sessions()
            self.session_panel.set_sessions(items, self._current_session_id, query)
            self.session_panel.update_hint(total, len(items))
        except Exception:
            pass

    def _on_session_search(self, query: str) -> None:
        self._session_query = query or ""
        self._refresh_sessions()

    def _save_current_session(self) -> None:
        cid = self.chat_panel.session_id
        if not cid:
            return
        data = self.chat_panel.export_session()
        existing = sessions.load_session(cid) or {}
        existing.update(data)
        existing["updated_at"] = time.time()
        sessions.save_session(existing)

    def _on_chat_changed(self) -> None:
        """ChatPanel 在用户消息 / 思考 / 工具调用 / 最终回复等事件后回调：自动命名并保存会话。"""
        cid = self.chat_panel.session_id
        if not cid:
            return
        title = (self.chat_panel.session_title or "").strip()
        if title in ("", "新会话", "新对话", sessions.DEFAULT_TITLE):
            for ev in getattr(self.chat_panel, "_events", []):
                if ev.get("type") == "user":
                    text = " ".join(str(ev.get("text") or "").split())
                    if text:
                        self.chat_panel.set_session_title(text[:24] + ("…" if len(text) > 24 else ""))
                    break
        try:
            self._save_current_session()
            self._refresh_sessions()
        except Exception:
            pass

    def _on_session_selected(self, session_id: str) -> None:
        if not session_id or session_id == self._current_session_id:
            return
        if self.chat_panel.is_busy():
            self.toast.show_message("当前会话正在生成中，请先停止生成再切换会话", "warning")
            self._refresh_sessions()
            return
        self._save_current_session()
        data = sessions.load_session(session_id)
        if data is None:
            self.toast.show_message("读取会话失败（文件可能已被删除）", "error")
            self._refresh_sessions()
            return
        self._current_session_id = session_id
        self.chat_panel.load_session(data)
        self._refresh_sessions()
        self.toast.show_message(f"已切换到会话：{data.get('title', '新会话')}", "info", 1800)

    def _on_new_session(self) -> None:
        if self.chat_panel.is_busy():
            self.toast.show_message("当前会话正在生成中，请先停止生成再新建会话", "warning")
            return
        self._save_current_session()
        data = sessions.create_session("新会话")
        self._current_session_id = str(data["id"])
        self.chat_panel.load_session(data)
        self._switch_left_page(1)
        self._refresh_sessions()
        self.chat_panel.input.setFocus()
        self.toast.show_message("已新建会话", "success", 1600)

    def _on_delete_session(self, session_id: str) -> None:
        if self.chat_panel.is_busy() and session_id == self._current_session_id:
            self.toast.show_message("当前会话正在生成中，请先停止生成再删除", "warning")
            return
        data = sessions.load_session(session_id)
        title = str((data or {}).get("title") or "新会话")
        if not AlertSheet.ask(
            self, "删除会话", f"确定删除会话「{title}」吗？\n此操作不可撤销（会话记录文件将被永久删除）。",
            confirm_text="删除", cancel_text="取消", danger=True, icon_name="trash",
        ):
            return
        sessions.delete_session(session_id)
        if session_id == self._current_session_id:
            remaining = sessions.list_sessions()
            if remaining:
                nxt = sessions.load_session(str(remaining[0]["id"])) or sessions.create_session("新会话")
            else:
                nxt = sessions.create_session("新会话")
            self._current_session_id = str(nxt["id"])
            self.chat_panel.load_session(nxt)
        self._refresh_sessions()
        self.toast.show_message(f"已删除会话「{title}」", "success", 2000)

    def _on_rename_session(self, session_id: str) -> None:
        if self.chat_panel.is_busy() and session_id == self._current_session_id:
            self.toast.show_message("当前会话正在生成中，请先停止生成再重命名", "warning")
            return
        data = sessions.load_session(session_id)
        if data is None:
            self.toast.show_message("会话不存在（可能已被删除）", "error")
            self._refresh_sessions()
            return
        new_title = InputSheet.get_text(
            self, "重命名会话", "输入新的会话标题：", default=str(data.get("title") or "新会话"),
            placeholder="会话标题", confirm_text="保存",
        )
        if not new_title:
            return
        sessions.rename_session(session_id, new_title)
        if session_id == self._current_session_id:
            self.chat_panel.set_session_title(new_title)
            self._save_current_session()
        self._refresh_sessions()
        self.toast.show_message("会话已重命名", "success", 1600)

    # ======================================================================
    # 路径与来源解析
    # ======================================================================
    def _resolve_path(self, raw: str | Path, must_exist: bool = False) -> Path:
        text = str(raw or "").strip().strip("\"'“”")
        if not text:
            raise ValueError("路径为空")
        expanded = Path(text).expanduser()
        if expanded.is_absolute():
            target = expanded
        else:
            target = self.workspace_dir / expanded
            if not target.exists():
                # 兼容相对项目根目录的写法（如 workspace/examples/Cu_bulk.cif）
                from ..paths import ROOT

                alt = ROOT / expanded
                if alt.exists():
                    target = alt
        if not target.exists():
            # 尝试工作区内按文件名递归搜索
            if not expanded.is_absolute() and "/" not in text and "\\" not in text:
                matches = [p for p in self.workspace_dir.rglob(text) if p.is_file()]
                if len(matches) == 1:
                    target = matches[0]
        if must_exist and not target.exists():
            raise FileNotFoundError(f"找不到文件：{target}")
        return target

    def list_workspace_structures(self, limit: int = 12) -> list[str]:
        found: list[str] = []
        try:
            for path in sorted(self.workspace_dir.rglob("*")):
                if len(found) >= limit:
                    break
                if not path.is_file():
                    continue
                rel_parts = path.relative_to(self.workspace_dir).parts
                if any(part.startswith(".") or part == "__pycache__" for part in rel_parts):
                    continue
                name_upper = path.name.upper()
                if path.suffix.lower() in (".vasp", ".cif", ".poscar", ".contcar", ".xyz") or name_upper.startswith(("POSCAR", "CONTCAR")):
                    found.append(str(path.relative_to(self.workspace_dir)).replace("\\", "/"))
        except Exception:
            pass
        return found

    def resolve_atoms(self, source: Any, default_current: bool = True) -> Atoms:
        if isinstance(source, Atoms):
            return source
        if isinstance(source, Document):
            return self.displayed_atoms(source)
        if source is None or (isinstance(source, str) and source.strip().lower() in ("", "current", "active", "当前", "当前文档", "当前结构")):
            if default_current:
                return self.require_atoms()
            raise ValueError("需要指定结构来源")
        if isinstance(source, int) and not isinstance(source, bool):
            if 1 <= source <= len(self.docs):
                return self.displayed_atoms(self.docs[source - 1])
            raise ValueError(f"文档序号 {source} 超出范围（共 {len(self.docs)} 个文档）")
        text = str(source).strip().strip("\"'“”")
        if re.fullmatch(r"#?\d+", text):
            index = int(text.lstrip("#"))
            if 1 <= index <= len(self.docs):
                return self.displayed_atoms(self.docs[index - 1])
        for doc in self.docs:
            if doc.title == text:
                return self.displayed_atoms(doc)
        for doc in self.docs:
            if doc.title.lower() == text.lower():
                return self.displayed_atoms(doc)
        try:
            path = self._resolve_path(text, must_exist=True)
        except Exception:
            titles = "、".join(f"「{d.title}」" for d in self.docs) or "（当前没有打开的文档）"
            raise ValueError(f"找不到来源「{text}」：它既不是已打开文档的标题（{titles}），也不是工作区中存在的结构文件路径")
        atoms, _meta = read_structure(path)
        return atoms

    def resolve_source_label(self, source: Any) -> str:
        if source is None or (isinstance(source, str) and source.strip().lower() in ("", "current", "active", "当前", "当前文档", "当前结构")):
            doc = self.active_doc()
            return doc.title if doc else "当前结构"
        if isinstance(source, Atoms):
            return "内联结构"
        if isinstance(source, Document):
            return source.title
        text = str(source).strip().strip("\"'“”")
        for doc in self.docs:
            if doc.title.lower() == text.lower():
                return doc.title
        try:
            path = self._resolve_path(text, must_exist=False)
            return path.stem
        except Exception:
            return text

    # ======================================================================
    # 文件操作
    # ======================================================================
    def op_open(self, path: str | Path) -> Document:
        target = self._resolve_path(path, must_exist=True)
        resolved = str(target.resolve())
        for i, doc in enumerate(self.docs):
            if doc.path and Path(doc.path).resolve() == Path(resolved):
                self.set_active(i)
                self._done(f"已切换到已打开的文档：{doc.title}")
                return doc
        atoms, meta = read_structure(target)
        if not has_valid_cell(atoms):
            from ..core.io import ensure_cell
            atoms = ensure_cell(atoms, padding=5.0)
        fmt = meta.get("format", "FILE")
        atoms.info.setdefault("source_format", fmt)
        side_data = candidate_meta.load_candidate_meta(target)
        doc_meta = candidate_meta.candidate_doc_meta(side_data, fmt=fmt, natoms=len(atoms)) if side_data else {"format": fmt}
        kind = "adsorption" if doc_meta.get("adsorbates") else "structure"
        doc = self.new_document(atoms, target.name, path=resolved, dirty=False, kind=kind, meta=doc_meta)
        recent = [resolved] + [r for r in (self.settings.get("recent_files") or []) if r != resolved]
        self.settings["recent_files"] = recent[:12]
        save_settings(self.settings)
        extra = f"，已恢复吸附物元数据（{doc_meta['adsorbates'][0].get('name')}）" if kind == "adsorption" else ""
        self._done(f"已打开 {target.name}（{fmt}，{len(atoms)} 原子{extra}）")
        return doc

    def op_save(self, path: str | None = None, fmt: str | None = None) -> Path:
        doc = self.require_doc()
        atoms = self.displayed_atoms(doc)
        if path:
            target = self._resolve_path(path, must_exist=False)
            if fmt:
                suffix = target.suffix.lower()
                want = fmt.strip().lower()
                if want in ("vasp", "poscar") and suffix not in (".vasp", ".poscar", ".contcar"):
                    target = target.with_name(target.name + ".vasp") if not suffix else target.with_suffix(".vasp")
                elif want == "cif" and suffix not in (".cif", ".mcif"):
                    target = target.with_name(target.name + ".cif") if not suffix else target.with_suffix(".cif")
                elif want == "xyz" and suffix != ".xyz":
                    target = target.with_name(target.name + ".xyz") if not suffix else target.with_suffix(".xyz")
            elif not target.suffix and not target.name.upper().startswith(("POSCAR", "CONTCAR")):
                target = target.with_name(target.name + ".vasp")
        elif doc.path:
            target = Path(doc.path)
        else:
            safe = re.sub(r'[\\/:*?"<>|]+', "_", doc.title).strip() or "structure"
            target = self.workspace_dir / f"{safe}.vasp"
        target.parent.mkdir(parents=True, exist_ok=True)
        comment = f"{doc.title} ({len(atoms)} atoms)"
        write_structure(atoms, target, comment=comment)
        old_path = doc.path
        if old_path is None or doc.title == Path(old_path).name:
            new_title = self._unique_title(target.name)
            if new_title != doc.title:
                doc.title = new_title
        doc.path = str(target.resolve())
        doc.dirty = False
        self._done(f"已保存：{target}")
        self.refresh_all(keep_view=True)
        self.refresh_workspace_files()
        return target

    @staticmethod
    def _safe_name(text: str) -> str:
        return re.sub(r'[\\/:*?"<>|\s]+', "_", str(text)).strip("_") or "structure"

    # ======================================================================
    # 切晶面 / 晶格 / 超胞
    # ======================================================================
    def op_capture_viewer_screenshot(self, path: str | None = None) -> dict[str, Any]:
        """截取当前 3D 视图并保存为 PNG，返回保存路径、尺寸与 data URL（供智能体/LLM 读取）。"""
        if self.active_doc() is None:
            raise ValueError("当前没有打开的结构文档，无法截取 3D 视图；请先打开或构建结构")
        data_url = self.viewer.screenshot_sync(4000)
        if not isinstance(data_url, str) or not data_url.startswith("data:image") or "," not in data_url:
            raise RuntimeError("当前 3D 视图尚未就绪或截图失败，请稍后重试")
        try:
            raw = base64.b64decode(data_url.split(",", 1)[1])
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"截图数据解码失败：{exc}") from exc
        if path and str(path).strip():
            text = str(path).strip().strip('"').strip("'")
            candidate = Path(text).expanduser()
            if not candidate.is_absolute():
                candidate = self.workspace_dir / candidate
            candidate = candidate.resolve()
            try:
                candidate.relative_to(self.workspace_dir)
            except ValueError as exc:
                raise ValueError(f"截图保存路径必须位于当前工作区目录内：{self.workspace_dir}") from exc
            if not candidate.suffix:
                candidate = candidate.with_suffix(".png")
            elif candidate.suffix.lower() not in (".png",):
                raise ValueError("3D 视图截图仅支持保存为 .png 文件")
            target = candidate
            target.parent.mkdir(parents=True, exist_ok=True)
        else:
            target = self.workspace_dir / "screenshots" / f"view_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        try:
            rel = str(target.relative_to(self.workspace_dir)).replace("\\", "/")
        except ValueError:
            rel = target.name
        width = height = 0
        try:
            image = QImage()
            if image.loadFromData(raw):
                width, height = int(image.width()), int(image.height())
        except Exception:
            pass
        size_text = f"{width}×{height} 像素" if width and height else f"{len(raw)} 字节"
        message = f"已截取当前 3D 视图并保存为 {rel}（{size_text}）；截图将通过下一条多模态消息提供给你查看分析。"
        return {
            "message": message,
            "image_path": str(target),
            "relative_path": rel,
            "width": width,
            "height": height,
            "image_data_url": data_url,
        }

    def op_mesh_info(self, atoms: Atoms, hkl: Any, engine: str = "ms") -> dict[str, Any]:
        return surface.mesh_info(atoms, hkl, engine=engine)

    def op_terminations(self, atoms: Atoms, hkl: Any, thickness: float = 10.0, vacuum: float = 18.0,
                        cap_element: str | None = None, cap_faces: tuple[str, ...] = ("top", "bottom")) -> dict[str, Any]:
        return surface.surface_terminations(atoms, hkl, thickness=thickness, vacuum=vacuum, cap_element=cap_element, cap_faces=cap_faces)

    def op_cleave(self, atoms: Atoms, hkl: Any, thickness: float = 10.0, vacuum: float = 18.0, top: float = 0.0,
                  supercell: tuple[int, int] = (1, 1), cap_element: str | None = None,
                  cap_faces: tuple[str, ...] = ("top", "bottom"), fix_layers: int = 0, engine: str = "ms",
                  all_terminations: bool = False, termination_index: int = 0) -> tuple[Document, dict[str, Any]]:
        result = surface.cleave(
            atoms, hkl, thickness=thickness, vacuum=vacuum, top=top, supercell=supercell,
            cap_element=cap_element, cap_faces=cap_faces, fix_layers=fix_layers, engine=engine,
            all_terminations=all_terminations, termination_index=termination_index,
        )
        slab = result["slabs"][result["chosen_index"]]
        # 切出的 slab 统一转到标准表面取向（法向 c 沿 +Z、b 沿 +Y、a 在 XY 平面），
        # 并放在晶胞底部：slab 最低原子距晶胞底面约 2 Å，真空全部留在 slab 上方。
        # 若请求的真空层 < 2 Å，则底部间距不能超过真空层，避免 slab 顶出晶胞。
        vacuum_f = float(vacuum)
        bottom_gap = min(2.0, max(0.0, vacuum_f))
        slab["atoms"] = ops.place_slab_bottom(ops.align_normal_to_z(slab["atoms"]), bottom_gap=bottom_gap)
        triple = surface.parse_hkl(hkl)
        formula = short_formula(slab["atoms"].get_chemical_symbols()) or "slab"
        u, v = int(supercell[0]), int(supercell[1])
        title = f"{formula}({triple[0]}{triple[1]}{triple[2]}) {thickness:g}Å"
        if u * v > 1:
            title += f" {u}×{v}"
        if all_terminations:
            title += f" T{result['chosen_index'] + 1}"
        if cap_element:
            title += f" +{cap_element}"
        if fix_layers:
            title += f" 固定{fix_layers}层"
        meta = {
            "hkl": list(triple), "kind": "slab", "slab_bottom_gap": float(bottom_gap),
            "thickness": float(thickness), "actual_thickness": float(slab["thickness"]),
            "vacuum": vacuum_f, "supercell": [u, v],
            "fix_layers": int(fix_layers), "termination": slab.get("termination"),
        }
        doc = self.new_document(slab["atoms"], title, dirty=True, kind="slab", meta=meta)
        self._done(
            f"已生成 {doc.title}：{slab['n_atoms']} 原子，厚度 {slab['thickness']:.3f} Å，"
            f"终端 {slab['termination']}；slab 底部距晶胞底 {bottom_gap:.2f} Å，真空位于 slab 上方"
        )
        return doc, result

    def op_supercell(self, repeats: tuple[int, int, int]) -> str:
        atoms = self.require_atoms()
        out = ops.make_supercell(atoms, repeats)
        lat = structure.lattice_parameters(out)
        msg = f"扩胞完成：{len(atoms)} → {len(out)} 原子（{repeats[0]}×{repeats[1]}×{repeats[2]}），新晶胞 a={lat['a']:.4f}, b={lat['b']:.4f}, c={lat['c']:.4f} Å"
        self.replace_active_atoms(out, "超胞")
        return self._done(msg)

    def op_modify_lattice(self, keep_fracs: bool = True, **params: Any) -> str:
        atoms = self.require_atoms()
        out = ops.modify_lattice(atoms, keep_fracs=bool(keep_fracs), **params)
        lat = structure.lattice_parameters(out)
        msg = (f"晶格已修改：a={lat['a']:.4f}, b={lat['b']:.4f}, c={lat['c']:.4f} Å；"
               f"α={lat['alpha']:.3f}°, β={lat['beta']:.3f}°, γ={lat['gamma']:.3f}°；V={lat['volume']:.3f} Å³"
               + ("（分数坐标不变）" if keep_fracs else "（笛卡尔位置不变）"))
        # 仅改变晶胞，不改变原子数与顺序：保留已有吸附物元数据（否则后续位点识别会把吸附物当成基底顶层）
        self.replace_active_atoms(out, "修改晶格参数", keep_adsorbate_meta=True)
        return self._done(msg)

    def op_redefine_lattice(self, matrix: Any, reorient: bool = True) -> str:
        atoms = self.require_atoms()
        out = ops.apply_lattice_matrix(atoms, matrix)
        if reorient:
            out = ops.orient_standard(out)
        lat = structure.lattice_parameters(out)
        det = int(round(float(np.linalg.det(np.asarray(matrix, dtype=float)))))
        msg = (f"晶格已重定义：体积 ×{abs(det)}，{len(atoms)} → {len(out)} 原子；新晶格 a={lat['a']:.4f}, b={lat['b']:.4f}, c={lat['c']:.4f} Å，"
               f"α={lat['alpha']:.2f}°, β={lat['beta']:.2f}°, γ={lat['gamma']:.2f}°" + ("，已重新取向" if reorient else ""))
        self.replace_active_atoms(out, "重定义晶格")
        return self._done(msg)

    def op_suggest_matrix(self) -> str:
        atoms = self.require_atoms()
        matrix = surface.suggest_reduced_matrix(atoms)
        self.last_suggested_matrix = matrix
        return "Niggli 约化建议矩阵：" + "; ".join(" ".join(str(int(v)) for v in row) for row in matrix)

    def op_flip_vacuum(self, axes: str = "c") -> str:
        atoms = self.require_atoms()
        chars = [ch for ch in str(axes).lower() if ch in "abc"]
        out = ops.flip_vacuum(atoms, chars or ["c"])
        msg = f"已翻转 {'、'.join(sorted(set(chars or ['c']))) } 方向的真空层"
        self.replace_active_atoms(out, "翻转真空层", keep_adsorbate_meta=True)
        return self._done(msg)

    def op_center_slab(self, vacuum: float | None = None) -> str:
        atoms = self.require_atoms()
        out = ops.center_slab(atoms, vacuum=vacuum)
        c_len = float(np.linalg.norm(out.cell[2]))
        msg = "已沿 c 轴居中" if vacuum is None else f"已沿 c 轴居中并设置真空层总厚度 {float(vacuum):g} Å（c={c_len:.3f} Å）"
        self.replace_active_atoms(out, "居中/设置真空", keep_adsorbate_meta=True)
        return self._done(msg)

    def op_orient_standard(self) -> str:
        atoms = self.require_atoms()
        out = ops.align_normal_to_z(atoms)
        self.replace_active_atoms(out, "标准表面取向", keep_adsorbate_meta=True)
        return self._done("已旋转到标准表面取向：表面法向（c 轴）沿 +Z，b 沿 +Y，a 在 XY 平面内")

    # ======================================================================
    # 分子 / 吸附
    # ======================================================================
    def _run_blocking_with_ui(self, fn, status_text: str = "正在处理…"):
        """在后台线程运行耗时任务，同时用局部事件循环保持界面响应。"""
        import threading
        import time as _time

        from PySide6.QtCore import QEventLoop, QTimer

        result: dict[str, Any] = {}
        error: dict[str, BaseException] = {}

        def target() -> None:
            try:
                result["value"] = fn()
            except BaseException as exc:  # noqa: BLE001
                error["error"] = exc

        old_status = self._status_info.text()
        self._status_info.setText(status_text)
        QApplication.processEvents()
        QApplication.setOverrideCursor(Qt.CursorShape.BusyCursor)
        worker = threading.Thread(target=target, daemon=True)
        worker.start()
        loop = QEventLoop(self)
        timer = QTimer(self)
        timer.setInterval(100)
        deadline = _time.time() + 900.0

        def check() -> None:
            if not worker.is_alive() or _time.time() > deadline:
                loop.quit()

        timer.timeout.connect(check)
        timer.start()
        if worker.is_alive():
            loop.exec()
        timer.stop()
        try:
            worker.join(timeout=2.0)
        except Exception:
            pass
        QApplication.restoreOverrideCursor()
        self._status_info.setText(old_status)
        if "error" in error:
            raise error["error"]
        return result.get("value")

    def register_generated_molecule(self, atoms: Atoms, meta: dict[str, Any], payload: dict[str, Any] | None = None) -> Document:
        """把生成好的分子结构登记为新文档（对话框 Worker 与工具共用）。"""
        meta = dict(meta)
        meta.pop("_generation", None)
        payload = payload or {}
        label = str(payload.get("name") or payload.get("formula") or meta.get("name") or meta.get("formula") or "分子").strip()
        title = f"分子 {label}"
        doc = self.new_document(atoms, title, dirty=True, kind="molecule", meta=meta)
        note = f"（{meta.get('note')}）" if meta.get("note") else ""
        self._done(f"已生成 {doc.title}：{meta['natoms']} 原子（{meta.get('formula', '')}），盒子 {' × '.join(str(v) for v in meta['cell'])} Å {note}")
        return doc

    def op_build_molecule(self, query: str | None = None, atoms_text: str | None = None, vacuum: float = 10.0,
                          payload: dict[str, Any] | None = None, optimize: bool = False) -> tuple[Document, dict[str, Any]]:
        """生成分子：手动坐标直接成盒；否则走 MK-MOLE 式 LLM 流式生成（未配置 LLM 时回退本地模板）。"""
        payload = dict(payload or {})
        if not payload and query:
            payload = molecules.query_to_payload(str(query))
        base_llm = dict(self.settings.get("llm") or {})
        configured = bool(base_llm.get("base_url") and base_llm.get("model"))
        # 分子生成使用「分子生成智能体」的独立模型 / 思考强度 / max_tokens 设置
        llm_cfg = self.agent_llm("molecule")
        manual = bool(atoms_text and str(atoms_text).strip())
        if manual:
            atoms, meta = molecules.build_molecule_local(query, atoms_text, vacuum=vacuum, payload=payload)
        elif configured:
            self._status_info.setText(f"正在由 {llm_cfg.get('model')} 生成分子结构（流式推理中）…")
            try:
                atoms, meta = self._run_blocking_with_ui(
                    lambda: molecules.build_molecule(None, None, vacuum=vacuum, llm_cfg=llm_cfg, payload=payload),
                    status_text=f"分子生成智能体（{llm_cfg.get('model')} · 思考强度 {llm_cfg.get('reasoning_effort', 'high')}）正在生成…",
                )
            except Exception:
                self._status_info.setText(self._doc_summary_text(self.require_doc()) if self.active_doc() else "")
                raise
        else:
            atoms, meta = molecules.build_molecule(query, None, vacuum=vacuum, llm_cfg=None, payload=payload)
        doc = self.register_generated_molecule(atoms, meta, payload)
        return doc, meta

    @staticmethod
    def _meta_adsorbate_indices(meta: dict[str, Any] | None, natoms: int) -> list[int]:
        """从文档元数据中读取全部已记录吸附物的原子下标（0-based，自动过滤越界值）。"""
        meta = meta or {}
        found: set[int] = set()
        entries: list[Any] = []
        raw_list = meta.get("adsorbates")
        if isinstance(raw_list, list) and raw_list:
            entries = list(raw_list)
        elif isinstance(meta.get("adsorbate"), dict):
            entries = [meta.get("adsorbate")]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for value in entry.get("added_indices") or []:
                try:
                    index = int(value)
                except (TypeError, ValueError):
                    continue
                if 0 <= index < natoms:
                    found.add(index)
        return sorted(found)

    def bare_substrate_atoms(self, atoms: Atoms | None = None) -> Atoms:
        """当前文档的基底原子（排除已记录的吸附物原子），用于位点识别与表面约束检查。"""
        doc = self.active_doc()
        atoms = self.require_atoms() if atoms is None else atoms
        if doc is None:
            return atoms
        indices = self._meta_adsorbate_indices(doc.meta, len(atoms))
        if not indices or len(indices) >= len(atoms):
            return atoms
        excluded = set(indices)
        return atoms[[i for i in range(len(atoms)) if i not in excluded]]

    def op_find_sites(self, kind: str = "all") -> list[dict[str, Any]]:
        atoms = self.bare_substrate_atoms()
        sites = adsorb.find_adsorption_sites(atoms)
        return adsorb.filter_sites(sites, kind)

    def op_add_adsorbate(self, species: str | None = None, site: str = "ontop", site_index: int = 0, height: float = 2.0,
                         offset: Any = (0.0, 0.0), rotation: Any = (0.0, 0.0, 0.0), orient: str = "auto",
                         anchor: Any = None, atoms_text: str | None = None, position: Any = None,
                         frac_position: Any = None) -> dict[str, Any]:
        atoms = self.require_atoms()
        doc = self.require_doc()
        existing_indices = self._meta_adsorbate_indices(doc.meta, len(atoms))
        previous_entries: list[dict[str, Any]] = []
        if isinstance(doc.meta.get("adsorbates"), list):
            previous_entries = [dict(item) for item in doc.meta.get("adsorbates") or [] if isinstance(item, dict)]
        elif isinstance(doc.meta.get("adsorbate"), dict):
            previous_entries = [dict(doc.meta["adsorbate"])]
        out, info = adsorb.add_adsorbate(
            atoms, species=species, site=site, site_index=int(site_index), height=float(height), offset=offset,
            rotation=rotation, orient=orient, anchor=anchor, atoms_text=atoms_text, position=position,
            frac_position=frac_position, exclude_indices=existing_indices,
        )
        # 归一化后原子按元素分组，可能使已有吸附物的原子下标发生变化；用 index_map 同步更新旧条目
        adsorb.remap_adsorbate_indices(previous_entries, info.get("index_map") or [])
        self.replace_active_atoms(out, "添加吸附物", clear_selection=True)
        doc = self.require_doc()
        site_info = info.get("site") or {}
        site_frac = site_info.get("frac")
        check = info.get("adsorption_check") or {}
        entry = {
            "name": info.get("name"), "formula": info.get("formula"),
            "added_indices": [int(i) for i in info.get("added_indices") or []],
            "n_added": int(info.get("n_added") or 0),
            "site_label": site_info.get("label"),
            "site_frac": [float(site_frac[0]), float(site_frac[1])] if isinstance(site_frac, (list, tuple)) and len(site_frac) >= 2 else None,
            "height": float(info.get("height", height) or 0.0),
            "anchor_element": info.get("anchor_element"),
            "constraints": {
                "ok": bool(check.get("ok", True)),
                "a": float((check.get("metrics") or {}).get("a", 0.0)),
                "b": float((check.get("metrics") or {}).get("b", 0.0)),
                "vacuum": float((check.get("metrics") or {}).get("vacuum", 0.0)),
                "image_distance": float(check.get("image_distance", 0.0) or 0.0),
            },
        }
        doc.meta["adsorbates"] = previous_entries + [entry]
        doc.meta["adsorbate"] = entry  # 最新一个吸附物（兼容旧字段 / 元数据）
        indices = [i for i in info["added_indices"] if i < len(self.require_atoms())]
        self.op_select(indices)
        msg = f"已放置 {info['name']}（{info['formula']}）于 {info['site']['label']} 位点，高度 {height:.2f} Å"
        self._done(msg)
        return info

    # ======================================================================
    # 原子编辑
    # ======================================================================
    def op_add_atom(self, symbol: str, position: Any, frac: bool = False) -> tuple[int, str]:
        atoms = self.require_atoms()
        out, idx = ops.add_atom(atoms, symbol, position, frac=frac)
        self.replace_active_atoms(out, "添加原子", clear_selection=False)
        self.op_select([idx])
        msg = f"已添加 {out[idx].symbol} 原子（序号 #{idx + 1}），当前共 {len(out)} 个原子"
        self._done(msg)
        return idx, msg

    def op_delete_atoms(self, indices: list[int]) -> str:
        atoms = self.require_atoms()
        out = ops.delete_atoms(atoms, indices)
        self.replace_active_atoms(out, "删除原子")
        msg = f"已删除 {len(indices)} 个原子，剩余 {len(out)} 个原子"
        return self._done(msg)

    def op_modify_atoms(self, indices: list[int], element: str | None = None, position: Any = None,
                        delta: Any = None, frac: bool = False) -> str:
        atoms = self.require_atoms()
        out = ops.modify_atoms(atoms, indices, element=element, position=position, frac=frac, delta=delta, delta_frac=frac)
        # 仅修改坐标时原子数与顺序不变，保留吸附物元数据；替换元素会按元素重新分组，索引可能变化，故不保留
        self.replace_active_atoms(out, "修改原子", keep_adsorbate_meta=(element is None))
        parts = [f"修改了 {len(indices)} 个原子"]
        if element:
            parts.append(f"元素 → {element}")
        if position is not None:
            parts.append("坐标已设置")
        if delta is not None:
            parts.append("已平移")
        msg = "，".join(parts) + f"；当前共 {len(out)} 个原子"
        return self._done(msg)

    def op_fix(self, spec: dict[str, Any], fixed: bool = True) -> int:
        atoms = self.require_atoms()
        idx = ops.fixed_indices_from_spec(atoms, spec)
        if not idx:
            raise ValueError("没有满足条件的原子")
        out = ops.set_fixed(atoms, idx, fixed=fixed)
        self.replace_active_atoms(out, "固定原子" if fixed else "取消固定", keep_adsorbate_meta=True)
        total_fixed = int(fixed_mask(out).sum())
        if fixed:
            msg = f"已固定 {len(idx)} 个原子（F F F）；当前共 {total_fixed} 个固定原子、{len(out) - total_fixed} 个自由原子"
        else:
            msg = f"已取消固定 {len(idx)} 个原子（T T T）；当前共 {total_fixed} 个固定原子"
        self._done(msg)
        return len(idx)

    def op_unfix(self, indices: list[int] | None = None) -> int:
        atoms = self.require_atoms()
        mask = fixed_mask(atoms)
        if indices is None:
            idx = np.flatnonzero(mask).tolist()
        else:
            idx = [i for i in indices if 0 <= i < len(atoms)]
        if not idx:
            self.toast.show_message("当前没有需要取消固定的原子", "info")
            return 0
        out = ops.set_fixed(atoms, idx, fixed=False)
        self.replace_active_atoms(out, "取消固定", keep_adsorbate_meta=True)
        changed = len(idx)
        msg = f"已取消固定 {changed} 个原子（恢复 T T T）"
        self._done(msg)
        return changed

    def op_select(self, indices: list[int] | None) -> None:
        doc = self.active_doc()
        if doc is None:
            self.selection = []
            return
        n = len(self.displayed_atoms(doc))
        clean: list[int] = []
        for value in indices or []:
            try:
                i = int(value)
            except Exception:
                continue
            if 0 <= i < n and i not in clean:
                clean.append(i)
        self.selection = sorted(clean)
        self.viewer.set_selection(self.selection)
        self._status_info.setText(self._doc_summary_text(doc))

    def _on_viewer_picked(self, payload: dict[str, Any]) -> None:
        if payload.get("measure"):
            if payload.get("distance") is not None:
                self._status_info.setText(f"测距：{float(payload['distance']):.3f} Å（{payload.get('element', '')}）")
            return
        doc = self.active_doc()
        if doc is None:
            return
        idx = payload.get("index")
        if idx is None:
            return
        try:
            idx = int(idx)
        except Exception:
            return
        n = len(self.displayed_atoms(doc))
        if not (0 <= idx < n):
            return
        additive = bool(payload.get("additive"))
        if additive:
            if idx in self.selection:
                self.selection.remove(idx)
            else:
                self.selection.append(idx)
            self.selection.sort()
        else:
            self.selection = [idx]
        self.viewer.set_selection(self.selection)
        atoms = self.displayed_atoms(doc)
        pos = atoms.positions[idx]
        self._status_info.setText(
            f"已选原子 #{idx + 1} {atoms[idx].symbol}（{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}）"
            + ("（周期镜像）" if payload.get("mirror") else "")
            + f"  ·  已选 {len(self.selection)} 个"
        )

    # ======================================================================
    # 变换 / 切分
    # ======================================================================
    def op_translate(self, vector: Any = None, axis: Any = None, distance: float = 0.0, frac: bool = False,
                     indices: list[int] | None = None, wrap: bool = False) -> str:
        atoms = self.require_atoms()
        out = ops.translate_atoms(atoms, vector=vector, axis=axis, distance=distance, frac=frac, indices=indices, wrap=wrap)
        if vector is not None and axis is None:
            desc = f"向量 ({', '.join(f'{float(v):.3f}' for v in vector)})" + ("（分数）" if frac else " Å")
        else:
            desc = f"沿 {axis} 方向 {distance:g}" + ("（分数）" if frac else " Å")
        msg = f"已平移{'选中的 ' + str(len(indices)) + ' 个' if indices else '全部'}原子：{desc}" + ("，并折回晶胞" if wrap else "")
        self.replace_active_atoms(out, "平移", keep_adsorbate_meta=True)
        return self._done(msg)

    def op_rotate(self, angle: float, axis: Any = "z", center: Any = None, indices: list[int] | None = None,
                  rotate_cell: bool | None = None) -> str:
        atoms = self.require_atoms()
        out = ops.rotate_atoms(atoms, angle, axis=axis, center=center, indices=indices, rotate_cell=rotate_cell)
        axis_desc = axis if isinstance(axis, str) else "[" + ", ".join(f"{float(v):g}" for v in axis) + "]"
        scope = f"选中的 {len(indices)} 个原子" if indices else "整个结构"
        msg = f"已将{scope}绕 {axis_desc} 旋转 {float(angle):g}°"
        self.replace_active_atoms(out, "旋转", keep_adsorbate_meta=True)
        return self._done(msg)

    def op_split(self, mode: str, params: dict[str, Any], save: bool = False) -> list[dict[str, Any]]:
        doc = self.require_doc()
        atoms = self.displayed_atoms(doc)
        parts = ops.split_atoms(atoms, mode, **params)
        created: list[dict[str, Any]] = []
        first_new_index: int | None = None
        folder = self.workspace_dir / "split"
        for part in parts:
            title = self._unique_title(f"{doc.title} · {part['name']}")
            path = None
            dirty = True
            if save:
                folder.mkdir(parents=True, exist_ok=True)
                target = folder / f"{self._safe_name(doc.title)}_{self._safe_name(part['name'])}.vasp"
                write_structure(part["atoms"], target, comment=f"{doc.title} split: {part['name']}")
                path = str(target.resolve())
                dirty = False
            new_doc = Document(title=title, atoms=copy_atoms(part["atoms"]), path=path, dirty=dirty, kind="fragment")
            if first_new_index is None:
                first_new_index = len(self.docs)
            self._add_document_silent(new_doc)
            created.append({"title": title, "note": part["note"] + (f"；已写出 {path}" if path else "")})
        if first_new_index is not None:
            self._active = first_new_index
            self.selection = []
            self.refresh_all(force=True, keep_view=False)
        self._done(f"已切分为 {len(created)} 个新文档")
        return created

    # ======================================================================
    # 水盒子 / 异质结 / NEB
    # ======================================================================
    def op_water_box(self, params: dict[str, Any]) -> tuple[Document, dict[str, Any]]:
        atoms, summary = water.build_water(**params)
        title = f"水盒子 {summary['n_water']}H2O {summary['a']:.0f}×{summary['b']:.0f}×{summary['c']:.0f}"
        doc = self.new_document(atoms, title, dirty=True, kind="water_box", meta={"summary": summary})
        self._done(f"已生成 {doc.title}：{summary['n_water']} 个水分子（{summary['atom_count']} 原子）")
        return doc, summary

    def op_hetero_stack(self, layers: list[Atoms], layer_names: list[str], vacuum: float = 18.0, gap: float = 2.5,
                        strain: str = "average", twists: list[float] | None = None, shifts: Any = None,
                        fix_bottom_layers: int = 0) -> tuple[Document, dict[str, Any]]:
        result, info = hetero.stack_layers(
            layers, vacuum=vacuum, gap=gap, strain=strain, twists=twists, shifts=shifts,
            fix_bottom_layers=fix_bottom_layers, layer_names=layer_names,
        )
        title = "异质结 " + "+".join(layer_names[:3])
        doc = self.new_document(result, title, dirty=True, kind="heterostructure", meta={"info": info})
        self._done(f"已构建 {doc.title}：{info['n_atoms']} 原子，c={info['c_length']:.3f} Å")
        return doc, info

    def op_lattice_match(self, up_atoms: Atoms, dn_atoms: Atoms, params: dict[str, Any],
                         up_source: str = "", dn_source: str = "") -> dict[str, Any]:
        result = hetero.find_lattice_matches(up_atoms, dn_atoms, **params)
        self.last_matches = {
            "up_atoms": copy_atoms(up_atoms), "dn_atoms": copy_atoms(dn_atoms),
            "up_source": up_source or "UP", "dn_source": dn_source or "DN", **result,
        }
        return {"up_source": up_source or "UP", "dn_source": dn_source or "DN", **result}

    def op_hetero_from_match(self, up_atoms: Atoms, dn_atoms: Atoms, match: dict[str, Any] | None = None,
                             gap: float = 2.5, vacuum: float = 18.0, strain: str = "average",
                             shift: Any = (0.0, 0.0), fix_bottom_layers: int = 0, up_label: str = "UP",
                             dn_label: str = "DN", search: dict[str, Any] | None = None) -> tuple[Document, dict[str, Any]]:
        if match is None:
            raise ValueError("缺少匹配结果，请先运行晶格匹配")
        result, info = hetero.build_from_match(
            up_atoms, dn_atoms, match=match, gap=gap, vacuum=vacuum, strain=strain, shift=shift,
            fix_bottom_layers=fix_bottom_layers,
        )
        title = f"异质结 {up_label}+{dn_label}"
        doc = self.new_document(result, title, dirty=True, kind="heterostructure", meta={"info": info, "up": up_label, "dn": dn_label})
        self._done(f"已构建 {doc.title}：{info['n_atoms']} 原子，共格晶格 a={info['target']['a']:.3f}, b={info['target']['b']:.3f}, γ={info['target']['gamma']:.1f}°，c={info['c_length']:.2f} Å")
        return doc, info

    def _resolve_output_dir(self, write_dir: str | None, default_name: str) -> Path | None:
        if not write_dir:
            return None
        text = str(write_dir).strip()
        if text.lower() == "auto":
            return self.workspace_dir / default_name
        target = Path(text).expanduser()
        if not target.is_absolute():
            target = self.workspace_dir / target
        return target

    def op_neb(self, initial_atoms: Atoms, final_atoms: Atoms, nimages: int = 4, method: str = "idpp",
               write_dir: str | None = None, initial_label: str = "IS", final_label: str = "FS") -> tuple[Document, dict[str, Any]]:
        result = neb.interpolate_neb(initial_atoms, final_atoms, nimages=nimages, method=method)
        frames = result["frames"]
        title = f"NEB {initial_label}→{final_label} ({len(frames)}帧)"
        doc = Document(
            title=self._unique_title(title), atoms=copy_atoms(frames[0]), path=None, dirty=True, kind="neb",
            frames=[copy_atoms(f) for f in frames], frame_index=0,
            meta={"initial_label": initial_label, "final_label": final_label, "method": result["method"]},
        )
        if write_dir:
            target_dir = self._resolve_output_dir(write_dir, "NEB_images")
            if target_dir is not None:
                written = neb.write_neb_images(frames, target_dir, comment_prefix=f"{initial_label} -> {final_label} NEB image")
                result["written"] = [str(p) for p in written]
                doc.path = None
                doc.meta["written_dir"] = str(target_dir)
        self._add_document_silent(doc)
        self._active = len(self.docs) - 1
        self.selection = []
        self._last_view_doc_id = None
        self.refresh_all(force=True, keep_view=False)
        self._done(f"已生成 {doc.title}：{len(frames)} 帧（{result['nimages']} 个中间态），方法 {result['method']}")
        return doc, result

    def op_write_neb(self, out_dir: str = "NEB_images") -> list[Path]:
        doc = self.require_doc()
        if not doc.frames:
            raise ValueError("当前文档不包含 NEB 插点帧（请先生成 NEB 插点）")
        target = self._resolve_output_dir(out_dir or "NEB_images", "NEB_images")
        frames = doc.frames
        written = neb.write_neb_images(
            frames, target,
            comment_prefix=f"{doc.meta.get('initial_label', 'IS')} -> {doc.meta.get('final_label', 'FS')} NEB image",
        )
        self._done(f"已写出 {len(written)} 帧到 {target}")
        return written

    def _on_frame_changed(self, index: int) -> None:
        doc = self.active_doc()
        if doc is None or not doc.frames or not (0 <= index < len(doc.frames)):
            return
        doc.frame_index = index
        payload = self._viewer_payload(doc)
        self.viewer.set_structure(payload, keep_view=True)
        atoms = self.displayed_atoms(doc)
        self._status_info.setText(self._doc_summary_text(doc))
        self._refresh_tabs()

    # ======================================================================
    # 撤销 / 重做
    # ======================================================================
    def undo(self) -> str:
        doc = self.require_doc()
        if not doc.undo:
            raise ValueError("没有可撤销的操作")
        item = doc.undo.pop()
        snapshot, label = item[0], item[1]
        meta_snap = item[2] if len(item) > 2 else None
        doc.redo.append((copy_atoms(self.displayed_atoms(doc)), label, self._adsorbate_meta_snapshot(doc)))
        doc.atoms = copy_atoms(snapshot)
        doc.frames = []
        doc.frame_index = 0
        doc.dirty = True
        self._restore_adsorbate_meta(doc, meta_snap)
        self.selection = []
        self.refresh_all(keep_view=True)
        msg = f"已撤销：{label}"
        self.toast.show_message(msg, "info", 1800)
        return msg

    def redo(self) -> str:
        doc = self.require_doc()
        if not doc.redo:
            raise ValueError("没有可重做的操作")
        item = doc.redo.pop()
        snapshot, label = item[0], item[1]
        meta_snap = item[2] if len(item) > 2 else None
        doc.undo.append((copy_atoms(self.displayed_atoms(doc)), label, self._adsorbate_meta_snapshot(doc)))
        doc.atoms = copy_atoms(snapshot)
        doc.frames = []
        doc.frame_index = 0
        doc.dirty = True
        self._restore_adsorbate_meta(doc, meta_snap)
        self.selection = []
        self.refresh_all(keep_view=True)
        msg = f"已重做：{label}"
        self.toast.show_message(msg, "info", 1800)
        return msg

    # ======================================================================
    # 智能体工具入口 / 拖放 / 关闭
    # ======================================================================
    def execute_tool(self, name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
        result = agent_tools.execute_tool(self, name, args or {})
        QApplication.processEvents()
        return result

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path and Path(path).is_file():
                self._open_path_safe(path)
        event.acceptProposedAction()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "toast") and self.toast.isVisible():
            self.toast.reposition()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        dirty = [doc.title for doc in self.docs if doc.dirty]
        if dirty:
            names = "、".join(dirty[:5]) + (" 等" if len(dirty) > 5 else "")
            if not AlertSheet.ask(
                self, f"退出 {__app_name__}",
                f"以下 {len(dirty)} 个文档尚未保存：\n{names}\n\n确定退出吗？",
                confirm_text="退出", cancel_text="取消", danger=True, icon_name="x",
            ):
                event.ignore()
                return
        try:
            ui = self.settings.setdefault("ui", {})
            ui["style"] = self.viewer.style()
            ui["show_cell"] = self.viewer.show_cell()
            ui["show_labels"] = self.viewer.show_labels()
            ui["periodic_images"] = self.viewer.show_periodic()
            ratios = self._current_splitter_ratios()
            if ratios:
                ui["splitter_ratios"] = ratios
            save_settings(self.settings)
        except Exception:
            pass
        event.accept()


def off_help() -> str:
    from ..agent import offline

    return offline.HELP_TEXT
