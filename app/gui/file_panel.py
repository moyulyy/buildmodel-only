"""左侧工作区文件浏览器（自动刷新的懒加载目录树，显示目录与全部工作区文件）。

- 使用 QFileSystemWatcher 监听工作区根目录与已展开目录：智能体/路径弹窗/外部程序在磁盘上新建目录或
  保存结构文件（POSCAR / CONTCAR / CIF / VASP / XYZ 等）后，目录树会自动更新。
- 另有低频轮询兜底（网络盘/部分文件系统 watcher 不触发时仍可自动同步）。
- 刷新时保留已展开目录、当前选中项与滚动位置，避免“刷新后目录又全部折叠”。
- 双击结构文件打开 3D 结构；双击非结构文件发出 file_activated（主窗口按类型预览文本或打开图片）。
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

from PySide6.QtCore import QFileSystemWatcher, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QMenu, QPushButton, QTreeWidget, QTreeWidgetItem,
    QVBoxLayout, QWidget,
)

from ..core.io import detect_structure_suffix
from . import icons
from .frame import polish_round_menu
from .theme import COLORS


class FilePanel(QFrame):
    open_requested = Signal(str)       # 双击结构文件：交给主窗口按结构打开
    file_activated = Signal(str)       # 双击非结构文件：交给主窗口预览/打开
    workspace_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("FilePanelInner")
        self.setStyleSheet("QFrame#FilePanelInner { background: transparent; border: none; }")
        self._workspace = Path.cwd()
        self.setMinimumWidth(220)
        self.setMaximumWidth(360)
        # 自动刷新状态
        self._refreshing = False
        self._examples_auto_expanded = False
        self._expanded_paths: set[str] = set()
        self._watched_dirs: set[str] = set()
        self._last_signature: tuple | None = None
        self._visible_file_count = 0

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.setSpacing(7)

        header = QHBoxLayout()
        header.setSpacing(6)
        icon_label = QLabel()
        icon_label.setPixmap(icons.pixmap("folder-open", COLORS["accent_hover"], 16))
        header.addWidget(icon_label)
        title = QLabel("工作区")
        title.setObjectName("SectionTitle")
        header.addWidget(title)
        header.addStretch(1)
        switch_btn = QPushButton()
        switch_btn.setProperty("variant", "tool")
        switch_btn.setIcon(icons.icon("folder", COLORS["text_soft"], 15))
        switch_btn.setToolTip("切换工作区目录")
        switch_btn.setFixedSize(28, 28)
        switch_btn.clicked.connect(self._choose_workspace)
        self._refresh_btn = QPushButton()
        self._refresh_btn.setProperty("variant", "tool")
        self._refresh_btn.setIcon(icons.icon("refresh", COLORS["text_soft"], 15))
        self._refresh_btn.setToolTip("立即刷新（目录树也会随文件变化自动更新）")
        self._refresh_btn.setFixedSize(28, 28)
        self._refresh_btn.clicked.connect(lambda: self.refresh(force=True))
        header.addWidget(switch_btn)
        header.addWidget(self._refresh_btn)
        layout.addLayout(header)

        self._path_label = QLabel("")
        self._path_label.setObjectName("Hint")
        self._path_label.setWordWrap(False)
        layout.addWidget(self._path_label)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels(["文件 / 目录", "大小"])
        self._tree.header().setStretchLastSection(False)
        self._tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self._tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self._tree.setColumnWidth(1, 60)
        self._tree.setIndentation(14)
        self._tree.setAnimated(True)
        self._tree.setUniformRowHeights(True)
        self._tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._tree.customContextMenuRequested.connect(self._context_menu)
        self._tree.itemDoubleClicked.connect(self._on_double_click)
        self._tree.itemExpanded.connect(self._on_expanded)
        self._tree.itemCollapsed.connect(self._on_collapsed)
        layout.addWidget(self._tree, 1)

        self._hint = QLabel("显示工作区全部目录与文件（结构文件、保存的 POSCAR/CONTCAR/CIF、图片、日志等）。\n双击结构文件在 3D 视图打开；双击文本文件在应用内预览；图像用图片查看器打开；右键可在资源管理器中显示。")
        self._hint.setObjectName("Hint")
        self._hint.setWordWrap(True)
        layout.addWidget(self._hint)

        # 文件系统监听：目录变化后短防抖刷新，实现“即时更新”
        self._watcher = QFileSystemWatcher(self)
        self._watcher.directoryChanged.connect(self._on_fs_changed)
        self._watcher.fileChanged.connect(self._on_fs_changed)
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.setInterval(45)
        self._refresh_timer.timeout.connect(self._deferred_refresh)
        # 低频轮询兜底：防止某些文件系统 / 外部写入不触发 QFileSystemWatcher
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(1600)
        self._poll_timer.timeout.connect(self._poll_changes)
        self._poll_timer.start()

        self.set_workspace(self._workspace)

    # ------------------------------------------------------------------ 对外
    def workspace(self) -> Path:
        return self._workspace

    def set_workspace(self, path: str | Path, emit: bool = False) -> None:
        target = Path(path).expanduser().resolve()
        if not target.is_dir():
            target = target.parent if target.parent.is_dir() else Path.cwd()
        changed = target != self._workspace
        self._workspace = target
        self._path_label.setText(self._short_path(str(target)))
        self._path_label.setToolTip(str(target))
        if changed or self._last_signature is None:
            self._examples_auto_expanded = False
            self._expanded_paths = set()
            self._tree.clear()
            self._last_signature = None
        self.refresh(force=True)
        if emit:
            self.workspace_changed.emit(str(target))

    def request_refresh(self, delay_ms: int = 45) -> None:
        """请求一次防抖刷新（可由主窗口/智能体工具/路径弹窗调用；总是异步执行，避免在树信号中重建自身）。"""
        self._refresh_timer.start(max(0, int(delay_ms)))

    def refresh(self, force: bool = False) -> None:  # noqa: D401
        """重建可见目录树；保留展开状态 / 选中项 / 滚动位置。force=False 时若磁盘无变化则跳过。"""
        if self._refreshing:
            return
        if not force and self._last_signature is not None:
            try:
                current = self._compute_signature()
            except Exception:
                current = None
            if current is not None and current == self._last_signature:
                return
        self._refreshing = True
        self._tree.blockSignals(True)
        try:
            bar = self._tree.verticalScrollBar()
            old_scroll = bar.value()
            current_item = self._tree.currentItem()
            selected_path = str(current_item.data(0, Qt.ItemDataRole.UserRole)) if current_item is not None else ""
            prev_expanded = set(self._expanded_paths) if self._last_signature is not None else set()
            prev_expanded |= self._collect_expanded_paths()

            root_path = self._workspace
            try:
                entries = self._visible_entries(root_path)
            except Exception as exc:  # noqa: BLE001
                self._tree.clear()
                self._hint.setText(f"无法读取工作区：{exc}")
                self._last_signature = None
                return
            self._tree.clear()
            expanded_build = set(prev_expanded)
            first_load = not self._examples_auto_expanded
            examples_dir: Path | None = None
            for entry in entries:
                if entry.is_dir() and entry.name == "examples":
                    examples_dir = entry
                    break
            if first_load:
                self._examples_auto_expanded = True
                if examples_dir is not None:
                    expanded_build.add(self._norm_path(examples_dir))
            file_count = 0
            root_dir_count = 0
            for entry in entries:
                if entry.is_dir():
                    item = self._make_dir_item(entry)
                    self._tree.addTopLevelItem(item)
                    root_dir_count += 1
                    if self._norm_path(entry) in expanded_build:
                        self._populate_expanded(item, entry, expanded_build, file_count_ref=[0])
                elif entry.is_file():
                    self._tree.addTopLevelItem(self._make_file_item(entry))
                    file_count += 1
            # 统计整棵可见树中的结构文件数量
            self._visible_file_count = self._count_visible_files()
            # 恢复展开（递归在 _populate_expanded 中已设置；这里确保标志位一致）
            self._expanded_paths = self._collect_expanded_paths()
            self._restore_selection(selected_path)
            self._sync_watchers()
            if old_scroll > 0:
                def _restore_scroll() -> None:
                    try:
                        bar.setValue(min(old_scroll, bar.maximum()))
                    except Exception:
                        pass

                QTimer.singleShot(0, _restore_scroll)
            self._hint.setText(
                f"工作区根目录有 {root_dir_count} 个文件夹、{file_count} 个文件；目录树随工作区自动更新（无需手动刷新）。\n"
                "双击结构文件在 3D 视图打开；双击结果/文本文件在应用内预览；展开子目录查看 OSZICAR / OUTCAR / XDATCAR 等文件。"
            )
            self._last_signature = self._compute_signature()
        finally:
            self._tree.blockSignals(False)
            self._refreshing = False

    # ------------------------------------------------------------------ 目录树构建
    @staticmethod
    def _norm_path(path: Path | str) -> str:
        try:
            return os.path.normcase(str(Path(path).resolve()))
        except Exception:
            return os.path.normcase(str(path))

    @staticmethod
    def _is_hidden_entry(entry: Path) -> bool:
        return entry.name.startswith(".") or entry.name == "__pycache__"

    def _visible_entries(self, dir_path: Path) -> list[Path]:
        entries = [p for p in dir_path.iterdir() if not self._is_hidden_entry(p)]
        entries.sort(key=lambda p: (not p.is_dir(), p.name.lower()))
        return entries

    def _make_dir_item(self, path: Path) -> QTreeWidgetItem:
        item = QTreeWidgetItem([path.name + "/", ""])
        item.setData(0, Qt.ItemDataRole.UserRole, str(path))
        item.setData(0, Qt.ItemDataRole.UserRole + 1, True)
        item.setIcon(0, icons.icon("folder", COLORS["warning"], 15))
        item.setForeground(0, Qt.GlobalColor.white)
        item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
        item.setToolTip(0, str(path))
        return item

    @staticmethod
    def _is_image_file(path: Path) -> bool:
        return path.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".svg")

    def _make_file_item(self, path: Path) -> QTreeWidgetItem:
        try:
            size = path.stat().st_size
            if size >= 1024 * 1024:
                size_text = f"{size / (1024 * 1024):.1f} MB"
            else:
                size_text = f"{size / 1024:.1f} KB" if size >= 1024 else f"{size} B"
        except Exception:
            size_text = ""
        item = QTreeWidgetItem([path.name, size_text])
        item.setData(0, Qt.ItemDataRole.UserRole, str(path))
        item.setData(0, Qt.ItemDataRole.UserRole + 1, False)
        if detect_structure_suffix(path):
            icon_name, color = "file", COLORS["accent_hover"]
            tip = f"结构文件：{path}\n双击在 3D 视图中打开"
        elif self._is_image_file(path):
            icon_name, color = "image", COLORS["teal"]
            tip = f"图像文件：{path}\n双击用图片查看器打开"
        else:
            icon_name, color = "file", COLORS["text_soft"]
            tip = f"文件：{path}\n双击预览（文本结果）或在资源管理器中显示"
        item.setIcon(0, icons.icon(icon_name, color, 15))
        item.setToolTip(0, tip)
        item.setTextAlignment(1, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return item

    def _populate_expanded(
        self, item: QTreeWidgetItem, dir_path: Path, expanded: set[str], file_count_ref: list[int] | None = None,
        depth: int = 0,
    ) -> None:
        if depth > 40:
            return
        try:
            entries = self._visible_entries(dir_path)
        except Exception:
            item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.DontShowIndicator)
            return
        if not entries:
            item.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.DontShowIndicator)
        for entry in entries:
            if entry.is_dir():
                child = self._make_dir_item(entry)
                item.addChild(child)
                if self._norm_path(entry) in expanded:
                    self._populate_expanded(child, entry, expanded, file_count_ref, depth + 1)
                    child.setExpanded(True)
                    if child.childCount() == 0:
                        child.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.DontShowIndicator)
            elif entry.is_file():
                item.addChild(self._make_file_item(entry))
        item.setExpanded(True)

    def _count_visible_files(self) -> int:
        count = 0
        stack = [self._tree.topLevelItem(i) for i in range(self._tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            if not item.data(0, Qt.ItemDataRole.UserRole + 1):
                count += 1
            for i in range(item.childCount()):
                stack.append(item.child(i))
        return count

    def _collect_expanded_paths(self) -> set[str]:
        """收集当前树中已展开的目录（只统计祖先均已展开的可见项）。"""
        result: set[str] = set()

        def walk(item: QTreeWidgetItem) -> None:
            if not item.data(0, Qt.ItemDataRole.UserRole + 1):
                return
            if not item.isExpanded():
                return
            path = str(item.data(0, Qt.ItemDataRole.UserRole) or "")
            if path:
                result.add(self._norm_path(path))
            for i in range(item.childCount()):
                walk(item.child(i))

        for i in range(self._tree.topLevelItemCount()):
            walk(self._tree.topLevelItem(i))
        return result

    def _find_item(self, norm_path: str) -> QTreeWidgetItem | None:
        if not norm_path:
            return None
        stack = [self._tree.topLevelItem(i) for i in range(self._tree.topLevelItemCount())]
        while stack:
            item = stack.pop()
            raw = str(item.data(0, Qt.ItemDataRole.UserRole) or "")
            if raw and self._norm_path(raw) == norm_path:
                return item
            for i in range(item.childCount()):
                stack.append(item.child(i))
        return None

    def _restore_selection(self, selected_path: str) -> None:
        if not selected_path:
            return
        item = self._find_item(self._norm_path(selected_path))
        if item is not None:
            try:
                self._tree.setCurrentItem(item)
            except Exception:
                pass

    # ------------------------------------------------------------------ 自动刷新 / watcher
    def _on_fs_changed(self, _path: str) -> None:
        if self._refreshing:
            self.request_refresh(60)
            return
        self.request_refresh(45)

    def _deferred_refresh(self) -> None:
        self.refresh()

    def _poll_changes(self) -> None:
        if self._refreshing or not self.isVisible():
            return
        try:
            signature = self._compute_signature()
        except Exception:
            return
        if signature != self._last_signature:
            self.request_refresh(0)

    def _compute_signature(self) -> tuple:
        expanded = set(self._expanded_paths)
        try:
            expanded |= {p for p in self._collect_expanded_paths()}
        except Exception:
            pass
        visited: set[str] = set()

        def dir_sig(path: Path, depth: int = 0) -> tuple:
            norm = self._norm_path(path)
            if norm in visited or depth > 40:
                return ()
            visited.add(norm)
            try:
                entries = self._visible_entries(path)
            except Exception:
                return (("!", str(path)),)
            out: list[tuple] = []
            for entry in entries:
                try:
                    is_dir = entry.is_dir()
                except OSError:
                    continue
                if is_dir:
                    try:
                        mtime = entry.stat().st_mtime_ns
                    except OSError:
                        mtime = 0
                    child = dir_sig(entry, depth + 1) if norm in expanded or self._norm_path(entry) in expanded else None
                    # 注意：只有父目录已展开时才递归记录子目录内容
                    if self._norm_path(entry) not in expanded:
                        child = None
                    out.append((entry.name, True, mtime, child))
                elif entry.is_file():
                    try:
                        st = entry.stat()
                        out.append((entry.name, False, st.st_size, st.st_mtime_ns))
                    except OSError:
                        out.append((entry.name, False, -1, -1))
            return tuple(out)

        return (self._norm_path(self._workspace), dir_sig(self._workspace))

    def _sync_watchers(self) -> None:
        desired: set[str] = set()
        try:
            desired.add(str(self._workspace.resolve()))
        except Exception:
            pass
        for raw in list(self._expanded_paths):
            try:
                p = Path(raw)
                if p.is_dir():
                    desired.add(str(p.resolve()))
            except Exception:
                continue
        # QFileSystemWatcher 只监听真实存在的目录路径（normcase 仅用于比较）
        desired_by_norm: dict[str, str] = {}
        for p in desired:
            desired_by_norm[self._norm_path(p)] = p
        current_by_norm = {self._norm_path(p): p for p in self._watched_dirs if Path(p).is_dir()}
        stale = [p for n, p in current_by_norm.items() if n not in desired_by_norm]
        if stale:
            try:
                self._watcher.removePaths(stale)
            except Exception:
                pass
        add = [p for n, p in desired_by_norm.items() if n not in current_by_norm]
        if add:
            try:
                self._watcher.addPaths(add)
            except Exception:
                pass
        self._watched_dirs = set(desired_by_norm.values())

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.request_refresh(0)

    # ------------------------------------------------------------------ 交互
    @staticmethod
    def _short_path(text: str, limit: int = 34) -> str:
        if len(text) <= limit:
            return text
        return "…" + text[-(limit - 1):]

    def _choose_workspace(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择工作区目录", str(self._workspace))
        if chosen:
            self.set_workspace(chosen, emit=True)

    def _on_double_click(self, item: QTreeWidgetItem, column: int) -> None:
        is_dir = item.data(0, Qt.ItemDataRole.UserRole + 1)
        path = item.data(0, Qt.ItemDataRole.UserRole)
        if is_dir:
            item.setExpanded(not item.isExpanded())
        elif path:
            if detect_structure_suffix(Path(str(path))):
                self.open_requested.emit(str(path))
            else:
                self.file_activated.emit(str(path))

    def _on_expanded(self, item: QTreeWidgetItem) -> None:
        if self._refreshing or not item.data(0, Qt.ItemDataRole.UserRole + 1):
            return
        # 展开后异步重建可见子树（加载其子目录与结构文件，并同步 watcher），避免在信号回调中销毁发送者 item
        self.request_refresh(0)

    def _on_collapsed(self, item: QTreeWidgetItem) -> None:
        if self._refreshing or not item.data(0, Qt.ItemDataRole.UserRole + 1):
            return
        QTimer.singleShot(0, self._sync_after_collapse)

    def _sync_after_collapse(self) -> None:
        if self._refreshing:
            return
        try:
            self._expanded_paths = self._collect_expanded_paths()
            self._sync_watchers()
            self._last_signature = self._compute_signature()
        except Exception:
            pass

    def _context_menu(self, pos) -> None:
        item = self._tree.itemAt(pos)
        if item is None:
            return
        path = item.data(0, Qt.ItemDataRole.UserRole)
        is_dir = item.data(0, Qt.ItemDataRole.UserRole + 1)
        menu = polish_round_menu(QMenu(self))
        if not is_dir:
            if detect_structure_suffix(Path(str(path))):
                act_open = menu.addAction(icons.icon("folder-open", COLORS["text"], 14), "打开结构")
                act_open.triggered.connect(lambda: self.open_requested.emit(str(path)))
            else:
                act_open = menu.addAction(icons.icon("eye", COLORS["text"], 14), "预览 / 打开")
                act_open.triggered.connect(lambda: self.file_activated.emit(str(path)))
        act_reveal = menu.addAction("在资源管理器中显示")
        act_reveal.triggered.connect(lambda: self._reveal(str(path)))
        menu.exec(self._tree.viewport().mapToGlobal(pos))

    def _reveal(self, path: str) -> None:
        try:
            target = Path(path)
            if os.name == "nt":
                if target.is_dir():
                    subprocess.Popen(["explorer", str(target)])
                else:
                    subprocess.Popen(["explorer", "/select,", str(target)])
        except Exception:
            pass
