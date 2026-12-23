"""构建路径结构 / 路径智能体弹窗（参考 Sci-Circle「创建路径结构」）：流式思考 / 工具调用，创建规范化计算目录结构。"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QProgressBar, QPushButton,
    QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from ..agent import llm as llm_client
from ..agent import path_agent
from . import icons
from .chat_widgets import (
    AssistantMessage, ErrorBlock, NoticeBlock, StreamingNarration, ThinkingBlock, ToolBlock,
)
from .frame import DragArea, SheetDialog, make_passthrough
from .theme import COLORS

EXAMPLE_REQUIREMENTS = (
    "构建 Pt(111) 4×4 表面吸附 CO 的模型，计算 CO 吸附能：结构优化、DOS、差分电荷、Bader 电荷、COHP、"
    "频率（吸附自由能）；同时计算纯 Pt(111) 表面的结构优化、功函数与 DOS。"
)


class PathAgentWorker(QThread):
    """后台运行路径智能体（流式思考 + 目录工具调用）。"""

    event = Signal(str, str)
    succeeded = Signal(str)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, llm_cfg: dict[str, Any], root: str, requirements: str, max_rounds: int, parent=None) -> None:
        super().__init__(parent)
        self._llm = dict(llm_cfg)
        self._root = str(root)
        self._requirements = str(requirements)
        self._max_rounds = int(max_rounds)
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # noqa: D401
        def emit(kind: str, data: dict[str, Any]) -> None:
            try:
                self.event.emit(kind, json.dumps(data, ensure_ascii=False, default=str))
            except Exception:
                pass

        try:
            result = path_agent.run_path_agent(
                self._llm, self._root, self._requirements,
                on_event=emit, is_cancelled=self._cancel.is_set, max_rounds=self._max_rounds,
            )
            if self._cancel.is_set():
                self.cancelled.emit()
                return
            self.succeeded.emit(json.dumps(result, ensure_ascii=False, default=str))
        except llm_client.LlmCancelled:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            if self._cancel.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))


class PathAgentDialog(SheetDialog):
    """构建路径结构（路径智能体）弹窗：根目录 / readme / 计算需求 + 流式消息流 + 最终目录树。"""

    workspace_changed = Signal()

    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent, margins=14, radius=22)
        self.controller = controller
        self._worker: PathAgentWorker | None = None
        self._live_thinking: ThinkingBlock | None = None
        self._live_content: StreamingNarration | None = None
        self._live_content_buffer = ""
        self._active_tool: ToolBlock | None = None
        self._round_start = 0.0
        self._auto_scroll = True
        self._auto_filled = False
        self._last_readme_text = ""
        self._saw_streamed_content = False
        self._closing = False
        self.result_info: dict[str, Any] | None = None
        self.setWindowTitle("构建路径结构 · 路径智能体")
        self.resize(1000, 800)
        self.setMinimumSize(880, 660)

        root = self.root
        root.setSpacing(10)

        # ---------------- 头部
        header_widget = DragArea(self)
        header = QHBoxLayout(header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        badge = QLabel()
        badge.setPixmap(icons.pixmap("folder-open", COLORS["accent_hover"], 22))
        badge.setFixedSize(38, 38)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(f"background: {COLORS['accent_soft']}; border-radius: 12px;")
        header.addWidget(badge)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        t1 = QLabel("构建路径结构 · 路径智能体")
        t1.setObjectName("DialogTitle")
        t2 = QLabel(
            "参考 Sci-Circle「创建路径结构」：读取 readme / 计算需求，调用目录工具在根目录内创建 task-files/ 下规范化的 VASP 计算路径"
            "（如 task-files/Pt111/relax、task-files/Pt111/ads_CO/relax、task-files/Pt111/ads_CO/freq）；目录名只用字母/数字/@/-/_。"
        )
        t2.setObjectName("DialogDesc")
        t2.setWordWrap(True)
        titles.addWidget(t1)
        titles.addWidget(t2)
        header.addLayout(titles, 1)
        make_passthrough(badge, t1, t2)
        root.addWidget(header_widget)

        # ---------------- 配置卡片：根目录 + readme + 计算需求
        card = QFrame()
        card.setObjectName("DialogBody")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 12, 14, 12)
        cl.setSpacing(7)

        root_row = QHBoxLayout()
        root_row.setSpacing(6)
        root_label = QLabel("根目录")
        root_label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12px; font-weight: 600;")
        root_label.setFixedWidth(52)
        root_row.addWidget(root_label)
        self.root_edit = QLineEdit(str(getattr(controller, "workspace_dir", Path.cwd())))
        self.root_edit.setPlaceholderText("选择用于创建 task-files/ 计算路径的根目录")
        self.root_edit.editingFinished.connect(lambda: self._refresh_readme(auto=True))
        root_row.addWidget(self.root_edit, 1)
        self.choose_btn = QPushButton("选择…")
        self.choose_btn.setToolTip("选择计算路径根目录")
        self.choose_btn.clicked.connect(self._choose_root)
        root_row.addWidget(self.choose_btn)
        self.readme_btn = QPushButton("读取 readme")
        self.readme_btn.setToolTip("读取根目录下 readme / readme.md / readme.txt（自动识别 UTF-8 / GBK 编码）并填入计算需求")
        self.readme_btn.clicked.connect(self._on_read_readme_clicked)
        root_row.addWidget(self.readme_btn)
        cl.addLayout(root_row)

        self.readme_hint = QLabel("")
        self.readme_hint.setWordWrap(True)
        self.readme_hint.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; padding-left: 58px;")
        cl.addWidget(self.readme_hint)

        req_head = QHBoxLayout()
        req_head.setSpacing(6)
        req_head.addSpacing(52)
        req_label = QLabel("计算需求")
        req_label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12px; font-weight: 600;")
        req_head.addWidget(req_label)
        req_head.addStretch(1)
        self.example_btn = QPushButton("填入示例")
        self.example_btn.setProperty("variant", "chip")
        self.example_btn.setToolTip("填入示例计算需求（Pt(111) 上 CO 吸附与电子结构计算）")
        self.example_btn.clicked.connect(self._fill_example)
        req_head.addWidget(self.example_btn)
        cl.addLayout(req_head)

        self.req_edit = QPlainTextEdit()
        self.req_edit.setFixedHeight(108)
        self.req_edit.setPlaceholderText(
            "自动从根目录 readme 文件读取；也可以直接在此填写计算需求，例如：\n"
            "构建 Cu(111) 表面吸附 CH3OH 的模型，计算吸附能与反应路径：结构优化、DOS、差分电荷、Bader 电荷、COHP、频率。"
        )
        self.req_edit.setStyleSheet(
            f"QPlainTextEdit {{ background: {COLORS['surface_sunken']}; color: {COLORS['text']};"
            f" border: 1px solid {COLORS['border']}; border-radius: 11px; padding: 7px 9px; font-size: 12px; }}"
            f"QPlainTextEdit:focus {{ border: 1px solid {COLORS['accent']}; background: {COLORS['surface_sunken']}; }}"
        )
        cl.addWidget(self.req_edit)
        root.addWidget(card)

        # ---------------- 消息流滚动区（复用 Codex 风格思考 / 工具卡片）
        self._scroll = QScrollArea()
        self._scroll.setObjectName("PathChatScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet(
            f"#PathChatScroll {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border']}; border-radius: 15px; }}"
        )
        self._content = QWidget()
        self._content.setObjectName("PathChatContent")
        self._content.setStyleSheet("QWidget#PathChatContent { background: transparent; }")
        self._vbox = QVBoxLayout(self._content)
        self._vbox.setContentsMargins(8, 10, 8, 8)
        self._vbox.setSpacing(8)
        self._placeholder = QLabel(
            "点击「开始创建」后，思考过程、工具调用（get_directory_tree / create_directory / check_path_exists）"
            "与结果将实时显示在这里；已存在的目录会自动跳过，左侧目录树会随目录创建自动更新。\n"
            "路径规则：所有计算路径位于 task-files/ 下——task-files/<结构>/relax、task-files/<结构>/ads_<物种>/relax；freq/dos 等后处理目录与对应体系的 relax 同级。"
        )
        self._placeholder.setWordWrap(True)
        self._placeholder.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._placeholder.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px; padding: 22px 24px;")
        self._vbox.addWidget(self._placeholder)
        self._vbox.addStretch(1)
        self._scroll.setWidget(self._content)
        bar = self._scroll.verticalScrollBar()
        bar.rangeChanged.connect(self._on_scroll_range)
        bar.valueChanged.connect(self._on_scroll_value)
        root.addWidget(self._scroll, 1)

        # ---------------- 状态行 + 进度条
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self._status = QLabel("就绪：选择根目录与计算需求后点击「开始创建」。")
        self._status.setWordWrap(True)
        self._status.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px;")
        status_row.addWidget(self._status, 1)
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        self._progress.setFixedWidth(130)
        self._progress.setVisible(False)
        status_row.addWidget(self._progress)
        root.addLayout(status_row)

        # ---------------- 底部按钮
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.open_root_btn = QPushButton("打开根目录")
        self.open_root_btn.setProperty("variant", "ghost")
        self.open_root_btn.setToolTip("在资源管理器中打开当前根目录")
        self.open_root_btn.clicked.connect(self._open_root)
        footer.addWidget(self.open_root_btn)
        footer.addStretch(1)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setProperty("variant", "danger")
        self.stop_btn.setMinimumWidth(84)
        self.stop_btn.setVisible(False)
        self.stop_btn.clicked.connect(self._stop)
        footer.addWidget(self.stop_btn)
        self.close_btn = QPushButton("关闭")
        self.close_btn.setMinimumWidth(84)
        self.close_btn.clicked.connect(self.reject)
        footer.addWidget(self.close_btn)
        self.start_btn = QPushButton("开始创建")
        self.start_btn.setProperty("variant", "primary")
        self.start_btn.setMinimumWidth(104)
        self.start_btn.clicked.connect(self._start)
        footer.addWidget(self.start_btn)
        root.addLayout(footer)

        self._refresh_readme(auto=True)

    # ======================================================================
    # 根目录 / readme / 示例
    # ======================================================================
    def _root_path(self) -> Path | None:
        text = self.root_edit.text().strip().strip('"').strip("'")
        if not text:
            return None
        try:
            return Path(text).expanduser().resolve()
        except Exception:
            return None

    def _choose_root(self) -> None:
        current = str(self._root_path() or getattr(self.controller, "workspace_dir", Path.cwd()))
        chosen = QFileDialog.getExistingDirectory(self, "选择计算路径根目录", current)
        if chosen:
            self.root_edit.setText(chosen)
            self._refresh_readme(auto=True)

    def _refresh_readme(self, auto: bool = True, announce: bool = False) -> None:
        root = self._root_path()
        current = self.req_edit.toPlainText().strip()
        last_text = self._last_readme_text.strip()
        # 只有需求框为空或内容仍与上次自动填入的 readme 完全一致时才自动覆盖；用户手动改过的需求不会被自动刷新冲掉
        can_autofill = (not current) or (bool(last_text) and current == last_text)

        def _clear_if_auto() -> None:
            if not current or (bool(last_text) and current == last_text):
                self.req_edit.clear()

        if root is None or not root.is_dir():
            self.readme_hint.setText("根目录不存在或未选择；请选择已有目录（可点击「选择…」）。")
            if self._auto_filled:
                _clear_if_auto()
                self._auto_filled = False
                self._last_readme_text = ""
            if announce:
                self._set_status("根目录不存在，请先选择已有目录。", "warning")
            return
        readme_path, text = path_agent.read_readme(root)
        if readme_path is not None:
            if text:
                if (not auto) or can_autofill:
                    self.req_edit.setPlainText(text)
                    self._auto_filled = True
                else:
                    self._auto_filled = False
                self._last_readme_text = text
                if can_autofill or not auto:
                    self.readme_hint.setText(f"已从根目录读取 readme：{readme_path.name}（{len(text)} 字符）→ 已填入下方计算需求。")
                else:
                    self.readme_hint.setText(
                        f"根目录 readme：{readme_path.name}（{len(text)} 字符）；当前需求框已有自定义内容，自动刷新不会覆盖"
                        "（需要重新载入请点击「读取 readme」）。"
                    )
                if announce:
                    self._set_status(f"已读取 {readme_path.name}，可检查计算需求后点击「开始创建」。", "success")
            else:
                if self._auto_filled:
                    _clear_if_auto()
                self._auto_filled = False
                self._last_readme_text = ""
                self.readme_hint.setText(
                    f"根目录下的 {readme_path.name} 内容为空；请先在下方填写计算需求，或编辑 readme 后点击「读取 readme」。"
                )
                if announce:
                    self._set_status(f"{readme_path.name} 内容为空，请在下方填写计算需求。", "warning")
        else:
            if self._auto_filled:
                _clear_if_auto()
            self._auto_filled = False
            self._last_readme_text = ""
            self.readme_hint.setText(
                "根目录下未找到 readme 文件（readme / readme.md / readme.txt）；可直接在下方填写计算需求，"
                "或在根目录放入 readme 后点击「读取 readme」。"
            )
            if announce:
                self._set_status("未找到 readme 文件，请在下方直接填写计算需求。", "warning")

    def _on_read_readme_clicked(self) -> None:
        self._refresh_readme(auto=False, announce=True)

    def _fill_example(self) -> None:
        self.req_edit.setPlainText(EXAMPLE_REQUIREMENTS)
        self._auto_filled = False
        self._set_status("已填入示例计算需求，点击「开始创建」运行路径智能体。", "info")

    def _open_root(self) -> None:
        root = self._root_path()
        if root is None or not root.is_dir():
            self._set_status("根目录不存在，无法打开。", "warning")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(root)))

    # ======================================================================
    # 运行控制
    # ======================================================================
    def _set_status(self, text: str, kind: str = "info") -> None:
        color = {
            "success": COLORS["success"], "error": COLORS["danger"], "danger": COLORS["danger"],
            "warning": COLORS["warning"], "info": COLORS["muted"],
        }.get(kind, COLORS["muted"])
        self._status.setStyleSheet(f"color: {color}; font-size: 11.5px;")
        self._status.setText(text)

    def _set_running(self, running: bool) -> None:
        for widget in (self.root_edit, self.choose_btn, self.readme_btn, self.example_btn, self.req_edit, self.start_btn):
            widget.setEnabled(not running)
        self.stop_btn.setVisible(running)
        self.stop_btn.setEnabled(running)
        self._progress.setVisible(running)
        self.open_root_btn.setEnabled(True)
        self.close_btn.setEnabled(True)

    def _start(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        root = self._root_path()
        if root is None or not root.is_dir():
            self._set_status("根目录不存在：请选择一个已有目录（或新建目录）作为计算路径根目录。", "warning")
            return
        requirements = self.req_edit.toPlainText().strip()
        if not requirements:
            self._set_status("请填写计算需求，或在根目录放入 readme 文件后点击「读取 readme」。", "warning")
            self.req_edit.setFocus()
            return
        try:
            llm_cfg = self.controller.agent_llm("path")
        except Exception:
            llm_cfg = dict(self.controller.settings.get("llm") or {})
        if not (llm_cfg.get("base_url") and llm_cfg.get("model")):
            self._set_status("尚未配置 LLM：请先在 设置 → 模型服务 中填写 Base URL、API Key 与模型名称。", "warning")
            return
        try:
            max_rounds = int(llm_cfg.get("max_tool_rounds") or 1000)
        except (TypeError, ValueError):
            max_rounds = 1000
        self._clear_stream()
        self._reset_stream_refs()
        self._auto_scroll = True
        self._saw_streamed_content = False
        self._round_start = time.perf_counter()
        self._set_running(True)
        self._set_status(f"⏳ 正在连接 {llm_cfg.get('model')}（路径智能体 · 最多 {max_rounds} 轮工具调用）…", "info")
        worker = PathAgentWorker(llm_cfg, str(root), requirements, max_rounds, self)
        worker.event.connect(self._on_event)
        worker.succeeded.connect(self._on_succeeded)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(worker.deleteLater)
        worker.finished.connect(self._on_thread_finished)
        self._worker = worker
        worker.start()

    def _stop(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.stop_btn.setEnabled(False)
            self._set_status("⏹ 正在停止路径智能体…", "warning")

    def _on_thread_finished(self) -> None:
        sender = self.sender()
        if self._worker is not None and (sender is None or sender is self._worker):
            self._worker = None
        if self._closing:
            QTimer.singleShot(0, self._close_now)

    def _close_now(self) -> None:
        self._closing = False
        super().reject()

    def reject(self) -> None:  # noqa: D401
        worker = self._worker
        if worker is not None and worker.isRunning():
            # 不阻塞界面：发出取消请求，线程结束后自动关闭窗口
            self._closing = True
            worker.cancel()
            self.stop_btn.setEnabled(False)
            self._set_status("⏹ 正在停止路径智能体，完成后自动关闭窗口…", "warning")
            return
        super().reject()

    # ======================================================================
    # 消息流显示
    # ======================================================================
    def _clear_stream(self) -> None:
        while self._vbox.count() > 1:
            item = self._vbox.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def _reset_stream_refs(self) -> None:
        self._live_thinking = None
        self._live_content = None
        self._live_content_buffer = ""
        self._active_tool = None

    def _insert_widget(self, widget: QWidget) -> None:
        self._vbox.insertWidget(self._vbox.count() - 1, widget)
        if self._auto_scroll:
            QTimer.singleShot(0, self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> None:
        bar = self._scroll.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _on_scroll_range(self, minimum: int, maximum: int) -> None:
        if self._auto_scroll:
            self._scroll.verticalScrollBar().setValue(maximum)

    def _on_scroll_value(self, value: int) -> None:
        bar = self._scroll.verticalScrollBar()
        if bar.maximum() - value <= 36:
            self._auto_scroll = True
        elif value < bar.maximum() - 80:
            self._auto_scroll = False

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        try:
            self._content.setMaximumWidth(max(160, self._scroll.viewport().width()))
        except Exception:
            pass

    def _finalize_thinking(self) -> None:
        if self._live_thinking is not None:
            seconds = time.perf_counter() - self._round_start if self._round_start else 0.0
            self._live_thinking.finish(seconds)
            self._live_thinking = None

    def _finalize_content(self, badge: str = "路径智能体") -> str:
        widget = self._live_content
        text = self._live_content_buffer
        self._live_content = None
        self._live_content_buffer = ""
        if widget is None:
            return ""
        if text.strip():
            widget.finish(badge=badge)
            return text
        widget.setParent(None)
        widget.deleteLater()
        return ""

    def _finalize_live_blocks(self, badge: str = "路径智能体") -> None:
        self._finalize_thinking()
        self._finalize_content(badge=badge)

    def _on_event(self, kind: str, raw: str) -> None:
        try:
            data = json.loads(raw) if raw else {}
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        if kind == "round_start":
            self._finalize_live_blocks("路径智能体")
            self._round_start = time.perf_counter()
            self._set_status(f"⏳ 第 {data.get('round', '?')} 轮：路径智能体正在规划计算路径…", "info")
        elif kind == "thinking_delta":
            if self._live_content is not None:
                self._finalize_content("路径智能体")
            if self._live_thinking is None:
                self._live_thinking = ThinkingBlock()
                self._insert_widget(self._live_thinking)
            self._live_thinking.append(str(data.get("text") or ""))
            self._set_status(f"🧠 路径智能体正在思考… {len(self._live_thinking.text())} 字", "info")
        elif kind == "content_delta":
            self._finalize_thinking()
            delta = str(data.get("text") or "")
            if not delta:
                return
            if self._live_content is None:
                self._live_content = StreamingNarration(badge="路径智能体 · 生成中")
                self._insert_widget(self._live_content)
                self._live_content_buffer = ""
            self._live_content.append(delta)
            self._live_content_buffer += delta
            self._saw_streamed_content = True
            self._set_status("✍️ 路径智能体正在输出…", "info")
        elif kind == "tool_start":
            self._finalize_live_blocks("路径智能体")
            name = str(data.get("name") or "")
            args = data.get("arguments") if isinstance(data.get("arguments"), dict) else {}
            block = ToolBlock(name, args)
            block.set_running()
            self._insert_widget(block)
            self._active_tool = block
            self._set_status(f"🔧 正在执行工具：{name} …", "info")
        elif kind == "tool_result":
            tool_name = str(data.get("name") or "")
            if self._active_tool is not None:
                result = data.get("result") if isinstance(data.get("result"), dict) else {"success": False, "error": "无结果"}
                # ToolBlock 使用 ok 字段显示 ✓/✗；目录工具结果用 success 字段
                normalized = dict(result)
                if "ok" not in normalized:
                    normalized["ok"] = bool(normalized.get("success", True))
                if not normalized.get("message"):
                    if normalized.get("success"):
                        rel = normalized.get("relative_path") or normalized.get("path") or ""
                        if "tree" in normalized:
                            normalized["message"] = f"目录树：\n{normalized.get('tree') or ''}"
                        elif normalized.get("created"):
                            normalized["message"] = f"目录创建成功：{rel}"
                        elif "is_dir" in normalized:
                            normalized["message"] = (
                                f"{rel}：存在（{'目录' if normalized.get('is_dir') else '文件' if normalized.get('is_file') else '不存在'}）"
                            )
                        else:
                            normalized["message"] = f"完成：{rel}"
                    else:
                        normalized["message"] = str(normalized.get("error") or "工具执行失败")
                try:
                    self._active_tool.finish(normalized, float(data.get("seconds") or 0.0))
                except Exception:
                    pass
                self._active_tool = None
                if tool_name == "create_directory" and normalized.get("success"):
                    # 目录已在磁盘创建/确认存在：立即刷新主窗口左侧目录树
                    self.workspace_changed.emit()
            self._set_status("🔧 工具执行完成，路径智能体继续规划…", "info")
        elif kind == "done":
            pass

    # ======================================================================
    # 完成 / 失败 / 停止
    # ======================================================================
    def _on_succeeded(self, raw: str) -> None:
        self._finalize_live_blocks("路径智能体")
        self._progress.setVisible(False)
        self._set_running(False)
        try:
            data = json.loads(raw) if raw else {}
        except Exception:
            data = {}
        if not isinstance(data, dict):
            data = {}
        self.result_info = data
        tree = str(data.get("tree") or "")
        created = list(data.get("created") or [])
        verified = list(data.get("verified") or [])
        missing = list(data.get("missing") or [])
        auto_created = list(data.get("auto_created") or [])
        rounds = int(data.get("rounds") or 0)
        hit_limit = bool(data.get("hit_limit"))
        final_content = str(data.get("content") or "")
        if final_content and not self._saw_streamed_content:
            self._insert_widget(AssistantMessage(final_content, badge="路径智能体", final=True))
        if hit_limit:
            notice = f"已达到最大工具调用轮数上限（{rounds} 轮），已停止；可在 设置 → 智能体 → 路径智能体 中调大最大工具轮数后重试。"
            if missing:
                notice += f" 尚有未通过核验的目录：{'、'.join(missing[:8])}"
            self._insert_widget(NoticeBlock(notice, "warning"))
            self._set_status(notice, "warning")
        elif missing:
            notice = f"路径结构部分完成：共 {rounds} 轮，新建 {len(created)} 个目录，但以下目录核验未通过：{'、'.join(missing[:8])}。请检查后重试。"
            self._insert_widget(NoticeBlock(notice, "warning"))
            self._set_status("⚠️ " + notice, "warning")
        else:
            extra = f"（其中自动补齐 {len(auto_created)} 个固定目录：{'、'.join(auto_created)}）" if auto_created else ""
            notice = f"计算路径结构创建完成：共 {rounds} 轮，新建 {len(created)} 个目录{extra}，全部 {len(verified)} 个目录已核验存在。"
            self._insert_widget(NoticeBlock(notice, "success"))
            self._set_status(
                f"✅ 创建完成：共 {rounds} 轮，新建 {len(created)} 个目录{extra}，全部 {len(verified)} 个目录核验通过（已存在目录自动跳过）；最终目录树见下方。",
                "success",
            )
        if tree:
            root_path = Path(str(data.get("root") or self.root_edit.text().strip() or "."))
            root_name = root_path.name or str(root_path)
            self._insert_widget(AssistantMessage(
                f"**根目录：`{root_name}/`**\n\n```text\n{tree}\n```",
                badge="最终目录树", final=False,
            ))
        self._auto_scroll = True
        self._scroll_soon()
        self.workspace_changed.emit()

    def _on_failed(self, error: str) -> None:
        self._finalize_live_blocks("路径智能体 · 已中断")
        self._progress.setVisible(False)
        self._set_running(False)
        hint = "请检查 设置 → 模型服务 的连接配置与 设置 → 智能体 → 路径智能体 的模型设置；也可检查根目录是否可写后重试。"
        self._insert_widget(ErrorBlock("路径智能体执行失败", error, hint))
        self._set_status(f"❌ 执行失败：{error}", "danger")
        self.workspace_changed.emit()

    def _on_cancelled(self) -> None:
        self._finalize_live_blocks("路径智能体 · 已停止")
        self._progress.setVisible(False)
        self._set_running(False)
        self._insert_widget(NoticeBlock("已停止路径智能体（已创建的目录保留在根目录中）。", "warning"))
        self._set_status("已停止生成（已创建的目录保留）。", "warning")
        self.workspace_changed.emit()

    def _scroll_soon(self) -> None:
        if self._auto_scroll:
            QTimer.singleShot(0, self._scroll_to_bottom)
