"""右侧「智能体」面板：流式 LLM function calling + 可折叠思考 / 工具卡片 + 会话事件记录。"""
from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from typing import Any

from PySide6.QtCore import QEvent, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QFrame, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QScrollArea,
    QSizePolicy, QVBoxLayout, QWidget,
)

from ..agent import chgnet_tools
from ..agent import llm as llm_client
from ..agent import offline, prompts, specialist_tools, workflow_progress
from ..agent.tools import execute_tool, openai_tools, tool_result_for_llm
from ..core import attachments as attach_mod
from ..paths import DATA_DIR
from ..settings import agent_llm, agent_settings, llm_configured
from . import icons
from .chat_widgets import (
    AssistantMessage, ErrorBlock, NoticeBlock, QuestionBlock, StreamingNarration, ThinkingBlock, ToolBlock,
    TurnFooter, UserMessage, WelcomeBlock, format_question_answers,
)
from .flowchart import FloatingFlowchart, FlowchartCard
from .image_utils import ClickableImageLabel, load_scaled_pixmap
from .image_viewer import open_image_viewer
from .theme import COLORS, mono_family

DEFAULT_MAX_TOOL_ROUNDS = 1000
MAX_HISTORY_ITEMS = 80
MAX_HISTORY_CHARS = 95000
MAX_AUTO_CONTINUE = 3
# 模型只输出思考、正文为空（常见于思考耗尽 max_tokens，finish_reason=length）时的自动恢复重试次数
MAX_EMPTY_RESPONSE_RETRIES = 2
AUTO_CONTINUE_NOTE_PREFIX = "【自动续跑"

# 计划模式下，用户回复“确认/按这个方案执行/修改后直接执行”等即视为方案定稿：
# 自动切换到执行模式，并按最终确认的方案直接执行（无需用户再手动切换）。
_PLAN_QUESTION_RE = re.compile(r"[?？]")
_PLAN_QUESTION_START_RE = re.compile(r"^(?:是否|能否|可否|能不能|可不可以|要不要|怎么|如何|为什么|什么|何时|什么时候)")
_PLAN_QUESTION_END_RE = re.compile(r"(?:吗|呢)\s*$")
_PLAN_EN_EXACT_RE = re.compile(
    r"^(?:ok(?:ay)?|yes|yep|confirm(?:ed)?|approve(?:d)?|go ahead|proceed|run it|do it|start|execute|"
    r"execute (?:the )?plan|run (?:the )?plan|start (?:the )?plan|go for it)[!. ]*$",
    re.IGNORECASE,
)
_PLAN_MODIFY_RE = re.compile(
    r"(?:改成|改为|改一下|修改|调整|换成|换为|删除|去掉|增加|加上|不要|别用|但是|不过|另外|除了|先别|暂不|先不)"
)
_PUNCT = r",，、。.!！~～\s"
_PLAN_SHORT_CONFIRM_RE = re.compile(
    r"^(?:(?:嗯+|好的?|好吧|可以|行|没问题|ok|okay|yes|对|嗯嗯)[" + _PUNCT + r"]*)?"
    r"(?:(?:我)?(?:确认|确定|同意|批准|认可|通过|没问题|可以)(?:执行|方案|计划|无误|没问题|开始|吧|了|的|啦|哈)*[" + _PUNCT + r"]*)?"
    r"(?:(?:那|那就|就|请|现在|直接|立即|马上)?(?:按|照|按照|就按|就照)(?:这个|此|这版|上述|上面|修改后|修订后|最终|当前|最新|新的?|确认的?)?(?:的)?(?:方案|计划|流程|流程图)?(?:来|做|执行|开始|推进|办|吧|了)*[" + _PUNCT + r"]*)?"
    r"(?:(?:那|那就|就|请|现在|直接|立即|马上|开始|继续|执行|动手|开工)(?:开始|执行|开工|动手|推进|做|来吧?|吧|了)*[" + _PUNCT + r"]*)?"
    r"(?:吧|了|的|啊|呀|哈|啦)*[" + _PUNCT + r"]*$",
    re.IGNORECASE,
)
_PLAN_EXPLICIT_RUN_RE = re.compile(
    r"(?:"
    r"(?:直接|立即|马上|立刻就?|现在就?|开始|然后|接着|之后|最后|改完|修改后|修订后|确定后|确认后)(?:就)?(?:直接|立即|马上|立刻)?\s*[,，、]?\s*(?:按|照|执行|开始|开工|动手|推进|继续|做|来)"
    r"|(?:按|照|按照|就按|就照)(?:这个|此|这版|上述|上面|修改后|修订后|最终|当前|最新|新|确认的?)(?:的)?(?:方案|计划|流程|流程图)(?:来|做|执行|开始|推进|办|直接执行)?"
    r"|就(?:这么|这样|按这个|按此|按计划|按方案|照这个|照此)(?:执行|做|办|来|干|开始)"
    r"|(?:确认|同意|批准)(?:执行|按|照|修改后|修订后|最终|当前|最新|这个|此)"
    r"|(?:修改|改|调整)(?:后|完|好)(?:就)?(?:直接|立即|马上)?(?:执行|开始|按|照)"
    r"|(?:然后|接着)(?:直接|立即|马上)?(?:执行|开始|按这个|按方案|按计划|照这个)"
    r"|execute\s+(?:the\s+)?(?:plan|it)|run\s+(?:the\s+)?(?:plan|it)|go\s+ahead"
    r")",
    re.IGNORECASE,
)


def looks_like_plan_confirmation(text: str, has_plan: bool = True) -> bool:
    """判断用户消息是否表示“计划已确定/确认执行”（用于自动切到执行模式并按最终方案执行）。

    - 计划模式中提出修改但未要求执行（如“把频率改成只算吸附物”）返回 False，继续修订方案；
    - “确认”“没问题，按这个方案执行”“修改后直接执行”等返回 True；
    - 问句（如“按这个方案执行吗？”）不触发自动执行；
    - 没有流程图方案时一律返回 False（避免误触发）。
    """
    if not has_plan:
        return False
    raw = str(text or "").strip()
    if not raw:
        return False
    compact = re.sub(r"\s+", "", raw)
    if not compact:
        return False
    if _PLAN_QUESTION_RE.search(raw) or _PLAN_QUESTION_START_RE.search(compact) or _PLAN_QUESTION_END_RE.search(compact):
        return False
    low = re.sub(r"\s+", " ", raw.strip().lower())
    if _PLAN_EN_EXACT_RE.match(low):
        return True
    # 明确的执行指令（如“按最终方案直接执行”“改完直接执行”）优先
    if _PLAN_EXPLICIT_RUN_RE.search(compact):
        return True
    # 简短确认语（整句匹配，避免长需求文本里出现“执行/可以”被误判）
    if len(compact) <= 28 and _PLAN_SHORT_CONFIRM_RE.match(compact):
        if _PLAN_MODIFY_RE.search(compact):
            return False
        return True
    # 较长但明确表达“确认/同意方案/计划”的句子（若同时含修改意见则视为继续修订）
    if len(compact) <= 80 and re.search(
        r"(?:确认|确定|同意|批准|认可|通过|没问题|可以).{0,16}(?:方案|计划|流程|流程图)", compact
    ):
        if _PLAN_MODIFY_RE.search(compact):
            return False
        return True
    return False


_MIDWAY_PAUSE_PATTERNS = (
    r"需要我(?:直接|继续|现在|马上|立即)?(?:执行|开始|继续|做|计算|动手)",
    r"是否需要(?:我)?(?:直接|继续|现在|马上|立即)?(?:执行|开始|继续|做|计算)",
    r"(?:要|需要)(?:我)?(?:继续|开始|执行|动手)(?:吗|么)",
    r"(?:回复|可直接说|请回复|告诉我|说)[^。\n]{0,10}[「“\"']?(?:按方案继续|按计划继续|继续执行|继续|确认执行|开始执行|开始吧)",
    r"(?:是否|可否|能否)(?:继续|开始|执行|按[^。\n]{0,8}方案)",
    r"(?:你|您)(?:确认|同意|回复)后(?:我)?(?:再|就|开始|执行|继续)",
    r"(?:按方案继续|按计划继续|接着做|继续做完|我就(?:继续|开始|接着))",
    r"(?:是否现在开始|要我继续|需要我继续|需要我直接)",
)
_MIDWAY_OPTIONAL_RE = re.compile(
    r"(?:如需|如果需要|如想|若需|如果需要我)[^。\n]{0,12}(?:进一步|更多|后续|其他|额外)"
    r"|(?:继续|进一步|额外)[^。\n]{0,16}(?:其他体系|其他计算|其他任务|额外计算|更多计算|后续分析)"
)
_EXECUTION_INTENT_RE = re.compile(
    r"(?:继续|接着|执行|开始|直到|按(?:这个|此|上述|最终|修改后)?(?:方案|计划)|方案继续|确认|直接|做完|完成|计算|优化|频率|台阶图|建模|构建|生成|绘制)"
)


def looks_like_midway_pause(text: str) -> bool:
    """判断执行模式下的最终回复是否在“还有计划未完成时询问是否继续/把下一步推给用户”。"""
    raw = str(text or "").strip()
    if not raw:
        return False
    if _MIDWAY_OPTIONAL_RE.search(raw):
        return False
    return any(re.search(pattern, raw, re.IGNORECASE) for pattern in _MIDWAY_PAUSE_PATTERNS)


def _message_chars(msg: dict[str, Any]) -> int:
    total = 0
    content = msg.get("content")
    if isinstance(content, str):
        total += len(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                kind = part.get("type")
                if kind == "text":
                    total += len(str(part.get("text") or ""))
                elif kind == "image_path":
                    total += len(str(part.get("path") or "")) + 80
                else:
                    total += 60
            else:
                total += len(str(part))
    elif content is not None:
        total += len(str(content))
    for tc in msg.get("tool_calls") or []:
        total += len(str(tc))
    return total


def compact_history(history: list[dict[str, Any]], *, max_items: int = MAX_HISTORY_ITEMS,
                    max_chars: int = MAX_HISTORY_CHARS) -> list[dict[str, Any]]:
    """安全裁剪 LLM 历史：以完整工具调用组为单位丢弃中间较早记录，保留首条真实用户请求与最新消息。

    旧实现按条数从中间切到下一条 user，可能从“图像附件”内部 user 消息开始，把原始任务需求与已确认方案
    全部裁掉，导致模型丢失任务上下文并编造无关体系。此实现：
    - 绝不留下孤立的 tool / assistant(tool_calls) 消息；
    - 固定保留第一条真实用户消息（字符串内容）和最后一条消息；
    - 同时按条数与总字符数预算裁剪。
    """
    items = [dict(m) for m in (history or []) if isinstance(m, dict)]
    if not items:
        return []
    units: list[list[dict[str, Any]]] = []
    i = 0
    while i < len(items):
        m = items[i]
        if m.get("role") == "assistant" and m.get("tool_calls"):
            group = [m]
            i += 1
            while i < len(items) and items[i].get("role") == "tool":
                group.append(items[i])
                i += 1
            units.append(group)
        elif m.get("role") == "tool":
            # 孤立 tool 消息（不应出现；若旧历史已损坏则丢弃）
            i += 1
        else:
            units.append([m])
            i += 1
    if not units:
        return []
    total_items = sum(len(u) for u in units)
    total_chars = sum(_message_chars(m) for u in units for m in u)
    if total_items <= max_items and total_chars <= max_chars:
        return [m for u in units for m in u]
    pin_idx: int | None = None
    for idx, unit in enumerate(units):
        m = unit[0]
        content = m.get("content")
        if m.get("role") != "user":
            continue
        real_text = ""
        if isinstance(content, str):
            real_text = content
        elif isinstance(content, list):
            texts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
            real_text = "\n".join(texts).strip()
        if (
            real_text
            and not real_text.startswith(AUTO_CONTINUE_NOTE_PREFIX)
            and not real_text.startswith("以下是刚通过工具生成")
        ):
            pin_idx = idx
            break
    keep = [True] * len(units)
    last_idx = len(units) - 1
    for idx, unit in enumerate(units):
        if total_items <= max_items and total_chars <= max_chars:
            break
        if idx == pin_idx or idx == last_idx:
            continue
        keep[idx] = False
        total_items -= len(unit)
        total_chars -= sum(_message_chars(m) for m in unit)
    return [m for idx, unit in enumerate(units) if keep[idx] for m in unit]


def _sanitize_tool_result(result: dict[str, Any]) -> dict[str, Any]:
    """移除工具结果中的大体积 base64 data URL（仅保留 image_path 等元数据），避免会话/卡片存储膨胀。"""
    if not isinstance(result, dict):
        return result
    data = result.get("data")
    if isinstance(data, dict) and ("image_data_url" in data or "image_base64" in data):
        clean = dict(result)
        clean_data = {k: v for k, v in data.items() if k not in ("image_data_url", "image_base64")}
        clean_data["image_attached"] = True
        clean["data"] = clean_data
        return clean
    return result
# 会写入/改变工作区文件的工具（仅这些工具完成后刷新左侧目录树，避免只读工具也触发文件树重建）
WORKSPACE_CHANGING_TOOLS = {
    "save_structure", "create_directory", "create_directories", "build_calculation_paths", "mp_import_cif",
    "capture_viewer_screenshot", "cod_import_cif", "local_structure_import", "convert_structure",
    "chgnet_relax", "chgnet_bulk", "chgnet_single_point", "build_amorphous_structure",
}
# 会创建/修改结构文档的工具：回合结束时若尚未调用 audit_model，会自动补做一次模型审查
MODELING_TOOLS = {
    "cleave_surface", "build_supercell", "modify_lattice", "redefine_lattice", "flip_vacuum", "center_slab",
    "orient_standard", "add_adsorbate", "add_atom", "delete_atoms", "modify_atoms", "fix_atoms", "unfix_atoms",
    "translate_structure", "rotate_structure", "build_molecule", "hetero_stack", "build_hetero_from_match",
    "build_water_box", "wrap_atoms", "strip_adsorbates", "undo", "redo",
}


class LlmWorker(QThread):
    """后台流式调用 LLM：实时发出思考/正文增量，最终发出 done / failed / cancelled。"""

    thinking_delta = Signal(str)
    content_delta = Signal(str)
    done = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, llm_cfg: dict[str, Any], messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, parent=None) -> None:
        super().__init__(parent)
        self._llm = dict(llm_cfg)
        self._messages = messages
        self._tools = tools
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # noqa: D401
        llm_cfg = self._llm
        effort = str(llm_cfg.get("reasoning_effort") or "high").strip().lower()
        thinking = effort != "none"
        max_tokens = int(llm_cfg.get("max_tokens") or 8192)
        if thinking:
            max_tokens = max(max_tokens, 8192)
        try:
            result = llm_client.stream_chat_completion(
                llm_cfg, self._messages, self._tools,
                on_thinking=self.thinking_delta.emit, on_content=self.content_delta.emit,
                is_cancelled=self._cancel.is_set, max_tokens=max_tokens,
                reasoning_effort=effort, thinking=thinking,
                temperature=float(llm_cfg.get("temperature", 0.2) if llm_cfg.get("temperature") not in (None, "") else 0.2),
            )
            if self._cancel.is_set():
                self.cancelled.emit()
                return
            self.done.emit(result)
        except llm_client.LlmCancelled:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            if self._cancel.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))


class ChatInput(QPlainTextEdit):
    submit_requested = Signal()
    files_dropped = Signal(list)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier):
            event.accept()
            self.submit_requested.emit()
            return
        # Ctrl+V：剪贴板为图像时保存为临时 PNG 并作为图像引用附件
        if (
            event.key() == Qt.Key.Key_V
            and (event.modifiers() & Qt.KeyboardModifier.ControlModifier)
            and not (event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        ):
            try:
                clipboard = QApplication.clipboard()
                mime = clipboard.mimeData() if clipboard is not None else None
                if mime is not None and mime.hasImage():
                    image = clipboard.image()
                    if not image.isNull():
                        tmp_dir = DATA_DIR / "tmp"
                        tmp_dir.mkdir(parents=True, exist_ok=True)
                        path = tmp_dir / f"clipboard_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.png"
                        if image.save(str(path), "PNG"):
                            self.files_dropped.emit([str(path)])
                            event.accept()
                            return
            except Exception:
                pass
        super().keyPressEvent(event)

    @staticmethod
    def _local_file_urls(mime) -> list[str]:
        if mime is None or not mime.hasUrls():
            return []
        out: list[str] = []
        for url in mime.urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if path:
                    out.append(path)
        return out

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self._local_file_urls(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if self._local_file_urls(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = self._local_file_urls(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self.files_dropped.emit(paths)
            return
        super().dropEvent(event)


class ChatPanel(QWidget):

    def __init__(self, controller, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._history: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._busy = False
        self._loading = False
        self._worker: LlmWorker | None = None
        self._tool_rounds = 0
        self._max_tool_rounds = DEFAULT_MAX_TOOL_ROUNDS
        self._current_text = ""
        self._tools_disabled_notified = False
        # 会话信息
        self.session_id = ""
        self.session_title = "新会话"
        # 统一主控建模智能体（可使用全部建模 / 审查 / 路径 / MP-CIF 工具）与对话模式（execute 执行 / plan 计划）
        # 默认计划模式（只读分析 + 泳道流程图规划），用户切到「执行」后才修改结构/文件
        self._agent_key = "orchestrator"
        self._mode = "plan"
        # 回合状态
        self._turn_start = 0.0
        self._turn_tools = 0
        self._turn_thinking_chars = 0
        self._turn_rounds = 0
        self._turn_modified = False
        self._turn_audited = False
        self._turn_plan_confirmed = False
        self._turn_execution_intent = False
        self._auto_continue_count = 0
        self._empty_response_retry_count = 0
        self._tool_calls_batch: list[dict[str, Any]] = []
        self._round_images: list[dict[str, Any]] = []
        # 异步 CHGNet 任务等待（严格串行后台任务；QTimer 轮询状态，界面保持可操作）
        self._pending_tool: dict[str, Any] | None = None
        # 交互式提问等待（ask_user 暂停当前轮，用户提交问题卡片后继续后续步骤）
        self._pending_question: dict[str, Any] | None = None
        self._pending_timer = QTimer(self)
        self._pending_timer.setInterval(300)
        self._pending_timer.timeout.connect(self._on_pending_timer)
        self._pending_ui_last = 0.0
        # 流式正文渲染节流（避免每个 token 都重排 Markdown 导致卡顿）
        self._content_render_pending = ""
        self._content_render_timer = QTimer(self)
        self._content_render_timer.setSingleShot(True)
        self._content_render_timer.setInterval(45)
        self._content_render_timer.timeout.connect(self._flush_content_render)
        self._last_stream_scroll = 0.0
        # 工具调用期间延迟合并会话落盘，避免批量工具调用时反复写大 JSON 卡顿
        self._tool_notify_timer = QTimer(self)
        self._tool_notify_timer.setSingleShot(True)
        self._tool_notify_timer.setInterval(450)
        self._tool_notify_timer.timeout.connect(self._notify_changed)
        # 流程图执行进度跟踪（真实步骤状态：当前进行中/已完成/待执行/失败）
        self._workflow_tracker = workflow_progress.WorkflowProgressTracker()
        self._progress_ui_timer = QTimer(self)
        self._progress_ui_timer.setSingleShot(True)
        self._progress_ui_timer.setInterval(55)
        self._progress_ui_timer.timeout.connect(self._update_progress_ui)
        # 思考流式追加节流（避免每个 token 都 insertPlainText 导致长思考卡顿）
        self._thinking_pending = ""
        self._thinking_timer = QTimer(self)
        self._thinking_timer.setSingleShot(True)
        self._thinking_timer.setInterval(40)
        self._thinking_timer.timeout.connect(self._flush_thinking)
        # 长会话历史消息渐进渲染（先显示最近消息，较早事件分块插入，避免切换会话卡顿）
        self._pending_session_events: list[dict[str, Any]] = []
        self._session_render_token = 0
        self._history_render_timer = QTimer(self)
        self._history_render_timer.setSingleShot(True)
        self._history_render_timer.setInterval(12)
        self._history_render_timer.timeout.connect(self._render_history_chunk)
        # 当前流式块
        self._live_thinking: ThinkingBlock | None = None
        self._live_content: StreamingNarration | None = None
        self._live_content_buffer = ""
        self._round_start = 0.0
        self._round_thinking_chars = 0
        self._auto_scroll = True
        self._welcome: WelcomeBlock | None = None
        # 输入框附件（文件引用 / 图像引用）；整个智能体面板支持拖拽文件/图像作为引用
        self._attachments: list[dict[str, Any]] = []
        self._current_attachments: list[dict[str, Any]] = []
        self.setAcceptDrops(True)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(7)

        # ---------------- 顶栏：智能体 + 会话标题 + 模型徽标 + 操作按钮
        header = QHBoxLayout()
        header.setSpacing(7)
        icon_label = QLabel()
        icon_label.setPixmap(icons.pixmap("sparkles", COLORS["accent_hover"], 17))
        header.addWidget(icon_label)
        title = QLabel("智能体")
        title.setObjectName("SectionTitle")
        header.addWidget(title)
        self._session_label = QLabel("新会话")
        self._session_label.setStyleSheet(f"color: {COLORS['faint']}; font-size: 11px;")
        self._session_label.setMaximumWidth(150)
        header.addWidget(self._session_label)
        self._model_chip = QLabel("离线命令模式")
        header.addWidget(self._model_chip)
        header.addStretch(1)
        self._clear_btn = QPushButton()
        self._clear_btn.setProperty("variant", "tool")
        self._clear_btn.setIcon(icons.icon("trash", COLORS["muted"], 15))
        self._clear_btn.setToolTip("清空当前会话内容（会话仍保留在左侧会话列表）")
        self._clear_btn.setFixedSize(28, 28)
        self._clear_btn.clicked.connect(self.clear_chat)
        self._export_btn = QPushButton()
        self._export_btn.setProperty("variant", "tool")
        self._export_btn.setIcon(icons.icon("download", COLORS["muted"], 15))
        self._export_btn.setToolTip("导出当前会话（Markdown / JSON）")
        self._export_btn.setFixedSize(28, 28)
        self._export_btn.clicked.connect(self._on_export_clicked)
        help_btn = QPushButton()
        help_btn.setProperty("variant", "tool")
        help_btn.setIcon(icons.icon("circle-help", COLORS["muted"], 15))
        help_btn.setToolTip("查看离线命令示例")
        help_btn.setFixedSize(28, 28)
        help_btn.clicked.connect(lambda: self._handle_user_text("帮助"))
        header.addWidget(help_btn)
        header.addWidget(self._export_btn)
        header.addWidget(self._clear_btn)
        root.addLayout(header)

        # ---------------- 消息滚动区
        self._scroll = QScrollArea()
        self._scroll.setObjectName("ChatScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet(f"#ChatScroll {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border']}; border-radius: 15px; }}")
        self._content = QWidget()
        self._content.setObjectName("ChatContent")
        self._content.setStyleSheet("QWidget#ChatContent { background: transparent; }")
        self._vbox = QVBoxLayout(self._content)
        self._vbox.setContentsMargins(8, 10, 8, 8)
        self._vbox.setSpacing(8)
        self._vbox.addStretch(1)
        self._scroll.setWidget(self._content)
        bar = self._scroll.verticalScrollBar()
        bar.rangeChanged.connect(self._on_scroll_range)
        bar.valueChanged.connect(self._on_scroll_value)
        # 悬浮在会话框中的「当前进度追踪」最新流程图（切换会话/新流程图时自动更新；可收起展开）
        self._floating_flowchart = FloatingFlowchart(self._scroll.viewport())
        self._scroll.viewport().installEventFilter(self)
        root.addWidget(self._scroll, 1)

        # ---------------- 运行状态行
        self._status = QLabel("")
        self._status.setObjectName("Hint")
        self._status.setVisible(False)
        self._status.setStyleSheet(f"color: {COLORS['accent_hover']}; font-size: 11.5px; padding-left: 4px;")
        root.addWidget(self._status)

        # ---------------- 输入区（iOS 圆角 composer）
        composer = QFrame()
        composer.setObjectName("Composer")
        self._composer = composer
        comp_layout = QVBoxLayout(composer)
        comp_layout.setContentsMargins(11, 8, 8, 7)
        comp_layout.setSpacing(4)
        # 待发送附件栏（图像缩略图 / 文件引用 chip，可单独移除）
        self._attach_scroll = QScrollArea()
        self._attach_scroll.setObjectName("AttachScroll")
        self._attach_scroll.setWidgetResizable(True)
        self._attach_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._attach_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._attach_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._attach_scroll.setFixedHeight(46)
        self._attach_scroll.setStyleSheet(
            "#AttachScroll { background: transparent; border: none; }"
            "QScrollBar:horizontal { height: 4px; background: transparent; }"
        )
        self._attach_strip = QWidget()
        self._attach_strip.setObjectName("AttachStrip")
        self._attach_strip.setStyleSheet("QWidget#AttachStrip { background: transparent; }")
        self._attach_layout = QHBoxLayout(self._attach_strip)
        self._attach_layout.setContentsMargins(0, 0, 0, 0)
        self._attach_layout.setSpacing(5)
        self._attach_layout.addStretch(1)
        self._attach_scroll.setWidget(self._attach_strip)
        self._attach_scroll.setVisible(False)
        comp_layout.addWidget(self._attach_scroll)
        self.input = ChatInput()
        self.input.setPlaceholderText("描述目标；输入 @路径 引用文件，或拖拽 / 粘贴图片与文件到此处…")
        self.input.setFixedHeight(54)
        self.input.setStyleSheet("QPlainTextEdit { background: transparent; border: none; padding: 0px; font-size: 12.5px; }")
        self.input.submit_requested.connect(self._on_submit)
        self.input.files_dropped.connect(self._add_attachment_paths)
        comp_layout.addWidget(self.input)
        bottom = QHBoxLayout()
        bottom.setSpacing(6)
        # 执行 / 计划模式切换
        self._mode_btns: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("execute", "执行", "执行模式：允许调用全部建模、模型审查、保存与路径目录工具"),
            ("plan", "计划", "计划模式（PLAN MODE）：只读分析与规划，只允许只读工具 + present_workflow 流程图；不修改结构/文件。方案确定后回复「确认执行」会自动切到执行模式并按最终方案执行"),
        ):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setFixedHeight(26)
            btn.setMinimumWidth(40)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked=False, k=key: self.set_mode(k, announce=True))
            self._mode_btns[key] = btn
            bottom.addWidget(btn)
        bottom.addStretch(1)
        self._hint = QLabel("Enter 发送")
        self._hint.setStyleSheet(f"color: {COLORS['faint']}; font-size: 10.5px;")
        bottom.addWidget(self._hint)
        self.attach_btn = QPushButton()
        self.attach_btn.setToolTip("引用文件（只读参考；也可输入 @路径 或直接拖拽文件到输入框）")
        self.attach_btn.setFixedSize(30, 30)
        self.attach_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.attach_btn.setIcon(icons.icon("paperclip", COLORS["text_soft"], 15))
        self.attach_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: 1px solid {COLORS['border']}; border-radius: 10px; }}"
            f"QPushButton:hover {{ background: {COLORS['surface_alt']}; }}"
        )
        self.attach_btn.clicked.connect(self._choose_attach_files)
        bottom.addWidget(self.attach_btn)
        self.image_btn = QPushButton()
        self.image_btn.setToolTip("引用图像（支持 PNG/JPG 等；也可拖拽、Ctrl+V 粘贴截图）")
        self.image_btn.setFixedSize(30, 30)
        self.image_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.image_btn.setIcon(icons.icon("image", COLORS["text_soft"], 15))
        self.image_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: 1px solid {COLORS['border']}; border-radius: 10px; }}"
            f"QPushButton:hover {{ background: {COLORS['surface_alt']}; }}"
        )
        self.image_btn.clicked.connect(self._choose_attach_images)
        bottom.addWidget(self.image_btn)
        self.send_btn = QPushButton("发送")
        self.send_btn.setProperty("variant", "primary")
        self.send_btn.setIcon(icons.icon("send", "#FFFFFF", 14))
        self.send_btn.setFixedHeight(30)
        self.send_btn.setMinimumWidth(76)
        self.send_btn.clicked.connect(self._on_send_clicked)
        bottom.addWidget(self.send_btn)
        comp_layout.addLayout(bottom)
        root.addWidget(composer)

        self._refresh_controls()
        self._insert_welcome()
        self.refresh_model_status()

    # ======================================================================
    # 会话：标题 / 事件导出 / 载入（由主窗口的会话管理调用）
    # ======================================================================
    def is_busy(self) -> bool:
        return self._busy

    def set_session_title(self, title: str) -> None:
        self.session_title = str(title or "新会话").strip() or "新会话"
        fm = self._session_label.fontMetrics()
        self._session_label.setText(fm.elidedText(self.session_title, Qt.TextElideMode.ElideRight, 140))
        self._session_label.setToolTip(self.session_title)

    def export_session(self) -> dict[str, Any]:
        return {
            "id": self.session_id,
            "title": self.session_title,
            "agent": "orchestrator",
            "mode": self._mode,
            "events": list(self._events),
            "llm_history": list(self._history),
        }

    def load_session(self, data: dict[str, Any]) -> None:
        """从会话记录恢复消息流与 LLM 历史（不触发保存回调）。"""
        if self._busy:
            return
        self._loading = True
        try:
            self._clear_attachments()
            # 切换会话先立即清空上一会话的进度追踪（tracker + 悬浮卡片 + 定时刷新），
            # 避免新会话没有流程图时仍残留旧会话的「当前进度追踪」，也避免异步渲染期间显示旧进度。
            self._progress_ui_timer.stop()
            self._workflow_tracker.clear()
            self._set_floating_flowchart(None)
            self.session_id = str(data.get("id") or "")
            self.set_session_title(str(data.get("title") or "新会话"))
            # 统一主控智能体（旧会话里遗留的 agent 字段一律忽略/归并到 orchestrator）；未记录模式时默认计划模式
            self._agent_key = "orchestrator"
            mode = str(data.get("mode") or "plan").strip().lower()
            self._mode = "execute" if mode == "execute" else "plan"
            events = data.get("events") or []
            self._events = [dict(ev) for ev in events if isinstance(ev, dict)]
            self._history = [dict(m) for m in (data.get("llm_history") or []) if isinstance(m, dict)]
            # 恢复最近一次流程图方案（供计划修订 / 确认执行时作为最终方案上下文）
            latest_wf = None
            for ev in reversed(self._events):
                if ev.get("type") == "workflow" and isinstance(ev.get("payload"), dict) and ev["payload"].get("steps"):
                    latest_wf = ev["payload"]
                    break
            try:
                self.controller.last_workflow = latest_wf
            except Exception:
                pass
            # 先从事件重放恢复真实执行进度（最新流程图 + 之后全部工具调用），再据此渲染消息卡片
            try:
                rebuilt = workflow_progress.tracker_from_events(self._events)
                self._workflow_tracker = rebuilt if rebuilt is not None else workflow_progress.WorkflowProgressTracker()
            except Exception:
                self._workflow_tracker = workflow_progress.WorkflowProgressTracker()
            progress_payload: dict[str, Any] = {}
            if self._workflow_tracker.has_workflow():
                progress_payload = self._workflow_tracker.snapshot().get("payload") or {}
            last_wf_index = self._last_workflow_index()
            self._history_render_timer.stop()
            self._pending_session_events = []
            self._session_render_token += 1
            self._clear_layout()
            self._welcome = None
            # 批量重建消息控件时暂停重绘；长会话（>70 条事件）先同步渲染最近 30 条，较早事件分块后台插入
            events_to_render = list(self._events)
            pending_events: list[dict[str, Any]] = []
            if len(events_to_render) > 70:
                pending_events = events_to_render[:-30]
                events_to_render = events_to_render[-30:]
                start_offset = len(pending_events)
            else:
                start_offset = 0
            try:
                self._scroll.setUpdatesEnabled(False)
            except Exception:
                pass
            try:
                if not self._events:
                    self._insert_welcome()
                else:
                    self._welcome = WelcomeBlock(llm_configured(getattr(self.controller, "settings", {})),
                                                 self._current_model_name())
                    self._welcome.setVisible(False)
                    self._vbox.insertWidget(self._vbox.count() - 1, self._welcome)
                    for local_i, ev in enumerate(events_to_render):
                        idx = start_offset + local_i
                        try:
                            widget = self._widget_from_event(ev, progress_workflow=progress_payload if idx == last_wf_index else None)
                        except Exception:
                            widget = None
                        if widget is not None:
                            self._vbox.insertWidget(self._vbox.count() - 1, widget)
            finally:
                try:
                    self._scroll.setUpdatesEnabled(True)
                except Exception:
                    pass
            if pending_events:
                self._pending_session_events = pending_events
                self._history_render_timer.start()
            self._live_thinking = None
            self._live_content = None
            self._live_content_buffer = ""
            self._thinking_pending = ""
            self._thinking_timer.stop()
            self._progress_ui_timer.stop()
            self._update_progress_ui()
            self._status.setVisible(False)
            self._pending_tool = None
            self._pending_question = None
            self._pending_timer.stop()
            self._content_render_pending = ""
            self._content_render_timer.stop()
            self._tool_notify_timer.stop()
            self._set_busy(False)
            self._refresh_controls()
            self.refresh_model_status()
            self._auto_scroll = True
            self._scroll_soon()
        finally:
            self._loading = False

    def _render_history_chunk(self) -> None:
        """长会话较早事件分块插入（每块 12 条，随后让出事件循环，保持界面可交互）。"""
        pending = self._pending_session_events
        if not pending:
            return
        token = self._session_render_token
        take = 4
        chunk = pending[-take:]
        del pending[-take:]
        start_idx = len(pending)
        last_wf_index = self._last_workflow_index()
        progress_payload: dict[str, Any] = {}
        try:
            if self._workflow_tracker.has_workflow():
                progress_payload = self._workflow_tracker.snapshot().get("payload") or {}
        except Exception:
            pass
        base_index = 1 if self._welcome is not None else 0
        try:
            self._scroll.setUpdatesEnabled(False)
        except Exception:
            pass
        try:
            for j, ev in enumerate(chunk):
                idx = start_idx + j
                try:
                    widget = self._widget_from_event(ev, progress_workflow=progress_payload if idx == last_wf_index else None)
                except Exception:
                    widget = None
                if widget is not None:
                    try:
                        self._vbox.insertWidget(base_index + j, widget)
                    except Exception:
                        pass
        finally:
            try:
                self._scroll.setUpdatesEnabled(True)
            except Exception:
                pass
        if pending and token == self._session_render_token:
            self._history_render_timer.start()

    def new_empty_session(self, data: dict[str, Any]) -> None:
        """切换到全新的空会话。"""
        self.load_session(data)

    def _current_model_name(self) -> str:
        settings = getattr(self.controller, "settings", {})
        try:
            return str(agent_llm(settings, "orchestrator").get("model") or "")
        except Exception:
            return str((settings.get("llm") or {}).get("model") or "")

    # ---------------------- 执行 / 计划模式控制 ----------------------
    def current_agent(self) -> str:
        return "orchestrator"

    def current_mode(self) -> str:
        return self._mode

    def set_mode(self, mode: str, announce: bool = False) -> None:
        if self._busy:
            self._refresh_controls()
            return
        self._mode = "plan" if str(mode or "").strip().lower() == "plan" else "execute"
        self._refresh_controls()
        self.refresh_model_status()
        if not self._loading:
            self._notify_changed()  # 立即保存当前会话的模式，重启/切换会话后保持一致
        if announce:
            if self._mode == "plan":
                msg = "已切换到计划模式（只读）：只分析并输出方案/流程图，不修改结构或文件；方案确定后回复「确认执行」会自动按最终方案执行（也可手动切回「执行」）。"
            else:
                msg = "已切换到执行模式：主控建模智能体可正常调用建模、模型审查与计算路径目录工具；若已有确认方案将直接按方案执行。"
            self._status.setVisible(True)
            self._status.setText(("🧭 " if self._mode == "plan" else "⚡ ") + msg)
            QTimer.singleShot(4200, lambda: (not self._busy) and self._status.setVisible(False))

    def _refresh_controls(self) -> None:
        for key, btn in getattr(self, "_mode_btns", {}).items():
            active = key == self._mode
            if key == "plan":
                bg = COLORS.get("warning_soft", "#3A321A") if active else "transparent"
                fg = COLORS.get("warning", "#FF9F0A") if active else COLORS["muted"]
                border = COLORS.get("warning", "#FF9F0A") if active else COLORS["border"]
            else:
                bg = COLORS.get("accent_soft", "#12314F") if active else "transparent"
                fg = COLORS.get("accent_hover", "#5AC8FA") if active else COLORS["muted"]
                border = COLORS.get("accent", "#0A84FF") if active else COLORS["border"]
            btn.setChecked(active)
            btn.setStyleSheet(
                f"QPushButton {{ background: {bg}; color: {fg}; border: 1px solid {border}; border-radius: 8px;"
                f" padding: 2px 9px; font-size: 11px; font-weight: {'700' if active else '600'}; }}"
            )
        if hasattr(self, "_composer"):
            if self._mode == "plan":
                border = COLORS.get("warning", "#FF9F0A")
                self._composer.setStyleSheet(
                    f"#Composer {{ background: {COLORS['surface_sunken']}; border: 1.5px solid {border}; border-radius: 16px; }}"
                )
            else:
                self._composer.setStyleSheet(
                    f"#Composer {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border_strong']}; border-radius: 16px; }}"
                )
        if hasattr(self, "input"):
            if self._mode == "plan":
                self.input.setPlaceholderText("计划模式（只读）：描述目标（可 @路径 引用文件、拖拽/粘贴图像）→ 输出方案/流程图；回复「确认执行」自动执行…")
            else:
                self.input.setPlaceholderText("描述建模目标（@路径 引用文件、拖拽/粘贴图像）；例如：切 Cu(111) 4×4 slab 加 CO 并审查 / COD 检索 TiO2 CIF / 转成 XSD / CHGNet 弛豫 / 构建非晶…")

    def _widget_from_event(self, ev: dict[str, Any], progress_workflow: dict[str, Any] | None = None) -> QWidget | None:
        kind = ev.get("type")
        if kind == "user":
            return UserMessage(str(ev.get("text") or ""), str(ev.get("time") or ""), attachments=ev.get("attachments") or [])
        if kind == "thinking":
            block = ThinkingBlock()
            block.set_text(str(ev.get("text") or ""))
            block.finish(float(ev.get("seconds") or 0.0))
            return block
        if kind == "narration":
            widget = StreamingNarration(badge=str(ev.get("badge") or "智能体"))
            widget.append(str(ev.get("text") or ""))
            widget.finish(badge=str(ev.get("badge") or "智能体"))
            return widget
        if kind == "assistant":
            badge = str(ev.get("badge") or "智能体")
            if ev.get("render") == "stream":
                widget = StreamingNarration(badge=badge)
                widget.append(str(ev.get("text") or ""))
                widget.finish(badge=badge)
                return widget
            return AssistantMessage(str(ev.get("text") or ""), badge=badge, final=bool(ev.get("final", True)))
        if kind == "tool":
            name = str(ev.get("name") or "")
            args = ev.get("args") if isinstance(ev.get("args"), dict) else {}
            result = ev.get("result") if isinstance(ev.get("result"), dict) else {"ok": True, "message": ""}
            block = ToolBlock(name, args)
            block.set_running()
            block.finish(result, float(ev.get("seconds") or 0.0))
            return block
        if kind == "workflow":
            payload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {"steps": []}
            if isinstance(progress_workflow, dict) and progress_workflow.get("steps"):
                payload = progress_workflow
            return FlowchartCard(payload)
        if kind == "question":
            qpayload = ev.get("payload") if isinstance(ev.get("payload"), dict) else {}
            return QuestionBlock(
                qpayload, answers=ev.get("answers") if isinstance(ev.get("answers"), list) else None,
                status=str(ev.get("status") or "pending"), interactive=False,
            )
        if kind == "notice":
            return NoticeBlock(str(ev.get("text") or ""), str(ev.get("kind") or "info"))
        if kind == "error":
            return ErrorBlock(str(ev.get("title") or "错误"), str(ev.get("message") or ""), str(ev.get("hint") or ""))
        if kind == "footer":
            return TurnFooter(str(ev.get("text") or ""))
        return None

    def _notify_changed(self) -> None:
        if self._loading:
            return
        cb = getattr(self.controller, "_on_chat_changed", None)
        if callable(cb):
            try:
                cb()
            except Exception:
                pass

    # ======================================================================
    # 模型状态 / 欢迎页
    # ======================================================================
    def refresh_model_status(self) -> None:
        settings = self.controller.settings if hasattr(self.controller, "settings") else {}
        if llm_configured(settings):
            try:
                llm = agent_llm(settings, "orchestrator")
            except Exception:
                llm = dict(settings.get("llm") or {})
            mode = " · 计划模式" if self._mode == "plan" else ""
            self._model_chip.setText(f" {llm.get('model', '')}{mode} ")
            self._model_chip.setStyleSheet(
                (f"background: {COLORS.get('warning_soft', '#3A321A')}; color: {COLORS.get('warning', '#FF9F0A')};" if self._mode == "plan" else
                 f"background: {COLORS['success_soft']}; color: {COLORS['success']};")
                + " border-radius: 9px; padding: 2px 8px; font-size: 10.5px; font-weight: 600;"
            )
            try:
                spec = agent_settings(settings, "orchestrator")
            except Exception:
                spec = {}
            override = f"（主控智能体覆盖：{spec.get('model')}）" if spec.get("model") else ""
            mode_note = "当前为计划模式：仅只读 + 流程图规划" if self._mode == "plan" else "当前为执行模式：全部建模与审查工具可用（建模 / 模型审查 / 路径目录 / MP-CIF）"
            self._model_chip.setToolTip(f"{mode_note}\n{llm.get('base_url', '')}\n{override or ('配置文件：' + 'config.ini')}")
        else:
            self._model_chip.setText(" 离线命令模式 ")
            self._model_chip.setStyleSheet(
                f"background: {COLORS['warning_soft']}; color: {COLORS['warning']}; border-radius: 9px;"
                f" padding: 2px 8px; font-size: 10.5px; font-weight: 600;"
            )
            self._model_chip.setToolTip("尚未配置 LLM：使用内置规则解析常见建模指令。\n可在右上角设置 → 模型服务中配置 OpenAI 兼容接口。")

    # ---------------------- 操作提示（Toast 通知） ----------------------
    def _voice_toast(self, text: str, kind: str = "info", ms: int = 3200) -> None:
        toast = getattr(self.controller, "toast", None)
        if toast is not None and hasattr(toast, "show_message"):
            try:
                toast.show_message(text, kind, ms)
                return
            except Exception:
                pass
        try:
            self._status.setVisible(True)
            self._status.setText(text)
            QTimer.singleShot(ms, lambda: (not self._busy) and self._status.setVisible(False))
        except Exception:
            pass

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self._history_render_timer.stop()
            self._pending_session_events = []
            self._session_render_token += 1
            self._progress_ui_timer.stop()
            self._thinking_timer.stop()
            self._content_render_timer.stop()
            self._tool_notify_timer.stop()
            self._pending_timer.stop()
            self._pending_tool = None
            self._pending_question = None
        except Exception:
            pass
        super().closeEvent(event)

    def _insert_welcome(self) -> None:
        settings = getattr(self.controller, "settings", {})
        configured = llm_configured(settings)
        self._welcome = WelcomeBlock(configured, self._current_model_name())
        self._vbox.insertWidget(0, self._welcome)

    def _add_widget(self, widget: QWidget, event: dict[str, Any] | None = None) -> None:
        """插入到 stretch 之前，并按需自动滚动到底部；可同时记录会话事件。"""
        self._vbox.insertWidget(self._vbox.count() - 1, widget)
        if event is not None and not self._loading:
            self._events.append(event)
        self._scroll_soon()

    def _scroll_soon(self) -> None:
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

    def _set_floating_flowchart(self, payload: dict[str, Any] | None, progress: dict[str, Any] | None = None) -> None:
        try:
            if isinstance(payload, dict) and payload.get("steps"):
                self._floating_flowchart.set_progress(payload, progress)
                self._floating_flowchart.show()
                self._floating_flowchart.raise_()
                QTimer.singleShot(0, self._position_floating_flowchart)
            else:
                self._floating_flowchart.clear_flowchart()
        except Exception:
            pass

    def _last_workflow_index(self) -> int:
        for i in range(len(self._events) - 1, -1, -1):
            ev = self._events[i]
            if isinstance(ev, dict) and ev.get("type") == "workflow" and isinstance(ev.get("payload"), dict) and ev["payload"].get("steps"):
                return i
        return -1

    def _schedule_progress_ui(self) -> None:
        if not self._progress_ui_timer.isActive():
            self._progress_ui_timer.start()

    def _progress_on_tool_start(self, name: str, args: dict[str, Any] | None = None) -> None:
        try:
            if self._workflow_tracker.on_tool_start(name, args or {}) is not None:
                self._schedule_progress_ui()
        except Exception:
            pass

    def _progress_on_tool_end(self, name: str, result: dict[str, Any] | None) -> None:
        try:
            if self._workflow_tracker.on_tool_end(name, result or {}) is not None:
                self._schedule_progress_ui()
        except Exception:
            pass

    def _update_progress_ui(self) -> None:
        try:
            self._progress_ui_timer.stop()
            if not self._workflow_tracker.has_workflow():
                # 没有流程图（如新会话 / 仅聊天会话）时必须清空并隐藏悬浮进度卡片，不能保留上一会话内容
                self._set_floating_flowchart(None)
                return
            snap = self._workflow_tracker.snapshot()
            self._set_floating_flowchart(snap.get("payload") or {}, snap.get("progress") or {})
        except Exception:
            pass

    def _position_floating_flowchart(self) -> None:
        try:
            if not self._floating_flowchart.has_flowchart():
                return
            vp = self._scroll.viewport()
            width = max(240, min(336, vp.width() - 24))
            self._floating_flowchart.position_in(vp, width)
        except Exception:
            pass

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        try:
            if obj is self._scroll.viewport() and event.type() == QEvent.Type.Resize:
                QTimer.singleShot(0, self._position_floating_flowchart)
        except Exception:
            pass
        return super().eventFilter(obj, event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._floating_flowchart.has_flowchart():
            QTimer.singleShot(0, self._position_floating_flowchart)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        try:
            self._content.setMaximumWidth(max(120, self._scroll.viewport().width()))
        except Exception:
            pass
        if hasattr(self, "_floating_flowchart") and self._floating_flowchart.has_flowchart():
            QTimer.singleShot(0, self._position_floating_flowchart)

    def _clear_layout(self) -> None:
        while self._vbox.count() > 1:
            item = self._vbox.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def clear_chat(self) -> None:
        """清空当前会话的消息内容（会话本身保留）。"""
        if self._busy:
            return
        self._clear_attachments()
        self._history_render_timer.stop()
        self._pending_session_events = []
        self._session_render_token += 1
        self._history.clear()
        self._events.clear()
        self._pending_tool = None
        self._pending_question = None
        self._pending_timer.stop()
        self._reset_content_render()
        self._thinking_pending = ""
        self._thinking_timer.stop()
        self._tool_notify_timer.stop()
        self._progress_ui_timer.stop()
        try:
            self.controller.last_workflow = None
        except Exception:
            pass
        self._workflow_tracker.clear()
        self._set_floating_flowchart(None)
        self._clear_layout()
        self._insert_welcome()
        self.refresh_model_status()
        self._auto_scroll = True
        self._scroll_soon()
        self._notify_changed()

    # ======================================================================
    # 输入与回合控制
    # ======================================================================
    def _on_send_clicked(self) -> None:
        if self._busy:
            self._stop_generation()
        else:
            self._on_submit()

    def _on_submit(self) -> None:
        if self._busy:
            return
        text = self.input.toPlainText().strip()
        pending = list(self._attachments)
        # 文本中的 @路径 引用自动解析为附件（仅当文件真实存在时生效）
        try:
            ws = getattr(self.controller, "workspace_dir", None)
            at_atts = attach_mod.parse_at_references(text, ws) if text else []
        except Exception:
            at_atts = []
        merged: list[dict[str, Any]] = []
        seen: set[str] = set()
        for att in pending + at_atts:
            path = str(att.get("path") or "")
            if not path or path in seen:
                continue
            seen.add(path)
            merged.append(att)
        if not text and not merged:
            return
        self.input.setPlainText("")
        self._clear_attachments()
        self._handle_user_text(text, attachments=merged)

    def _set_busy(self, busy: bool, status_text: str = "") -> None:
        self._busy = busy
        self._clear_btn.setEnabled(not busy)
        for btn in getattr(self, "_mode_btns", {}).values():
            btn.setEnabled(not busy)
        self._status.setVisible(bool(status_text))
        if status_text:
            self._status.setText(status_text)
        if busy:
            self.send_btn.setText("停止")
            self.send_btn.setIcon(icons.icon("square", "#FFFFFF", 12))
            self.send_btn.setToolTip("停止生成（保留已输出内容）")
        else:
            self.send_btn.setText("发送")
            self.send_btn.setIcon(icons.icon("send", "#FFFFFF", 14))
            self.send_btn.setToolTip("发送（Enter）")
            self.send_btn.setEnabled(True)
            self.refresh_model_status()

    def _handle_user_text(self, text: str, attachments: list[dict[str, Any]] | None = None) -> None:
        text = (text or "").strip()
        atts = []
        seen: set[str] = set()
        ws = getattr(self.controller, "workspace_dir", None)
        for a in attachments or []:
            if not isinstance(a, dict):
                continue
            path = str(a.get("path") or "")
            if not path or path in seen:
                continue
            try:
                att = attach_mod.prepare_attachment(path, ws)
            except Exception:
                att = dict(a)
            att["kind"] = "image" if att.get("kind") == "image" or attach_mod.is_image_path(path) else "file"
            seen.add(path)
            atts.append(att)
        if not text and not atts:
            return
        if self._busy:
            return
        if not text:
            text = "请查看以下引用的文件/图像并协助分析。"
        self._current_text = text
        self._current_attachments = atts
        self._auto_scroll = True
        if self._welcome is not None:
            self._welcome.setVisible(False)
        stamp = datetime.now().strftime("%H:%M")
        display_atts = [
            {k: a.get(k) for k in ("path", "name", "rel", "kind", "size", "ext")} for a in atts
        ]
        self._add_widget(
            UserMessage(text, stamp, attachments=display_atts),
            event={"type": "user", "text": text, "time": stamp, "attachments": display_atts},
        )
        self._notify_changed()
        self._turn_start = time.perf_counter()
        self._turn_tools = 0
        self._turn_thinking_chars = 0
        self._turn_rounds = 0
        self._turn_modified = False
        self._turn_audited = False
        self._turn_plan_confirmed = False
        self._turn_execution_intent = False
        prev_chgnet_intent = bool(getattr(self.controller, "chgnet_explicit_request", False))
        self.controller.chgnet_explicit_request = chgnet_tools.text_requests_chgnet(text)
        self._auto_continue_count = 0
        self._empty_response_retry_count = 0
        self._pending_tool = None
        self._pending_timer.stop()
        self._content_render_pending = ""
        self._content_render_timer.stop()
        settings = getattr(self.controller, "settings", {})
        if not llm_configured(settings):
            if self._mode == "plan":
                msg = "计划模式需要配置 LLM（设置 → 模型服务）：计划模式只读分析并用流程图输出方案，不会执行离线建模命令。"
                self._add_widget(NoticeBlock(msg, "warning"), event={"type": "notice", "text": msg, "kind": "warning"})
                self._finish_turn("未执行", footer=False)
                return
            self._run_offline(text, badge="离线命令 · 未配置 LLM")
            return
        # 计划模式中，用户确认方案（或要求“修改后直接执行”）→ 自动切到执行模式，按最终确认的方案直接执行
        if self._mode == "plan":
            wf = self._current_workflow_payload()
            if wf is not None and looks_like_plan_confirmation(text, True):
                self.set_mode("execute", announce=False)
                self._turn_plan_confirmed = True
                self._turn_execution_intent = True
                # 确认执行沿用用户在制定计划时对 CHGNet 计算的明确请求（若当前确认语句本身也提到 CHGNet 则同样放行）
                self.controller.chgnet_explicit_request = bool(
                    chgnet_tools.text_requests_chgnet(text) or prev_chgnet_intent
                )
                note = "已确认计划：自动切换到执行模式，直接按最终确认的方案执行。"
                self._add_widget(NoticeBlock(note, "success"), event={"type": "notice", "text": note, "kind": "success"})
                self._notify_changed()
        if self._mode == "execute" and not self._turn_execution_intent:
            self._turn_execution_intent = bool(_EXECUTION_INTENT_RE.search(text))
        try:
            context = prompts.build_context_block(self.controller)
        except Exception as exc:  # noqa: BLE001
            context = f"[当前软件状态读取失败：{exc}]"
        if self._turn_plan_confirmed:
            extra = (
                "\n\n[计划确认] 用户已确认计划，系统已自动从计划模式切换到执行模式。"
                "请直接按最近一次确认的最终方案连续执行，不要再次询问确认或切换模式。"
            )
            wf = self._current_workflow_payload()
            if wf is not None:
                brief = prompts.workflow_brief(wf)
                if brief:
                    extra += "\n[最终确认方案]\n" + brief
            context = f"{context}{extra}"
        try:
            llm_content = attach_mod.build_llm_user_content(text, atts, ws, context=context)
        except Exception:
            llm_content = f"{text}\n\n{context}"
        self._history.append({"role": "user", "content": llm_content})
        self._trim_history()
        self._tool_rounds = 0
        self._start_round()

    # ---------------------- 输入框附件（文件 / 图像引用） ----------------------
    @staticmethod
    def _drop_local_files(mime) -> list[str]:
        if mime is None or not mime.hasUrls():
            return []
        out: list[str] = []
        for url in mime.urls():
            if url.isLocalFile():
                path = url.toLocalFile()
                if path:
                    out.append(path)
        return out

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        if self._drop_local_files(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:  # noqa: N802
        if self._drop_local_files(event.mimeData()):
            event.acceptProposedAction()
            return
        super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:  # noqa: N802
        paths = self._drop_local_files(event.mimeData())
        if paths:
            event.acceptProposedAction()
            self._add_attachment_paths(paths)
            return
        super().dropEvent(event)

    def _choose_attach_files(self) -> None:
        if self._busy:
            return
        start = str(getattr(self.controller, "workspace_dir", "") or "")
        paths, _ = QFileDialog.getOpenFileNames(self, "引用文件（只读参考，随消息发送给智能体）", start, "所有文件 (*.*)")
        if paths:
            self._add_attachment_paths(paths)

    def _choose_attach_images(self) -> None:
        if self._busy:
            return
        start = str(getattr(self.controller, "workspace_dir", "") or "")
        paths, _ = QFileDialog.getOpenFileNames(
            self, "引用图像（可放大查看并作为多模态输入）", start,
            "图像文件 (*.png *.jpg *.jpeg *.webp *.bmp *.gif *.tif *.tiff *.svg);;所有文件 (*.*)",
        )
        if paths:
            self._add_attachment_paths(paths)

    def _add_attachment_paths(self, paths: list[str]) -> None:
        if self._busy:
            return
        ws = getattr(self.controller, "workspace_dir", None)
        existing = {str(a.get("path") or "") for a in self._attachments}
        errors: list[str] = []
        added = 0
        for raw in paths or []:
            try:
                att = attach_mod.prepare_attachment(raw, ws)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{Path(str(raw)).name}: {exc}")
                continue
            if att["path"] in existing:
                continue
            if len(self._attachments) >= 16:
                errors.append("最多一次引用 16 个文件/图像")
                break
            self._attachments.append(att)
            existing.add(att["path"])
            added += 1
        if added:
            self._rebuild_attach_bar()
        if errors:
            self._voice_toast("附件：" + "；".join(errors[:2]), "warning", 3600)
        elif added == 1:
            att = self._attachments[-1]
            self._voice_toast(f"已引用{'图像' if att.get('kind') == 'image' else '文件'}：{att.get('name')}（发送时生效）", "info", 2000)

    def _remove_attachment(self, index: int) -> None:
        if 0 <= index < len(self._attachments):
            self._attachments.pop(index)
            self._rebuild_attach_bar()

    def _clear_attachments(self) -> None:
        self._attachments = []
        if hasattr(self, "_attach_layout"):
            self._rebuild_attach_bar()

    def _rebuild_attach_bar(self) -> None:
        if not hasattr(self, "_attach_layout"):
            return
        while self._attach_layout.count():
            item = self._attach_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        if not self._attachments:
            self._attach_scroll.setVisible(False)
            return
        ws = getattr(self.controller, "workspace_dir", None)
        for idx, att in enumerate(self._attachments):
            chip = QFrame()
            chip.setObjectName("AttachChip")
            chip.setStyleSheet(
                f"#AttachChip {{ background: {COLORS['surface_alt']}; border: 1px solid {COLORS['border']}; border-radius: 10px; }}"
            )
            hl = QHBoxLayout(chip)
            hl.setContentsMargins(4, 3, 4, 3)
            hl.setSpacing(5)
            path = str(att.get("path") or "")
            name = str(att.get("name") or Path(path).name)
            if att.get("kind") == "image":
                thumb = ClickableImageLabel("")
                thumb.setStyleSheet("background: transparent;")
                pm = load_scaled_pixmap(path, max_width=38, max_height=34)
                if not pm.isNull():
                    dpr = float(pm.devicePixelRatio() or 1.0)
                    thumb.setPixmap(pm)
                    thumb.setFixedSize(max(20, int(round(pm.width() / dpr))), max(20, int(round(pm.height() / dpr))))
                    thumb.clicked.connect(lambda p=path, n=name: open_image_viewer(self, p, title=n))
                else:
                    thumb.setText("🖼")
                    thumb.setStyleSheet("color: #FFFFFF; background: transparent; font-size: 15px;")
                hl.addWidget(thumb)
            else:
                ic = QLabel("📎")
                ic.setStyleSheet("background: transparent; font-size: 12px;")
                hl.addWidget(ic)
            label_text = name if len(name) <= 18 else name[:16] + "…"
            lbl = QLabel(label_text)
            lbl.setStyleSheet(f"color: {COLORS['text']}; font-size: 10.5px; background: transparent;")
            lbl.setToolTip(f"{'图像' if att.get('kind') == 'image' else '文件'}引用：{att.get('rel') or path}\n{attach_mod.format_size(int(att.get('size') or 0))}（发送消息时提供给智能体）")
            hl.addWidget(lbl)
            rm = QPushButton("×")
            rm.setFixedSize(18, 18)
            rm.setCursor(Qt.CursorShape.PointingHandCursor)
            rm.setToolTip("移除该引用")
            rm.setStyleSheet(
                f"QPushButton {{ background: transparent; color: {COLORS['muted']}; border: none; font-size: 12px; font-weight: 700; }}"
                f"QPushButton:hover {{ color: {COLORS['danger']}; }}"
            )
            rm.clicked.connect(lambda checked=False, i=idx: self._remove_attachment(i))
            hl.addWidget(rm)
            self._attach_layout.addWidget(chip)
        self._attach_layout.addStretch(1)
        self._attach_scroll.setVisible(True)

    @staticmethod
    def _clean_path_hint(att: dict[str, Any], ws) -> str:
        return f"{att.get('rel') or att.get('path')}（{attach_mod.format_size(int(att.get('size') or 0))}）"

    def _current_workflow_payload(self) -> dict[str, Any] | None:
        try:
            return prompts.latest_workflow(self.controller, self._events)
        except Exception:
            return None

    def _notify_workspace_changed(self) -> None:
        """工具执行后立即通知主窗口刷新左侧目录树（文件系统监听/轮询之外的即时通道）。"""
        cb = getattr(self.controller, "refresh_workspace_files", None)
        if callable(cb):
            try:
                cb()
            except Exception:
                pass

    def _on_export_clicked(self) -> None:
        cb = getattr(self.controller, "action_export_session", None)
        if callable(cb):
            try:
                cb()
            except Exception as exc:  # noqa: BLE001
                self._status.setVisible(True)
                self._status.setText(f"导出会话失败：{exc}")

    def _trim_history(self) -> None:
        self._history = compact_history(self._history)

    def _run_offline(self, text: str, badge: str = "离线命令") -> None:
        started = time.perf_counter()
        self.controller.chgnet_explicit_request = chgnet_tools.text_requests_chgnet(text)
        try:
            response = offline.interpret(self.controller, text)
        except Exception as exc:  # noqa: BLE001
            response = f"❌ 执行失败：{type(exc).__name__}: {exc}"
        self._add_widget(AssistantMessage(response, badge="离线命令", final=True),
                         event={"type": "assistant", "text": response, "badge": "离线命令", "final": True, "render": "message"})
        footer = f"离线命令 · 用时 {time.perf_counter() - started:.2f} s"
        self._add_widget(TurnFooter(footer), event={"type": "footer", "text": footer})
        self._history.append({"role": "user", "content": text})
        self._history.append({"role": "assistant", "content": response})
        self._trim_history()
        self._set_busy(False)
        self._notify_changed()

    # ======================================================================
    # LLM 流式回合
    # ======================================================================
    def _start_round(self, *, force_no_thinking: bool = False) -> None:
        settings = self.controller.settings
        plan_mode = self._mode == "plan"
        try:
            llm_cfg = agent_llm(settings, "orchestrator")
        except Exception:
            llm_cfg = dict(settings.get("llm") or {})
        self._max_tool_rounds = max(1, int(llm_cfg.get("max_tool_rounds") or DEFAULT_MAX_TOOL_ROUNDS))
        if force_no_thinking:
            # 恢复重试：关闭深度思考，避免再次把全部输出预算耗在 reasoning_content 上
            llm_cfg["reasoning_effort"] = "none"
        system_prompt = prompts.SYSTEM_PROMPT
        if plan_mode:
            system_prompt += "\n\n" + prompts.PLAN_MODE_INSTRUCTION
        elif self._turn_plan_confirmed:
            system_prompt += "\n\n" + prompts.CONFIRMED_PLAN_INSTRUCTION
        if force_no_thinking:
            system_prompt += (
                "\n\n【空回复恢复模式】上一轮只输出了思考内容（reasoning_content）而没有返回正文或工具调用。"
                "本轮已关闭深度思考：请直接基于已完成的思考执行下一步——要么立即调用所需工具，要么输出简洁清晰的最终答复；"
                "不要重复或重新展开长思考过程。"
            )
        # 每次请求都附带会话任务锚点：即使 llm_history 被裁剪，也不会丢失用户原始需求与最终方案
        try:
            anchor = prompts.build_task_anchor(self.controller, self._events)
            if anchor:
                system_prompt += "\n\n" + anchor
        except Exception:
            pass
        messages = [{"role": "system", "content": system_prompt}] + llm_client.expand_history_images(self._history)
        allowed = specialist_tools.allowed_tools_for("orchestrator", "plan" if plan_mode else "execute")
        tool_schemas = openai_tools(allowed)
        self._live_thinking = None
        self._live_content = None
        self._live_content_buffer = ""
        self._round_start = time.perf_counter()
        self._round_thinking_chars = 0
        self._turn_rounds += 1
        mode_label = " · 计划模式" if plan_mode else ""
        self._set_busy(True, f"⏳ 正在请求 {llm_cfg.get('model', '')}（第 {self._turn_rounds} 轮 · 主控智能体{mode_label}）…")
        worker = LlmWorker(llm_cfg, messages, tool_schemas, self)
        worker.thinking_delta.connect(self._on_thinking_delta)
        worker.content_delta.connect(self._on_content_delta)
        worker.done.connect(self._on_llm_done)
        worker.failed.connect(self._on_llm_failed)
        worker.cancelled.connect(self._on_llm_cancelled)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _from_current_worker(self) -> bool:
        sender = self.sender()
        return sender is None or sender is self._worker

    def _stream_scroll_soon(self) -> None:
        now = time.perf_counter()
        if now - self._last_stream_scroll >= 0.12:
            self._last_stream_scroll = now
            self._scroll_soon()

    def _on_thinking_delta(self, delta: str) -> None:
        if not self._busy or not delta or not self._from_current_worker():
            return
        if self._live_thinking is None:
            self._live_thinking = ThinkingBlock()
            self._add_widget(self._live_thinking)
        # 节流：token 先累积，约 40ms 批量写入 QPlainTextEdit，避免长思考流式卡顿
        self._thinking_pending += delta
        if not self._thinking_timer.isActive():
            self._thinking_timer.start()
        self._round_thinking_chars += len(delta)
        self._turn_thinking_chars += len(delta)
        now = time.perf_counter()
        if now - getattr(self, "_thinking_status_last", 0.0) >= 0.12:
            self._thinking_status_last = now
            self._status.setText(f"🧠 模型正在思考… {self._round_thinking_chars} 字")
        self._stream_scroll_soon()

    def _on_content_delta(self, delta: str) -> None:
        if not self._busy or not delta or not self._from_current_worker():
            return
        if self._live_content is None:
            self._live_content = StreamingNarration(badge="智能体 · 生成中")
            self._add_widget(self._live_content)
        # 节流渲染：token 只累积文本，最多约 20fps 重新渲染 Markdown，避免长时间流式输出卡顿
        self._live_content_buffer += delta
        self._content_render_pending += delta
        if not self._content_render_timer.isActive():
            self._content_render_timer.start()
        self._status.setText("✍️ 正在输出回复…")

    def _flush_thinking(self) -> None:
        self._thinking_timer.stop()
        pending = self._thinking_pending
        self._thinking_pending = ""
        if pending and self._live_thinking is not None:
            try:
                self._live_thinking.append(pending)
                self._stream_scroll_soon()
            except Exception:
                pass

    def _flush_content_render(self) -> None:
        self._content_render_timer.stop()
        pending = self._content_render_pending
        self._content_render_pending = ""
        if pending and self._live_content is not None:
            try:
                self._live_content.append(pending)
                self._stream_scroll_soon()
            except Exception:
                pass

    def _reset_content_render(self) -> None:
        self._content_render_timer.stop()
        self._content_render_pending = ""
        self._thinking_timer.stop()
        self._thinking_pending = ""

    def _finalize_thinking(self) -> None:
        self._flush_thinking()
        if self._live_thinking is not None:
            seconds = time.perf_counter() - self._round_start
            text = self._live_thinking.text()
            self._live_thinking.finish(seconds)
            self._live_thinking = None
            if text.strip():
                if not self._loading:
                    self._events.append({"type": "thinking", "text": text, "seconds": round(seconds, 2)})
                self._notify_changed()

    def _finalize_content(self, badge: str, keep_empty: bool = False, record_type: str = "narration",
                          final: bool = False) -> str:
        """结束当前流式正文块；返回文本。空内容且 keep_empty=False 时移除该块。"""
        self._flush_content_render()
        widget = self._live_content
        text = self._live_content_buffer
        self._live_content = None
        self._live_content_buffer = ""
        if widget is None:
            self._reset_content_render()
            return ""
        if text.strip() or keep_empty:
            widget.finish(badge=badge)
            if text.strip() and not self._loading:
                self._events.append({
                    "type": record_type, "text": text, "badge": badge, "render": "stream", "final": bool(final),
                })
            return text
        widget.setParent(None)
        widget.deleteLater()
        return ""

    def _on_llm_done(self, result: dict[str, Any]) -> None:
        if not self._busy or not self._from_current_worker():
            return
        content = str(result.get("content") or "").strip()
        raw_tool_calls = result.get("tool_calls") or []
        tool_calls: list[dict[str, Any]] = []
        for i, c in enumerate(raw_tool_calls):
            item = dict(c)
            item["id"] = str(item.get("id") or f"call_{self._turn_rounds}_{i}")
            item["name"] = str(item.get("name") or "")
            item["arguments"] = item.get("arguments") or "{}"
            tool_calls.append(item)
        if result.get("tools_disabled") and not self._tools_disabled_notified:
            self._tools_disabled_notified = True
            msg = "当前模型不支持函数调用（tools），无法自动操作结构；建议改用支持工具调用的模型（如 deepseek-flash / kimi-k3），或使用离线命令模式。"
            self._add_widget(NoticeBlock(msg, "warning"), event={"type": "notice", "text": msg, "kind": "warning"})
        self._finalize_thinking()

        if tool_calls:
            self._empty_response_retry_count = 0
            streamed = self._finalize_content(badge="智能体", record_type="narration")
            if content and not streamed:
                self._add_widget(AssistantMessage(content, badge="智能体"),
                                 event={"type": "narration", "text": content, "badge": "智能体", "render": "message"})
            self._history.append({
                "role": "assistant", "content": content or None,
                "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c.get("arguments") or "{}"}}
                    for c in tool_calls
                ],
            })
            self._tool_calls_batch = tool_calls
            self._round_images = []
            self._run_tool_at(0)
            return

        # 最终回复：若有流式正文块则就地定稿，否则新建
        streamed = self._finalize_content(badge="智能体", record_type="assistant", final=True)
        finish_reason = str(result.get("finish_reason") or "")
        reasoning_text = str(result.get("reasoning") or "")
        # 空回复恢复：部分推理模型（high/max 思考模式）会把输出预算全部花在 reasoning_content 上，
        # 导致 content 为空且无 tool_calls（常伴随 finish_reason=length），不能直接显示
        # “模型没有返回文本内容”并结束回合；自动关闭深度思考后重试一次/两次，让模型直接给正文或工具调用。
        if not content and not streamed and not tool_calls:
            if self._empty_response_retry_count < MAX_EMPTY_RESPONSE_RETRIES:
                self._empty_response_retry_count += 1
                reason_parts = []
                if finish_reason:
                    reason_parts.append(f"finish_reason={finish_reason}")
                if reasoning_text:
                    reason_parts.append(f"思考 {len(reasoning_text)} 字")
                reason_text = "，".join(reason_parts)
                notice = (
                    "检测到模型只输出了思考过程而未返回正文/工具调用"
                    + (f"（{reason_text}）" if reason_text else "")
                    + f"，已自动关闭深度思考重试"
                    f"（{self._empty_response_retry_count}/{MAX_EMPTY_RESPONSE_RETRIES}）…"
                )
                self._add_widget(NoticeBlock(notice, "warning"), event={"type": "notice", "text": notice, "kind": "warning"})
                retry_prompt = (
                    "【系统恢复提示】你上一轮只输出了思考过程（reasoning_content），没有返回正文或工具调用"
                    + (f"（{reason_text}）" if reason_text else "")
                    + "。本轮已关闭深度思考：请直接基于已有思考继续下一步——如仍需操作则立即调用所需工具，"
                    "否则直接输出简洁清晰的最终答复，不要重复长思考过程。"
                )
                self._history.append({"role": "user", "content": retry_prompt})
                self._trim_history()
                self._status.setVisible(True)
                self._status.setText("⏩ 模型仅返回思考未返回正文，已关闭深度思考自动重试…")
                self._start_round(force_no_thinking=True)
                return
            # 连续重试仍为空：给出可操作错误提示并结束，而不是显示无意义的占位文本
            reason_parts = []
            if finish_reason:
                reason_parts.append(f"finish_reason={finish_reason}")
            if reasoning_text:
                reason_parts.append(f"思考 {len(reasoning_text)} 字")
            msg = (
                "模型连续未返回正文内容（只输出了思考过程"
                + (f"：{'，'.join(reason_parts)}" if reason_parts else "")
                + "）。已自动关闭深度思考重试仍失败；请在「设置 → 智能体 → 主控智能体」降低思考强度（low/none）"
                "或提高 Max Tokens 后重新发送。"
            )
            self._add_widget(NoticeBlock(msg, "error"), event={"type": "notice", "text": msg, "kind": "error"})
            self._history.append({"role": "assistant", "content": msg})
            self._trim_history()
            self._maybe_auto_audit()
            self._finish_turn("未返回正文")
            return
        self._empty_response_retry_count = 0
        final_text = content or streamed
        if not streamed:
            self._add_widget(AssistantMessage(final_text, badge="智能体", final=True),
                             event={"type": "assistant", "text": final_text, "badge": "智能体", "final": True, "render": "message"})
        self._history.append({"role": "assistant", "content": final_text})
        self._trim_history()
        self._maybe_auto_audit()
        if self._should_auto_continue(final_text):
            self._auto_continue_count += 1
            notice = (
                f"检测到回复在询问是否继续（最终方案尚未完成）：自动继续按方案执行"
                f"（{self._auto_continue_count}/{MAX_AUTO_CONTINUE}）…"
            )
            self._add_widget(NoticeBlock(notice, "info"), event={"type": "notice", "text": notice, "kind": "info"})
            self._status.setVisible(True)
            self._status.setText("⏩ 自动继续执行未完成的方案步骤…")
            self._history.append({"role": "user", "content": prompts.AUTO_CONTINUE_INSTRUCTION})
            self._trim_history()
            self._start_round()
            return
        self._finish_turn("完成")

    # ======================================================================
    # 工具调用执行（建模 / 审查 / 路径 / MP-CIF 工具）
    # ======================================================================
    def _run_tool_at(self, idx: int) -> None:
        calls: list[dict[str, Any]] = list(getattr(self, "_tool_calls_batch", []) or [])
        while idx < len(calls):
            if not self._busy:
                return
            call = calls[idx]
            name = str(call.get("name") or "")
            raw_args = call.get("arguments") or "{}"
            parse_error: str | None = None
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                if not isinstance(args, dict):
                    raise ValueError("工具参数必须是 JSON 对象")
            except Exception as exc:  # noqa: BLE001
                args, parse_error = {}, f"参数解析失败：{exc}"
            block = ToolBlock(name, args)
            block.set_running()
            self._add_widget(block)
            self._status.setVisible(True)
            self._status.setText(f"🔧 正在执行：{name} …")
            try:
                from PySide6.QtWidgets import QApplication

                QApplication.processEvents()
            except Exception:
                pass
            t0 = time.perf_counter()
            if parse_error:
                tool_result: dict[str, Any] = {"ok": False, "message": parse_error}
                self._finish_tool_call(idx, call, name, args, tool_result, block, t0)
                idx += 1
                continue
            allowed_now, deny_reason = specialist_tools.tool_allowed(name, "orchestrator", self._mode)
            if not allowed_now:
                tool_result = {"ok": False, "message": deny_reason}
                self._finish_tool_call(idx, call, name, args, tool_result, block, t0)
                idx += 1
                continue
            self._progress_on_tool_start(name, args)
            try:
                tool_result = execute_tool(self.controller, name, args)
            except Exception as exc:  # noqa: BLE001
                tool_result = {"ok": False, "message": f"工具执行异常：{type(exc).__name__}: {exc}"}
            if name == "ask_user" and isinstance(tool_result, dict) and tool_result.get("ok"):
                qdata = tool_result.get("data") if isinstance(tool_result.get("data"), dict) else {}
                if qdata.get("pending_interaction"):
                    self._begin_pending_question(idx, call, name, args, qdata, block, t0)
                    return
            # CHGNet 计算 / 非晶构建为后台串行任务：若返回 job_id 且仍在排队/运行，则用 QTimer 异步轮询直至完成
            if name in chgnet_tools.ASYNC_CHGNET_TOOLS and isinstance(tool_result, dict) and tool_result.get("ok"):
                data = tool_result.get("data") if isinstance(tool_result.get("data"), dict) else {}
                job_id = str(data.get("job_id") or "")
                state = str(data.get("status") or "")
                if job_id and state in ("queued", "running"):
                    self._pending_tool = {
                        "idx": idx, "call": call, "name": name, "args": args, "block": block,
                        "job_id": job_id, "t0": t0, "title": str(data.get("title") or name),
                    }
                    self._pending_ui_last = 0.0
                    self._pending_timer.start()
                    self._update_pending_status(force=True)
                    return
            self._finish_tool_call(idx, call, name, args, tool_result, block, t0)
            idx += 1
        self._finish_tool_batch()

    def _begin_pending_question(
        self, idx: int, call: dict[str, Any], name: str, args: dict[str, Any],
        data: dict[str, Any], block: ToolBlock | None, started_at: float,
    ) -> None:
        """由 ask_user 工具触发：移除占位工具卡，插入交互式问题卡片并暂停当前轮。"""
        if block is not None:
            try:
                self._vbox.removeWidget(block)
                block.setParent(None)
                block.deleteLater()
            except Exception:
                pass
        payload = {
            "interaction_id": str(data.get("interaction_id") or ""),
            "title": str(data.get("title") or "需要与您确认"),
            "reason": str(data.get("reason") or ""),
            "questions": [q for q in (data.get("questions") or []) if isinstance(q, dict)],
            "allow_cancel": bool(data.get("allow_cancel", True)),
            "confirm_label": str(data.get("confirm_label") or "确认并继续"),
            "cancel_label": str(data.get("cancel_label") or "取消并停止"),
        }
        call_id = str(call.get("id") or f"call_{self._turn_rounds}_{idx}")
        event: dict[str, Any] = {
            "type": "question",
            "payload": payload,
            "answers": None,
            "status": "pending",
            "tool_call_id": call_id,
            "time": datetime.now().strftime("%H:%M"),
        }
        widget = QuestionBlock(payload, interactive=True)
        widget.answered.connect(lambda result, w=widget: self._on_question_answered(w, result))
        widget.cancelled.connect(lambda w=widget: self._on_question_cancelled(w))
        self._add_widget(widget, event=event)
        self._pending_question = {
            "idx": int(idx), "call": call, "name": name, "args": args, "widget": widget, "event": event,
            "payload": payload, "t0": float(started_at), "call_id": call_id,
        }
        self._status.setVisible(True)
        self._status.setText("⏳ 等待您在交互问题组件中选择/填写并确认后继续…")
        self._auto_scroll = True
        self._scroll_soon()
        self._notify_changed()

    def _on_question_answered(self, widget: QuestionBlock, result_payload: dict[str, Any]) -> None:
        pending = self._pending_question
        if pending is None or widget is not pending.get("widget"):
            return
        if not self._busy:
            return
        answers = [dict(a) for a in (result_payload.get("answers") or []) if isinstance(a, dict)]
        summary = str(result_payload.get("summary") or "").strip() or format_question_answers(answers)
        interaction_id = str(result_payload.get("interaction_id") or pending["payload"].get("interaction_id") or "")
        event = pending["event"]
        event["answers"] = answers
        event["answer_summary"] = summary
        event["status"] = "answered"
        event["answered_at"] = time.time()
        try:
            widget.set_result(answers, "answered")
        except Exception:
            pass
        self._pending_question = None
        self._auto_scroll = True
        self._scroll_soon()
        self._notify_changed()
        tool_result = {
            "ok": True,
            "message": "用户已通过交互问题组件确认：\n" + (summary or "（已确认）"),
            "data": {
                "interaction_id": interaction_id, "answered": True, "status": "answered",
                "answers": answers, "summary": summary,
            },
        }
        idx = int(pending["idx"])
        self._finish_tool_call(
            idx, pending["call"], "ask_user", pending["args"], tool_result, None, float(pending["t0"]),
            record_event=False,
        )
        self._status.setVisible(True)
        self._status.setText("✅ 已收到用户确认，继续执行后续步骤…")
        try:
            self._run_tool_at(idx + 1)
        except Exception as exc:  # noqa: BLE001
            msg = f"用户回答后继续执行失败：{type(exc).__name__}: {exc}"
            self._add_widget(NoticeBlock(msg, "error"), event={"type": "notice", "text": msg, "kind": "error"})
            self._finish_turn("失败")

    def _on_question_cancelled(self, widget: QuestionBlock) -> None:
        pending = self._pending_question
        if pending is None or widget is not pending.get("widget"):
            return
        self._cancel_pending_question()

    def _cancel_pending_question(self) -> None:
        pending = self._pending_question
        if pending is None:
            return
        self._pending_question = None
        event = pending["event"]
        event["status"] = "cancelled"
        event["answers"] = []
        try:
            pending["widget"].set_result([], "cancelled")
        except Exception:
            pass
        interaction_id = str(pending["payload"].get("interaction_id") or "")
        idx = int(pending["idx"])
        tool_result = {
            "ok": False,
            "message": "用户取消了交互式提问，未提供选择；本次执行已停止。",
            "data": {"interaction_id": interaction_id, "status": "cancelled", "answers": []},
        }
        self._finish_tool_call(
            idx, pending["call"], "ask_user", pending["args"], tool_result, None, float(pending["t0"]),
            record_event=False,
        )
        calls = list(self._tool_calls_batch or [])
        for j in range(idx + 1, len(calls)):
            call = calls[j]
            call_id = str(call.get("id") or f"call_{self._turn_rounds}_{j}")
            self._history.append({
                "role": "tool", "tool_call_id": call_id,
                "content": "用户取消了交互式提问并停止本次执行，该工具调用未执行。",
            })
        self._tool_calls_batch = []
        self._round_images = []
        self._auto_scroll = True
        self._scroll_soon()
        self._notify_changed()
        self._finish_turn("已取消")

    def _finish_tool_call(self, idx: int, call: dict[str, Any], name: str, args: dict[str, Any],
                          tool_result: dict[str, Any], block: ToolBlock | None, started_at: float,
                          *, record_event: bool = True) -> None:
        duration = max(0.0, time.perf_counter() - started_at)
        original_data = tool_result.get("data") if isinstance(tool_result, dict) and isinstance(tool_result.get("data"), dict) else {}
        if isinstance(original_data, dict) and original_data.get("image_data_url") and original_data.get("image_path"):
            self._round_images.append({
                "image_path": str(original_data.get("image_path")),
                "relative_path": str(original_data.get("relative_path") or ""),
                "width": original_data.get("width"),
                "height": original_data.get("height"),
            })
        public_result = _sanitize_tool_result(tool_result)
        if block is not None:
            block.finish(public_result, duration)
        # 仅会改变工作区文件的工具才刷新左侧目录树（只读工具不再触发文件树重建，减少卡顿）
        if name in WORKSPACE_CHANGING_TOOLS:
            self._notify_workspace_changed()
        self._turn_tools += 1
        if name == "audit_model":
            self._turn_audited = True
        elif name in MODELING_TOOLS and public_result.get("ok"):
            self._turn_modified = True
            self._turn_audited = False
        elif name in ("undo", "redo") and public_result.get("ok"):
            self._turn_modified = True
            self._turn_audited = False
        try:
            stored_result = json.loads(json.dumps(public_result, ensure_ascii=False, default=str))
        except Exception:
            stored_result = {"ok": bool(public_result.get("ok")), "message": str(public_result.get("message") or "")}
        if not self._loading and record_event:
            self._events.append({
                "type": "tool", "name": name, "args": json.loads(json.dumps(args, ensure_ascii=False, default=str)),
                "result": stored_result, "seconds": round(duration, 3),
            })
        # 流程图卡片：present_workflow 成功后插入可视化流程图，并初始化/更新进度跟踪
        if name == "present_workflow" and public_result.get("ok"):
            wf_data = tool_result.get("data") if isinstance(tool_result, dict) else {}
            wf_payload = wf_data.get("workflow") if isinstance(wf_data, dict) else None
            if isinstance(wf_payload, dict) and wf_payload.get("steps"):
                self._add_widget(FlowchartCard(wf_payload), event={"type": "workflow", "payload": wf_payload})
                try:
                    self._workflow_tracker.set_workflow(wf_payload, preserve_runtime=(self._mode != "plan"))
                    self._schedule_progress_ui()
                except Exception:
                    self._set_floating_flowchart(wf_payload)
        else:
            self._progress_on_tool_end(name, public_result)
        if isinstance(original_data, dict) and original_data.get("image_path") and block is not None:
            try:
                block.set_expanded(True)
            except Exception:
                pass
        call_id = str(call.get("id") or f"call_{self._turn_rounds}_{idx}")
        self._history.append({"role": "tool", "tool_call_id": call_id, "content": tool_result_for_llm(public_result)})
        self._auto_scroll = True
        self._scroll_soon()
        # 合并防抖落盘：批量工具调用时不必每条工具事件都同步写一次大 JSON
        self._tool_notify_timer.start()
        # 偶尔落盘较大进度（平时由 450ms 合并防抖定时器统一保存，避免每 5 条工具事件写一次大 JSON）
        if self._events and len(self._events) % 20 == 0:
            self._notify_changed()

    def _finish_tool_batch(self) -> None:
        if self._round_images:
            round_images = list(self._round_images)
            self._round_images = []
            parts: list[dict[str, Any]] = [{
                "type": "text",
                "text": (
                    f"以下是刚通过工具截取/生成的结构图像（共 {len(round_images)} 张，如 3D 结构视图截图），"
                    "请结合图像查看并分析（结构外观 / 吸附构型 / 成键与位点 / 重叠或跨边界等）："
                ),
            }]
            for image in round_images:
                parts.append({
                    "type": "image_path",
                    "path": image["image_path"],
                    "alt": image.get("relative_path") or Path(image["image_path"]).name,
                })
                if image.get("relative_path"):
                    parts.append({"type": "text", "text": f"图像文件：{image['relative_path']}"})
            self._history.append({"role": "user", "content": parts})
        self._tool_calls_batch = []
        self._tool_rounds += 1
        if self._tool_rounds >= self._max_tool_rounds:
            msg = f"已达到单轮工具调用上限（{self._max_tool_rounds} 轮），已停止。可以把任务拆成更小的步骤继续。"
            self._add_widget(NoticeBlock(msg, "warning"), event={"type": "notice", "text": msg, "kind": "warning"})
            self._history.append({"role": "assistant", "content": msg})
            self._maybe_auto_audit()
            self._finish_turn("已停止")
            return
        self._trim_history()
        self._start_round()

    def _update_pending_status(self, force: bool = False) -> None:
        pending = self._pending_tool
        if not pending:
            return
        now = time.perf_counter()
        if not force and now - self._pending_ui_last < 0.8:
            return
        self._pending_ui_last = now
        job_id = str(pending.get("job_id") or "")
        try:
            prog = chgnet_tools.job_progress(job_id)
        except Exception:
            prog = {}
        state = str(prog.get("status") or "")
        state_cn = {"queued": "排队中", "running": "运行中", "done": "已完成", "failed": "失败", "cancelled": "已取消"}.get(state, state or "运行中")
        elapsed = float(prog.get("elapsed") or (now - float(pending.get("t0") or now)))
        tail = str(prog.get("tail") or "").strip()
        tail_line = ""
        if tail:
            lines = [ln.strip() for ln in tail.splitlines() if ln.strip()]
            if lines:
                tail_line = " · " + (" ".join(lines[-1].split())[:90])
        title = str(prog.get("title") or pending.get("title") or pending.get("name") or "CHGNet 任务")
        self._status.setVisible(True)
        self._status.setText(f"⏳ {title} `{job_id}`：{state_cn}（{elapsed:.0f}s）{tail_line}；界面可正常操作，可点「停止」结束等待")

    def _on_pending_timer(self) -> None:
        pending = self._pending_tool
        if pending is None:
            self._pending_timer.stop()
            return
        if not self._busy:
            self._pending_timer.stop()
            self._pending_tool = None
            return
        job_id = str(pending.get("job_id") or "")
        status = chgnet_tools.poll_async_job(job_id)
        if status is None:
            self._update_pending_status()
            return
        self._pending_timer.stop()
        self._pending_tool = None
        try:
            result = chgnet_tools.format_job_status(self.controller, status)
        except Exception as exc:  # noqa: BLE001
            result = {"ok": False, "message": f"读取 CHGNet 任务结果失败：{exc}"}
        now = time.perf_counter()
        self._finish_tool_call(
            int(pending.get("idx") or 0), pending.get("call") or {}, str(pending.get("name") or ""),
            pending.get("args") or {}, result, pending.get("block"), float(pending.get("t0") or now),
        )
        self._run_tool_at(int(pending.get("idx") or 0) + 1)

    def _cancel_pending_wait(self) -> None:
        pending = self._pending_tool
        self._pending_timer.stop()
        self._pending_tool = None
        if not pending:
            return
        job_id = str(pending.get("job_id") or "")
        message = (
            f"已停止等待 CHGNet 任务 {job_id}（任务仍在后台串行队列中运行/排队；"
            "可稍后查看原输入结构所在目录的输出文件，或重新提交/打开结果）。"
        )
        result = {"ok": False, "message": message}
        idx = int(pending.get("idx") or 0)
        self._finish_tool_call(
            idx, pending.get("call") or {}, str(pending.get("name") or ""),
            pending.get("args") or {}, result, pending.get("block"), float(pending.get("t0") or time.perf_counter()),
        )
        calls = list(self._tool_calls_batch or [])
        for j in range(idx + 1, len(calls)):
            call = calls[j]
            call_id = str(call.get("id") or f"call_{self._turn_rounds}_{j}")
            self._history.append({
                "role": "tool", "tool_call_id": call_id,
                "content": "用户已停止本轮生成，该工具调用未执行。",
            })
        self._tool_calls_batch = []
        self._round_images = []

    def _should_auto_continue(self, final_text: str) -> bool:
        if self._mode != "execute" or not self._busy:
            return False
        if self._auto_continue_count >= MAX_AUTO_CONTINUE:
            return False
        if self._current_workflow_payload() is None:
            return False
        if not (
            self._turn_plan_confirmed or self._turn_execution_intent
            or self._turn_tools > 0 or self._auto_continue_count > 0
        ):
            return False
        return looks_like_midway_pause(final_text)

    def _maybe_auto_audit(self) -> None:
        """模型修改/构建了结构但未调用 audit_model 时，在回合结束前自动补做一次模型审查。"""
        if self._mode == "plan" or not self._turn_modified or self._turn_audited:
            return
        self._turn_audited = True
        try:
            name = "audit_model"
            args: dict[str, Any] = {}
            block = ToolBlock(name, args)
            block.set_running()
            self._add_widget(block)
            self._status.setText("🔍 正在自动审查模型合理性（成键 / 位点 / 间距）…")
            try:
                from PySide6.QtWidgets import QApplication

                QApplication.processEvents()
            except Exception:
                pass
            t0 = time.perf_counter()
            self._progress_on_tool_start(name, args)
            tool_result = execute_tool(self.controller, name, args)
            duration = time.perf_counter() - t0
            block.finish(tool_result, duration)
            self._progress_on_tool_end(name, tool_result)
            self._turn_tools += 1
            try:
                stored_result = json.loads(json.dumps(tool_result, ensure_ascii=False, default=str))
            except Exception:
                stored_result = {"ok": bool(tool_result.get("ok")), "message": str(tool_result.get("message") or "")}
            if not self._loading:
                self._events.append({
                    "type": "tool", "name": name, "args": {},
                    "result": stored_result, "seconds": round(duration, 3),
                })
            data = tool_result.get("data") if isinstance(tool_result.get("data"), dict) else {}
            errors = list(data.get("errors") or [])
            warnings = list(data.get("warnings") or [])
            if tool_result.get("ok"):
                msg = "建完模型后已自动执行「模型审查」：" + (
                    f"{len(warnings)} 项提示，详见上方审查卡片。" if warnings else "✅ 通过，未发现明显问题。"
                )
                self._add_widget(NoticeBlock(msg, "info"), event={"type": "notice", "text": msg, "kind": "info"})
            else:
                msg = (
                    f"自动「模型审查」发现 {len(errors)} 项问题" + (f"、{len(warnings)} 项提示" if warnings else "")
                    + "，请查看上方审查结果并修复（可让智能体继续修正）。"
                )
                self._add_widget(NoticeBlock(msg, "warning"), event={"type": "notice", "text": msg, "kind": "warning"})
            report_text = str(tool_result.get("message") or "")
            if report_text:
                audit_note = "\n\n---\n（系统在后台自动执行了 audit_model 模型审查，结果如下）\n" + report_text[:3500]
                last = self._history[-1] if self._history else None
                if isinstance(last, dict) and last.get("role") == "assistant" and not last.get("tool_calls"):
                    last["content"] = str(last.get("content") or "") + audit_note
                else:
                    self._history.append({"role": "assistant", "content": audit_note.strip()})
                self._trim_history()
            self._auto_scroll = True
            self._scroll_soon()
            self._notify_changed()
        except Exception:
            pass

    def _on_llm_failed(self, error: str) -> None:
        if not self._busy or not self._from_current_worker():
            return
        self._finalize_thinking()
        self._finalize_content(badge="智能体 · 已中断", record_type="narration")
        can_fallback = self._mode != "plan"
        hint = (
            "已尝试用离线命令解析器执行本条指令；也可以检查「设置 → 模型服务」与「设置 → 智能体」中的 Base URL / API Key / 模型名称后重试。"
            if can_fallback else
            "计划模式与专家智能体不会回退执行离线建模命令；请检查「设置 → 模型服务」与「设置 → 智能体」中的 Base URL / API Key / 模型名称后重试。"
        )
        self._add_widget(ErrorBlock("LLM 调用失败", error, hint),
                         event={"type": "error", "title": "LLM 调用失败", "message": error, "hint": hint})
        if not can_fallback:
            self._finish_turn("失败")
            return
        self._finish_turn("失败", footer=False)
        response = offline.interpret(self.controller, self._current_text)
        if not response.startswith("没有识别这条离线指令"):
            started = time.perf_counter()
            self._add_widget(NoticeBlock("LLM 不可用，已切换为离线命令执行", "warning"),
                             event={"type": "notice", "text": "LLM 不可用，已切换为离线命令执行", "kind": "warning"})
            self._add_widget(AssistantMessage(response, badge="离线命令", final=True),
                             event={"type": "assistant", "text": response, "badge": "离线命令", "final": True, "render": "message"})
            self._history.append({"role": "assistant", "content": response})
            self._trim_history()
            footer = f"离线回退 · 用时 {time.perf_counter() - started:.2f} s"
            self._add_widget(TurnFooter(footer), event={"type": "footer", "text": footer})
            self._notify_changed()

    def _on_llm_cancelled(self) -> None:
        if not self._busy or not self._from_current_worker():
            return
        self._finalize_thinking()
        self._finalize_content(badge="智能体 · 已停止", record_type="narration")
        msg = "已停止生成（已保留已输出的内容）"
        self._add_widget(NoticeBlock(msg, "warning"), event={"type": "notice", "text": msg, "kind": "warning"})
        self._finish_turn("已停止")

    def _finish_turn(self, label: str, footer: bool = True) -> None:
        elapsed = time.perf_counter() - self._turn_start if self._turn_start else 0.0
        if footer:
            parts = [label, f"用时 {elapsed:.2f} s"]
            if self._turn_tools:
                parts.append(f"工具调用 {self._turn_tools} 次")
            if self._turn_thinking_chars:
                parts.append(f"思考 {self._turn_thinking_chars} 字")
            if self._turn_rounds > 1:
                parts.append(f"{self._turn_rounds} 轮")
            text = "  ·  ".join(parts)
            self._add_widget(TurnFooter(text), event={"type": "footer", "text": text})
        self._pending_timer.stop()
        self._pending_tool = None
        self._pending_question = None
        self._flush_thinking()
        self._reset_content_render()
        self._tool_notify_timer.stop()
        if self._mode == "execute" and label == "完成" and not self._loading:
            try:
                self._workflow_tracker.finish_turn()
                self._schedule_progress_ui()
            except Exception:
                pass
        self._worker = None
        self._set_busy(False)
        self._auto_scroll = True
        self._scroll_soon()
        self._notify_changed()

    def _stop_generation(self) -> None:
        if getattr(self, "_pending_question", None) is not None:
            self._cancel_pending_question()
            return
        if self._pending_tool is not None:
            self._cancel_pending_wait()
            msg = "已停止等待 CHGNet 任务（任务仍在后台串行队列中运行/排队，可稍后查看输出文件）"
            self._add_widget(NoticeBlock(msg, "warning"), event={"type": "notice", "text": msg, "kind": "warning"})
            self._finish_turn("已停止")
            return
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._status.setVisible(True)
            self._status.setText("⏹ 正在停止生成…")
            self.send_btn.setEnabled(False)
            QTimer.singleShot(1500, lambda: self.send_btn.setEnabled(True))

    # 兼容旧接口
    def add_assistant_bubble(self, text: str, prefix: str = "") -> None:
        self._add_widget(AssistantMessage(text, badge=prefix or "智能体", final=True))
