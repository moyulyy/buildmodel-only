"""iOS 风格设置弹窗（无标题栏圆角 Sheet）：模型服务、各智能体设置、工作区与外观、关于。"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QPlainTextEdit, QPushButton, QScrollArea, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from .. import __app_name__, __version__
from .. import settings as settings_mod
from ..agent import llm as llm_client
from ..paths import CONFIG_FILE, DATA_DIR
from . import icons
from .frame import DragArea, SheetDialog, make_passthrough
from .theme import COLORS, font_family, mono_family


class TestWorker(QThread):
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, cfg: dict[str, Any], parent=None) -> None:
        super().__init__(parent)
        self._cfg = dict(cfg)

    def run(self) -> None:
        try:
            self.done.emit(llm_client.test_connection(self._cfg))
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))


class SettingsDialog(SheetDialog):
    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent, margins=14, radius=22)
        self.controller = controller
        self._worker: TestWorker | None = None
        self._current_agent = ""
        self._agents_buffer: dict[str, dict[str, Any]] = {}
        self._loading_agent = False
        self.setWindowTitle("设置")
        self.resize(980, 700)
        self.setMinimumSize(920, 640)

        root = self.root
        root.setSpacing(10)

        # ---------------- 头部（拖动区域）
        header_widget = DragArea(self)
        header = QHBoxLayout(header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        badge = QLabel()
        badge.setPixmap(icons.pixmap("settings", COLORS["accent_hover"], 22))
        badge.setFixedSize(38, 38)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(f"background: {COLORS['accent_soft']}; border-radius: 12px;")
        header.addWidget(badge)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        t1 = QLabel("设置")
        t1.setObjectName("DialogTitle")
        t2 = QLabel(f"模型服务 · 智能体 · 工作区与外观 · 关于（所有设置仅保存在本机 {settings_mod.config_file()}）")
        t2.setObjectName("DialogDesc")
        t2.setWordWrap(True)
        titles.addWidget(t1)
        titles.addWidget(t2)
        header.addLayout(titles, 1)
        make_passthrough(badge, t1, t2)
        root.addWidget(header_widget)

        # ---------------- 主体：左侧 iOS 设置导航 + 右侧页面
        body = QHBoxLayout()
        body.setSpacing(12)
        self.nav = QListWidget()
        self.nav.setObjectName("SettingsNav")
        self.nav.setFixedWidth(168)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.nav.setStyleSheet(self.nav.styleSheet() + f"QListWidget#SettingsNav {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border']}; border-radius: 14px; padding: 6px; }}")
        for key, label, icon_name in (
            ("model", "模型服务", "key"),
            ("agents", "智能体", "cpu"),
            ("general", "工作区与外观", "sliders"),
            ("about", "关于", "info"),
        ):
            item = QListWidgetItem(icons.icon(icon_name, COLORS["muted"], 15), " " + label)
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.nav.addItem(item)
        self.nav.currentRowChanged.connect(self._on_nav_changed)
        body.addWidget(self.nav)

        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_model_page())
        self.stack.addWidget(self._build_agents_page())
        self.stack.addWidget(self._build_general_page())
        self.stack.addWidget(self._build_about_page())
        body.addWidget(self.stack, 1)
        root.addLayout(body, 1)

        # ---------------- 底部
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.status_label = QLabel("")
        self.status_label.setWordWrap(True)
        self.status_label.setObjectName("Hint")
        self.status_label.setMinimumWidth(0)
        self.status_label.setSizePolicy(self.status_label.sizePolicy().horizontalPolicy(), self.status_label.sizePolicy().verticalPolicy())
        footer.addWidget(self.status_label, 1)
        self.test_btn = QPushButton("测试连接")
        self.test_btn.clicked.connect(self._test_connection)
        footer.addWidget(self.test_btn)
        cancel = QPushButton("取消")
        cancel.setMinimumWidth(84)
        cancel.clicked.connect(self.reject)
        footer.addWidget(cancel)
        save = QPushButton("保存设置")
        save.setProperty("variant", "primary")
        save.setMinimumWidth(104)
        save.clicked.connect(self._save)
        footer.addWidget(save)
        root.addLayout(footer)

        self.nav.setCurrentRow(0)
        self._load_general_values()
        self._load_agent("orchestrator")

    # ======================================================================
    # 左侧分组卡片辅助
    # ======================================================================
    def _scroll_page(self) -> tuple[QScrollArea, QVBoxLayout]:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        host = QWidget()
        host.setObjectName("SettingsScrollHost")
        host.setStyleSheet("QWidget#SettingsScrollHost { background: transparent; }")
        layout = QVBoxLayout(host)
        layout.setContentsMargins(2, 0, 10, 6)
        layout.setSpacing(10)
        scroll.setWidget(host)
        return scroll, layout

    @staticmethod
    def _section(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; font-weight: 700; letter-spacing: 0.6px; padding-left: 4px;")
        return label

    def _group(self, rows: list[tuple[str, QWidget]], hint: str = "") -> QFrame:
        card = QFrame()
        card.setObjectName("DialogBody")
        layout = QVBoxLayout(card)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(6)
        form = QFormLayout()
        form.setHorizontalSpacing(14)
        form.setVerticalSpacing(8)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        for label_text, widget in rows:
            label = QLabel(label_text)
            label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12px;")
            form.addRow(label, widget)
        layout.addLayout(form)
        if hint:
            hint_label = QLabel(hint)
            hint_label.setWordWrap(True)
            hint_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; padding-left: 2px;")
            layout.addWidget(hint_label)
        return card

    # ======================================================================
    # 页面 1：模型服务
    # ======================================================================
    def _build_model_page(self) -> QWidget:
        scroll, layout = self._scroll_page()
        llm = dict(self.controller.settings.get("llm") or {})
        base_model = str(llm.get("model") or "")

        layout.addWidget(self._section("服务与连接"))
        self.preset_combo = QComboBox()
        self.preset_combo.addItem("自定义 / 保持不变", None)
        for name, preset in settings_mod.PROVIDER_PRESETS.items():
            self.preset_combo.addItem(f"{name}（{preset['model']}）", name)
        self.preset_combo.currentIndexChanged.connect(self._apply_preset)
        self.base_url = QLineEdit(str(llm.get("base_url") or ""))
        self.base_url.setPlaceholderText("如 https://api.deepseek.com 或 https://api.moonshot.cn/v1")
        key_row = QWidget()
        key_row.setObjectName("KeyRow")
        key_row.setStyleSheet("QWidget#KeyRow { background: transparent; }")
        key_layout = QHBoxLayout(key_row)
        key_layout.setContentsMargins(0, 0, 0, 0)
        key_layout.setSpacing(6)
        self.api_key = QLineEdit(str(llm.get("api_key") or ""))
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setPlaceholderText("sk-…（本地模型可留空）")
        key_layout.addWidget(self.api_key, 1)
        self._show_key_btn = QPushButton("显示")
        self._show_key_btn.setCheckable(True)
        self._show_key_btn.setFixedWidth(56)
        self._show_key_btn.toggled.connect(self._toggle_key_visibility)
        key_layout.addWidget(self._show_key_btn)
        self.model = QLineEdit(base_model)
        self.model.setPlaceholderText("如 deepseek-flash、kimi-k3、gpt-4o-mini、qwen2.5:14b")
        layout.addWidget(self._group([
            ("服务预设", self.preset_combo),
            ("API Base URL", self.base_url),
            ("API Key", key_row),
            ("模型名称", self.model),
            ], hint=f"任意 OpenAI 兼容接口（建议支持 function calling 与流式思考输出）。设置仅保存在本机配置文件 {settings_mod.config_file()}，不从其它工具或环境变量导入。"))

        layout.addWidget(self._section("生成参数（主设置，可被各智能体单独覆盖）"))
        self.effort_combo = QComboBox()
        for label, value in settings_mod.REASONING_EFFORT_OPTIONS:
            self.effort_combo.addItem(label, value)
        effort_idx = self.effort_combo.findData(str(llm.get("reasoning_effort") or "high"))
        if effort_idx >= 0:
            self.effort_combo.setCurrentIndex(effort_idx)
        self.temperature = QDoubleSpinBox()
        self.temperature.setRange(0.0, 2.0)
        self.temperature.setSingleStep(0.05)
        self.temperature.setDecimals(2)
        self.temperature.setValue(float(llm.get("temperature", 0.2) if llm.get("temperature") not in (None, "") else 0.2))
        self.temperature.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.max_tokens = QSpinBox()
        self.max_tokens.setRange(512, 262144)
        self.max_tokens.setSingleStep(512)
        self.max_tokens.setValue(int(llm.get("max_tokens", 8192) or 8192))
        self.max_tokens.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.timeout = QSpinBox()
        self.timeout.setRange(10, 900)
        self.timeout.setSingleStep(10)
        self.timeout.setValue(int(llm.get("timeout", 180) or 180))
        self.timeout.setSuffix(" 秒")
        self.timeout.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        layout.addWidget(self._group([
            ("思考强度", self.effort_combo),
            ("Temperature", self.temperature),
            ("Max Tokens", self.max_tokens),
            ("请求超时", self.timeout),
        ], hint="DeepSeek 风格 thinking / reasoning_effort 参数在遇到不支持的服务时会自动去掉重试。"))

        layout.addWidget(self._section("配置文件"))
        layout.addWidget(self._group([
            ("配置文件路径", self._path_label(str(settings_mod.config_file()))),
        ], hint="所有设置（模型服务、各智能体、工作区与外观）只保存在本机 config.ini 文件中；不会读取或导入 vasp-agent、Sci-Circle、环境变量等外部配置。修改后点击「保存设置」写入。"))
        layout.addStretch(1)
        return scroll

    # ======================================================================
    # 页面 2：智能体（每个智能体的相关设置）
    # ======================================================================
    def _build_agents_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("AgentsPage")
        page.setStyleSheet("QWidget#AgentsPage { background: transparent; }")
        outer = QVBoxLayout(page)
        outer.setContentsMargins(2, 0, 10, 0)
        outer.setSpacing(8)
        info = QLabel("每个智能体可单独覆盖模型、思考强度、Temperature、Max Tokens 与最大工具轮数（1–1000 轮）；模型留空表示沿用「模型服务」主设置。")
        info.setWordWrap(True)
        info.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px; padding-left: 4px;")
        outer.addWidget(info)

        body = QHBoxLayout()
        body.setSpacing(10)
        self.agent_nav = QListWidget()
        self.agent_nav.setObjectName("AgentNav")
        self.agent_nav.setFixedWidth(208)
        self.agent_nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.agent_nav.setStyleSheet(self.agent_nav.styleSheet() + f"QListWidget#AgentNav {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border']}; border-radius: 14px; padding: 6px; }}")
        for key in settings_mod.AGENT_SPECS:
            spec = settings_mod.agent_settings(self.controller.settings, key)
            item = QListWidgetItem(icons.icon("cpu", COLORS["muted"], 15), " " + str(spec.get("name") or key))
            item.setData(Qt.ItemDataRole.UserRole, key)
            self.agent_nav.addItem(item)
        self.agent_nav.currentRowChanged.connect(self._on_agent_row_changed)
        body.addWidget(self.agent_nav)

        # 右侧详情
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.Shape.NoFrame)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        detail_host = QWidget()
        detail_host.setObjectName("AgentDetailHost")
        detail_host.setStyleSheet("QWidget#AgentDetailHost { background: transparent; }")
        dl = QVBoxLayout(detail_host)
        dl.setContentsMargins(0, 5, 8, 6)
        dl.setSpacing(9)

        self.agent_name_label = QLabel("")
        self.agent_name_label.setStyleSheet(f"color: {COLORS['text']}; font-size: 15px; font-weight: 700;")
        self.agent_desc_label = QLabel("")
        self.agent_desc_label.setWordWrap(True)
        self.agent_desc_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px;")
        dl.addWidget(self.agent_name_label)
        dl.addWidget(self.agent_desc_label)

        self.agent_model_edit = QLineEdit()
        self.agent_model_edit.textChanged.connect(self._on_agent_field_changed)
        self.agent_effort_combo = QComboBox()
        self.agent_effort_combo.addItem("沿用主设置", "")
        for label, value in (("high（默认，思考较充分）", "high"), ("low（较快）", "low"), ("max（最充分，较慢）", "max"), ("none（关闭思考，最快）", "none")):
            self.agent_effort_combo.addItem(label, value)
        self.agent_effort_combo.currentIndexChanged.connect(self._on_agent_field_changed)
        self.agent_temperature = QDoubleSpinBox()
        self.agent_temperature.setRange(0.0, 2.0)
        self.agent_temperature.setSingleStep(0.05)
        self.agent_temperature.setDecimals(2)
        self.agent_temperature.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.agent_temperature.valueChanged.connect(self._on_agent_field_changed)
        self.agent_max_tokens = QSpinBox()
        self.agent_max_tokens.setRange(512, 262144)
        self.agent_max_tokens.setSingleStep(512)
        self.agent_max_tokens.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.agent_max_tokens.valueChanged.connect(self._on_agent_field_changed)
        self.agent_rounds = QSpinBox()
        self.agent_rounds.setRange(1, settings_mod.TOOL_ROUNDS_LIMIT)
        self.agent_rounds.setSingleStep(1)
        self.agent_rounds.setSuffix(" 轮")
        self.agent_rounds.setToolTip("单次用户请求中最多允许的工具调用轮数（1–1000 轮；主控智能体用于右侧对话）")
        self.agent_rounds.setButtonSymbols(QSpinBox.ButtonSymbols.NoButtons)
        self.agent_rounds.valueChanged.connect(self._on_agent_field_changed)
        self.agent_tools_label = QLabel("")
        self.agent_tools_label.setWordWrap(True)
        self.agent_tools_label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11.5px;")
        self.agent_note_label = QLabel("")
        self.agent_note_label.setWordWrap(True)
        self.agent_note_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px;")

        model_row = QWidget()
        model_row.setObjectName("AgentModelRow")
        model_row.setStyleSheet("QWidget#AgentModelRow { background: transparent; }")
        mr = QHBoxLayout(model_row)
        mr.setContentsMargins(0, 0, 0, 0)
        mr.setSpacing(6)
        mr.addWidget(self.agent_model_edit, 1)
        self.agent_reset_btn = QPushButton("恢复默认")
        self.agent_reset_btn.setProperty("variant", "chip")
        self.agent_reset_btn.setToolTip("把当前智能体的模型覆盖与生成参数恢复为默认值")
        self.agent_reset_btn.clicked.connect(self._reset_current_agent)
        mr.addWidget(self.agent_reset_btn)

        dl.addWidget(self._group([
            ("模型覆盖", model_row),
            ("思考强度", self.agent_effort_combo),
            ("Temperature", self.agent_temperature),
            ("Max Tokens", self.agent_max_tokens),
            ("最大工具轮数（1–1000）", self.agent_rounds),
        ], hint="模型留空沿用主模型；思考强度「沿用主设置」使用模型服务页的默认值；最大工具轮数上限 1000 轮（主控智能体默认 1000 轮，用于右侧对话的工具调用循环）。"))
        dl.addWidget(self._group([
            ("可用工具 / 能力", self.agent_tools_label),
            ("提示词 / 说明", self.agent_note_label),
        ]))
        dl.addStretch(1)
        right_scroll.setWidget(detail_host)
        body.addWidget(right_scroll, 1)
        outer.addLayout(body, 1)
        return page

    # ======================================================================
    # 页面 3：工作区与外观
    # ======================================================================
    def _build_general_page(self) -> QWidget:
        scroll, layout = self._scroll_page()
        ws_row = QWidget()
        ws_row.setObjectName("WorkspaceRow")
        ws_row.setStyleSheet("QWidget#WorkspaceRow { background: transparent; }")
        wl = QHBoxLayout(ws_row)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.setSpacing(6)
        self._ws_label = QLineEdit(str(self.controller.workspace_dir))
        self._ws_label.setReadOnly(True)
        wl.addWidget(self._ws_label, 1)
        ws_btn = QPushButton("更改…")
        ws_btn.clicked.connect(self._choose_workspace)
        wl.addWidget(ws_btn)
        layout.addWidget(self._section("工作区"))
        layout.addWidget(self._group([("工作区目录", ws_row)], hint="智能体与对话框中的相对路径、导出的 POSCAR/NEB 图像与 split 片段都相对于工作区目录。"))

        self.style_combo = QComboBox()
        for label, value in (("球棍", "ballstick"), ("空间填充", "sphere"), ("棍状", "stick"), ("线框", "line")):
            self.style_combo.addItem(label, value)
        self.cell_check = QCheckBox("显示晶胞线框")
        self.labels_check = QCheckBox("显示元素标签")
        self.periodic_check = QCheckBox("显示周期镜像原子（跨边界键）")
        ui_box = QWidget()
        ui_box.setObjectName("DisplayOptionsBox")
        ui_box.setStyleSheet("QWidget#DisplayOptionsBox { background: transparent; }")
        ubl = QVBoxLayout(ui_box)
        ubl.setContentsMargins(0, 0, 0, 0)
        ubl.setSpacing(7)
        for cb in (self.cell_check, self.labels_check, self.periodic_check):
            ubl.addWidget(cb)
        layout.addWidget(self._section("默认显示"))
        layout.addWidget(self._group([("3D 显示样式", self.style_combo), ("显示选项", ui_box)]))
        layout.addWidget(self._group([
            ("页面布局", self._path_label("左侧 20% · 中间 44% · 右侧 36%（默认比例；可在主界面拖动分隔条调整并自动保存，视图 → 重置页面布局比例可恢复默认）")),
        ]))

        cache_row = QWidget()
        cache_row.setObjectName("CacheRow")
        cache_row.setStyleSheet("QWidget#CacheRow { background: transparent; }")
        crl = QHBoxLayout(cache_row)
        crl.setContentsMargins(0, 0, 0, 0)
        crl.setSpacing(6)
        cache_path = QLabel(str(DATA_DIR / "molecule_cache.json"))
        cache_path.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; font-family: {mono_family()};")
        cache_path.setWordWrap(True)
        crl.addWidget(cache_path, 1)
        clear_cache_btn = QPushButton("清除分子缓存")
        clear_cache_btn.setProperty("variant", "chip")
        clear_cache_btn.clicked.connect(self._clear_cache)
        crl.addWidget(clear_cache_btn)
        layout.addWidget(self._section("数据与缓存"))
        layout.addWidget(self._group([
            ("CAS 检索缓存", cache_row),
            ("配置文件", self._path_label(str(settings_mod.config_file()))),
            ("会话目录", self._path_label(str(DATA_DIR / "sessions"))),
        ], hint="设置仅保存在应用根目录 config.ini（包含 API Key，请勿分享）；会话保存在 data/sessions/，每个会话为独立 JSON 文件。"))
        layout.addStretch(1)
        return scroll

    @staticmethod
    def _path_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; font-family: {mono_family()};")
        label.setWordWrap(True)
        return label

    # ======================================================================
    # 页面 4：关于
    # ======================================================================
    def _build_about_page(self) -> QWidget:
        scroll, layout = self._scroll_page()
        card = QFrame()
        card.setObjectName("DialogBody")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 16, 18, 16)
        cl.setSpacing(8)
        title = QLabel(f"{__app_name__}  v{__version__}")
        title.setStyleSheet(f"color: {COLORS['text']}; font-size: 18px; font-weight: 700;")
        cl.addWidget(title)
        sub = QLabel("面向计算化学表面催化的本地建模助手（专注建模与模型审查）\nPySide6 无边框圆角桌面窗口 + 内嵌 3Dmol（无 Web 服务器）")
        sub.setStyleSheet(f"color: {COLORS['accent_hover']}; font-size: 12.5px;")
        cl.addWidget(sub)
        body = QLabel(
            "<b>功能（专注建模）</b>：MP-CIF 本地晶体库取体相 / 切晶面 / 终端枚举 / 超胞 / 晶格编辑 / 吸附位点与吸附物 / "
            "异质结（直接堆叠与 UP-DN 晶格匹配）/ NEB 插点 / 显式水盒子 / 原子增删改查 / 固定与切分 / 平移旋转 / 折回晶胞 / 移除吸附物 / "
            "分子生成（MK-MOLE 式 LLM 流式生成）/ 吸附构型构建智能体 / 空间结构拓扑分析 / 会话管理 / 六标准视角与正交·透视投影 / Markdown 会话输出。<br><br>"
            "<b>吸附构型构建智能体</b>：find_inequivalent_adsorption_sites（spglib 对称性/局部配位环境不等效吸附位点类：ontop/bridge/fcc/hcp/hollow4，含倍数、配位顶层原子与近邻环境）/ "
            "enumerate_adsorption_configurations（遍历不等效位点 × 吸附物单位点（全部非等价重原子锚定环境 + 绕表面法向方位角采样 azimuth_angles）/ 多位点双齿（重原子锚定对 × 对称不等效位点对、双向分配、roll 取向）模式，"
            "高度自适应；自动约束与空间拓扑校验、chemistry_score/priority 优先级排序、WL 拓扑哈希+局部几何描述符快速筛选 + 基底对称性空间匹配精确去重、分组交错多样性选取；写出 POSCAR + .meta.json + summary.json/md 并打开首个候选）/ "
            "deduplicate_adsorption_configurations（候选库近似重复归并，同距离分布但取向不同不误合并）/ list_adsorption_candidates（只读浏览/筛选候选库，仅列模型，不启动计算）；"
            "重新打开候选文件（open_structure）会自动读取侧车恢复吸附物元数据；拓扑阈值（surface_min_factor/internal_min_factor/penetration_tolerance）可由 analyze_structure_topology 参数调整。<br><br>"
            "<b>模型审查工具</b>：audit_model（全面审查：间距/重叠、成键与键长、配位数、吸附物内部键角、锚定接触与位点一致性、吸附约束、固定原子）/ "
            "inspect_slab（slab 几何指标与约束校验）/ analyze_bonds（成键分析）/ analyze_structure_topology（空间成键拓扑：键长/键角/配位/连通分量/环秩/孤立原子/重叠与 WL 拓扑哈希；"
            "吸附物内部成键模板图同构比对、键长/键角、表面接触过短、穿入顶层校验；多吸附物自动分组联合校验与吸附物间碰撞检查）/ analyze_symmetry（spglib 空间群与点群）/ "
            "measure_geometry（距离/键角/二面角）/ compare_structures（结构对比与 RMSD）/ 建完模型自动审查兜底。<br><br>"
            "<b>计算路径构建</b>：build_calculation_paths（首选，按结构化体系列表批量创建并核验）/ create_directories / create_directory / "
            "check_path_exists / get_directory_tree；路径规范 task-files/&lt;结构&gt;[/ads_&lt;物种&gt;]/relax（不创建 0.model/，不使用 1.job/）；"
            "路径智能体弹窗（参考 Sci-Circle 创建路径结构）。<br><br>"
            "<b>数据检索与格式转换</b>：COD 在线检索（qiserver.ugr.es/cod：cod_search → cod_import_cif，用于寻找 MP 库找不到的 CIF）；"
            "本地补充结构库（data/CoRE-COFs_1242-v7.0 与 data/Crystal_structures-master：local_structure_search / local_structure_import）；"
            "结构格式互转 convert_structure（CIF / POSCAR / XSD / CAR / ARC / XYZ / PDB）。<br><br>"
            "<b>CHGNet 计算与非晶构建</b>：三个内置计算器工具 chgnet_relax（固定晶胞弛豫，默认 fmax=0.05 eV/Å，保留固定原子）、"
            "chgnet_bulk（变胞体相优化，默认 fmax=0.05）、chgnet_single_point（固定结构单点能/受力/应力）；"
            "非晶构建智能体 plan_amorphous_protocol / build_amorphous_structure：五段首尾连接熔融-淬火 AIMD（Preparation → Melting → Melting plateau → "
            "Quenching → Equilibration），严格校验温度/时间/步数与段间结构连续性，温度/步长/每段步数或时长可自由修改（stages/steps/durations_ps）；"
            "calculate_rdf 计算径向分布函数 RDF 与配位数（支持立方/非立方任意周期晶胞 PBC、总 RDF 与偏 RDF、CSV/PNG）评估非晶状态。"
            "CHGNet 计算严格按需授权：未明确要求使用 CHGNet 时工具层会阻止启动计算，只生成/检查/保存模型（dry_run 规划不启动计算）。<br><br>"
            "<b>交互式提问组件</b>：ask_user 在会话中插入单选/多选/自定义输入问题卡片（可必答/默认选项/取消），适用于关键参数不确定或存在多种合理方案的场景；"
            "本轮暂停等待，用户提交后自动把答案返回给智能体并继续后续建模/审查/保存步骤；问题与回答会随会话保存/导出。<br><br>"
            "<b>吸附体系约束</b>：表面 a、b ≥ 10 Å（特殊 8–10 Å 可接受，不得更小）；c 方向真空 ≥ 15 Å；吸附物与周期镜像距离 &gt; 5 Å。<br><br>"
            "<b>核心算法参考</b>：Sci-Circle 构建菜单（cleave-surface、水盒子、NEB IDPP 等）、Binary-heterojunction（UP/DN 晶格矢量匹配）、"
            "sc 系列工具（fixatom、split-POSCAR、idpp_win、MK-MOLE 等）、Vasper 与 vasp-agent（界面与交互思路）。<br><br>"
            f"<b>配置文件</b>：{settings_mod.config_file()}<br><b>数据目录</b>：{DATA_DIR}"
        )
        body.setTextFormat(Qt.TextFormat.RichText)
        body.setWordWrap(True)
        body.setMinimumWidth(0)
        body.setSizePolicy(body.sizePolicy().horizontalPolicy(), body.sizePolicy().verticalPolicy())
        body.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12px; line-height: 160%;")
        cl.addWidget(body)
        layout.addWidget(card)
        layout.addStretch(1)
        return scroll

    # ======================================================================
    # 数据加载与同步
    # ======================================================================
    def _on_nav_changed(self, row: int) -> None:
        if 0 <= row < self.stack.count():
            self.stack.setCurrentIndex(row)
            self.test_btn.setVisible(row == 0)

    def _load_general_values(self) -> None:
        ui = self.controller.settings.get("ui") or {}
        idx = self.style_combo.findData(str(ui.get("style") or "ballstick"))
        if idx >= 0:
            self.style_combo.setCurrentIndex(idx)
        self.cell_check.setChecked(bool(ui.get("show_cell", True)))
        self.labels_check.setChecked(bool(ui.get("show_labels", False)))
        self.periodic_check.setChecked(bool(ui.get("periodic_images", True)))

    # ---------------- 智能体 ----------------
    def _on_agent_row_changed(self, row: int) -> None:
        item = self.agent_nav.item(row)
        if item is None:
            return
        key = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if key:
            self._load_agent(key)

    def _store_current_agent_fields(self) -> None:
        if self._loading_agent or not self._current_agent:
            return
        buf = self._agents_buffer.setdefault(self._current_agent, {})
        buf["model"] = self.agent_model_edit.text().strip()
        buf["reasoning_effort"] = str(self.agent_effort_combo.currentData() or "")
        buf["temperature"] = round(float(self.agent_temperature.value()), 3)
        buf["max_tokens"] = int(self.agent_max_tokens.value())
        buf["max_tool_rounds"] = max(1, min(settings_mod.TOOL_ROUNDS_LIMIT, int(self.agent_rounds.value())))

    def _load_agent(self, key: str) -> None:
        self._store_current_agent_fields()
        self._current_agent = key
        spec = settings_mod.agent_settings(self.controller.settings, key)
        buf = self._agents_buffer.setdefault(key, {k: spec.get(k) for k in ("model", "reasoning_effort", "temperature", "max_tokens", "max_tool_rounds")})
        defaults = settings_mod.AGENT_SPECS.get(key, {})
        merged = dict(defaults)
        merged.update({k: v for k, v in buf.items() if v is not None})
        base_model = (self.model.text().strip() or (self.controller.settings.get("llm") or {}).get("model") or "未设置")
        self._loading_agent = True
        try:
            self.agent_name_label.setText(str(merged.get("name") or key))
            self.agent_desc_label.setText(str(merged.get("desc") or ""))
            self.agent_model_edit.setText(str(merged.get("model") or ""))
            self.agent_model_edit.setPlaceholderText(f"留空沿用主模型：{base_model}")
            effort = str(merged.get("reasoning_effort") or "")
            eidx = self.agent_effort_combo.findData(effort)
            self.agent_effort_combo.setCurrentIndex(max(0, eidx))
            self.agent_temperature.setValue(float(merged.get("temperature", 0.2) if merged.get("temperature") not in (None, "") else 0.2))
            self.agent_max_tokens.setValue(int(merged.get("max_tokens", 8192) or 8192))
            self.agent_rounds.setValue(int(merged.get("max_tool_rounds", settings_mod.DEFAULT_TOOL_ROUNDS) or settings_mod.DEFAULT_TOOL_ROUNDS))
            self.agent_tools_label.setText(str(merged.get("tools") or "—"))
            self.agent_note_label.setText(str(merged.get("prompt_note") or "—"))
        finally:
            self._loading_agent = False

    def _on_agent_field_changed(self, *args) -> None:
        self._store_current_agent_fields()

    def _reset_current_agent(self) -> None:
        key = self._current_agent
        defaults = settings_mod.AGENT_SPECS.get(key, {})
        self._agents_buffer[key] = {k: defaults.get(k) for k in ("model", "reasoning_effort", "temperature", "max_tokens", "max_tool_rounds")}
        self._load_agent(key)
        self._set_status(f"已将 {defaults.get('name', key)} 的参数恢复为默认值（点击「保存设置」后生效）", "info")

    # ======================================================================
    # 模型页事件
    # ======================================================================
    def _toggle_key_visibility(self, checked: bool) -> None:
        self.api_key.setEchoMode(QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password)
        self._show_key_btn.setText("隐藏" if checked else "显示")

    def _apply_preset(self, index: int) -> None:
        name = self.preset_combo.itemData(index)
        if not name:
            return
        preset = settings_mod.PROVIDER_PRESETS.get(name)
        if preset:
            self.base_url.setText(preset["base_url"])
            self.model.setText(preset["model"])
            self._set_status(f"已填入 {name} 的默认接口地址与模型名称；请填写对应的 API Key。", "info")

    def _set_status(self, text: str, kind: str = "info") -> None:
        color = {"success": COLORS["success"], "error": COLORS["danger"], "warning": COLORS["warning"]}.get(kind, COLORS["muted"])
        self.status_label.setStyleSheet(f"color: {color}; font-size: 11.5px;")
        self.status_label.setText(text)

    def _choose_workspace(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择工作区目录", self._ws_label.text())
        if chosen:
            self._ws_label.setText(chosen)

    def _clear_cache(self) -> None:
        path = DATA_DIR / "molecule_cache.json"
        try:
            if path.is_file():
                path.unlink()
                self._set_status("已清除分子 CAS 检索缓存。", "success")
            else:
                self._set_status("当前没有分子缓存文件。", "info")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"清除缓存失败：{exc}", "error")

    def _current_llm(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url.text().strip(),
            "api_key": self.api_key.text().strip(),
            "model": self.model.text().strip(),
            "temperature": float(self.temperature.value()),
            "max_tokens": int(self.max_tokens.value()),
            "timeout": int(self.timeout.value()),
            "reasoning_effort": self.effort_combo.currentData() or "high",
        }

    def _test_connection(self) -> None:
        cfg = self._current_llm()
        if not cfg["base_url"] or not cfg["model"]:
            self._set_status("请先填写 API Base URL 与模型名称。", "warning")
            return
        self.test_btn.setEnabled(False)
        self._set_status("正在测试连接…", "info")
        worker = TestWorker(cfg, self)
        worker.done.connect(self._on_test_done)
        worker.failed.connect(self._on_test_failed)
        worker.finished.connect(worker.deleteLater)
        self._worker = worker
        worker.start()

    def _on_test_done(self, reply: str) -> None:
        self.test_btn.setEnabled(True)
        self._set_status(f"✅ 连接成功，模型回复：{reply[:80]}", "success")

    def _on_test_failed(self, error: str) -> None:
        self.test_btn.setEnabled(True)
        self._set_status(f"❌ 连接失败：{error}", "error")

    def _save(self) -> None:
        self._store_current_agent_fields()
        cfg = self._current_llm()
        if bool(cfg["base_url"]) != bool(cfg["model"]):
            self._set_status("Base URL 与模型名称需要同时填写（或同时留空以使用离线命令模式）。", "warning")
            return
        agents: dict[str, dict[str, Any]] = {}
        defaults = settings_mod.default_agents()
        for key, default_spec in defaults.items():
            current = settings_mod.agent_settings(self.controller.settings, key)
            buf = self._agents_buffer.get(key, {})
            merged = dict(current)
            merged.update({k: v for k, v in buf.items() if v is not None})
            merged["name"] = default_spec.get("name", key)
            merged["desc"] = default_spec.get("desc", "")
            merged["tools"] = default_spec.get("tools", "")
            merged["prompt_note"] = default_spec.get("prompt_note", "")
            agents[key] = merged
        ui = {
            "style": self.style_combo.currentData() or "ballstick",
            "show_cell": bool(self.cell_check.isChecked()),
            "show_labels": bool(self.labels_check.isChecked()),
            "periodic_images": bool(self.periodic_check.isChecked()),
        }
        new_ws = self._ws_label.text().strip()
        try:
            self.controller.apply_settings(
                llm=cfg, agents=agents, ui=ui, workspace=new_ws,
            )
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"保存失败：{exc}", "error")
            return
        self.accept()
