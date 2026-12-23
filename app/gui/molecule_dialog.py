"""生成分子对话框（参考 MK-MOLE：DeepSeek 流式推理生成 POSCAR + 校验 + 居中 + 真实思考过程展示）。"""
from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication, QDialog, QDoubleSpinBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QProgressBar, QPushButton, QVBoxLayout, QWidget,
)

from .. import settings as settings_mod
from ..core import molecules
from . import icons
from .frame import DragArea, SheetDialog, make_passthrough
from .theme import COLORS, mono_family

QUICK_EXAMPLES = [
    ("苯", {"name": "苯", "english_name": "benzene", "formula": "C6H6", "smiles": "C1=CC=CC=C1"}),
    ("乙醇", {"name": "乙醇", "english_name": "ethanol", "formula": "C2H6O", "smiles": "CCO"}),
    ("乙酸", {"name": "乙酸", "english_name": "acetic acid", "formula": "C2H4O2", "smiles": "CC(=O)O"}),
    ("丙酮", {"name": "丙酮", "english_name": "acetone", "formula": "C3H6O", "smiles": "CC(C)=O"}),
    ("阿司匹林", {"name": "阿司匹林", "english_name": "aspirin", "formula": "C9H8O4", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"}),
    ("咖啡因", {"name": "咖啡因", "english_name": "caffeine", "formula": "C8H10N4O2", "smiles": "CN1C=NC2=C1C(=O)N(C)C(=O)N2C"}),
]


class MoleculeWorker(QThread):
    event = Signal(str, str)       # kind: status / thinking / content
    succeeded = Signal(object, object)   # atoms, meta
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, llm_cfg: dict[str, Any], payload: dict[str, Any], vacuum: float, parent=None) -> None:
        super().__init__(parent)
        self._llm_cfg = dict(llm_cfg)
        self._payload = dict(payload)
        self._vacuum = float(vacuum)
        self._cancel = threading.Event()

    def cancel(self) -> None:
        self._cancel.set()

    def run(self) -> None:  # noqa: D401
        try:
            atoms, meta = molecules.build_molecule(
                None, None, vacuum=self._vacuum, llm_cfg=self._llm_cfg, payload=self._payload,
                on_event=lambda kind, text: self.event.emit(kind, text), is_cancelled=self._cancel.is_set,
            )
            if self._cancel.is_set():
                self.cancelled.emit()
                return
            self.succeeded.emit(atoms, meta)
        except molecules.MoleculeGenerationError as exc:
            if self._cancel.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))
        except Exception as exc:  # noqa: BLE001
            if self._cancel.is_set():
                self.cancelled.emit()
            else:
                self.failed.emit(f"{type(exc).__name__}: {exc}")


class MoleculeGenDialog(SheetDialog):
    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent)
        self.controller = controller
        self._worker: MoleculeWorker | None = None
        self._cancel = threading.Event()
        self._thinking_text = ""
        self._content_text = ""
        self._started_at = 0.0
        self._done = False
        self._last_payload: dict[str, Any] = {}
        self._timer = QTimer(self)
        self._timer.setInterval(120)
        self._timer.timeout.connect(self._tick)

        self.setWindowTitle("生成分子（Build Molecule）")
        self.setMinimumWidth(760)
        self.resize(800, 840)

        root = self.root
        root.setSpacing(10)

        # ---------------- 头部（同时是窗口拖动区域）
        header_widget = DragArea(self)
        header = QHBoxLayout(header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        badge = QLabel()
        badge.setPixmap(icons.pixmap("flask", COLORS["accent_hover"], 22))
        badge.setFixedSize(38, 38)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(f"background: {COLORS['accent_soft']}; border-radius: 11px;")
        header.addWidget(badge)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        title = QLabel("生成分子（Build Molecule）")
        title.setObjectName("DialogTitle")
        desc = QLabel("参考 MK-MOLE：由 LLM 流式推理生成 VASP5 POSCAR（支持分子式 / 名称 / SMILES / 结构文件），"
                      "自动提取、严格校验、居中并放入真空盒；不使用 ASE 内置分子库。")
        desc.setObjectName("DialogDesc")
        desc.setWordWrap(True)
        titles.addWidget(title)
        titles.addWidget(desc)
        header.addLayout(titles, 1)
        make_passthrough(badge, title, desc)
        root.addWidget(header_widget)

        llm = dict(controller.settings.get("llm") or {})
        self._configured = bool(llm.get("base_url") and llm.get("model"))
        self._chip = QLabel()
        if self._configured:
            self._chip.setText(f"  {llm.get('model')} · 思考强度 {llm.get('reasoning_effort', 'high')}  ")
            self._chip.setStyleSheet(f"background: {COLORS['success_soft']}; color: {COLORS['success']}; border-radius: 9px; padding: 3px 8px; font-size: 11.5px; font-weight: 600;")
        else:
            self._chip.setText("  未配置 LLM：离线模式仅支持本地模板中的常见小分子  ")
            self._chip.setStyleSheet(f"background: {COLORS['warning_soft']}; color: {COLORS['warning']}; border-radius: 9px; padding: 3px 8px; font-size: 11.5px; font-weight: 600;")
        self._chip.setSizePolicy(self._chip.sizePolicy().horizontalPolicy(), self._chip.sizePolicy().verticalPolicy())
        root.addWidget(self._chip, 0, Qt.AlignmentFlag.AlignLeft)

        # ---------------- 输入卡片
        form_card = QFrame()
        form_card.setObjectName("DialogBody")
        form = QVBoxLayout(form_card)
        form.setContentsMargins(14, 12, 14, 12)
        form.setSpacing(8)

        def _label(text: str) -> QLabel:
            lbl = QLabel(text)
            lbl.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12px; font-weight: 600;")
            return lbl

        def _edit(placeholder: str, value: str = "") -> QLineEdit:
            e = QLineEdit(value)
            e.setPlaceholderText(placeholder)
            return e

        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(7)
        self.formula_edit = _edit("如 C6H6、C9H8O4（可选，有 SMILES 时可不填）")
        self.name_edit = _edit("如 苯、阿司匹林（中文名）")
        self.english_edit = _edit("如 benzene、aspirin")
        self.cas_edit = _edit("如 71-43-2（可选）")
        self.cas_btn = QPushButton("CAS 检索")
        self.cas_btn.setFixedWidth(78)
        self.cas_btn.setToolTip("通过 PubChem 按 CAS 号检索名称 / 分子式 / SMILES 并自动填入")
        self.cas_btn.clicked.connect(self._lookup_cas)
        self.smiles_edit = _edit("如 C1=CC=CC=C1；SMILES 优先级高于名称/分子式")
        self.smiles_edit.setFont(__import__("PySide6.QtGui", fromlist=["QFont"]).QFont(mono_family(), 10))
        self.desc_edit = _edit("补充说明（可选）：电荷、顺反/手性、构象偏好等")

        grid.addWidget(_label("分子式"), 0, 0)
        grid.addWidget(self.formula_edit, 1, 0)
        grid.addWidget(_label("名称"), 0, 1)
        grid.addWidget(self.name_edit, 1, 1)
        grid.addWidget(_label("英文名称"), 2, 0)
        grid.addWidget(self.english_edit, 3, 0)
        grid.addWidget(_label("CAS 号"), 2, 1)
        cas_row = QHBoxLayout()
        cas_row.setSpacing(6)
        cas_row.addWidget(self.cas_edit, 1)
        cas_row.addWidget(self.cas_btn)
        grid.addLayout(cas_row, 3, 1)
        grid.addWidget(_label("SMILES"), 4, 0)
        grid.addWidget(self.smiles_edit, 5, 0, 1, 2)
        grid.addWidget(_label("补充说明"), 6, 0)
        grid.addWidget(self.desc_edit, 7, 0, 1, 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        form.addLayout(grid)

        mol_row = QHBoxLayout()
        mol_row.setSpacing(6)
        mol_label = _label("结构文件 / molfile（可选）")
        mol_row.addWidget(mol_label)
        mol_row.addStretch(1)
        import_btn = QPushButton("从文件导入…")
        import_btn.setProperty("variant", "chip")
        import_btn.clicked.connect(self._import_molfile)
        clear_btn = QPushButton("清空")
        clear_btn.setProperty("variant", "chip")
        clear_btn.clicked.connect(lambda: self.mol_edit.clear())
        mol_row.addWidget(import_btn)
        mol_row.addWidget(clear_btn)
        form.addLayout(mol_row)
        self.mol_edit = QPlainTextEdit()
        self.mol_edit.setPlaceholderText("可粘贴 SDF / MOL / XYZ / PDB 文本（优先级最高）；留空则由 SMILES / 名称 / 分子式生成")
        self.mol_edit.setFixedHeight(70)
        self.mol_edit.setStyleSheet(f"font-family: {mono_family()}; font-size: 11.5px;")
        form.addWidget(self.mol_edit)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)
        bottom_row.addWidget(_label("真空层 (Å)"))
        self.vacuum_spin = QDoubleSpinBox()
        self.vacuum_spin.setRange(2.0, 30.0)
        self.vacuum_spin.setSingleStep(1.0)
        self.vacuum_spin.setDecimals(1)
        self.vacuum_spin.setValue(10.0)
        self.vacuum_spin.setFixedWidth(86)
        self.vacuum_spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        bottom_row.addWidget(self.vacuum_spin)
        bottom_row.addSpacing(10)
        quick_label = QLabel("快速填入：")
        quick_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px;")
        bottom_row.addWidget(quick_label)
        for label, data in QUICK_EXAMPLES:
            btn = QPushButton(label)
            btn.setProperty("variant", "chip")
            btn.clicked.connect(lambda checked=False, d=data: self._fill_example(d))
            bottom_row.addWidget(btn)
        bottom_row.addStretch(1)
        form.addLayout(bottom_row)
        root.addWidget(form_card)

        # ---------------- 流式输出卡片
        stream_card = QFrame()
        stream_card.setObjectName("DialogBody")
        stream_layout = QVBoxLayout(stream_card)
        stream_layout.setContentsMargins(14, 11, 14, 12)
        stream_layout.setSpacing(7)

        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self.status_label = QLabel("⏳ 等待输入：填写分子信息后点击「生成分子」")
        self.status_label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12.5px; font-weight: 600;")
        self.status_label.setWordWrap(True)
        status_row.addWidget(self.status_label, 1)
        self.elapsed_label = QLabel("")
        self.elapsed_label.setStyleSheet(f"color: {COLORS['muted']}; font-family: {mono_family()}; font-size: 11.5px;")
        status_row.addWidget(self.elapsed_label)
        stream_layout.addLayout(status_row)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        stream_layout.addWidget(self.progress)

        # 思考过程（可折叠）
        think_head = QHBoxLayout()
        think_head.setSpacing(6)
        self.think_toggle = QPushButton("▸ 思考过程")
        self.think_toggle.setProperty("variant", "chip")
        self.think_toggle.setCheckable(True)
        self.think_toggle.setChecked(False)
        self.think_toggle.toggled.connect(self._toggle_thinking)
        think_head.addWidget(self.think_toggle)
        self.think_meta = QLabel("0 字")
        self.think_meta.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
        think_head.addWidget(self.think_meta)
        think_head.addStretch(1)
        stream_layout.addLayout(think_head)
        self.think_view = QPlainTextEdit()
        self.think_view.setReadOnly(True)
        self.think_view.setFixedHeight(150)
        self.think_view.setPlaceholderText("模型的思考过程（reasoning_content）会实时显示在这里，完成后可折叠收起。")
        self.think_view.setStyleSheet(
            f"background: {COLORS['surface_sunken']}; color: {COLORS['muted']}; border-left: 2px solid {COLORS['border_strong']};"
            f"border-top: none; border-right: none; border-bottom: none; border-radius: 0 8px 8px 0; padding: 6px 8px;"
            f"font-family: {mono_family()}; font-size: 11.5px;"
        )
        self.think_view.setVisible(False)
        stream_layout.addWidget(self.think_view)

        # 生成正文
        content_toggle_row = QHBoxLayout()
        content_toggle_row.setSpacing(6)
        self.content_toggle = QPushButton("▸ 生成正文 / POSCAR")
        self.content_toggle.setProperty("variant", "chip")
        self.content_toggle.setCheckable(True)
        self.content_toggle.setChecked(False)
        self.content_toggle.toggled.connect(self._toggle_content)
        content_toggle_row.addWidget(self.content_toggle)
        self.content_meta = QLabel("0 字")
        self.content_meta.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
        content_toggle_row.addWidget(self.content_meta)
        content_toggle_row.addStretch(1)
        stream_layout.addLayout(content_toggle_row)
        self.content_view = QPlainTextEdit()
        self.content_view.setReadOnly(True)
        self.content_view.setFixedHeight(150)
        self.content_view.setPlaceholderText("模型输出的正文与 POSCAR 代码块会实时显示在这里。")
        self.content_view.setStyleSheet(
            f"background: {COLORS['surface_sunken']}; color: {COLORS['text_soft']}; border: 1px solid {COLORS['border']};"
            f"border-radius: 8px; padding: 6px 8px; font-family: {mono_family()}; font-size: 11.5px;"
        )
        self.content_view.setVisible(False)
        stream_layout.addWidget(self.content_view)
        root.addWidget(stream_card, 1)

        # ---------------- 底部按钮
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self.cancel_btn = QPushButton("取消生成")
        self.cancel_btn.setProperty("variant", "danger")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self._cancel_generation)
        footer.addWidget(self.cancel_btn)
        footer.addStretch(1)
        self.close_btn = QPushButton("关闭")
        self.close_btn.clicked.connect(self.reject)
        footer.addWidget(self.close_btn)
        self.generate_btn = QPushButton("生成分子")
        self.generate_btn.setProperty("variant", "primary")
        self.generate_btn.setIcon(icons.icon("sparkles", "#FFFFFF", 15))
        self.generate_btn.setMinimumWidth(120)
        self.generate_btn.clicked.connect(self._on_primary)
        footer.addWidget(self.generate_btn)
        root.addLayout(footer)

        self._load_last()

    # ------------------------------------------------------------------ 初始值 / 快捷
    def _load_last(self) -> None:
        last = self.controller.settings.get("molecule_last") or {}
        if not isinstance(last, dict):
            return
        self.formula_edit.setText(str(last.get("formula") or ""))
        self.name_edit.setText(str(last.get("name") or ""))
        self.english_edit.setText(str(last.get("english_name") or ""))
        self.cas_edit.setText(str(last.get("cas") or ""))
        self.smiles_edit.setText(str(last.get("smiles") or ""))

    def _save_last(self, payload: dict[str, Any]) -> None:
        last = {k: payload.get(k, "") for k in ("formula", "name", "english_name", "cas", "smiles", "description")}
        self.controller.settings["molecule_last"] = last
        settings_mod.save_settings(self.controller.settings)

    def _fill_example(self, data: dict[str, str]) -> None:
        self.formula_edit.setText(data.get("formula", ""))
        self.name_edit.setText(data.get("name", ""))
        self.english_edit.setText(data.get("english_name", ""))
        self.smiles_edit.setText(data.get("smiles", ""))
        self.cas_edit.clear()
        self.desc_edit.clear()
        self.mol_edit.clear()

    def _import_molfile(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "导入结构文件", str(self.controller.workspace_dir),
            "结构/化学文件 (*.sdf *.mol *.xyz *.pdb *.mol2 *.vasp *.cif);;所有文件 (*)",
        )
        if not path:
            return
        try:
            text = Path(path).read_text(encoding="utf-8", errors="ignore")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"读取文件失败：{exc}", "error")
            return
        self.mol_edit.setPlainText(text[:12000])
        self._set_status(f"已导入 {Path(path).name}（{len(text)} 字符，截取前 12000 字符作为结构数据）", "info")

    def _lookup_cas(self) -> None:
        cas = self.cas_edit.text().strip()
        if not cas:
            self._set_status("请先填写 CAS 号，例如 71-43-2", "warning")
            return
        if not self._configured:
            self._set_status("CAS 检索不依赖 LLM，但当前网络可能无法访问 PubChem；仍可尝试…", "info")
        self.cas_btn.setEnabled(False)
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        QApplication.processEvents()
        try:
            info = molecules.cas_lookup(cas)
            if info.get("formula"):
                self.formula_edit.setText(info["formula"])
            if info.get("name"):
                if not self.name_edit.text().strip():
                    self.name_edit.setText(info["name"])
                if not self.english_edit.text().strip():
                    self.english_edit.setText(info["name"])
            if info.get("smiles"):
                self.smiles_edit.setText(info["smiles"])
            self._set_status(f"✅ CAS {cas} → {info.get('name', '')}（{info.get('formula', '')}），SMILES：{info.get('smiles', '')}", "success")
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"CAS 检索失败：{exc}", "warning")
        finally:
            QApplication.restoreOverrideCursor()
            self.cas_btn.setEnabled(True)

    # ------------------------------------------------------------------ 界面状态
    def _set_status(self, text: str, kind: str = "info") -> None:
        color = {"success": COLORS["success"], "error": COLORS["danger"], "warning": COLORS["warning"]}.get(kind, COLORS["text_soft"])
        self.status_label.setStyleSheet(f"color: {color}; font-size: 12.5px; font-weight: 600;")
        self.status_label.setText(text)

    def _toggle_thinking(self, checked: bool) -> None:
        self.think_view.setVisible(checked)
        self.think_toggle.setText(("▾" if checked else "▸") + " 思考过程")

    def _toggle_content(self, checked: bool) -> None:
        self.content_view.setVisible(checked)
        self.content_toggle.setText(("▾" if checked else "▸") + " 生成正文 / POSCAR")

    def _tick(self) -> None:
        if self._started_at:
            self.elapsed_label.setText(f"{time.perf_counter() - self._started_at:.1f} s")

    def _set_running(self, running: bool) -> None:
        self.generate_btn.setEnabled(not running)
        self.cancel_btn.setEnabled(running)
        self.cas_btn.setEnabled(not running)
        for widget in (self.formula_edit, self.name_edit, self.english_edit, self.cas_edit, self.smiles_edit, self.desc_edit, self.mol_edit, self.vacuum_spin):
            widget.setEnabled(not running)
        if running:
            self._timer.start()
            self.progress.setRange(0, 0)
        else:
            self._timer.stop()
            self.progress.setRange(0, 100)

    # ------------------------------------------------------------------ 生成
    def _collect_payload(self) -> dict[str, Any]:
        payload = {
            "formula": self.formula_edit.text().strip(),
            "name": self.name_edit.text().strip(),
            "english_name": self.english_edit.text().strip(),
            "cas": self.cas_edit.text().strip(),
            "description": self.desc_edit.text().strip(),
            "smiles": self.smiles_edit.text().strip(),
            "molfile": self.mol_edit.toPlainText().strip(),
        }
        payload["structure_source"] = (
            "结构文件" if payload["molfile"] else "SMILES（手填）" if payload["smiles"] else "名称/分子式"
        )
        return payload

    def _on_primary(self) -> None:
        if self._done:
            self.accept()
            return
        if self._worker is not None and self._worker.isRunning():
            return
        payload = self._collect_payload()
        if not (payload["formula"] or payload["name"] or payload["smiles"] or payload["molfile"]):
            self._set_status("请至少填写分子式、名称、SMILES 或粘贴结构文件之一。", "warning")
            self.name_edit.setFocus()
            return
        if payload["formula"] and not molecules.parse_formula(payload["formula"]):
            self._set_status(f"分子式格式不正确：{payload['formula']}（示例：C6H6、C9H8O4）", "warning")
            self.formula_edit.setFocus()
            return
        self._last_payload = payload
        self._save_last(payload)
        try:
            llm_cfg = self.controller.agent_llm("molecule")
        except Exception:
            llm_cfg = dict(self.controller.settings.get("llm") or {})
        configured = bool(llm_cfg.get("base_url") and llm_cfg.get("model"))

        # 未配置 LLM：直接尝试本地模板（同步、秒级）
        if not configured:
            self._run_local_template(payload)
            return

        self._thinking_text = ""
        self._content_text = ""
        self.think_view.clear()
        self.content_view.clear()
        self.think_meta.setText("0 字")
        self.content_meta.setText("0 字")
        self._done = False
        self._started_at = time.perf_counter()
        self.elapsed_label.setText("0.0 s")
        self.progress.setValue(0)
        self._set_status(f"⏳ 正在连接 {llm_cfg.get('model')}（思考强度 {llm_cfg.get('reasoning_effort', 'high')}）…", "info")
        self._set_running(True)
        # 生成开始：思考过程自动展开，正文折叠
        self.think_toggle.setChecked(True)
        self.content_toggle.setChecked(False)

        worker = MoleculeWorker(llm_cfg, payload, float(self.vacuum_spin.value()), self)
        worker.event.connect(self._on_event)
        worker.succeeded.connect(self._on_succeeded)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        worker.start()

    def _run_local_template(self, payload: dict[str, Any]) -> None:
        self._done = False
        self._started_at = time.perf_counter()
        try:
            atoms, meta = molecules.build_molecule_local(
                payload.get("name") or payload.get("formula"), None, vacuum=float(self.vacuum_spin.value()), payload=payload,
            )
        except Exception as exc:  # noqa: BLE001
            self._done = False
            self._set_status(f"❌ 未配置 LLM，且本地模板无法生成：{exc}", "error")
            return
        meta["note"] = "本地模板（离线，未调用 LLM）"
        self._thinking_text = ""
        self._content_text = meta.get("poscar", "")
        self._handle_success(atoms, meta, elapsed=time.perf_counter() - self._started_at)

    def _on_event(self, kind: str, text: str) -> None:
        if kind == "status":
            self._set_status("⏳ " + text, "info")
            return
        if kind == "thinking":
            self._thinking_text += text
            self.think_view.moveCursor(self.think_view.textCursor().MoveOperation.End)
            self.think_view.insertPlainText(text)
            self.think_view.verticalScrollBar().setValue(self.think_view.verticalScrollBar().maximum())
            self.think_meta.setText(f"{len(self._thinking_text)} 字 · 推理中…")
            self._set_status("🧠 模型正在思考推理…", "info")
        elif kind == "content":
            self._content_text += text
            if not self.content_view.isVisible():
                # 收到正文时自动展开正文，并收起长时间思考（仍可手动展开）
                self.content_toggle.setChecked(True)
            self.content_view.moveCursor(self.content_view.textCursor().MoveOperation.End)
            self.content_view.insertPlainText(text)
            self.content_view.verticalScrollBar().setValue(self.content_view.verticalScrollBar().maximum())
            self.content_meta.setText(f"{len(self._content_text)} 字")
            self._set_status("✍️ 模型正在输出正文 / POSCAR…", "info")

    def _on_succeeded(self, atoms, meta) -> None:
        elapsed = time.perf_counter() - self._started_at if self._started_at else float(meta.get("elapsed") or 0.0)
        self._handle_success(atoms, meta, elapsed)

    def _handle_success(self, atoms, meta: dict[str, Any], elapsed: float) -> None:
        thinking = str(meta.get("reasoning") or self._thinking_text or "")
        content = str(meta.get("reply") or self._content_text or meta.get("poscar") or "")
        if thinking and not self.think_view.toPlainText():
            self.think_view.setPlainText(thinking)
        if content and not self.content_view.toPlainText():
            self.content_view.setPlainText(content)
        self.think_meta.setText(f"{len(thinking)} 字")
        self.content_meta.setText(f"{len(content)} 字")
        if thinking:
            self.think_toggle.setChecked(False)  # 完成后自动折叠思考，保持界面清爽
        self._done = True
        self.progress.setValue(100)
        self.elapsed_label.setText(f"{elapsed:.1f} s")
        self._set_running(False)
        self.cancel_btn.setEnabled(False)
        # 登记到主窗口（新建文档并显示）
        try:
            doc = self.controller.register_generated_molecule(atoms, meta, self._last_payload)
        except Exception as exc:  # noqa: BLE001
            self._done = False
            self._set_status(f"❌ 保存文档失败：{exc}", "error")
            return
        warning_text = ("；⚠ " + "；".join(meta.get("warnings") or [])) if meta.get("warnings") else ""
        self._set_status(
            f"✅ 已生成 {doc.title}：{meta['natoms']} 原子（{meta.get('formula', '')}），{meta.get('note', '')}{warning_text}",
            "warning" if meta.get("warnings") else "success",
        )
        self.generate_btn.setText("查看结构（关闭）")

    def _on_failed(self, message: str) -> None:
        self._set_running(False)
        self.cancel_btn.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._set_status(f"❌ 生成失败：{message}", "error")

    def _on_cancelled(self) -> None:
        self._set_running(False)
        self.cancel_btn.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._set_status("已取消生成（已保留当前思考/输出片段）", "warning")

    def _on_worker_finished(self) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.deleteLater()

    def _cancel_generation(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._set_status("正在取消请求…", "warning")
            self.cancel_btn.setEnabled(False)

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2500)
        super().closeEvent(event)

    def reject(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(2500)
        super().reject()
