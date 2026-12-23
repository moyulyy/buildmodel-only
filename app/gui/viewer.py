"""3D 结构查看面板：QWebEngineView + 3Dmol（本地文件 + QWebChannel，无 HTTP 服务）。"""
from __future__ import annotations

import json
import sys

from PySide6.QtCore import QEventLoop, QObject, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (
    QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

from ..paths import ASSETS_DIR
from . import icons
from .theme import COLORS


class ViewerBridge(QObject):
    ready = Signal()
    state_changed = Signal(dict)
    picked = Signal(dict)
    failed = Signal(str)

    @Slot()
    def onReady(self) -> None:  # noqa: N802
        self.ready.emit()

    @Slot(str)
    def onState(self, payload: str) -> None:  # noqa: N802
        try:
            self.state_changed.emit(json.loads(payload))
        except Exception:
            pass

    @Slot(str)
    def onPick(self, payload: str) -> None:  # noqa: N802
        try:
            self.picked.emit(json.loads(payload))
        except Exception:
            pass

    @Slot(str)
    def onError(self, message: str) -> None:  # noqa: N802
        self.failed.emit(message)


class ViewerPanel(QFrame):
    picked = Signal(dict)
    notify = Signal(str, str)
    frame_changed = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ViewerCard")
        self._web_ready = False
        self._pending: tuple[dict, bool] | None = None
        self._style = "ballstick"
        self._show_cell = True
        self._show_labels = False
        self._show_fixed = True
        self._show_periodic = True
        self._projection = "orthographic"
        self._frame_count = 0
        self._frame_index = 0
        self._playing = False
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(650)
        self._play_timer.timeout.connect(self._advance_frame)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        # ---------------- 顶部标题 + 工具栏
        header = QHBoxLayout()
        header.setSpacing(8)
        titles = QVBoxLayout()
        titles.setSpacing(1)
        self._title = QLabel("未打开结构")
        self._title.setObjectName("Title")
        self._meta = QLabel("从工作区打开结构文件，或在右侧输入智能体指令 / 顶部「构建」菜单新建模型")
        self._meta.setObjectName("Subtitle")
        titles.addWidget(self._title)
        titles.addWidget(self._meta)
        header.addLayout(titles, 1)

        self._style_combo = QComboBox()
        self._style_combo.addItem("球棍", "ballstick")
        self._style_combo.addItem("空间填充", "sphere")
        self._style_combo.addItem("棍状", "stick")
        self._style_combo.addItem("线框", "line")
        self._style_combo.setFixedWidth(92)
        self._style_combo.setToolTip("显示样式")
        self._style_combo.currentIndexChanged.connect(self._on_style)
        header.addWidget(self._style_combo)

        self._cell_btn = self._tool_button("cube", "显示 / 隐藏晶胞", checkable=True, checked=True, slot=self._on_cell)
        self._labels_btn = self._tool_button("tag", "显示元素标签", checkable=True, slot=self._on_labels)
        self._fixed_btn = self._tool_button("pin", "高亮固定原子（F F F）", checkable=True, checked=True, slot=self._on_fixed)
        self._periodic_btn = self._tool_button("eye", "显示周期镜像原子（跨边界键）", checkable=True, checked=True, slot=self._on_periodic)
        self._measure_btn = self._tool_button("ruler", "测距模式：依次点击两个原子", checkable=True, slot=self._on_measure)
        self._reset_btn = self._tool_button("rotate", "重置视角", slot=lambda: self._run("CatViewer.reset()"))
        self._shot_btn = self._tool_button("camera", "保存 3D 截图到工作区", slot=self._on_screenshot)
        for button in (self._cell_btn, self._labels_btn, self._fixed_btn, self._periodic_btn, self._measure_btn, self._reset_btn, self._shot_btn):
            header.addWidget(button)
        layout.addLayout(header)

        # ---------------- 视角 / 投影工具条（六个标准视角 + 正交 / 透视投影）
        view_bar = QHBoxLayout()
        view_bar.setContentsMargins(0, 0, 0, 0)
        view_bar.setSpacing(2)
        view_label = QLabel("视角")
        view_label.setObjectName("SectionTitle")
        view_label.setToolTip("切换标准视角")
        view_bar.addWidget(view_label)
        view_bar.addSpacing(2)
        self._view_buttons: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("front", "正视", "正视图：从 -b 方向观察，a 向右、c 向上"),
            ("back", "后视", "后视图：从 +b 方向观察"),
            ("top", "俯视", "俯视图：沿 -c 方向俯视表面（a 向右、b 向上）"),
            ("bottom", "仰视", "仰视图：沿 +c 方向仰视（从晶胞底部向上看）"),
            ("left", "左视", "左视图：从 -a 方向观察（b 向右、c 向上）"),
            ("right", "右视", "右视图：从 +a 方向观察"),
        ):
            btn = QPushButton(label)
            btn.setProperty("variant", "viewbtn")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda checked=False, k=key: self.set_view(k))
            view_bar.addWidget(btn)
            self._view_buttons[key] = btn
        view_bar.addSpacing(8)
        sep_v = QFrame()
        sep_v.setFixedSize(1, 16)
        sep_v.setStyleSheet(f"background: {COLORS['border_strong']}; border: none;")
        view_bar.addWidget(sep_v)
        view_bar.addSpacing(4)
        proj_label = QLabel("投影")
        proj_label.setObjectName("SectionTitle")
        view_bar.addWidget(proj_label)
        proj_seg = QFrame()
        proj_seg.setObjectName("ProjectionSeg")
        proj_layout = QHBoxLayout(proj_seg)
        proj_layout.setContentsMargins(2, 2, 2, 2)
        proj_layout.setSpacing(2)
        self._ortho_btn = QPushButton("正交")
        self._ortho_btn.setProperty("variant", "seg")
        self._ortho_btn.setCheckable(True)
        self._ortho_btn.setChecked(True)
        self._ortho_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._ortho_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._ortho_btn.setToolTip("正交投影（默认）：平行线保持平行，适合查看晶体结构与测量")
        self._ortho_btn.clicked.connect(lambda checked=False: self.set_projection("orthographic"))
        proj_layout.addWidget(self._ortho_btn)
        self._persp_btn = QPushButton("透视")
        self._persp_btn.setProperty("variant", "seg")
        self._persp_btn.setCheckable(True)
        self._persp_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._persp_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._persp_btn.setToolTip("透视投影：近大远小，具有纵深感")
        self._persp_btn.clicked.connect(lambda checked=False: self.set_projection("perspective"))
        proj_layout.addWidget(self._persp_btn)
        view_bar.addWidget(proj_seg)
        view_bar.addStretch(1)
        layout.addLayout(view_bar)

        # ---------------- 3D 视图
        self._view = QWebEngineView(self)
        self._view.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self._view.page().setBackgroundColor(QColor("#17191F"))
        self._view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._view.setMinimumHeight(300)
        settings = self._view.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptEnabled, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls, True)
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.ScrollAnimatorEnabled, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.ShowScrollBars, False)
        self._bridge = ViewerBridge(self)
        self._bridge.ready.connect(self._mark_ready)
        self._bridge.state_changed.connect(self._on_state)
        self._bridge.picked.connect(self.picked.emit)
        self._bridge.failed.connect(self._on_js_error)
        self._channel = QWebChannel(self._view.page())
        self._channel.registerObject("bridge", self._bridge)
        self._view.page().setWebChannel(self._channel)
        self._view.loadFinished.connect(self._on_load_finished)
        self._view.load(QUrl.fromLocalFile(str(ASSETS_DIR / "viewer.html")))
        layout.addWidget(self._view, 1)

        # ---------------- NEB 帧播放条
        self._frame_bar = QWidget()
        frame_layout = QHBoxLayout(self._frame_bar)
        frame_layout.setContentsMargins(2, 0, 2, 0)
        frame_layout.setSpacing(6)
        self._prev_btn = QPushButton("上一帧")
        self._prev_btn.setProperty("variant", "ghost")
        self._prev_btn.clicked.connect(lambda: self._step_frame(-1))
        self._play_btn = QPushButton("播放")
        self._play_btn.setProperty("variant", "chip")
        self._play_btn.clicked.connect(self._toggle_play)
        self._next_btn = QPushButton("下一帧")
        self._next_btn.setProperty("variant", "ghost")
        self._next_btn.clicked.connect(lambda: self._step_frame(1))
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(0)
        self._slider.valueChanged.connect(self._on_slider)
        self._frame_label = QLabel("帧 0 / 0")
        self._frame_label.setObjectName("Hint")
        frame_layout.addWidget(self._prev_btn)
        frame_layout.addWidget(self._play_btn)
        frame_layout.addWidget(self._next_btn)
        frame_layout.addWidget(self._slider, 1)
        frame_layout.addWidget(self._frame_label)
        self._frame_bar.setVisible(False)
        layout.addWidget(self._frame_bar)

    # ------------------------------------------------------------------ 控件
    def _tool_button(self, icon_name: str, tip: str, *, checkable: bool = False, checked: bool = False, slot=None) -> QPushButton:
        button = QPushButton()
        button.setProperty("variant", "tool")
        button.setIcon(icons.icon(icon_name, COLORS["text_soft"], 17))
        button.setFixedSize(32, 32)
        button.setToolTip(tip)
        if checkable:
            button.setCheckable(True)
            button.setChecked(checked)
        if slot is not None:
            button.clicked.connect(slot)
        return button

    # ------------------------------------------------------------------ 状态属性
    def style(self) -> str:
        return self._style

    def show_cell(self) -> bool:
        return self._show_cell

    def show_labels(self) -> bool:
        return self._show_labels

    def show_fixed(self) -> bool:
        return self._show_fixed

    def show_periodic(self) -> bool:
        return self._show_periodic

    def apply_preferences(self, style: str, show_cell: bool, show_labels: bool, periodic: bool, live: bool = False) -> None:
        """从设置恢复显示偏好；live=True 时同步推送到当前 3D 视图。"""
        self._style = style if style in ("ballstick", "sphere", "stick", "line") else "ballstick"
        self._show_cell = bool(show_cell)
        self._show_labels = bool(show_labels)
        self._show_periodic = bool(periodic)
        for widget, value in ((self._style_combo, self._style), ):
            widget.blockSignals(True)
            index = widget.findData(value)
            if index >= 0:
                widget.setCurrentIndex(index)
            widget.blockSignals(False)
        for button, value in ((self._cell_btn, self._show_cell), (self._labels_btn, self._show_labels), (self._periodic_btn, self._show_periodic)):
            button.blockSignals(True)
            button.setChecked(value)
            button.blockSignals(False)
        if live and self._web_ready:
            # 先切周期镜像（内部会重放上一次 payload），再应用样式/晶胞/标签，避免样式被旧 payload 覆盖
            self._run(
                f"window.CatViewer && (CatViewer.setPeriodic({json.dumps(self._show_periodic)}),"
                f" CatViewer.setStyle({json.dumps(self._style)}),"
                f" CatViewer.setCell({json.dumps(self._show_cell)}),"
                f" CatViewer.setLabels({json.dumps(self._show_labels)}))"
            )

    # ------------------------------------------------------------------ 对外接口
    def set_structure(self, payload: dict, keep_view: bool = False) -> None:
        payload = dict(payload)
        payload.setdefault("style", self._style)
        payload["showCell"] = self._show_cell
        payload["showLabels"] = self._show_labels
        payload["showFixed"] = self._show_fixed
        payload["showPeriodic"] = self._show_periodic
        title = payload.get("name", "")
        self._title.setText(title or "未打开结构")
        self._title.setToolTip(title)
        self._meta.setText(payload.get("meta", ""))
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.load({json.dumps(payload, ensure_ascii=False)}, {json.dumps(bool(keep_view))})")
        else:
            self._pending = (payload, keep_view)

    def clear(self) -> None:
        self._pending = None
        self._title.setText("未打开结构")
        self._meta.setText("从工作区打开结构文件，或在右侧输入智能体指令 / 顶部「构建」菜单新建模型")
        if self._web_ready:
            self._run("window.CatViewer && CatViewer.clear()")

    def set_selection(self, indices: list[int]) -> None:
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setSelection({json.dumps([int(i) for i in indices])})")

    def set_measure(self, checked: bool) -> None:
        self._measure_btn.blockSignals(True)
        self._measure_btn.setChecked(bool(checked))
        self._measure_btn.blockSignals(False)
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setMeasure({json.dumps(bool(checked))})")

    def set_view(self, name: str) -> None:
        """切换到标准视角：front / back / top / bottom / left / right。"""
        key = str(name or "").lower()
        if key not in ("front", "back", "top", "bottom", "left", "right"):
            return
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setView({json.dumps(key)})")

    def projection(self) -> str:
        return self._projection

    def set_projection(self, mode: str) -> None:
        """切换投影方式：orthographic（正交，默认）/ perspective（透视）。"""
        mode = "perspective" if str(mode).lower() == "perspective" else "orthographic"
        self._projection = mode
        for button, value in ((self._ortho_btn, "orthographic"), (self._persp_btn, "perspective")):
            button.blockSignals(True)
            button.setChecked(mode == value)
            button.blockSignals(False)
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setProjection({json.dumps(mode)})")

    def set_frames(self, count: int, current: int = 0) -> None:
        self._frame_count = int(count)
        self._frame_index = max(0, min(int(current), max(0, count - 1)))
        self._frame_bar.setVisible(count > 1)
        if count > 1:
            self._slider.blockSignals(True)
            self._slider.setMaximum(count - 1)
            self._slider.setValue(self._frame_index)
            self._slider.blockSignals(False)
            self._frame_label.setText(f"帧 {self._frame_index + 1} / {count}")
        else:
            self._stop_play()

    def screenshot(self, callback) -> None:
        if not self._web_ready:
            callback("")
            return
        self._view.page().runJavaScript("window.CatViewer ? CatViewer.screenshot() : ''", callback)

    def screenshot_sync(self, timeout_ms: int = 4000) -> str:
        """同步获取当前 3D 视图截图（data:image/png;base64,...）；供智能体工具在工具循环中调用。"""
        if not self._web_ready:
            return ""
        result = {"data": ""}
        loop = QEventLoop()
        done = {"flag": False}

        def on_done(data) -> None:
            if done["flag"]:
                return
            done["flag"] = True
            result["data"] = data if isinstance(data, str) else ""
            try:
                loop.quit()
            except Exception:
                pass

        self._view.page().runJavaScript("window.CatViewer ? CatViewer.screenshot() : ''", on_done)
        timer = QTimer()
        timer.setSingleShot(True)
        timer.timeout.connect(loop.quit)
        timer.start(max(300, int(timeout_ms)))
        loop.exec()
        timer.stop()
        return result["data"]

    # ------------------------------------------------------------------ 内部
    def _run(self, script: str) -> None:
        self._view.page().runJavaScript(script)

    def _mark_ready(self) -> None:
        if self._web_ready:
            return
        self._web_ready = True
        self._run(f"window.CatViewer && CatViewer.setProjection({json.dumps(self._projection)})")
        if self._pending:
            payload, keep_view = self._pending
            self._pending = None
            self._run(f"window.CatViewer && CatViewer.load({json.dumps(payload, ensure_ascii=False)}, {json.dumps(bool(keep_view))})")

    def _on_load_finished(self, ok: bool) -> None:
        if not ok or self._web_ready:
            return
        if self._pending:
            self._mark_ready()

    def _on_js_error(self, message: str) -> None:
        print(f"[viewer] {message}", file=sys.stderr)

    def _on_state(self, payload: dict) -> None:
        pass

    def _on_style(self, index: int) -> None:
        style = self._style_combo.itemData(index) or "ballstick"
        self._style = style
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setStyle({json.dumps(style)})")

    def _on_cell(self, checked: bool) -> None:
        self._show_cell = bool(checked)
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setCell({json.dumps(bool(checked))})")

    def _on_labels(self, checked: bool) -> None:
        self._show_labels = bool(checked)
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setLabels({json.dumps(bool(checked))})")

    def _on_fixed(self, checked: bool) -> None:
        self._show_fixed = bool(checked)
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setFixed({json.dumps(bool(checked))})")

    def _on_periodic(self, checked: bool) -> None:
        self._show_periodic = bool(checked)
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setPeriodic({json.dumps(bool(checked))})")

    def _on_measure(self, checked: bool) -> None:
        if self._web_ready:
            self._run(f"window.CatViewer && CatViewer.setMeasure({json.dumps(bool(checked))})")

    def _on_screenshot(self) -> None:
        self.screenshot(self._handle_screenshot_data)

    def _handle_screenshot_data(self, data_url: str) -> None:
        if not data_url or not isinstance(data_url, str):
            self.notify.emit("当前没有可截图的结构", "error")
            return
        import base64
        from datetime import datetime
        from ..paths import DATA_DIR, ensure_dirs

        ensure_dirs()
        payload = data_url.split(",", 1)[-1]
        target_dir = DATA_DIR / "screenshots"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / f"structure_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        try:
            target.write_bytes(base64.b64decode(payload))
            self.notify.emit(f"截图已保存：{target}", "success")
        except Exception as exc:  # noqa: BLE001
            self.notify.emit(f"截图保存失败：{exc}", "error")

    # 帧播放
    def _on_slider(self, value: int) -> None:
        if value == self._frame_index:
            return
        self._frame_index = int(value)
        self._frame_label.setText(f"帧 {self._frame_index + 1} / {self._frame_count}")
        self.frame_changed.emit(self._frame_index)

    def _step_frame(self, delta: int) -> None:
        if self._frame_count <= 1:
            return
        value = (self._frame_index + delta) % self._frame_count
        self._slider.setValue(value)

    def _advance_frame(self) -> None:
        if self._frame_count <= 1:
            self._stop_play()
            return
        value = (self._frame_index + 1) % self._frame_count
        self._slider.setValue(value)

    def _toggle_play(self) -> None:
        if self._playing:
            self._stop_play()
            return
        if self._frame_count <= 1:
            return
        self._playing = True
        self._play_btn.setText("暂停")
        self._play_timer.start()

    def _stop_play(self) -> None:
        self._playing = False
        self._play_timer.stop()
        self._play_btn.setText("播放")
