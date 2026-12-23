"""智能体对话区的消息块组件（Codex / OpenCode / DeepSeek Harness 风格）。

不再是单一气泡：用户消息靠右紧凑卡片；助手回复为无气泡的排版正文；思考过程与工具调用为可折叠卡片
（运行中显示状态，完成后可展开查看参数 / 结果 / 推理原文）；另有通知、错误、回合总结等类型。
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path
from typing import Any

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QFrame, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit, QPushButton,
    QRadioButton, QSizePolicy, QVBoxLayout, QWidget,
)

from ..core.attachments import format_size
from . import icons
from .image_utils import ClickableImageLabel, load_scaled_pixmap
from .image_viewer import open_image_viewer
from .theme import COLORS, mono_family

TOOL_DISPLAY_NAMES: dict[str, str] = {
    "get_structure_info": "查看结构信息",
    "audit_model": "模型审查",
    "list_docs": "列出打开的文档",
    "close_document": "关闭文档标签页",
    "capture_viewer_screenshot": "截取 3D 视图",
    "list_atoms": "列出原子",
    "open_structure": "打开结构文件",
    "save_structure": "保存结构",
    "undo": "撤销",
    "redo": "重做",
    "list_surface_terminations": "枚举表面终端",
    "cleave_surface": "切晶面",
    "build_supercell": "构建超胞",
    "modify_lattice": "修改晶格参数",
    "redefine_lattice": "重定义晶格",
    "suggest_reduced_matrix": "Niggli 约化建议",
    "flip_vacuum": "翻转真空层",
    "center_slab": "居中 / 设置真空",
    "orient_standard": "标准表面取向",
    "list_molecules": "列出分子模板",
    "build_molecule": "生成分子",
    "find_adsorption_sites": "识别吸附位点",
    "find_inequivalent_adsorption_sites": "识别不等效吸附位点",
    "enumerate_adsorption_configurations": "遍历构建吸附构型",
    "analyze_structure_topology": "空间结构拓扑分析",
    "deduplicate_adsorption_configurations": "吸附构型近重复归并",
    "list_adsorption_candidates": "列出吸附构型候选库",
    "add_adsorbate": "添加吸附物",
    "add_atom": "添加原子",
    "delete_atoms": "删除原子",
    "modify_atoms": "修改原子",
    "fix_atoms": "固定原子",
    "unfix_atoms": "取消固定",
    "select_atoms": "选择原子",
    "clear_selection": "清除选择",
    "translate_structure": "平移结构",
    "rotate_structure": "旋转结构",
    "split_structure": "切分结构",
    "build_water_box": "构建水盒子",
    "hetero_stack": "堆叠异质结",
    "lattice_match": "遍历 UP/DN 晶格匹配",
    "build_hetero_from_match": "按匹配构建异质结",
    "neb_interpolate": "NEB 插点",
    "write_neb_images": "写出 NEB 图像",
    "present_workflow": "展示流程图",
    "inspect_slab": "Slab 指标与约束检查",
    "analyze_bonds": "成键分析",
    "analyze_symmetry": "对称性分析",
    "measure_geometry": "几何测量",
    "compare_structures": "结构对比",
    "wrap_atoms": "原子折回晶胞",
    "strip_adsorbates": "移除吸附物",
    "get_directory_tree": "查看目录树",
    "create_directory": "创建目录",
    "create_directories": "批量创建目录",
    "build_calculation_paths": "构建计算路径",
    "check_path_exists": "检查路径存在",
    "mp_library_info": "查看 MP 晶体库",
    "mp_search": "检索 MP 晶体库",
    "mp_import_cif": "导出并打开 MP CIF",
    "cod_search": "COD 在线检索晶体",
    "cod_import_cif": "下载并打开 COD CIF",
    "local_structure_library_info": "查看本地补充结构库",
    "local_structure_search": "检索本地补充结构库",
    "local_structure_import": "导入本地补充结构",
    "convert_structure": "结构格式转换",
    "chgnet_relax": "CHGNet 结构弛豫",
    "chgnet_bulk": "CHGNet 体相变胞优化",
    "chgnet_single_point": "CHGNet 单点能计算",
    "plan_amorphous_protocol": "规划非晶 AIMD 协议",
    "build_amorphous_structure": "构建非晶结构（五段 AIMD）",
    "calculate_rdf": "计算径向分布函数 RDF",
    "ask_user": "向用户提问确认",
}

# 需要在参数摘要中优先展示的键（按顺序）
_SUMMARY_KEYS = (
    "hkl", "formula", "name", "query", "smiles", "species", "site", "site_index", "height",
    "thickness", "vacuum", "supercell_u", "supercell_v", "fix_layers", "a", "b", "c",
    "indices", "elements", "layers", "z_min", "z_max", "angle", "axis", "mode", "parts",
    "nimages", "method", "kind", "up", "dn", "match_index", "path", "out_dir", "density", "n_water",
    "titles", "indices", "keep_current", "close_all", "close_current",
    "input", "material_id", "cell", "query", "doc", "other", "reference", "systems", "paths", "dry_run", "mode",
    "cod_id", "id", "output", "output_format", "target_format", "preset", "durations_ps", "fmax", "max_steps",
    "melting_temperature", "timestep_fs", "source", "elements", "formula", "category",
    "rmax", "dr", "pairs", "partial", "steps", "stages", "preparation_temperature", "equilibration_temperature",
    "site_types", "site_type", "modes", "anchor_elements", "multi_pairs", "max_models", "roll_angles",
    "azimuth_angles", "dedupe_tolerance", "adsorbate_indices", "input_dir", "tol", "bond_factor", "open_count",
    "priority", "site_label", "only_valid", "surface_min_factor", "internal_min_factor", "penetration_tolerance",
)


# --------------------------------------------------------------------------- #
# Markdown → Qt 富文本 HTML（适配 QLabel）
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"\x01(\d+)\x02")


def _inline(text: str) -> str:
    """行内 Markdown：行内代码、链接、粗体、斜体、删除线（输入已做 HTML 转义）。"""
    tokens: list[str] = []

    def stash(fragment: str) -> str:
        tokens.append(fragment)
        return f"\x01{len(tokens) - 1}\x02"

    def replace_code(match: re.Match) -> str:
        code = match.group(1)
        return stash(
            f"<span style='font-family:{mono_family()}; color:#8FD3FF; background-color:{COLORS['code_bg']};'>"
            f"&nbsp;{code}&nbsp;</span>"
        )

    text = re.sub(r"`([^`\n]+)`", replace_code, text)

    def replace_link(match: re.Match) -> str:
        label = match.group(1)
        url = match.group(2)
        if not re.match(r"^(https?://|mailto:)", url, re.I):
            return match.group(0)
        label = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", label)
        label = re.sub(r"~~(.+?)~~", r"<span style='text-decoration:line-through;'>\1</span>", label)
        inner = _TOKEN_RE.sub(lambda m: tokens[int(m.group(1))], label)
        return stash(f"<a href=\"{url}\" style='color:#64D2FF; text-decoration:none;'>{inner}</a>")

    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", replace_link, text)
    text = re.sub(r"~~(.+?)~~", r"<span style='text-decoration:line-through;'>\1</span>", text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.+?)__", r"<b>\1</b>", text)
    text = re.sub(r"(?<![A-Za-z0-9*])\*(?!\s)([^*\n]+?)(?<!\s)\*(?![A-Za-z0-9*])", r"<i>\1</i>", text)
    text = re.sub(r"(?<![A-Za-z0-9_])_(?!\s)([^_\n]+?)(?<!\s)_(?![A-Za-z0-9_])", r"<i>\1</i>", text)
    # 还原占位符（可能嵌套：链接文本中的行内代码/粗体）
    for _ in range(3):
        if "\x01" not in text:
            break
        text = _TOKEN_RE.sub(lambda m: tokens[int(m.group(1))], text)
    return text


def _split_row(line: str) -> list[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        text = text[:-1]
    return [c.strip() for c in text.split("|")]


def _code_block_html(code: str) -> str:
    lines = [line.rstrip() for line in code.strip("\n").split("\n")]
    escaped = "<br>".join(line.replace(" ", "&nbsp;") or "&nbsp;" for line in lines)
    return (
        f"<table cellspacing='0' cellpadding='8' width='100%'><tr><td style='background-color:{COLORS['code_bg']};"
        f" border-left:3px solid {COLORS['border_strong']}; border-radius:6px;'>"
        f"<span style='font-family:{mono_family()}; font-size:8.5pt; color:{COLORS['text_soft']};'>{escaped}</span>"
        f"</td></tr></table>"
    )


def _hr_html() -> str:
    return (
        f"<table width='100%' cellspacing='0' cellpadding='0'><tr>"
        f"<td style='background-color:{COLORS['border_strong']}; height:1px; font-size:1px;'>&nbsp;</td></tr></table>"
    )


def _table_html(headers: list[str], rows: list[list[str]], aligns: list[str] | None = None) -> str:
    aligns = aligns or ["left"] * len(headers)

    def align_attr(idx: int) -> str:
        value = aligns[idx] if idx < len(aligns) else "left"
        if value == "center":
            return " align='center'"
        if value == "right":
            return " align='right'"
        return ""

    table = ["<table cellspacing='0' cellpadding='6' width='100%' style='border-collapse:collapse;'>"]
    table.append(
        "<tr>" + "".join(
            f"<td align='{(aligns[i] if i < len(aligns) else 'left')}' style='background-color:{COLORS['surface_sunken']};"
            f" color:{COLORS['muted']}; font-size:8.5pt; border-bottom:1px solid {COLORS['border_strong']};'>"
            f"<b>{_inline(c)}</b></td>"
            for i, c in enumerate(headers)
        ) + "</tr>"
    )
    for row in rows:
        row = (row + [""] * len(headers))[: len(headers)]
        table.append(
            "<tr>" + "".join(
                f"<td{align_attr(i)} style='border-bottom:1px solid {COLORS['border']}; color:{COLORS['text_soft']};"
                f" font-size:9pt;'>{_inline(c)}</td>" for i, c in enumerate(row)
            ) + "</tr>"
        )
    table.append("</table>")
    return "".join(table)


def _list_marker(line: str) -> tuple[int, str] | None:
    """返回 (缩进层级, 列表标记 HTML)；不是列表行返回 None。"""
    match = re.match(r"^(\s*)([-*+•])\s+(.*)$", line)
    if match:
        indent = len(match.group(1).expandtabs(2))
        level = min(3, indent // 2)
        body = match.group(3)
        task = re.match(r"^\[([ xX])\]\s+(.*)$", body)
        if task:
            mark = "☑" if task.group(1).lower() == "x" else "☐"
            return level, f"{mark}&nbsp; {_inline(task.group(2))}"
        return level, _inline(body)
    match = re.match(r"^(\s*)(\d+[.)])\s+(.*)$", line)
    if match:
        indent = len(match.group(1).expandtabs(2))
        level = min(3, indent // 2)
        return level, f"<b>{match.group(2)}</b>&nbsp; {_inline(match.group(3))}"
    return None


def md_to_html(text: str) -> str:
    """把模型 / 离线命令 / 审查报告输出转成 QLabel / QTextBrowser 可显示的富文本。

    支持：标题（# ~ ######）、粗体/斜体/删除线、行内代码、代码块、链接、有序/无序/任务列表
    （含嵌套缩进）、引用、分隔线、管道表格、段落与空行。
    """
    escaped = html.escape(str(text or "").replace("\r\n", "\n").replace("\r", "\n"))
    blocks = re.split(r"```", escaped)
    parts: list[str] = []
    for i, block in enumerate(blocks):
        if i % 2 == 1:
            lines = block.split("\n")
            if lines and re.fullmatch(r"[A-Za-z0-9_+\-]*", lines[0].strip()) and lines[0].strip() and len(lines) > 1:
                lines = lines[1:]
            parts.append(_code_block_html("\n".join(lines)))
            continue
        lines = block.split("\n")
        rendered: list[str] = []
        idx = 0
        in_list = False
        while idx < len(lines):
            raw = lines[idx]
            stripped = raw.strip()
            # 管道表格
            if ("|" in stripped and idx + 1 < len(lines)
                    and re.match(r"^\s*\|?[\s:\-|]+\|?\s*$", lines[idx + 1]) and "-" in lines[idx + 1]):
                header_line = stripped
                sep_line = lines[idx + 1]
                if header_line.startswith("|") or header_line.count("|") >= 1:
                    headers = _split_row(header_line)
                    aligns: list[str] = []
                    for cell in _split_row(sep_line):
                        if cell.startswith(":") and cell.endswith(":"):
                            aligns.append("center")
                        elif cell.endswith(":"):
                            aligns.append("right")
                        else:
                            aligns.append("left")
                    rows: list[list[str]] = []
                    j = idx + 2
                    while j < len(lines) and lines[j].strip().startswith("|"):
                        rows.append(_split_row(lines[j]))
                        j += 1
                    rendered.append(_table_html(headers, rows, aligns))
                    in_list = False
                    idx = j
                    continue
            if re.match(r"^\s*([-*_])\s*\1\s*\1[\s\-*_]*$", stripped) and len(re.sub(r"[\s\-*_]", "", stripped)) == 0 and stripped:
                rendered.append(_hr_html())
                in_list = False
            elif stripped.startswith("###### "):
                rendered.append(f"<span style='color:{COLORS['text_soft']}; font-weight:700;'>{_inline(stripped[7:])}</span>")
            elif stripped.startswith("##### "):
                rendered.append(f"<span style='color:{COLORS['text_soft']}; font-weight:700;'>{_inline(stripped[6:])}</span>")
            elif stripped.startswith("#### "):
                rendered.append(f"<span style='color:{COLORS['accent_hover']}; font-weight:700;'>{_inline(stripped[5:])}</span>")
            elif stripped.startswith("### "):
                rendered.append(f"<span style='color:{COLORS['accent_hover']}; font-size:10.5pt; font-weight:700;'>{_inline(stripped[4:])}</span>")
            elif stripped.startswith("## "):
                rendered.append(f"<span style='font-size:11.5pt; font-weight:700; color:{COLORS['text']};'>{_inline(stripped[3:])}</span>")
            elif stripped.startswith("# "):
                rendered.append(f"<span style='font-size:12pt; font-weight:700; color:{COLORS['text']};'>{_inline(stripped[2:])}</span>")
            elif stripped.startswith("&gt;"):
                quote = re.sub(r"^(&gt;\s?)+", "", stripped)
                rendered.append(f"<span style='color:{COLORS['muted']};'>&nbsp;&nbsp;▏ {_inline(quote)}</span>")
            else:
                marker = _list_marker(raw)
                if marker is not None:
                    level, body = marker
                    indent = "&nbsp;&nbsp;&nbsp;&nbsp;" * level
                    bullet_prefix = "" if body.startswith("☑") or body.startswith("☐") else "•&nbsp; "
                    rendered.append(f"{indent}&nbsp;&nbsp;{bullet_prefix}{body}")
                    in_list = True
                elif stripped == "":
                    rendered.append("<br>")
                    in_list = False
                else:
                    rendered.append(_inline(raw))
                    in_list = False
            idx += 1
        parts.append("<br>".join(rendered))
    result = "".join(parts)
    result = re.sub(r"(<br>){3,}", "<br><br>", result)
    result = re.sub(r"^(<br>)+", "", result)
    result = re.sub(r"(<br>)+$", "", result)
    return result


def _wrap_label(label: QLabel) -> QLabel:
    """让 QLabel 在窄面板中正确换行：不把长文本当作最小宽度撑破滚动区。"""
    label.setWordWrap(True)
    label.setMinimumWidth(0)
    label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
    return label


def _elide(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _short_value(value: Any) -> str:
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_short_value(v) for v in value) + "]"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    text = str(value)
    return _elide(text, 48)


def summarize_args(args: dict[str, Any], limit: int = 3) -> str:
    """把工具参数压缩成一行易读摘要（用于折叠卡片标题）。"""
    if not isinstance(args, dict) or not args:
        return ""
    items: list[tuple[str, Any]] = []
    for key in _SUMMARY_KEYS:
        if key in args and args[key] not in (None, "", [], {}):
            items.append((key, args[key]))
            if len(items) >= limit:
                break
    if not items:
        for key, value in args.items():
            if value not in (None, "", [], {}):
                items.append((key, value))
                if len(items) >= limit:
                    break
    return " · ".join(f"{_short_value(v)}" for _, v in items)


# --------------------------------------------------------------------------- #
# 基础：可折叠卡片
# --------------------------------------------------------------------------- #
class _Header(QFrame):
    clicked = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("BlockHeader")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setStyleSheet(
            f"#BlockHeader {{ background: transparent; border: none; border-radius: 8px; }}"
            f"#BlockHeader:hover {{ background: {COLORS['surface_alt']}; }}"
        )

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


def _passthrough(widget: QWidget) -> QWidget:
    widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
    return widget


class CollapsibleCard(QFrame):
    """带可点击标题行的折叠卡片；子类填充 header_layout 与 body_layout。"""

    def __init__(self, kind: str = "tool", expanded: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._kind = kind
        self._expanded = False
        self.setObjectName("BlockCard")
        self._apply_style()
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(4)
        self._header = _Header(self)
        self._header.clicked.connect(self.toggle)
        self.header_layout = QHBoxLayout(self._header)
        self.header_layout.setContentsMargins(4, 3, 4, 3)
        self.header_layout.setSpacing(7)
        root.addWidget(self._header)
        self._body = QWidget(self)
        self.body_layout = QVBoxLayout(self._body)
        self.body_layout.setContentsMargins(22, 2, 6, 6)
        self.body_layout.setSpacing(6)
        root.addWidget(self._body)
        self._chevron = _passthrough(QLabel())
        self._chevron.setFixedSize(16, 16)
        self.header_layout.addWidget(self._chevron)
        self.set_expanded(expanded)

    def _apply_style(self) -> None:
        if self._kind == "thinking":
            self.setStyleSheet(
                f"#BlockCard {{ background: transparent; border: 1px solid {COLORS['border']}; border-radius: 10px; }}"
            )
        elif self._kind == "error":
            self.setStyleSheet(
                f"#BlockCard {{ background: {COLORS['danger_soft']}; border: 1px solid #5A2A27; border-radius: 10px; }}"
            )
        elif self._kind == "tool":
            self.setStyleSheet(
                f"#BlockCard {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border']}; border-radius: 10px; }}"
            )
        else:
            self.setStyleSheet(
                f"#BlockCard {{ background: {COLORS['surface']}; border: 1px solid {COLORS['border']}; border-radius: 10px; }}"
            )

    def set_kind(self, kind: str) -> None:
        self._kind = kind
        self._apply_style()

    def is_expanded(self) -> bool:
        return self._expanded

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self._body.setVisible(self._expanded)
        self._update_chevron()

    def toggle(self) -> None:
        self.set_expanded(not self._expanded)
        self._on_toggled()

    def _on_toggled(self) -> None:
        pass

    def _update_chevron(self) -> None:
        name = "chevron-down" if self._expanded else "chevron-right"
        self._chevron.setPixmap(icons.pixmap(name, COLORS["muted"], 14))


class ThinkingBlock(CollapsibleCard):
    """思考过程：流式追加 reasoning_content，完成后自动折叠并显示耗时与字数。"""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(kind="thinking", expanded=True, parent=parent)
        icon = _passthrough(QLabel())
        icon.setPixmap(icons.pixmap("sparkles", COLORS["purple"], 14))
        self.header_layout.addWidget(icon)
        title = _passthrough(QLabel("思考过程"))
        title.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12px; font-weight: 600;")
        self.header_layout.addWidget(title)
        self._meta = _passthrough(QLabel("思考中…"))
        self._meta.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
        self.header_layout.addWidget(self._meta)
        self.header_layout.addStretch(1)
        self._text = ""
        self._view = QPlainTextEdit()
        self._view.setReadOnly(True)
        self._view.setFrameShape(QFrame.Shape.NoFrame)
        self._view.setMaximumHeight(210)
        self._view.setMinimumHeight(48)
        self._view.setStyleSheet(
            f"QPlainTextEdit {{ background: transparent; color: {COLORS['muted']}; font-family: {mono_family()};"
            f" font-size: 11px; border: none; padding: 0px 2px 4px 0px; }}"
        )
        self._view.setPlaceholderText("模型正在思考…")
        self.body_layout.addWidget(self._view)
        self.setVisible(False)

    def append(self, delta: str) -> None:
        if not self.isVisible():
            self.setVisible(True)
        self._text += delta
        self._view.moveCursor(self._view.textCursor().MoveOperation.End)
        self._view.insertPlainText(delta)
        bar = self._view.verticalScrollBar()
        bar.setValue(bar.maximum())
        self._meta.setText(f"思考中… · {len(self._text)} 字")

    def text(self) -> str:
        return self._text

    def set_text(self, text: str) -> None:
        self._text = str(text or "")
        self._view.setPlainText(self._text)

    def finish(self, seconds: float | None = None) -> None:
        if not self._text:
            self.setVisible(False)
            return
        self.setVisible(True)
        elapsed = f"{seconds:.2f} s · " if seconds is not None else ""
        self._meta.setText(f"{elapsed}{len(self._text)} 字 · 点击展开 / 收起")
        self.set_expanded(False)

    def set_collapsed_silently(self, collapsed: bool) -> None:
        self.set_expanded(not collapsed)


class ToolBlock(CollapsibleCard):
    """工具调用卡片：运行中 ⏳ → 完成 ✓ / 失败 ✗，折叠时显示参数摘要与结果预览，展开显示参数与完整结果。"""

    def __init__(self, name: str, args: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(kind="tool", expanded=False, parent=parent)
        self.name = name
        self.args = args if isinstance(args, dict) else {}
        self._finished = False
        self._status = _passthrough(QLabel("⏳"))
        self._status.setFixedWidth(18)
        self._status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status.setStyleSheet("font-size: 12px;")
        self.header_layout.addWidget(self._status)
        display = TOOL_DISPLAY_NAMES.get(name, name)
        self._title = _passthrough(QLabel(display))
        self._title.setStyleSheet(f"color: {COLORS['text']}; font-size: 12px; font-weight: 600;")
        self.header_layout.addWidget(self._title)
        raw = _passthrough(QLabel(name))
        raw.setStyleSheet(f"color: {COLORS['faint']}; font-family: {mono_family()}; font-size: 10px;")
        self.header_layout.addWidget(raw)
        summary = summarize_args(self.args)
        self._summary = _passthrough(QLabel(summary))
        self._summary.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
        self._summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.header_layout.addWidget(self._summary, 1)
        self._duration = _passthrough(QLabel(""))
        self._duration.setStyleSheet(f"color: {COLORS['muted']}; font-family: {mono_family()}; font-size: 10.5px;")
        self.header_layout.addWidget(self._duration)
        # 折叠时的结果预览（单行）
        self._preview = QLabel("")
        self._preview.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; padding-left: 46px;")
        self._preview.setVisible(False)
        self._preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._preview.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._preview_full = ""
        self.layout().insertWidget(1, self._preview)
        # body：参数 + 结果
        args_pretty = json.dumps(self.args, ensure_ascii=False, indent=2) if self.args else "（无参数）"
        self._args_view = self._make_code_label(args_pretty, COLORS["muted"])
        self._result_view = self._make_code_label("正在执行…", COLORS["text_soft"])
        self._label_args = self._section_label("参数")
        self._label_result = self._section_label("结果")
        self.body_layout.addWidget(self._label_args)
        self.body_layout.addWidget(self._args_view)
        self.body_layout.addWidget(self._label_result)
        self.body_layout.addWidget(self._result_view)
        self._image_path = ""

    @staticmethod
    def _section_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet(f"color: {COLORS['accent_hover']}; font-size: 10.5px; font-weight: 700; letter-spacing: 0.5px;")
        return label

    @staticmethod
    def _make_code_label(text: str, color: str) -> QLabel:
        label = _wrap_label(QLabel(text))
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        label.setStyleSheet(
            f"background: {COLORS['code_bg']}; color: {color}; font-family: {mono_family()}; font-size: 11px;"
            f" border-radius: 7px; padding: 7px 9px;"
        )
        return label

    def set_running(self) -> None:
        self._status.setText("⏳")
        self._status.setStyleSheet(f"color: {COLORS['warning']}; font-size: 12px;")
        self._duration.setText("运行中…")

    def finish(self, result: dict[str, Any], seconds: float) -> None:
        self._finished = True
        ok = bool(result.get("ok"))
        message = str(result.get("message") or "").strip() or ("完成" if ok else "失败（无错误信息）")
        self._status.setText("✓" if ok else "✗")
        self._status.setStyleSheet(f"color: {COLORS['success'] if ok else COLORS['danger']}; font-size: 13px; font-weight: 700;")
        self._duration.setText(f"{seconds:.2f} s")
        display_text = message if len(message) <= 8000 else message[:8000] + "\n…（已截断显示）"
        self._result_view.setText(display_text)
        self._result_view.setStyleSheet(
            f"background: {COLORS['code_bg']}; color: {COLORS['danger'] if not ok else COLORS['text_soft']};"
            f" font-family: {mono_family()}; font-size: 11px; border-radius: 7px; padding: 7px 9px;"
        )
        # 图像工具结果（3D 视图截图等）：显示可点击放大的缩略图
        self._image_path = ""
        try:
            data = result.get("data") if isinstance(result.get("data"), dict) else {}
            image_path = str(data.get("image_path") or "") if data else ""
            self._image_path = image_path
            if image_path and Path(image_path).is_file():
                pixmap = load_scaled_pixmap(image_path, max_width=380, max_height=420)
                if not pixmap.isNull():
                    self._image_label.setPixmap(pixmap)
                    self._image_label.setVisible(True)
                    # 不使用原生 QToolTip（黑框会遮挡图像并拦截点击）；ClickableImageLabel 悬停自绘「⤢ 放大」胶囊
                    self._image_label.setToolTip("")
                else:
                    self._image_label.setVisible(False)
            else:
                self._image_label.setVisible(False)
        except Exception:
            self._image_label.setVisible(False)
        first_line = next((ln.strip() for ln in message.splitlines() if ln.strip()), "")
        first_line = re.sub(r"^[#>*\-\s]+", "", first_line).replace("**", "").replace("`", "")
        self._preview_full = ("✓ " if ok else "✗ ") + first_line
        self._update_preview_elide()
        self._preview.setStyleSheet(
            f"color: {COLORS['success'] if ok else COLORS['danger']}; font-size: 11px; padding-left: 46px;"
        )
        if not ok:
            self.set_kind("error")
            self.set_expanded(True)
            self._preview.setVisible(False)
        else:
            self._preview.setVisible(self._expanded is False)
        self._on_toggled()

    def _open_image(self) -> None:
        if not self._image_path:
            return
        open_image_viewer(self, self._image_path, title=TOOL_DISPLAY_NAMES.get(self.name, self.name) + " · 图片")

    def _on_toggled(self) -> None:
        if self._finished:
            self._preview.setVisible(not self._expanded)
            self._update_preview_elide()

    def _update_preview_elide(self) -> None:
        if not self._preview_full:
            return
        width = max(60, self._preview.width() - 8)
        fm = QFontMetrics(self._preview.font())
        self._preview.setText(fm.elidedText(self._preview_full, Qt.TextElideMode.ElideRight, width))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_preview_elide()


class ErrorBlock(CollapsibleCard):
    def __init__(self, title: str, message: str, hint: str = "", parent: QWidget | None = None) -> None:
        super().__init__(kind="error", expanded=True, parent=parent)
        icon = _passthrough(QLabel("✗"))
        icon.setStyleSheet(f"color: {COLORS['danger']}; font-size: 13px; font-weight: 700;")
        self.header_layout.addWidget(icon)
        title_label = _passthrough(QLabel(title))
        title_label.setStyleSheet(f"color: {COLORS['danger']}; font-size: 12px; font-weight: 700;")
        self.header_layout.addWidget(title_label)
        summary = _passthrough(QLabel(_elide(message, 64)))
        summary.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11px;")
        summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.header_layout.addWidget(summary, 1)
        body = _wrap_label(QLabel(message + (f"\n\n{hint}" if hint else "")))
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11.5px; padding: 0 4px;")
        self.body_layout.addWidget(body)


# --------------------------------------------------------------------------- #
# 消息块
# --------------------------------------------------------------------------- #
class UserMessage(QWidget):
    """用户消息：右对齐气泡卡片（宽度随内容自适应；长消息最宽可占对话区约 92%，不再被压得过窄）。"""

    LEFT_MARGIN = 32
    MAX_CARD_WIDTH = 580

    def __init__(self, text: str, timestamp: str = "", parent: QWidget | None = None,
                 attachments: list[dict[str, Any]] | None = None) -> None:
        super().__init__(parent)
        self._text = str(text or "")
        self._attachments = [a for a in (attachments or []) if isinstance(a, dict)]
        self._preferred_width = self._estimate_bubble_width(self._text)
        if self._attachments:
            n_img = sum(1 for a in self._attachments if str(a.get("kind") or "") == "image")
            if n_img >= 2:
                self._preferred_width = max(self._preferred_width, 470)
            elif n_img == 1:
                self._preferred_width = max(self._preferred_width, 250)
            else:
                self._preferred_width = max(self._preferred_width, 290)
        self._card_width = 0
        outer = QHBoxLayout(self)
        outer.setContentsMargins(self.LEFT_MARGIN, 4, 0, 2)
        outer.setSpacing(0)
        outer.addStretch(1)
        card = QFrame()
        card.setObjectName("UserCard")
        card.setStyleSheet(
            "#UserCard { background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #0A84FF, stop:1 #5E5CE6);"
            " border: none; border-radius: 17px; border-bottom-right-radius: 6px; }"
        )
        card.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(13, 8, 13, 10)
        layout.setSpacing(3)
        head = QHBoxLayout()
        head.setSpacing(6)
        head.addStretch(1)
        name = QLabel("你")
        name.setStyleSheet("color: rgba(255,255,255,0.82); font-size: 10.5px; font-weight: 700; background: transparent;")
        head.addWidget(name)
        if timestamp:
            ts = QLabel(timestamp)
            ts.setStyleSheet("color: rgba(255,255,255,0.62); font-size: 10px; background: transparent;")
            head.addWidget(ts)
        layout.addLayout(head)
        body = QLabel(md_to_html(self._text))
        body.setTextFormat(Qt.TextFormat.RichText)
        body.setWordWrap(True)
        body.setMinimumWidth(0)
        body.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse)
        body.setOpenExternalLinks(True)
        body.setStyleSheet("color: #FFFFFF; font-size: 12.5px; background: transparent;")
        body.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout.addWidget(body)
        if self._attachments:
            try:
                layout.addWidget(self._build_attachments_widget())
            except Exception:
                pass
        self._card = card
        self._body = body
        outer.addWidget(card, 0)
        self._apply_width()

    def _build_attachments_widget(self) -> QWidget:
        """用户消息附件：图像缩略图（点击放大）/ 文件引用标签。"""
        box = QWidget()
        box.setStyleSheet("background: transparent;")
        vl = QVBoxLayout(box)
        vl.setContentsMargins(0, 4, 0, 0)
        vl.setSpacing(4)
        images = [a for a in self._attachments if str(a.get("kind") or "") == "image"]
        files = [a for a in self._attachments if str(a.get("kind") or "") != "image"]
        for start in range(0, len(images), 2):
            row = QHBoxLayout()
            row.setSpacing(5)
            for att in images[start:start + 2]:
                path = str(att.get("path") or "")
                name = str(att.get("name") or Path(path).name)
                lbl = ClickableImageLabel("")
                lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
                lbl.setStyleSheet("background: rgba(255,255,255,0.14); border-radius: 10px; padding: 2px;")
                pm = load_scaled_pixmap(path, max_width=210, max_height=150) if path else QPixmap()
                if not pm.isNull():
                    dpr = float(pm.devicePixelRatio() or 1.0)
                    lbl.setPixmap(pm)
                    lbl.setFixedSize(int(round(pm.width() / dpr)) + 4, int(round(pm.height() / dpr)) + 4)
                    lbl.clicked.connect(lambda p=path, n=name: open_image_viewer(self, p, title=n))
                else:
                    lbl.setText(f"🖼 {name}\n（图像文件不可用）")
                    lbl.setStyleSheet("color: rgba(255,255,255,0.82); font-size: 10.5px; background: rgba(255,255,255,0.12); border-radius: 9px; padding: 6px 8px;")
                row.addWidget(lbl, 0, Qt.AlignmentFlag.AlignLeft)
            row.addStretch(1)
            vl.addLayout(row)
        for att in files:
            name = str(att.get("name") or Path(str(att.get("path") or "")).name)
            rel = str(att.get("rel") or att.get("path") or "")
            chip = QLabel(f"📎 {name}  ·  {format_size(int(att.get('size') or 0))}")
            chip.setToolTip(f"引用文件：{rel}\n（内容已随消息提供给智能体只读参考）")
            chip.setStyleSheet(
                "color: rgba(255,255,255,0.92); font-size: 10.5px; background: rgba(255,255,255,0.14);"
                " border-radius: 8px; padding: 3px 8px;"
            )
            chip.setMaximumWidth(400)
            vl.addWidget(chip, 0, Qt.AlignmentFlag.AlignLeft)
        return box

    @staticmethod
    def _estimate_bubble_width(text: str) -> int:
        """按中英文字符粗略估算单行宽度（用于短消息贴合内容，长消息交给对话区宽度上限决定）。"""
        raw = str(text or "")
        plain = re.sub(r"```[A-Za-z0-9_+\-]*", " ", raw).replace("```", " ")
        plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
        plain = re.sub(r"[`*_~#>|]", "", plain)
        plain = html.unescape(plain)
        lines = plain.splitlines() or [""]
        max_w = 0.0
        for line in lines[:12]:
            width = 0.0
            for ch in line.strip():
                width += 13.4 if ord(ch) > 0x2E7F else 7.3
            max_w = max(max_w, width)
        # 卡片左右内边距 26 + 边框/字符宽度余量
        return int(max_w + 40)

    def _apply_width(self) -> None:
        avail = max(120, self.width() - self.LEFT_MARGIN - 4)
        cap = min(self.MAX_CARD_WIDTH, max(180, int(avail * 0.92)))
        desired = int(min(cap, max(92, self._preferred_width)))
        if desired != self._card_width:
            self._card_width = desired
            self._card.setFixedWidth(desired)
            self._card.updateGeometry()
            self.updateGeometry()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._apply_width()


class AssistantMessage(QWidget):
    """助手正文：无气泡、排版化输出（可带来源徽标，如 LLM 模型名 / 离线命令 / 阶段说明）。"""

    def __init__(self, text: str, badge: str = "", timestamp: str = "", final: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._label = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 4, 2, 2)
        layout.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(6)
        icon = QLabel()
        icon.setPixmap(icons.pixmap("sparkles", COLORS["accent_hover"], 14))
        icon.setFixedSize(16, 16)
        head.addWidget(icon)
        title = QLabel("智能体" if final or not badge else badge)
        title.setStyleSheet(f"color: {COLORS['text'] if final else COLORS['muted']}; font-size: 11.5px; font-weight: 700;")
        head.addWidget(title)
        if badge and final:
            chip = QLabel(badge)
            chip.setStyleSheet(
                f"color: {COLORS['muted']}; font-size: 10px; font-family: {mono_family()};"
                f" border: 1px solid {COLORS['border']}; border-radius: 7px; padding: 1px 6px;"
            )
            head.addWidget(chip)
        head.addStretch(1)
        if timestamp:
            ts = QLabel(timestamp)
            ts.setStyleSheet(f"color: {COLORS['faint']}; font-size: 10px; font-family: {mono_family()};")
            head.addWidget(ts)
        layout.addLayout(head)
        self._label = _wrap_label(QLabel(md_to_html(text)))
        self._label.setTextFormat(Qt.TextFormat.RichText)
        self._label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self._label.setOpenExternalLinks(True)
        self._label.setStyleSheet(f"color: {COLORS['text']}; font-size: 12.5px; background: transparent;")
        self._label.setContentsMargins(22, 0, 2, 2)
        layout.addWidget(self._label)

    def set_text(self, text: str, markdown: bool = True) -> None:
        if markdown:
            self._label.setText(md_to_html(text))
        else:
            self._label.setText(text)


class StreamingNarration(QWidget):
    """流式正文占位块：实时显示模型输出的正文（例如调用工具前的说明）。"""

    def __init__(self, badge: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._text = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(2, 4, 2, 2)
        layout.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(6)
        icon = QLabel()
        icon.setPixmap(icons.pixmap("sparkles", COLORS["accent_hover"], 14))
        icon.setFixedSize(16, 16)
        head.addWidget(icon)
        self._title = QLabel(badge or "智能体")
        self._title.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px; font-weight: 700;")
        head.addWidget(self._title)
        self._meta = QLabel("生成中…")
        self._meta.setStyleSheet(f"color: {COLORS['faint']}; font-size: 10px;")
        head.addWidget(self._meta)
        head.addStretch(1)
        layout.addLayout(head)
        self._label = _wrap_label(QLabel(""))
        self._label.setTextFormat(Qt.TextFormat.RichText)
        self._label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse | Qt.TextInteractionFlag.LinksAccessibleByMouse)
        self._label.setOpenExternalLinks(True)
        self._label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12.5px; background: transparent;")
        self._label.setContentsMargins(22, 0, 2, 2)
        layout.addWidget(self._label)

    def append(self, delta: str) -> None:
        self._text += delta
        self._label.setText(md_to_html(self._text))

    def text(self) -> str:
        return self._text

    def finish(self, badge: str = "") -> None:
        if badge:
            self._title.setText(badge)
        self._title.setStyleSheet(f"color: {COLORS['text']}; font-size: 11.5px; font-weight: 700;")
        self._meta.setText("")
        self._label.setStyleSheet(f"color: {COLORS['text']}; font-size: 12.5px; background: transparent;")


class NoticeBlock(QLabel):
    """轻量通知行（如离线模式提示、停止生成、回退说明）。"""

    def __init__(self, text: str, kind: str = "info", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        color = {"info": COLORS["muted"], "warning": COLORS["warning"], "success": COLORS["success"], "error": COLORS["danger"]}.get(kind, COLORS["muted"])
        prefix = {"info": "ℹ", "warning": "⚠", "success": "✓", "error": "✗"}.get(kind, "ℹ")
        self.setText(f"{prefix}  {text}")
        _wrap_label(self)
        self.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.setStyleSheet(
            f"color: {color}; font-size: 11px; padding: 4px 8px; background: transparent;"
        )


class TurnFooter(QLabel):
    """回合总结行：—— 完成 · 4.6 s · 工具调用 3 次 ——"""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setText(text)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _wrap_label(self)
        self.setStyleSheet(
            f"color: {COLORS['faint']}; font-size: 10.5px; padding: 6px 4px 10px 4px;"
            f" border-top: 1px solid {COLORS['border']}; margin-top: 4px;"
        )


def format_question_answers(answers: list[dict[str, Any]]) -> str:
    """把交互问题答案格式化为简短可读文本。"""
    lines: list[str] = []
    for idx, ans in enumerate(answers or [], start=1):
        if not isinstance(ans, dict):
            continue
        q = str(ans.get("question") or ans.get("id") or f"问题 {idx}")
        selected = [str(x) for x in (ans.get("selected") or []) if str(x).strip()]
        custom = str(ans.get("custom") or "").strip()
        parts: list[str] = []
        if selected:
            parts.append("、".join(selected))
        if custom:
            parts.append(f"自定义：{custom}")
        lines.append(f"{idx}. {q} → {'；'.join(parts) if parts else '（未回答）'}")
    return "\n".join(lines)


class QuestionBlock(QFrame):
    """交互式提问卡片：支持单选、多选、自定义填空；提交后触发 answered 信号继续流程。"""

    answered = Signal(dict)
    cancelled = Signal()

    def __init__(
        self, payload: dict[str, Any], *, answers: list[dict[str, Any]] | None = None,
        status: str = "pending", interactive: bool = True, parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.payload = dict(payload or {})
        self.interaction_id = str(self.payload.get("interaction_id") or "")
        self.questions = [q for q in (self.payload.get("questions") or []) if isinstance(q, dict)]
        self._status = str(status or "pending")
        self._interactive = bool(interactive) and self._status == "pending"
        self._controls: dict[str, list[tuple[str, Any]]] = {}
        self._line_edits: dict[str, QLineEdit] = {}
        self._groups: list[QButtonGroup] = []
        self._finished = not self._interactive
        self.setObjectName("QuestionCard")
        self._apply_style()
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(7)
        # 标题行
        head = QHBoxLayout()
        head.setSpacing(6)
        icon = QLabel()
        icon.setPixmap(icons.pixmap("circle-help", COLORS["accent_hover"], 15))
        head.addWidget(icon)
        title = str(self.payload.get("title") or "需要与您确认")
        self._title = QLabel(title)
        self._title.setStyleSheet(f"color: {COLORS['text']}; font-size: 12.5px; font-weight: 700;")
        head.addWidget(self._title)
        self._badge = QLabel("")
        head.addWidget(self._badge)
        head.addStretch(1)
        root.addLayout(head)
        reason = str(self.payload.get("reason") or "").strip()
        if reason:
            rlabel = QLabel(reason)
            _wrap_label(rlabel)
            rlabel.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            rlabel.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11.5px;")
            root.addWidget(rlabel)
        # 问题列表
        for q in self.questions:
            qid = str(q.get("id") or f"q{len(self._controls) + 1}")
            box = QFrame()
            box.setObjectName("QuestionItem")
            box.setStyleSheet(
                f"#QuestionItem {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border']}; border-radius: 9px; }}"
            )
            lay = QVBoxLayout(box)
            lay.setContentsMargins(10, 8, 10, 8)
            lay.setSpacing(4)
            header = str(q.get("header") or "").strip()
            qtext = str(q.get("question") or "").strip()
            required = bool(q.get("required", True))
            prefix = f"【{header}】" if header else ""
            qlabel = QLabel(f"{prefix}{qtext}" + (" *" if required else "（可选）"))
            _wrap_label(qlabel)
            qlabel.setStyleSheet(f"color: {COLORS['text']}; font-size: 12px; font-weight: 600;")
            lay.addWidget(qlabel)
            options = [o for o in (q.get("options") or []) if isinstance(o, dict) and o.get("label")]
            multiple = bool(q.get("multiple", False))
            controls: list[tuple[str, Any]] = []
            group = QButtonGroup(self) if (options and not multiple) else None
            if group is not None:
                group.setExclusive(True)
                self._groups.append(group)
            default = set(str(x) for x in (q.get("default") or []))
            for opt in options:
                label = str(opt.get("label") or "")
                desc = str(opt.get("description") or "").strip()
                if multiple:
                    ctrl = QCheckBox(label)
                    ctrl.setChecked(label in default)
                else:
                    ctrl = QRadioButton(label)
                    if group is not None:
                        group.addButton(ctrl)
                    ctrl.setChecked(label in default)
                ctrl.setStyleSheet(f"color: {COLORS['text']}; font-size: 11.5px;")
                lay.addWidget(ctrl)
                if desc:
                    dl = QLabel(desc)
                    _wrap_label(dl)
                    dl.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10.8px; padding-left: 22px;")
                    lay.addWidget(dl)
                controls.append((label, ctrl))
            self._controls[qid] = controls
            if bool(q.get("allow_custom", True)):
                hint = QLabel("其他 / 自定义补充（可选）" if options else str(q.get("placeholder") or "请填写…"))
                hint.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10.8px;")
                lay.addWidget(hint)
                edit = QLineEdit()
                edit.setPlaceholderText(str(q.get("placeholder") or "可输入自定义内容…"))
                edit.setText(str(q.get("custom_default") or ""))
                edit.setStyleSheet(
                    f"QLineEdit {{ background: {COLORS['surface']}; color: {COLORS['text']};"
                    f" border: 1px solid {COLORS['border']}; border-radius: 7px; padding: 4px 7px; font-size: 11.5px; }}"
                )
                lay.addWidget(edit)
                self._line_edits[qid] = edit
            root.addWidget(box)
        # 校验/结果提示
        self._msg = QLabel("")
        _wrap_label(self._msg)
        self._msg.setStyleSheet(f"color: {COLORS['danger']}; font-size: 11px;")
        self._msg.setVisible(False)
        root.addWidget(self._msg)
        # 按钮行
        footer = QHBoxLayout()
        footer.setSpacing(6)
        footer.addStretch(1)
        self._cancel_btn = QPushButton(str(self.payload.get("cancel_label") or "取消并停止"))
        self._cancel_btn.setFixedHeight(27)
        self._cancel_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {COLORS['muted']}; border: 1px solid {COLORS['border']};"
            f" border-radius: 8px; padding: 2px 10px; font-size: 11.5px; }}"
            f"QPushButton:hover {{ background: {COLORS['surface_alt']}; color: {COLORS['text']}; }}"
        )
        self._cancel_btn.clicked.connect(self._on_cancel)
        footer.addWidget(self._cancel_btn)
        self._submit_btn = QPushButton(str(self.payload.get("confirm_label") or "确认并继续"))
        self._submit_btn.setFixedHeight(27)
        self._submit_btn.setStyleSheet(
            f"QPushButton {{ background: {COLORS['accent']}; color: #FFFFFF; border: none; border-radius: 8px;"
            f" padding: 2px 12px; font-size: 11.5px; font-weight: 700; }}"
            f"QPushButton:hover {{ background: {COLORS['accent_hover']}; }}"
            f"QPushButton:disabled {{ background: {COLORS['border_strong']}; color: {COLORS['muted']}; }}"
        )
        self._submit_btn.clicked.connect(self._on_submit)
        footer.addWidget(self._submit_btn)
        root.addLayout(footer)
        if not bool(self.payload.get("allow_cancel", True)) and self._interactive:
            self._cancel_btn.setVisible(False)
        if self._status == "answered":
            self.set_result(answers or [], "answered")
        elif self._status == "cancelled":
            self.set_result([], "cancelled")
        elif not self._interactive:
            self._freeze("history-pending")

    def _apply_style(self) -> None:
        self.setStyleSheet(
            f"#QuestionCard {{ background: {COLORS['surface']}; border: 1.5px solid {COLORS['accent']}; border-radius: 12px; }}"
        )

    def _set_badge(self, text: str, color: str) -> None:
        self._badge.setText(text)
        self._badge.setStyleSheet(f"color: {color}; font-size: 10.5px; font-weight: 600;")

    def _freeze(self, status: str = "") -> None:
        self._finished = True
        for controls in self._controls.values():
            for _label, ctrl in controls:
                ctrl.setEnabled(False)
        for edit in self._line_edits.values():
            edit.setEnabled(False)
        self._submit_btn.setVisible(False)
        self._cancel_btn.setVisible(False)
        if status == "history-pending":
            self._set_badge("未回答（历史会话）", COLORS["muted"])
            self._show_msg("该问题来自历史会话，未在当前会话中回答；如需继续请重新发起任务并提问。", COLORS["muted"])
            self._status = "expired"

    def _show_msg(self, text: str, color: str | None = None) -> None:
        self._msg.setText(text)
        self._msg.setStyleSheet(f"color: {color or COLORS['danger']}; font-size: 11px;")
        self._msg.setVisible(bool(text))

    def _collect_answers(self) -> list[dict[str, Any]]:
        answers: list[dict[str, Any]] = []
        for q in self.questions:
            qid = str(q.get("id") or "")
            selected: list[str] = []
            for label, ctrl in self._controls.get(qid, []):
                if ctrl.isChecked():
                    selected.append(label)
            if not bool(q.get("multiple", False)):
                selected = selected[:1]
            edit = self._line_edits.get(qid)
            custom = edit.text().strip() if edit is not None else ""
            answers.append({
                "id": qid,
                "header": str(q.get("header") or ""),
                "question": str(q.get("question") or ""),
                "selected": selected,
                "custom": custom,
            })
        return answers

    def _on_submit(self) -> None:
        if not self._interactive or self._finished:
            return
        answers = self._collect_answers()
        missing: list[str] = []
        for q, ans in zip(self.questions, answers):
            if bool(q.get("required", True)) and not ans.get("selected") and not ans.get("custom"):
                missing.append(str(q.get("header") or q.get("question") or ans.get("id")))
        if missing:
            self._show_msg("请先回答必答问题：" + "；".join(missing[:3]), COLORS["danger"])
            return
        self._show_msg("", COLORS["danger"])
        payload = {
            "interaction_id": self.interaction_id,
            "answers": answers,
            "summary": format_question_answers(answers),
            "status": "answered",
        }
        self._interactive = False
        self.set_result(answers, "answered")
        self.answered.emit(payload)

    def _on_cancel(self) -> None:
        if not self._interactive or self._finished:
            return
        self._interactive = False
        self.set_result([], "cancelled")
        self.cancelled.emit()

    def set_result(self, answers: list[dict[str, Any]], status: str = "answered") -> None:
        """把卡片设为已回答/已取消/失效状态（保持可读但不可修改）。"""
        self._status = status
        self._finished = True
        if status == "answered":
            self._freeze("answered")
            self._set_badge("已回答", COLORS["success"])
            summary = format_question_answers(answers)
            self._show_msg("已确认并继续：\n" + summary if summary else "已确认并继续。", COLORS["success"])
            # 历史回放时把选择状态还原到控件中
            by_id = {str(a.get("id") or ""): a for a in (answers or []) if isinstance(a, dict)}
            for q in self.questions:
                qid = str(q.get("id") or "")
                ans = by_id.get(qid)
                if not ans:
                    continue
                selected = set(str(x) for x in (ans.get("selected") or []))
                for label, ctrl in self._controls.get(qid, []):
                    ctrl.setChecked(label in selected)
                edit = self._line_edits.get(qid)
                if edit is not None:
                    edit.setText(str(ans.get("custom") or ""))
        elif status == "cancelled":
            self._freeze("cancelled")
            self._set_badge("已取消", COLORS["warning"])
            self._show_msg("已取消本次交互提问。", COLORS["warning"])
        else:
            self._freeze("expired")


class WelcomeBlock(QFrame):
    """欢迎 / 空状态卡片：说明能力与输入方式。"""

    def __init__(self, configured: bool, model_name: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("WelcomeCard")
        self.setStyleSheet(
            f"#WelcomeCard {{ background: {COLORS['surface_alt']}; border: 1px solid {COLORS['border']}; border-radius: 16px; }}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)
        title = QLabel("👋 我是建模助手")
        title.setStyleSheet(f"color: {COLORS['text']}; font-size: 13.5px; font-weight: 700;")
        layout.addWidget(title)
        if configured:
            lines = [
                f"当前模型：<b>{html.escape(model_name)}</b>。我是专注建模与审查的主控智能体：可完成 <b>晶体获取 / 切面扩胞 / 吸附 / 异质结 / NEB 插点 / 模型审查 / 计算路径构建</b>，并展示思考与每次工具调用、实时更新 3D 视图。",
                "• <b>表面建模</b>：从 MP-CIF 库取 Cu 体相 CIF，切 Cu(111) 4×4（真空 18 Å，固定底部 2 层），在中心位点吸附一个 CO 并审查模型",
                "• <b>吸附构型构建智能体</b>：识别 spglib 对称性/局部配位环境不等效吸附位点（top/bridge/hollow fcc/hcp/hollow4），遍历吸附物单位点与多位点（双齿）模式构建尽可能全面且多样化的构型库；空间拓扑工具校验键长/键角/成键并去除近似重复构型",
                "• <b>交互式提问组件</b>：遇到关键参数不明确/存在多种合理选择时，智能体会调用 ask_user 在会话中弹出问题卡片（单选/多选/自定义输入）；确认后自动继续后续建模/审查/保存步骤，可直接停止或取消",
                "• <b>空间结构拓扑</b>：analyze_structure_topology 计算成键图、键长/键角、配位、环秩与 WL 拓扑哈希，并校验吸附物内部成键模板、表面成键接触与穿入基底等问题；deduplicate_adsorption_configurations 可对候选库去重归并",
                "• <b>模型审查</b>：核查间距/重叠、成键与键长、吸附物内部键角、锚定接触与位点一致性、吸附约束（a/b ≥ 10 Å、真空 ≥ 15 Å、镜像距离 > 5 Å）、固定原子等；也可做几何测量、成键分析、对称性分析与结构对比",
                "• <b>数据检索与格式转换</b>：MP 库没有的 CIF 可用 COD 在线检索（cod_search → cod_import_cif）或本地补充库（CoRE-COFs / Crystal_structures：local_structure_search → local_structure_import）；convert_structure 支持 CIF / POSCAR / XSD / CAR / ARC / XYZ / PDB 互转",
                "• <b>CHGNet 与非晶（仅明确要求时启动）</b>：chgnet_relax / chgnet_bulk（默认 fmax=0.05 eV/Å）/ chgnet_single_point 三个内置计算器工具；非晶构建智能体按五段首尾连接熔融-淬火 AIMD 协议（Preparation → Melting → Melting plateau → Quenching → Equilibration）构建非晶结构，温度/步长/步数等参数可自由修改；calculate_rdf 计算 RDF（支持立方/非立方周期晶胞）评估非晶状态；未明确要求使用 CHGNet 时只生成/检查/保存模型，不自动启动任何 CHGNet 计算",
                "• <b>计算路径构建</b>：按 task-files/<结构>[/ads_<物种>]/relax 规范一次性批量创建并核验计算目录",
                "• <b>默认计划模式</b>：当前默认在「计划」模式（只读），我会先输出泳道流程图（横轴=次序、纵轴=智能体/工具）与分步方案；最后一个流程图会悬浮在会话框右上角追踪进度；方案确定后回复 <b>「确认执行」</b> 会自动切到执行模式并按最终方案连续执行（也可点输入区左下角「执行」手动切换）",
                "点击「思考过程」「工具调用」卡片可展开 / 收起细节；生成过程中可随时点「停止」。",
            ]
        else:
            lines = [
                "当前未配置 LLM，运行在<b>离线命令模式</b>：支持「切 (111) 面」「扩胞 4x4x1」「固定底部 2 层」「加 CO 吸附」「构建水盒子 12x12x12」「NEB 插点 4 张」等常见指令。",
                "任意分子的「生成分子」、流式思考与多步规划需要在「设置 → 模型服务」中填写 OpenAI 兼容接口与 API Key（设置保存在应用根目录 config.ini）。",
            ]
        body = _wrap_label(QLabel("<br>".join(lines)))
        body.setTextFormat(Qt.TextFormat.RichText)
        body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        body.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 12px; line-height: 155%;")
        layout.addWidget(body)
