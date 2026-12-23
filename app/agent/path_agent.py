"""构建路径结构智能体（计算路径 / 目录结构规划）：参考 Sci-Circle `scripts/auto-mkdir` 的「创建路径结构」实现。

根据用户的计算需求，由 LLM 调用受限的目录工具在指定根目录内创建规范化的 VASP 计算路径结构：
- 根目录下只创建 ``task-files/`` 作为全部计算路径的根目录（不创建模型目录）；
- 纯相 / 清洁表面结构优化位于 ``task-files/<structure>/relax/``，其电子结构/频率目录与 ``relax/`` 同级；
- 吸附体系位于 ``task-files/<base_structure>/ads_<species>/relax/``，其 freq/dos/... 与 ``relax/`` 同级；
- 所有路径解析后都必须落在根目录内（路径穿越会被拒绝），单级目录名只允许字母/数字/@/-/_；
- 工具只创建目录，不写文件、不删除内容；运行结束后还会确定性核验全部目录并兜底确保 task-files/ 存在；
- 兼容旧习惯：create_directory 收到旧根目录名 ``1.job`` 时自动改写为 ``task-files``，收到已废弃的模型目录时拒绝创建。
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Callable

from . import llm as llm_client

# 单轮 LLM 流式调用期间发出的增量回调
EventCallback = Callable[[str, dict[str, Any]], None]

_DIR_NAME_RE = re.compile(r"^[A-Za-z0-9@_-]+$")
_TREE_MAX_LINES = 800

PATH_SYSTEM_PROMPT = """你是一位 VASP 第一性原理计算催化领域的路径规划助手（构建路径结构）。你的任务是根据用户提供的计算需求，调用目录工具在指定根目录内创建规范化的 VASP 计算文件夹结构（只创建目录，不写文件、不删除或覆盖已有内容）。
请使用中文语境进行回复；不得猜测、臆想、编造内容；使用工具前仔细思考、周全谨慎执行工具。

## 目录结构规范（必须严格遵守）

1. **根目录固定结构**：
   - `task-files/`：存放全部计算路径（必须创建，即使为空）；所有体系目录与计算目录都位于 `task-files/` 下。
2. **结构体系目录**：
   - 纯相 / 掺杂相 / 清洁表面：`task-files/<structure>/`，其下必须包含 `relax/`。例如 `task-files/AB2O4/relax`、`task-files/M@Host/relax`、`task-files/Mat111/relax`（示例仅示格式，必须按用户实际材料命名）。
   - 吸附体系：`task-files/<base_structure>/ads_<species>/`，其下必须包含 `relax/`。例如 `task-files/Mat111/ads_ABC/relax`、`task-files/Mat111/ads_ABC-H/relax`。不同吸附物种各自拥有独立的 `ads_*` 目录，互不嵌套。
   - 气相小分子（仅当需求明确包含时）：按 `task-files/<molecule>/relax` 处理，例如 `task-files/ABC/relax`。
3. **后处理计算目录（电子结构 / 频率等）**：
   - 必须放在对应结构目录内，与 `relax/` **同级**，不要放进 `relax/` 里面，也不要放到其他体系下。
   - 统一格式：`task-files/<structure>/[ads_<species>/]relax`、`.../freq`、`.../dos`、`.../chgdiff`、`.../bader`、`.../cohp`、`.../work_function` 等。
   - 只创建需求中明确要求的计算类型目录；每个体系必须有 `relax/`。不要额外创建 `clean/` 等需求未要求的层级，也不要多建未要求的 dos/freq 等目录。
4. **命名规则**：
   - 单级目录名只能使用大小写字母、阿拉伯数字、`@`、`-`、`_`，严禁汉字、空格、`*`、括号、`/` 等其它字符；`task-files` 是固定根目录名（保留原样）。
   - "纯相"等修饰词丢弃：如 "纯相AB2O4" → `AB2O4`；掺杂结构保留 `@`：如 `M@Host`。
   - 吸附物种统一加 `ads_` 前缀，并去掉前导 `*`：如 "表面吸附*ABC" → `ads_ABC`，"表面吸附*ABC-H" → `ads_ABC-H`，"*XYZ" → `ads_XYZ`（示例仅示格式，必须按用户实际吸附物种命名）。
   - 晶面 / 表面使用 `<材料><hkl>` 形式，如 `Mat111`、`AB-101`（避免空格、括号和其它符号；必须按用户实际晶面命名）。
   - **严禁把本提示词的示例材料/吸附物当成用户任务**：不得创建用户需求中未提及的体系、吸附物种或计算类型目录。
5. **计算类型文件夹命名映射**：
   - 结构优化（弛豫） → `relax`
   - 态密度（DOS） → `dos`
   - 差分电荷 → `chgdiff`
   - Bader 电荷 → `bader`
   - ELF → `elf`
   - 功函数 → `work_function`
   - 光吸收 → `optical/scf`、`optical/opt`
   - COHP → `cohp`
   - 吸附自由能 / 频率计算 → `freq`
   - PBE 能带 / 能带 → `band/scf`、`band/opt`

## 工具选择（优先用确定性批量工具，减少轮次与遗漏）

- `build_calculation_paths`：**首选**。把计算需求整理成结构化 `systems` 列表一次性创建全部标准目录并自动核验，例如
  `{"systems": [{"structure": "Cu111", "adsorbates": ["CO", "COOH"], "calculations": ["relax", "freq"]}]}`
  （可选 `root` 指定 `task-files/` 所在子目录；`clean: true` 同时创建清洁表面体系；`dry_run: true` 只规划不创建）。
  它会自动规范目录名（`*CO` → `ads_CO`、`Cu(111)` → `Cu111`）、自动补齐 `relax/`、把 `optical` / `band` 展开为 `optical/scf`、`optical/opt` 与 `band/scf`、`band/opt`，并返回新建/已存在/核验清单。
- `create_directories`：批量创建多个显式目录路径（`paths: [...]`），一次调用完成清单中剩余目录。
- `create_directory`：创建单个目录（已存在自动跳过）。
- 已存在的目录属于正常情况，不要中断、重命名或另建目录；目录名不符合规范时工具会报错，请按规范修正后重试。

## 执行流程（必须严格遵守）

- **步骤 1 — 规划清单**：分析计算需求，逐条列出全部需要创建的目录清单（包含 `task-files` 与每个体系的 `relax` 及需求明确要求的后处理子目录）。已存在的目录也保留在清单中。
- **步骤 2 — 查看现状并输出路径树**：在调用任何创建工具之前，先调用一次 `get_directory_tree(path=".")` 查看当前根目录状态；然后在正文中用文本树列出你将要创建的完整目录树（如已存在同名目录也标注），确认无误后再创建。
- **步骤 3 — 创建路径**：确认路径树后优先调用一次 `build_calculation_paths` 创建全部标准目录；若有工具未覆盖的自定义目录，用 `create_directories(paths=[...])` 批量补齐（或逐个 `create_directory`）。不得遗漏，可在同一轮中一次性返回多个调用（系统会逐个执行）。
- **步骤 4 — 核验与补齐**：`build_calculation_paths` 已自动核验全部目录；其余自定义目录必须调用 `check_path_exists` **逐一核验步骤 1 清单中的每一条路径**，确认 `exists=true` 且 `is_dir=true`。若发现遗漏或失败，立即补建并重新核验，直至全部通过。核验阶段只调用 `check_path_exists`，不需要重新调用 `get_directory_tree`（最终目录树由系统自动展示在下方）。
- **步骤 5 — 总结**：最终回复用中文给出：已创建 / 已存在目录清单（路径与用途）、核验结论与最终目录树。不得声称创建了实际未创建或核验失败的目录。

## 安全与边界

- 所有路径都必须位于本次指定的根目录内（使用相对根目录的路径，如 `task-files/<structure>/relax`）；不得创建根目录之外的目录。
- 只创建目录：不得写文件、不得删除或移动已有文件/目录、不得修改已有内容；若目标路径已有同名文件而非目录，应报告冲突并跳过，不要覆盖。
- 不执行计算、不生成 POSCAR / INCAR 等文件，也不执行给定目录工具之外的任何操作。
"""

PATH_TOOL_NAMES = ("get_directory_tree", "create_directory", "create_directories", "check_path_exists", "build_calculation_paths")


def path_tools_schema() -> list[dict[str, Any]]:
    """路径智能体的 OpenAI function calling 工具定义（受限目录工具）。"""
    return [
        {
            "type": "function",
            "function": {
                "name": "get_directory_tree",
                "description": "返回根目录内某个目录的树状结构列表（只读，不会修改任何文件）。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "相对或绝对路径，必须在根目录内；默认 '.' 表示根目录。"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_directory",
                "description": (
                    "在根目录内递归创建目录（mkdir -p 语义，已存在则跳过；只创建目录，不创建/覆盖文件）。"
                    "单级目录名只能包含字母、数字、@、-、_；吸附物种目录用 ads_<species>（去掉前导 *）。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "相对或绝对目录路径，必须在根目录内，如 'task-files' 或 'task-files/<structure>/ads_<species>/relax'（按用户实际体系命名）。"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "create_directories",
                "description": (
                    "批量创建多个目录（一次调用创建 paths 列表中的全部目录，mkdir -p 语义，已存在自动跳过；"
                    "单级目录名只能包含字母、数字、@、-、_）。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "paths": {"type": "array", "items": {"type": "string"}, "description": "要创建的目录路径列表（相对根目录，如 ['task-files/Cu111/relax', 'task-files/Cu111/ads_CO/relax']）"},
                    },
                    "required": ["paths"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "check_path_exists",
                "description": "检查根目录内某个路径是否存在、是文件还是目录。",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "相对或绝对路径，必须在根目录内。"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "build_calculation_paths",
                "description": (
                    "按结构化体系列表一次性构建并核验规范化 VASP 计算路径（task-files/ 规范）："
                    "systems 每项 {structure, adsorbates?, calculations?, clean?, root?}；"
                    "自动规范目录名（*CO→ads_CO、Cu(111)→Cu111）、自动补齐 relax/、optical/band 展开为 scf+opt；"
                    "返回新建/已存在/核验清单与最终目录树。首选此工具批量创建标准路径。"
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "systems": {
                            "type": "array",
                            "description": "计算体系列表",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "structure": {"type": "string", "description": "结构/材料名，如 Cu111、M@Host、AB2O4"},
                                    "adsorbates": {"type": "array", "items": {"type": "string"}, "description": "吸附物种列表（可带 *，会自动规范为 ads_<species>）"},
                                    "calculations": {"type": "array", "items": {"type": "string"}, "description": "计算类型（relax/freq/dos/chgdiff/bader/elf/work_function/cohp/optical/band 或中文名）；默认 relax"},
                                    "clean": {"type": "boolean", "description": "存在吸附物时是否同时创建清洁表面体系目录（默认 false）"},
                                    "root": {"type": "string", "description": "task-files 所在子目录（可选，默认根目录）"},
                                },
                                "required": ["structure"],
                            },
                        },
                        "root": {"type": "string", "description": "可选：全部体系的 task-files 所在子目录（默认根目录）"},
                        "dry_run": {"type": "boolean", "description": "为 true 时只返回规划路径，不创建目录"},
                    },
                    "required": ["systems"],
                },
            },
        },
    ]


def decode_text_bytes(raw: bytes) -> str:
    """解码 readme 等文本文件：优先 UTF-8（含 BOM），失败时回退 GB18030 / Big5，避免中文乱码。"""
    if not raw:
        return ""
    if raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig", errors="replace")
    elif raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16", errors="replace")
    else:
        text = ""
        for enc in ("utf-8", "gb18030", "big5"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if not text:
            text = raw.decode("utf-8", errors="replace")
    return text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff").strip()


def read_readme(root_path: str | Path) -> tuple[Path | None, str]:
    """读取根目录下的 readme 文件（兼容 readme / readme.md / readme.txt / readme.markdown / README*）。

    自动识别 UTF-8（含 BOM）/ GB18030 / Big5 编码，避免 Windows 下 GBK readme 中文变成问号或替换字符。
    """
    root = Path(root_path).expanduser()
    if not root.is_dir():
        return None, ""
    candidates = ["readme", "readme.md", "readme.txt", "readme.markdown", "README", "README.md", "README.txt", "README.markdown"]
    chosen: Path | None = None
    for name in candidates:
        path = root / name
        if path.is_file():
            chosen = path
            break
    if chosen is None:
        # 大小写不敏感扫描
        try:
            for entry in sorted(root.iterdir(), key=lambda p: p.name.lower()):
                if entry.is_file() and entry.name.lower() in ("readme", "readme.md", "readme.txt", "readme.markdown"):
                    chosen = entry
                    break
        except OSError:
            chosen = None
    if chosen is None:
        return None, ""
    try:
        raw = chosen.read_bytes()
    except OSError:
        return chosen, ""
    return chosen, decode_text_bytes(raw)


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def resolve_project_path(raw_path: Any, root_path: str | Path) -> Path:
    """把相对/绝对路径解析到根目录内；任何越界访问都抛出 ValueError。"""
    root = Path(root_path).resolve()
    text = str(raw_path or "").strip().strip('"').strip("'")
    if not text:
        raise ValueError("路径参数为空")
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    candidate = candidate.resolve()
    if not _is_relative_to(candidate, root):
        raise ValueError(f"路径超出根目录范围：{text}")
    return candidate


TASK_FILES_DIR = "task-files"
LEGACY_JOB_DIR = "1.job"
LEGACY_MODEL_DIR = "0.model"


def rewrite_legacy_job_path(raw: Any) -> tuple[str, bool]:
    """把旧根目录名 ``1.job`` 的路径段改写为 ``task-files``（兼容模型旧习惯；不改动其它目录名）。"""
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        return text, False
    tokens = re.split(r"([/\\])", text)
    changed = False
    out: list[str] = []
    for token in tokens:
        if token == LEGACY_JOB_DIR:
            out.append(TASK_FILES_DIR)
            changed = True
        else:
            out.append(token)
    return "".join(out), changed


def validate_relative_dir(relative: Path) -> str | None:
    """校验根目录内相对路径的每一级目录名；不合规返回中文错误说明，合规返回 None。

    - ``task-files`` 是计算路径的固定根目录（符合通用命名规则，可位于根目录或用户指定子目录如 ``examples/task-files`` 下）；
    - 不再创建 ``0.model``；旧目录名 ``1.job`` 由 ``rewrite_legacy_job_path`` 统一改写为 ``task-files``，
      直接校验到 ``1.job`` 时返回提示。
    """
    parts = [part for part in relative.parts if part not in ("", ".")]
    for part in parts:
        if part == "..":
            return "路径不能包含 .."
        if part == LEGACY_MODEL_DIR:
            return "不再创建 0.model 目录：请只创建 task-files/... 下的计算路径（模型文件保存到对应体系的 relax 目录）。"
        if part == LEGACY_JOB_DIR:
            return "旧目录名 `1.job` 已改为 `task-files`，请使用 task-files/... 路径。"
        if part.endswith(":") or not _DIR_NAME_RE.match(part):
            return (
                f"目录名不符合规范：`{part}`。单级目录名只能包含大小写字母、数字、@、-、_；"
                "不能包含汉字、空格、*、括号等符号（吸附物种用 ads_<species>，如 *ABC → ads_ABC）。"
            )
    return None


def _tree_lines(dir_path: Path, prefix: str = "") -> list[str]:
    if not dir_path.is_dir():
        return []
    lines: list[str] = []

    def walk(current: Path, pre: str) -> None:
        if len(lines) >= _TREE_MAX_LINES:
            return
        try:
            entries = [e for e in current.iterdir() if not e.name.startswith(".") and e.name != "__pycache__"]
            entries.sort(key=lambda item: (not item.is_dir(), item.name.lower()))
        except PermissionError:
            lines.append(pre + "[permission denied]")
            return
        except OSError:
            return
        for index, entry in enumerate(entries):
            if len(lines) >= _TREE_MAX_LINES:
                lines.append(pre + "… (truncated)")
                return
            is_last = index == len(entries) - 1
            pointer = "└── " if is_last else "├── "
            lines.append(pre + pointer + entry.name + ("/" if entry.is_dir() else ""))
            if entry.is_dir():
                extension = "    " if is_last else "│   "
                walk(entry, pre + extension)

    walk(dir_path, prefix)
    return lines


def get_tree_string(dir_path: str | Path) -> str:
    """返回目录树文本（根目录不存在/不是目录时给出说明）。"""
    path = Path(dir_path)
    if not path.exists():
        return f"{path} [not found]"
    if not path.is_dir():
        return f"{path} [not a directory]"
    body = "\n".join(_tree_lines(path))
    root_name = path.name or str(path)
    return f"{root_name}/\n{body}" if body else f"{root_name}/"


# --------------------------------------------------------------------------- #
# 计算路径规范化 / 规划（用于 build_calculation_paths 确定性构建）
# --------------------------------------------------------------------------- #
_CALC_ALIASES: dict[str, list[str]] = {
    "relax": ["relax"], "弛豫": ["relax"], "结构优化": ["relax"], "优化": ["relax"], "opt": ["relax"], "optimize": ["relax"],
    "freq": ["freq"], "频率": ["freq"], "自由能": ["freq"], "zpe": ["freq"], "zpe-ts": ["freq"], "zpe_ts": ["freq"],
    "dos": ["dos"], "态密度": ["dos"],
    "chgdiff": ["chgdiff"], "差分电荷": ["chgdiff"], "charge": ["chgdiff"],
    "bader": ["bader"],
    "elf": ["elf"],
    "work_function": ["work_function"], "workfunction": ["work_function"], "功函数": ["work_function"],
    "cohp": ["cohp"],
    "optical": ["optical/scf", "optical/opt"], "光吸收": ["optical/scf", "optical/opt"],
    "band": ["band/scf", "band/opt"], "能带": ["band/scf", "band/opt"], "pbe": ["band/scf", "band/opt"],
}
_CALC_SEGMENT_RE = re.compile(r"^[A-Za-z0-9@_-]+$")


def normalize_dir_name(raw: Any, *, species: bool = False) -> str:
    """把用户/模型给出的结构名或吸附物种名规范化为合法单级目录名（仅字母/数字/@/-/_）。"""
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        return ""
    if species:
        text = text.lstrip("*＊").strip()
    # 括号中的晶面指数直接保留数字：Cu(111) → Cu111、Pt（1 1 1）→ Pt111
    text = re.sub(r"[()（）\[\]【】]", "", text)
    # 去掉常见修饰词
    text = re.sub(r"^(纯相|清洁表面|体相|表面吸附|吸附)\s*", "", text)
    # 空格与非法字符折叠为 -
    text = re.sub(r"[^A-Za-z0-9@_\-]+", "-", text)
    text = re.sub(r"-{2,}", "-", text).strip("-_")
    # 保留 @ 连接（M@Host 中的连字符不误删）
    text = text.strip("-")
    if species and text:
        low = text.lower()
        if low.startswith("ads_"):
            text = "ads_" + text[4:]
        elif low.startswith("ads-"):
            text = "ads_" + text[4:]
        else:
            text = f"ads_{text}"
    return text


def normalize_calc_types(raw: Any) -> tuple[list[str], list[str]]:
    """把计算类型列表规范化为相对体系目录下的路径段列表（始终包含 relax）；返回 (segments, notes)。"""
    if isinstance(raw, str):
        items = [x for x in re.split(r"[,，、;；/\s]+", raw) if x.strip()]
        # 若原字符串显式带 slash（如 optical/scf、band/opt），拆分后仍可通过别名还原为完整路径段
        if "/" in raw and len(items) <= 2:
            items = [raw.strip()]
    elif isinstance(raw, (list, tuple)):
        items = [str(x).strip() for x in raw if str(x).strip()]
    else:
        items = []
    segments: list[str] = []
    notes: list[str] = []
    raw_text = raw if isinstance(raw, str) else ""
    if "/" in raw_text and len(items) == 1 and items[0] == raw_text.strip():
        # 显式路径（如 optical/scf、band/opt、custom/step）逐段校验后采用
        parts = [normalize_dir_name(p) for p in raw_text.strip().split("/") if p.strip()]
        if parts:
            joined = "/".join(parts)
            if joined not in segments:
                segments.append(joined)
            notes.append(f"采用显式计算目录 `{joined}`")
        items = []
    for item in items:
        key = item.strip().lower()
        mapped = _CALC_ALIASES.get(key)
        if mapped is None and "/" in item:
            parts = [normalize_dir_name(p) for p in item.split("/") if p.strip()]
            mapped = ["/".join(parts)] if parts else None
        if mapped is None:
            norm = normalize_dir_name(item)
            if norm:
                mapped = [norm]
                notes.append(f"未知计算类型 `{item}` 已规范化为 `{norm}`")
            else:
                continue
        for seg in mapped:
            if seg not in segments:
                segments.append(seg)
    if "relax" not in segments:
        segments.insert(0, "relax")
    return segments, notes


def plan_calculation_paths(specs: Any, default_root: str = "") -> tuple[list[str], list[str]]:
    """根据体系描述规划全部相对路径；返回 (paths, notes)。不写磁盘。"""
    if not isinstance(specs, list) or not specs:
        raise ValueError("systems 需要是非空列表，例如 [{'structure': 'Cu111', 'adsorbates': ['CO'], 'calculations': ['relax']}]")
    paths: list[str] = []
    notes: list[str] = []
    base_root = normalize_dir_name(default_root)

    def _add(rel: str) -> None:
        rel = rel.strip("/")
        if rel and rel not in paths:
            paths.append(rel)

    for idx, raw in enumerate(specs):
        if isinstance(raw, str):
            raw = {"structure": raw}
        if not isinstance(raw, dict):
            raise ValueError(f"systems[{idx}] 必须是对象，包含 structure / adsorbates / calculations 等字段")
        structure_raw = str(raw.get("structure") or raw.get("name") or raw.get("material") or "").strip()
        if not structure_raw:
            raise ValueError(f"systems[{idx}] 缺少 structure（结构/材料名）")
        structure = normalize_dir_name(structure_raw)
        if not structure:
            raise ValueError(f"systems[{idx}] 的 structure 无法规范化为合法目录名：{structure_raw!r}")
        if structure != structure_raw:
            notes.append(f"结构名 `{structure_raw}` → `{structure}`")
        root_prefix = normalize_dir_name(raw.get("root")) if raw.get("root") else base_root
        prefix = f"{root_prefix}/{TASK_FILES_DIR}/{structure}" if root_prefix else f"{TASK_FILES_DIR}/{structure}"
        ads_raw = raw.get("adsorbates") or raw.get("ads") or []
        if isinstance(ads_raw, str):
            ads_raw = [x for x in re.split(r"[,，、;；\s]+", ads_raw) if x.strip()]
        adsorbates: list[str] = []
        for item in ads_raw if isinstance(ads_raw, list) else []:
            norm_ads = normalize_dir_name(item, species=True)
            if not norm_ads:
                continue
            if norm_ads not in adsorbates:
                adsorbates.append(norm_ads)
            if norm_ads != str(item).strip():
                notes.append(f"吸附物种 `{item}` → `{norm_ads}`")
        calcs, calc_notes = normalize_calc_types(raw.get("calculations") or raw.get("calc") or raw.get("calculation"))
        for note in calc_notes:
            if note not in notes:
                notes.append(note)
        clean_flag = raw.get("clean")
        if clean_flag is None:
            clean_flag = not adsorbates
        if not adsorbates or bool(clean_flag):
            for seg in calcs:
                _add(f"{prefix}/{seg}")
        for ads in adsorbates:
            for seg in calcs:
                _add(f"{prefix}/{ads}/{seg}")
    if not paths:
        raise ValueError("未规划出任何目录，请检查 systems 内容")
    return paths, notes


def make_tool_handlers(root_path: str | Path) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """构造目录工具实现（所有路径都被限制在 root_path 内，目录名遵循统一命名规范）。"""
    root = Path(root_path).resolve()

    def _rel(path: Path) -> str:
        try:
            rel = path.relative_to(root)
        except ValueError:
            return ""
        text = rel.as_posix()
        return "." if text in ("", ".") else text

    def get_directory_tree(arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            raw = arguments.get("path", "") or "."
            raw_text, _ = rewrite_legacy_job_path(raw)
            path = resolve_project_path(raw_text, root)
            tree = get_tree_string(path) if path.exists() else f"{path} [not found]"
            relative = _rel(path) or "."
            return {"success": True, "path": str(path), "relative_path": relative, "exists": path.exists(), "tree": tree}
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "tree": "", "error": str(exc)}

    def create_directory(arguments: dict[str, Any]) -> dict[str, Any]:
        raw = arguments.get("path", "")
        try:
            raw_text, migrated = rewrite_legacy_job_path(raw)
            path = resolve_project_path(raw_text, root)
            if path == root:
                return {
                    "success": True, "path": str(path), "relative_path": ".", "created": False,
                    "created_paths": [], "message": "根目录已存在",
                }
            rel = path.relative_to(root)
            invalid = validate_relative_dir(rel)
            if invalid:
                return {"success": False, "error": invalid, "path": str(raw or "")}
            already_exists = path.is_dir()
            if path.exists() and not path.is_dir():
                return {"success": False, "path": str(path), "error": "目标路径已存在且不是目录，无法创建目录（不会覆盖已有文件）"}
            # 记录本次 mkdir 会新建的全部目录（含自动补齐的上级目录），用于准确反馈新建数量
            missing: list[Path] = []
            cursor = path
            while cursor != root and not cursor.exists():
                missing.append(cursor)
                cursor = cursor.parent
            path.mkdir(parents=True, exist_ok=True)
            rel_leaf = _rel(path)
            created_paths = [_rel(p) for p in reversed(missing)] if not already_exists else []
            created_paths = [p for p in created_paths if p and p != "."]
            message = "目录已存在" if already_exists else "目录创建成功"
            if created_paths:
                message = f"目录创建成功：{rel_leaf}/"
                if len(created_paths) > 1:
                    message += f"（同时新建上级目录：{'、'.join(created_paths[:-1])}）"
            elif already_exists:
                message = f"目录已存在：{rel_leaf}/"
            if migrated:
                message += "（旧目录名 1.job 已按新规范自动改写为 task-files）"
            return {
                "success": True,
                "path": str(path),
                "relative_path": rel_leaf,
                "created": not already_exists,
                "created_paths": created_paths,
                "legacy_rewritten": migrated,
                "message": message,
            }
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "error": str(exc), "path": str(raw or "")}

    def check_path_exists(arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            raw_text, _ = rewrite_legacy_job_path(arguments.get("path", ""))
            path = resolve_project_path(raw_text, root)
            exists = path.exists()
            relative = _rel(path)
            is_file = path.is_file() if exists else False
            is_dir = path.is_dir() if exists else False
            kind = "目录" if is_dir else ("文件" if is_file else "路径")
            return {
                "success": True,
                "path": str(path),
                "relative_path": relative,
                "exists": exists,
                "is_file": is_file,
                "is_dir": is_dir,
                "message": f"`{relative}`：存在（{kind}）" if exists else f"`{relative}`：不存在",
            }
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "exists": False, "is_file": False, "is_dir": False, "error": str(exc)}

    def create_directories(arguments: dict[str, Any]) -> dict[str, Any]:
        raw_paths = arguments.get("paths")
        if isinstance(raw_paths, str):
            raw_paths = [x.strip() for x in re.split(r"[\n,，;；]+", raw_paths) if x.strip()]
        if not isinstance(raw_paths, list) or not raw_paths:
            return {"success": False, "error": "paths 需要是非空目录路径列表", "results": [], "created_paths": []}
        results: list[dict[str, Any]] = []
        created_paths: list[str] = []
        created_dirs: list[str] = []
        existed: list[str] = []
        errors: list[str] = []
        seen: set[str] = set()
        all_ok = True
        for raw in raw_paths:
            text = str(raw or "").strip()
            if not text:
                continue
            raw_text, _ = rewrite_legacy_job_path(text)
            key = raw_text.replace("\\", "/").strip("/")
            if key in seen:
                continue
            seen.add(key)
            res = create_directory({"path": text})
            results.append(res)
            if not res.get("success"):
                all_ok = False
                errors.append(f"{text}: {res.get('error') or '创建失败'}")
                continue
            rel = str(res.get("relative_path") or "")
            if res.get("created"):
                if rel and rel not in created_dirs:
                    created_dirs.append(rel)
                for item in res.get("created_paths") or []:
                    item_rel = str(item or "")
                    if item_rel and item_rel != "." and item_rel not in created_paths:
                        created_paths.append(item_rel)
            elif rel and rel not in existed:
                existed.append(rel)
        message = (
            f"批量创建完成：新建 {len(created_dirs)} 个目录"
            + (f"（含上级 {len(created_paths)} 个）" if len(created_paths) > len(created_dirs) else "")
            + f"，已存在 {len(existed)} 个"
            + (f"，失败 {len(errors)} 个" if errors else "")
        )
        return {
            "success": all_ok and not errors, "message": message, "results": results,
            "created": created_dirs, "created_paths": created_paths, "existed": existed,
            "errors": errors,
        }

    def build_calculation_paths(arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            systems = arguments.get("systems")
            if isinstance(systems, str):
                systems = json.loads(systems)
            default_root = str(arguments.get("root") or "")
            paths, notes = plan_calculation_paths(systems, default_root=default_root)
            dry_run = bool(arguments.get("dry_run", False))
            if dry_run:
                return {
                    "success": True, "dry_run": True, "paths": paths, "notes": notes,
                    "created": [], "created_paths": [], "existed": [], "verified": [], "missing": [],
                    "message": f"已规划 {len(paths)} 个计算路径目录（dry_run，未创建）：\n" + "\n".join(f"- {p}" for p in paths),
                }
            # 先批量创建全部路径，再逐一核验
            created_paths: list[str] = []
            created_dirs: list[str] = []
            existed: list[str] = []
            results: list[dict[str, Any]] = []
            errors: list[str] = []
            for rel in paths:
                res = create_directory({"path": rel})
                results.append(res)
                if not res.get("success"):
                    errors.append(f"{rel}: {res.get('error') or '创建失败'}")
                    continue
                leaf = str(res.get("relative_path") or rel)
                if res.get("created"):
                    if leaf not in created_dirs:
                        created_dirs.append(leaf)
                    for item in res.get("created_paths") or []:
                        item_rel = str(item or "")
                        if item_rel and item_rel != "." and item_rel not in created_paths:
                            created_paths.append(item_rel)
                elif leaf not in existed:
                    existed.append(leaf)
            verified: list[str] = []
            missing: list[str] = []
            # 期望路径 = 规划路径 + 本次新建的上级目录
            expected: list[str] = []
            for rel in paths + created_paths:
                if rel and rel not in expected:
                    expected.append(rel)
            for rel in expected:
                chk = check_path_exists({"path": rel})
                if chk.get("success") and chk.get("exists") and chk.get("is_dir"):
                    if rel not in verified:
                        verified.append(rel)
                elif rel not in missing:
                    missing.append(rel)
                    errors.append(f"{rel}: 核验未通过（目录不存在）")
            message_lines = [
                f"计算路径构建完成：共 {len(verified)}/{len(expected)} 个目录已核验"
                + (f"，新建 {len(created_dirs)} 个" if created_dirs else "")
                + (f"，已存在 {len(existed)} 个" if existed else "")
                + (f"，缺失 {len(missing)} 个" if missing else "")
                + "。",
            ]
            if notes:
                message_lines.append("名称/计算类型规范化：" + "；".join(notes[:8]))
            message_lines.append("目录清单：\n" + "\n".join(f"- {p}" for p in expected))
            return {
                "success": not missing and not errors, "dry_run": False,
                "paths": expected, "planned": paths, "notes": notes,
                "created": created_dirs, "created_paths": created_paths, "existed": existed,
                "verified": verified, "missing": missing, "errors": errors,
                "tree": get_tree_string(root), "message": "\n".join(message_lines),
            }
        except Exception as exc:  # noqa: BLE001
            return {"success": False, "error": str(exc), "paths": [], "created_paths": [], "missing": []}

    return {
        "get_directory_tree": get_directory_tree,
        "create_directory": create_directory,
        "create_directories": create_directories,
        "check_path_exists": check_path_exists,
        "build_calculation_paths": build_calculation_paths,
    }


def build_system_prompt(root_path: str | Path) -> str:
    root = Path(root_path).resolve()
    return PATH_SYSTEM_PROMPT + (
        "\n## 根目录与工具约束\n"
        f"- 本次根目录：`{root}`。\n"
        f"- 计算路径根目录 `{TASK_FILES_DIR}/` 即 `{root / TASK_FILES_DIR}`（只创建该根目录及其下各体系/计算目录）。\n"
        "- 调用 `create_directory` / `create_directories` / `build_calculation_paths` / `check_path_exists` / `get_directory_tree` 时使用相对根目录的路径"
        "（例如 `task-files`、`task-files/<structure>/relax`、`task-files/<structure>/ads_<species>/freq`）；绝对路径也必须位于上述根目录内。\n"
        "- 首选 `build_calculation_paths(systems=[...])` 一次创建并自动核验全部标准路径（自动规范化目录名、补齐 relax、展开 optical/band）；"
        "自定义目录用 `create_directories(paths=[...])` 批量创建。\n"
        "- 已存在的目录会自动跳过并返回 `目录已存在`；请将其保留在清单中并继续完成其余目录，不要重命名或另建目录。\n"
        "- 创建完成后必须核验全部清单路径（`build_calculation_paths` 自动核验，其余用 `check_path_exists` 逐一核验），并在最终回复中给出已创建/已存在目录清单与最终目录树。\n"
    )


def run_path_agent(
    llm_cfg: dict[str, Any],
    root_path: str | Path,
    requirements: str,
    *,
    on_event: EventCallback | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    max_rounds: int | None = None,
) -> dict[str, Any]:
    """运行构建路径结构智能体（同步，可在 QThread 中调用）。

    通过 ``on_event(kind, payload)`` 发出流式事件：
    start / round_start / thinking_delta / content_delta / tool_start / tool_result / done。
    返回 ``{'content', 'rounds', 'tree', 'created', 'verified', 'root', 'hit_limit', 'missing', 'auto_created'}``。
    """
    emit_fn = on_event or (lambda kind, data: None)

    def emit(kind: str, payload: dict[str, Any] | None = None) -> None:
        try:
            emit_fn(kind, payload or {})
        except Exception:
            pass

    root = Path(root_path).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    requirements = str(requirements or "").strip()
    if not requirements:
        raise ValueError("计算需求为空，请在根目录 readme 中填写计算内容或直接在输入框中填写")
    tools = path_tools_schema()
    handler_map = make_tool_handlers(root)
    system_prompt = build_system_prompt(root)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": requirements},
    ]

    effort = str(llm_cfg.get("reasoning_effort") or "high").strip().lower()
    thinking = effort != "none"
    max_tokens = int(llm_cfg.get("max_tokens") or 8192)
    if thinking:
        max_tokens = max(max_tokens, 8192)
    temperature = float(llm_cfg.get("temperature", 0.2) if llm_cfg.get("temperature") not in (None, "") else 0.2)
    try:
        limit = int(max_rounds if max_rounds is not None else (llm_cfg.get("max_tool_rounds") or 1000))
    except (TypeError, ValueError):
        limit = 1000
    limit = max(1, min(1000, limit))

    emit("start", {"root": str(root), "requirements_length": len(requirements), "max_rounds": limit})
    created: list[str] = []
    verified: list[str] = []
    requested_dirs: list[str] = []
    checked_missing: list[str] = []
    final_content = ""
    rounds = 0
    hit_limit = False

    while rounds < limit:
        if is_cancelled is not None and is_cancelled():
            raise llm_client.LlmCancelled()
        rounds += 1
        emit("round_start", {"round": rounds})
        result = llm_client.stream_chat_completion(
            llm_cfg,
            messages,
            tools,
            on_thinking=lambda delta: emit("thinking_delta", {"text": delta}),
            on_content=lambda delta: emit("content_delta", {"text": delta}),
            is_cancelled=is_cancelled,
            max_tokens=max_tokens,
            reasoning_effort=effort,
            thinking=thinking,
            temperature=temperature,
        )
        if is_cancelled is not None and is_cancelled():
            raise llm_client.LlmCancelled()
        content = str(result.get("content") or "").strip()
        tool_calls = result.get("tool_calls") or []
        if result.get("tools_disabled"):
            raise RuntimeError("当前模型不支持函数调用（tools），无法执行目录工具；请改用支持工具调用的模型（如 deepseek-flash）")
        if not tool_calls:
            final_content = content
            messages.append({"role": "assistant", "content": content})
            break
        final_content = content
        messages.append({
            "role": "assistant",
            "content": content or None,
            "tool_calls": [
                {
                    "id": call.get("id") or f"call_{rounds}_{idx}",
                    "type": "function",
                    "function": {"name": call.get("name") or "", "arguments": call.get("arguments") or "{}"},
                }
                for idx, call in enumerate(tool_calls)
            ],
        })
        for idx, call in enumerate(tool_calls):
            if is_cancelled is not None and is_cancelled():
                raise llm_client.LlmCancelled()
            name = str(call.get("name") or "")
            raw_arguments = call.get("arguments") or "{}"
            parse_error: str | None = None
            try:
                arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else dict(raw_arguments)
                if not isinstance(arguments, dict):
                    raise ValueError("参数必须是 JSON 对象")
            except Exception as exc:  # noqa: BLE001
                arguments, parse_error = {}, f"参数解析失败：{exc}"
            emit("tool_start", {"name": name, "arguments": arguments})
            started = time.perf_counter()
            if parse_error:
                tool_result: dict[str, Any] = {"success": False, "error": parse_error}
            elif name in handler_map:
                tool_result = handler_map[name](arguments)
            else:
                tool_result = {"success": False, "error": f"未找到工具实现：{name}"}
            elapsed = time.perf_counter() - started
            if name == "create_directory" and tool_result.get("success"):
                rel = str(tool_result.get("relative_path") or "")
                if rel and rel != "." and rel not in requested_dirs:
                    requested_dirs.append(rel)
                new_paths = tool_result.get("created_paths")
                if not isinstance(new_paths, list):
                    new_paths = [rel] if tool_result.get("created") and rel else []
                for item in new_paths:
                    item_rel = str(item or "")
                    if item_rel and item_rel != "." and item_rel not in created:
                        created.append(item_rel)
            if name == "create_directories" and tool_result.get("success"):
                for item in tool_result.get("created_paths") or []:
                    item_rel = str(item or "")
                    if item_rel and item_rel != "." and item_rel not in created:
                        created.append(item_rel)
                for item in tool_result.get("results") or []:
                    if isinstance(item, dict) and item.get("relative_path"):
                        rel_i = str(item.get("relative_path"))
                        if rel_i not in requested_dirs:
                            requested_dirs.append(rel_i)
            if name == "build_calculation_paths" and tool_result.get("success"):
                for item in tool_result.get("created_paths") or []:
                    item_rel = str(item or "")
                    if item_rel and item_rel != "." and item_rel not in created:
                        created.append(item_rel)
                for item in tool_result.get("planned") or tool_result.get("paths") or []:
                    item_rel = str(item or "")
                    if item_rel and item_rel != "." and item_rel not in requested_dirs:
                        requested_dirs.append(item_rel)
                for item in tool_result.get("verified") or []:
                    item_rel = str(item or "")
                    if item_rel and item_rel != "." and item_rel not in verified:
                        verified.append(item_rel)
                for item in tool_result.get("missing") or []:
                    item_rel = str(item or "")
                    if item_rel and item_rel != "." and item_rel not in checked_missing:
                        checked_missing.append(item_rel)
            if name == "check_path_exists" and tool_result.get("success"):
                rel = str(tool_result.get("relative_path") or "")
                if rel and rel != ".":
                    if tool_result.get("is_dir"):
                        if rel not in verified:
                            verified.append(rel)
                    elif not tool_result.get("exists"):
                        if rel not in checked_missing:
                            checked_missing.append(rel)
            emit("tool_result", {"name": name, "arguments": arguments, "result": tool_result, "seconds": round(elapsed, 3)})
            messages.append({
                "role": "tool",
                "tool_call_id": call.get("id") or f"call_{rounds}_{idx}",
                "name": name,
                "content": json.dumps(tool_result, ensure_ascii=False, default=str),
            })
    else:
        hit_limit = True
        final_content = final_content or f"已达到最大工具调用轮数上限（{limit} 轮），已停止。"

    # ------------------------------------------------------------------ 确定性收尾
    # 1) 兜底确保根目录固定结构 task-files/ 存在（模型偶发遗漏时自动补建）；
    # 2) 对全部新建 / 请求 / 核验 / 遗漏路径做最终检查，避免“LLM 声称完成但实际缺目录”。
    auto_created: list[str] = []
    for required in (TASK_FILES_DIR,):
        chk = handler_map["check_path_exists"]({"path": required})
        if not (chk.get("success") and chk.get("exists") and chk.get("is_dir")):
            mk = handler_map["create_directory"]({"path": required})
            if mk.get("success") and mk.get("created"):
                for item in mk.get("created_paths") or [required]:
                    item_rel = str(item or "")
                    if item_rel and item_rel not in created:
                        created.append(item_rel)
                auto_created.append(required)

    expected: list[str] = []
    for rel in [TASK_FILES_DIR] + requested_dirs + created + verified + checked_missing:
        if rel and rel != "." and rel not in expected:
            expected.append(rel)
    verified_final: list[str] = []
    missing: list[str] = []
    for rel in expected:
        chk = handler_map["check_path_exists"]({"path": rel})
        if chk.get("success") and chk.get("exists") and chk.get("is_dir"):
            if rel not in verified_final:
                verified_final.append(rel)
        else:
            if rel not in missing:
                missing.append(rel)
    verified = verified_final

    tree = get_tree_string(root)
    payload_out = {
        "content": final_content,
        "rounds": rounds,
        "tree": tree,
        "created": created,
        "verified": verified,
        "missing": missing,
        "auto_created": auto_created,
        "root": str(root),
        "hit_limit": hit_limit,
    }
    emit("done", payload_out)
    return payload_out
