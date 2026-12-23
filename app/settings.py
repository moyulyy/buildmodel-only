"""本地设置与 LLM 配置（项目根目录 config.ini）。

设置仅保存在本机 config.ini（与本应用同目录），不从其他工具 / 环境变量导入。
如果旧版 data/settings.json 存在且 config.ini 尚未创建，会一次性把旧配置迁移为 config.ini。
"""
from __future__ import annotations

import configparser
import copy
import io
import json
from typing import Any

from .paths import CONFIG_FILE, LEGACY_SETTINGS_FILE, ensure_dirs

# 各智能体的元信息与默认参数（可在「设置 → 智能体」中分别调整）
AGENT_SPECS: dict[str, dict[str, Any]] = {
    "orchestrator": {
        "name": "主控智能体",
        "desc": "右侧对话中的建模总管：理解建模需求、规划步骤、调用建模与审查工具并汇总结果。",
        "model": "",
        "reasoning_effort": "high",
        "temperature": 0.2,
        "max_tokens": 8192,
        "max_tool_rounds": 1000,
        "tools": (
            "全部建模、审查与数据工具（MP-CIF 取体相 / COD 在线检索 / 本地补充结构库 / 格式互转（CIF·POSCAR·XSD·CAR·XYZ·PDB）/ "
            "切晶面 / 超胞 / 晶格编辑 / 吸附位点与吸附物 / 原子增删改查 / 固定与切分 / 平移旋转 / 折叠晶胞 / 分子生成 / "
            "异质结与晶格匹配 / NEB 插点 / 水盒子 / 模型审查 / slab 指标 / 成键分析 / 对称性 / 几何测量 / 结构对比 / "
            "CHGNet 弛豫·体相优化·单点能 / 五段非晶熔融-淬火 AIMD / 3D 截图 / 流程图 / 计算路径目录（task-files/）/ "
            "不等效吸附位点识别 / 吸附构型遍历构建（单/多位点 + 方位角采样 + 化学优先级）/ 空间结构拓扑计算与校验（图同构模板 + 多吸附物联合）/ "
            "对称性精确去重与近似重复归并 / 交互式提问确认组件 ask_user）"
        ),
        "prompt_note": (
            "统一主控建模智能体提示词：以「MP-CIF / COD / 本地补充库取体相 → 格式互转 → 切面/扩胞/固定/吸附 → "
            "模型审查 → 保存 → 路径目录」为标准建模流程；本地 MP 找不到 CIF 时使用 COD 在线检索或本地补充库；"
            "三个 CHGNet 工具（relax 默认 fmax=0.05 / bulk / single_point）串行后台执行；非晶构建采用五段首尾连接熔融-淬火 AIMD 协议并严格校验参数；"
            "吸附构型构建智能体先识别对称性不等效位点（top/bridge/hollow fcc/hcp/hollow4 与局部配位环境），再遍历单位点（含绕表面法向方位角采样）/多位点（双齿）模式生成多样化吸附构型，"
            "用空间拓扑计算校验键长/键角/模板图同构/重叠/穿入基底并给出 chemistry_score 与 recommended/extended 优先级，先基于拓扑+局部几何描述符筛选、再用基底对称性允许的空间匹配精确去重；"
            "多吸附物文档按元数据分组联合校验并检查吸附物间碰撞；可用 list_adsorption_candidates 浏览候选库、open_structure 自动恢复侧车吸附物元数据；"
            "CHGNet 计算严格按需授权：用户未明确要求使用 CHGNet 时只生成/检查/保存模型，绝不自动启动 CHGNet 弛豫/单点能/非晶 AIMD；"
            "关键参数不明确或存在多种合理方案时使用交互式提问组件 ask_user（单选/多选/自定义输入），用户提交后按回答继续完成后续步骤；"
            "强调吸附体系硬性约束（a/b ≥ 10 Å、真空 ≥ 15 Å、镜像距离 > 5 Å）、建完模型必须审查并修复 ❌ 问题；计划模式只读并用 present_workflow 输出泳道流程图。"
        ),
    },
    "molecule": {
        "name": "分子生成智能体",
        "desc": "参考 MK-MOLE：流式思考生成 VASP5 POSCAR，自动提取校验、居中，首轮失败关闭思考重试。",
        "model": "",
        "reasoning_effort": "high",
        "temperature": 0.2,
        "max_tokens": 65536,
        "max_tool_rounds": 1,
        "tools": "build_molecule / list_molecules / CAS 检索 / 本地 46 个分子模板",
        "prompt_note": "使用 MK-MOLE 系统提示词：输入优先级 molfile/SMILES > 名称/CAS/分子式；只输出唯一一个 ```poscar 代码块，显式包含全部 H。",
    },
    "surface": {
        "name": "表面建模智能体",
        "desc": "负责切晶面、终端枚举、扩胞、晶格调整、吸附位点识别与吸附物放置。",
        "model": "",
        "reasoning_effort": "low",
        "temperature": 0.2,
        "max_tokens": 4096,
        "max_tool_rounds": 8,
        "tools": "cleave_surface / list_surface_terminations / build_supercell / modify_lattice / find_adsorption_sites / find_inequivalent_adsorption_sites / add_adsorbate",
        "prompt_note": "工具层强制吸附体系约束：表面 a、b ≥ 10 Å（特殊允许 8–10 Å，< 8 Å 不允许）；c 方向真空 ≥ 15 Å；吸附物与其周期镜像最小距离 > 5 Å。",
    },
    "adsorbate": {
        "name": "吸附构型构建智能体",
        "desc": "枚举表面不等效吸附位点（top/bridge/hollow fcc/hcp/hollow4 与局部配位环境），遍历吸附物单位点/多位点（双齿）结合模式构建尽可能全面且多样化的吸附构型；用空间拓扑计算校验键长/键角/成键合理性，并基于 WL 拓扑哈希+局部几何描述符去除近似重复构型。",
        "model": "",
        "reasoning_effort": "high",
        "temperature": 0.2,
        "max_tokens": 8192,
        "max_tool_rounds": 30,
        "tools": "find_inequivalent_adsorption_sites / enumerate_adsorption_configurations / analyze_structure_topology / deduplicate_adsorption_configurations / list_adsorption_candidates / ask_user / find_adsorption_sites / add_adsorbate / audit_model / inspect_slab / analyze_bonds / compare_structures / open_structure",
        "prompt_note": "先确认基底 slab 满足吸附体系约束（a/b≥10 Å、真空≥15 Å）；用 find_inequivalent_adsorption_sites 查看基于 spglib 对称性/局部配位环境的不等效位点类（含 top/bridge/hollow fcc/hcp/hollow4、倍数、配位顶层原子与近邻环境）；用 enumerate_adsorption_configurations 遍历单位点（各非等价重原子锚定环境 × 不等效位点 × 绕表面法向方位角采样 azimuth_angles，默认非线形多原子分子 0/90/180/270°）与多位点/双齿（重原子锚定对 × 对称不等效位点对、双向对应、roll 取向角），工具自动校验吸附约束与空间拓扑（内部成键与孤立分子模板图同构、键长/键角、重叠/过短键、吸附接触、不穿入基底），按 chemistry_score 标注 recommended/extended 优先级并在组内优先排序；去重先基于 WL 拓扑哈希+局部几何描述符快速筛选，再用基底对称性允许的元素匹配空间距离精确确认；按位点/模式/锚定原子/位点对分组轮询保证多样性，默认输出 POSCAR 与 sidecar/summary 并打开首个候选；可用 list_adsorption_candidates 浏览/筛选已保存候选库（只读，仅列模型），open_structure 重新打开候选文件会自动恢复侧车吸附物元数据；需要更细检查时用 analyze_structure_topology（可指定候选文件、吸附物原子序号、阈值因子，或自动按文档元数据对多吸附物分组联合校验并检查吸附物间碰撞），对已有候选目录可用 deduplicate_adsorption_configurations 归并近似重复；**只生成模型与静态检查/审查，未得到用户明确要求使用 CHGNet 时不得自动启动任何 CHGNet 计算/弛豫/单点能预筛**；最终用 audit_model/inspect_slab 复核并汇报不等效位点类、单/多位点模式覆盖、优先级分布、校验与去重统计、输出目录与候选清单。",
    },
    "hetero": {
        "name": "异质结与过渡态智能体",
        "desc": "负责 UP/DN 晶格矢量遍历匹配、异质结堆叠（共格应变/旋转）与 NEB 插点。",
        "model": "",
        "reasoning_effort": "low",
        "temperature": 0.2,
        "max_tokens": 4096,
        "max_tool_rounds": 8,
        "tools": "lattice_match / build_hetero_from_match / hetero_stack / neb_interpolate / write_neb_images",
        "prompt_note": "优先使用 lattice_match 枚举低失配候选，再按总原子数与失配率选择匹配构建异质结。",
    },
    "path": {
        "name": "路径智能体",
        "desc": "参考 Sci-Circle「创建路径结构」：根据计算需求调用目录工具，在根目录下生成规范化的 task-files/ 计算路径结构（仅创建 task-files/ 及其中目录，不创建 0.model/，不再使用 1.job/）。",
        "model": "",
        "reasoning_effort": "high",
        "temperature": 0.2,
        "max_tokens": 8192,
        "max_tool_rounds": 1000,
        "tools": "get_directory_tree / create_directory / create_directories / check_path_exists（只读目录树、递归创建单个或批量目录、路径存在性检查；所有路径限制在根目录内）",
        "prompt_note": "使用 Sci-Circle 路径规划助手提示词：task-files/<structure>/relax、task-files/<structure>/ads_<species>/relax 及与 relax 同级的电子结构/频率子目录规范（不创建 0.model/，不使用 1.job/）；先查目录树 → 输出路径树 → 创建目录（可批量）→ 逐一 check 核验。",
    },
    "cod": {
        "name": "COD 检索智能体",
        "desc": "使用 Crystallography Open Database（https://qiserver.ugr.es/cod/search.html）在线检索并下载 CIF，用于寻找 MP-CIF 本地库找不到的晶体结构；同时可使用本地补充结构库（CoRE-COFs_1242-v7.0 / Crystal_structures-master）与结构格式互转。",
        "model": "",
        "reasoning_effort": "high",
        "temperature": 0.2,
        "max_tokens": 8192,
        "max_tool_rounds": 30,
        "tools": "cod_search / cod_import_cif / local_structure_library_info / local_structure_search / local_structure_import / convert_structure / mp_search / mp_import_cif",
        "prompt_note": "当用户需要的晶体不在本地 MP-CIF 晶体库（或 mp_search 无匹配）时，优先用 cod_search 在线检索 COD（COD ID / 化学式 / 元素组合 / 名称 / 空间群 / DOI；化学式自动尝试 Hill 记法并回退文本检索），再用 cod_import_cif 下载 CIF 到 cod_cif/ 并打开；COF/MOF/已知无机晶体可同时检索本地补充库（CoRE-COFs_1242-v7.0、Crystal_structures-master）并导入；需要其他格式时用 convert_structure 在 CIF / POSCAR / XSD / CAR / ARC / XYZ / PDB 间转换。只使用检索到的真实 CIF，不编造 COD 编号或结构。",
    },
    "amorphous": {
        "name": "非晶构建智能体",
        "desc": "基于 CHGNet AIMD 五段首尾连接熔融-淬火协议构建非晶结构：Preparation（低温准备）→ Melting（升温熔化）→ Melting plateau（高温熔化平台）→ Quenching（淬火降温）→ Equilibration（低温平衡）；严格校验温度/时间/步数连续性并逐段延续原子速度。",
        "model": "",
        "reasoning_effort": "high",
        "temperature": 0.2,
        "max_tokens": 8192,
        "max_tool_rounds": 30,
        "tools": "plan_amorphous_protocol / build_amorphous_structure / calculate_rdf / chgnet_relax / chgnet_bulk / chgnet_single_point / inspect_slab / audit_model / open_structure / compare_structures",
        "prompt_note": "参考非晶形成动力学与热力学：高温下原子动能高、相互作用相对较弱、体系高度无序；快速冷却时原子来不及按晶格有序排列，无序状态被迅速冻结形成非晶。五段首尾连接协议（Preparation → Melting → Melting plateau → Quenching → Equilibration）是模板而非固定参数：温度、步长（timestep_fs）、每段步数/时长（steps / durations_ps / stages）、ramp_chunks 都可按材料与算力修改，不要求与示意图一致；相邻段必须温度首尾连接（前段结束温度=后段起始温度）且每段直接以上一段最终原子位置/晶胞/速度（momenta）为初态不重置；时间轴/步数连续累计，统一 timestep 下每段 steps×timestep=duration，含 H 体系建议 ≤1 fs；先用 plan_amorphous_protocol 校验参数并向用户说明总时长/总步数与耗时（preset 仅参考基线；可用 stages 逐段自定义或 steps 直接指定各段步数）；build_amorphous_structure 支持 dry_run；AIMD 完成后用 calculate_rdf 计算径向分布函数评估非晶状态（支持立方/非立方任意周期晶胞 PBC，可算总 RDF 与偏 RDF，报告第一峰/第一谷/第一壳层配位数/长程尾部 g(r) 与诊断提示），并 open_structure 打开 CONTCAR_amorphous、audit_model/compare_structures 检查。",
    },
}


def default_agents() -> dict[str, dict[str, Any]]:
    return {key: {k: v for k, v in spec.items()} for key, spec in AGENT_SPECS.items()}


# 单次用户请求中允许的最大工具调用轮数上限（设置 → 智能体 → 最大工具轮数，范围 1–1000）
TOOL_ROUNDS_LIMIT = 1000
DEFAULT_TOOL_ROUNDS = 1000
SETTINGS_VERSION = 3

DEFAULT_SETTINGS: dict[str, Any] = {
    "settings_version": SETTINGS_VERSION,
    "llm": {
        "base_url": "",
        "api_key": "",
        "model": "",
        "temperature": 0.2,
        "max_tokens": 8192,
        "timeout": 180,
        "reasoning_effort": "high",
    },
    "ui": {
        "theme": "dark",
        "style": "ballstick",
        "show_cell": True,
        "show_labels": False,
        "periodic_images": True,
        "chat_width": 430,
        "last_dir": "",
        # 左侧 / 中间 / 右侧面板的默认宽度比例（可拖动分隔条调整并自动保存）
        "splitter_ratios": [0.20, 0.44, 0.36],
    },
    "agents": default_agents(),
    "recent_files": [],
    "workspace": "",
    "molecule_last": {},
}

REASONING_EFFORT_OPTIONS = [
    ("high（默认，思考较充分）", "high"),
    ("low（较快）", "low"),
    ("max（最充分，较慢）", "max"),
    ("none（关闭思考，最快）", "none"),
]

# 常见可一键切换的 OpenAI 兼容服务（仅作为界面预设，不读取任何外部配置）
PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "DeepSeek": {"base_url": "https://api.deepseek.com", "model": "deepseek-flash"},
    "Kimi (Moonshot)": {"base_url": "https://api.moonshot.cn/v1", "model": "kimi-k3"},
    "OpenAI": {"base_url": "https://api.openai.com/v1", "model": "gpt-4o-mini"},
    "本地 Ollama": {"base_url": "http://127.0.0.1:11434/v1", "model": "qwen2.5:14b"},
}

AGENT_TUNABLE_FIELDS = ("model", "reasoning_effort", "temperature", "max_tokens", "max_tool_rounds")


def config_file():
    """当前设置文件路径（项目根目录 config.ini）。"""
    return CONFIG_FILE


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


# --------------------------------------------------------------------------- #
# config.ini 读写
# --------------------------------------------------------------------------- #
def _new_parser() -> configparser.ConfigParser:
    parser = configparser.ConfigParser(interpolation=None, delimiters=("=",))
    parser.optionxform = str
    return parser


def _stringify(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False)
    if value is None:
        return ""
    return str(value)


def _parse_typed(raw: str | None, default: Any) -> Any:
    if raw is None:
        return copy.deepcopy(default)
    text = str(raw).strip()
    if isinstance(default, bool):
        return text.lower() in ("1", "true", "yes", "on", "是")
    if isinstance(default, int):
        if not text:
            return copy.deepcopy(default)
        try:
            return int(float(text))
        except (TypeError, ValueError):
            return copy.deepcopy(default)
    if isinstance(default, float):
        if not text:
            return copy.deepcopy(default)
        try:
            return float(text)
        except (TypeError, ValueError):
            return copy.deepcopy(default)
    if isinstance(default, (list, dict)):
        if not text:
            return copy.deepcopy(default)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, type(default)):
                return parsed
        except Exception:
            pass
        return copy.deepcopy(default)
    return text


def _settings_to_ini_text(settings: dict[str, Any]) -> str:
    parser = _new_parser()
    parser["general"] = {
        "settings_version": str(int(settings.get("settings_version") or SETTINGS_VERSION)),
        "workspace": str(settings.get("workspace") or ""),
        "recent_files": json.dumps(settings.get("recent_files") or [], ensure_ascii=False),
        "molecule_last": json.dumps(settings.get("molecule_last") or {}, ensure_ascii=False),
    }
    llm = settings.get("llm") or {}
    parser["llm"] = {key: _stringify(llm.get(key, default)) for key, default in DEFAULT_SETTINGS["llm"].items()}
    ui = settings.get("ui") or {}
    parser["ui"] = {key: _stringify(ui.get(key, default)) for key, default in DEFAULT_SETTINGS["ui"].items()}
    agents = settings.get("agents") or {}
    for key, spec in AGENT_SPECS.items():
        stored = agents.get(key) or {}
        section = f"agents.{key}"
        parser[section] = {}
        for field in AGENT_TUNABLE_FIELDS:
            value = stored.get(field, spec.get(field, ""))
            parser[section][field] = _stringify(value)
    buf = io.StringIO()
    parser.write(buf)
    header = (
        "# 建模助手（Catalyst Builder Agent）本地配置文件\n"
        "# 设置仅保存在本文件；包含 API Key 时请勿提交或分享。\n"
        "# 智能体参数可在软件「设置 → 智能体」中调整，也可直接编辑本文件（重启后生效或重新保存设置）。\n\n"
    )
    return header + buf.getvalue()


def _read_ini(path) -> tuple[dict[str, Any], int]:
    parser = _new_parser()
    parser.read(str(path), encoding="utf-8")
    data: dict[str, Any] = {}
    version = 1
    if parser.has_section("general"):
        sec = parser["general"]
        if "settings_version" in sec:
            try:
                version = int(float(sec.get("settings_version", "1") or 1))
            except (TypeError, ValueError):
                version = 1
        if "workspace" in sec:
            data["workspace"] = sec.get("workspace", "").strip()
        for key, fallback in (("recent_files", "[]"), ("molecule_last", "{}")):
            if key in sec:
                try:
                    data[key] = json.loads(sec.get(key, fallback) or fallback)
                except Exception:
                    pass
    data["settings_version"] = version
    if parser.has_section("llm"):
        sec = parser["llm"]
        data["llm"] = {
            key: _parse_typed(sec.get(key), default)
            for key, default in DEFAULT_SETTINGS["llm"].items()
            if key in sec
        }
    if parser.has_section("ui"):
        sec = parser["ui"]
        data["ui"] = {
            key: _parse_typed(sec.get(key), default)
            for key, default in DEFAULT_SETTINGS["ui"].items()
            if key in sec
        }
    agents: dict[str, dict[str, Any]] = {}
    for key, spec in AGENT_SPECS.items():
        section = f"agents.{key}"
        if not parser.has_section(section):
            continue
        sec = parser[section]
        entry: dict[str, Any] = {}
        for field in AGENT_TUNABLE_FIELDS:
            if field in sec:
                entry[field] = _parse_typed(sec.get(field), spec.get(field, ""))
        if entry:
            agents[key] = entry
    if agents:
        data["agents"] = agents
    return data, version


def agent_settings(settings: dict[str, Any], key: str) -> dict[str, Any]:
    """返回某个智能体的完整配置（已与默认值合并）；名称/说明/工具等元信息始终取当前版本默认值。"""
    base = default_agents().get(key, {})
    stored = ((settings.get("agents") or {}).get(key) or {})
    merged = dict(base)
    for field in AGENT_TUNABLE_FIELDS:
        if stored.get(field) is not None:
            merged[field] = stored[field]
    return merged


def agent_llm(settings: dict[str, Any], key: str = "orchestrator") -> dict[str, Any]:
    """把主 LLM 配置与某智能体的覆盖参数（模型 / 思考强度 / temperature / max_tokens / 工具轮数）合并。"""
    llm = dict(settings.get("llm") or {})
    spec = agent_settings(settings, key)
    model = str(spec.get("model") or "").strip()
    if model:
        llm["model"] = model
    effort = str(spec.get("reasoning_effort") or "").strip().lower()
    if effort:
        llm["reasoning_effort"] = effort
    for field in ("temperature", "max_tokens"):
        value = spec.get(field)
        if value not in (None, ""):
            try:
                llm[field] = float(value) if field == "temperature" else int(value)
            except (TypeError, ValueError):
                pass
    try:
        llm["max_tool_rounds"] = max(1, min(TOOL_ROUNDS_LIMIT, int(spec.get("max_tool_rounds") or DEFAULT_TOOL_ROUNDS)))
    except (TypeError, ValueError):
        llm["max_tool_rounds"] = DEFAULT_TOOL_ROUNDS
    llm["agent_key"] = key
    return llm


def load_settings() -> dict[str, Any]:
    ensure_dirs()
    created = False
    migrated_from_legacy = False
    raw_version = 1
    data: dict[str, Any] = {}
    if CONFIG_FILE.is_file():
        try:
            data, raw_version = _read_ini(CONFIG_FILE)
        except Exception:
            data, raw_version = {}, 1
    elif LEGACY_SETTINGS_FILE.is_file():
        # 旧版 data/settings.json 一次性迁移到 config.ini（不再读取任何其它来源）
        try:
            legacy = json.loads(LEGACY_SETTINGS_FILE.read_text(encoding="utf-8"))
        except Exception:
            legacy = {}
        if isinstance(legacy, dict):
            data = legacy
            try:
                raw_version = int(legacy.get("settings_version") or 1)
            except (TypeError, ValueError):
                raw_version = 1
        created = True
        migrated_from_legacy = True
    else:
        created = True

    # 只保留当前版本仍存在的配置段（旧版本的 asr / structure_image 等自动忽略）
    known = {"llm", "ui", "agents", "workspace", "recent_files", "molecule_last", "settings_version"}
    cleaned = {k: v for k, v in (data if isinstance(data, dict) else {}).items() if k in known}
    data = cleaned
    settings = _deep_merge(DEFAULT_SETTINGS, data)
    settings["settings_version"] = SETTINGS_VERSION
    settings.get("llm", {}).pop("imported_from", None)
    migrated = False
    changed = created
    if raw_version < SETTINGS_VERSION:
        # v1/v2 → v3：旧默认工具轮数 12 / 100 迁移为 1000（用户自定义过的其它值保持不变）
        orch = settings.setdefault("agents", {}).setdefault("orchestrator", {})
        try:
            old_rounds = int(orch.get("max_tool_rounds") or 12)
        except (TypeError, ValueError):
            old_rounds = 12
        if old_rounds in (12, 100):
            orch["max_tool_rounds"] = DEFAULT_TOOL_ROUNDS
        migrated = True
        changed = True
    # 规范化各智能体的工具轮数范围（1–1000）；新增智能体时自动补全 config.ini 中的 section
    stored_agents = data.get("agents") if isinstance(data, dict) and isinstance(data.get("agents"), dict) else {}
    for key, spec in AGENT_SPECS.items():
        if key not in stored_agents:
            changed = True
        entry = settings.setdefault("agents", {}).setdefault(key, {})
        try:
            rounds = int(entry.get("max_tool_rounds", spec.get("max_tool_rounds", DEFAULT_TOOL_ROUNDS)) or DEFAULT_TOOL_ROUNDS)
        except (TypeError, ValueError):
            rounds = int(spec.get("max_tool_rounds", DEFAULT_TOOL_ROUNDS))
        clamped = max(1, min(TOOL_ROUNDS_LIMIT, rounds))
        if entry.get("max_tool_rounds") != clamped:
            entry["max_tool_rounds"] = clamped
            changed = True
    # 已移除的旧智能体 section（task / knowledge / structure_image / report）不再保留
    agents_dict = settings.get("agents") or {}
    for obsolete in list(agents_dict.keys()):
        if obsolete not in AGENT_SPECS:
            agents_dict.pop(obsolete, None)
            changed = True
    if changed or migrated:
        save_settings(settings)
        if migrated_from_legacy:
            # 迁移完成：旧 JSON 改名备份，之后只读写 config.ini，不再回头读取旧文件
            try:
                backup = LEGACY_SETTINGS_FILE.with_name(LEGACY_SETTINGS_FILE.name + ".migrated")
                LEGACY_SETTINGS_FILE.replace(backup)
            except Exception:
                pass
    return settings


def save_settings(settings: dict[str, Any]) -> None:
    ensure_dirs()
    CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    text = _settings_to_ini_text(settings)
    tmp = CONFIG_FILE.with_name(CONFIG_FILE.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(CONFIG_FILE)


def llm_configured(settings: dict[str, Any]) -> bool:
    llm = settings.get("llm") or {}
    return bool(llm.get("base_url") and llm.get("model"))
