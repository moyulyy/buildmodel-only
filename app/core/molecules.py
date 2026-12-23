"""分子构建：常用名称解析、自建小分子模板、LLM 生成（参考 MK-MOLE，不使用 ASE 内置分子库）、CAS 检索。"""
from __future__ import annotations

import json
import math
import os
import re
import time
from typing import Any, Callable

import numpy as np
from ase import Atoms
from ase.data import atomic_numbers

from .io import copy_atoms, normalize_symbol
from .molecule_llm import (
    DEFAULT_REASONING_EFFORT,
    MoleculeGenerationError,
    generate_molecule_atoms,
    structure_to_boxed_atoms,
)
from .molecule_poscar import StructureData, formula_from_counts, normalize_formula, parse_formula, parse_poscar
from .molecule_templates import TEMPLATES_XYZ, get_template_xyz, template_names

# 中文 / 常用名 → 模板名（或元素符号）
MOLECULE_ALIASES: dict[str, str] = {
    "水": "H2O", "水分子": "H2O", "water": "H2O", "h2o": "H2O",
    "一氧化碳": "CO", "co": "CO",
    "二氧化碳": "CO2", "co2": "CO2",
    "甲烷": "CH4", "ch4": "CH4",
    "氨": "NH3", "氨气": "NH3", "nh3": "NH3", "ammonia": "NH3",
    "乙烯": "C2H4", "c2h4": "C2H4", "ethylene": "C2H4",
    "乙炔": "C2H2", "c2h2": "C2H2", "acetylene": "C2H2",
    "苯": "C6H6", "c6h6": "C6H6", "benzene": "C6H6",
    "甲醇": "CH3OH", "ch3oh": "CH3OH", "methanol": "CH3OH",
    "乙醇": "C2H5OH", "c2h5oh": "C2H5OH", "c2h6o": "C2H5OH", "ethanol": "C2H5OH", "ch3ch2oh": "C2H5OH",
    "甲酸": "HCOOH", "hcooh": "HCOOH", "formic acid": "HCOOH",
    "乙酸": "CH3COOH", "醋酸": "CH3COOH", "ch3cooh": "CH3COOH", "acetic acid": "CH3COOH",
    "甲醛": "H2CO", "hcho": "H2CO", "h2co": "H2CO", "formaldehyde": "H2CO",
    "氢气": "H2", "h2": "H2", "hydrogen": "H2",
    "氧气": "O2", "o2": "O2", "oxygen": "O2",
    "氮气": "N2", "n2": "N2", "nitrogen": "N2",
    "一氧化氮": "NO", "no": "NO", "nitric oxide": "NO",
    "二氧化氮": "NO2", "no2": "NO2",
    "一氧化二氮": "N2O", "n2o": "N2O", "笑气": "N2O",
    "二氧化硫": "SO2", "so2": "SO2",
    "硫化氢": "SH2", "h2s": "SH2", "sh2": "SH2",
    "氰化氢": "HCN", "hcn": "HCN",
    "羟基": "OH", "oh": "OH", "hydroxyl": "OH",
    "甲基": "CH3", "ch3": "CH3", "methyl": "CH3",
    "亚甲基": "CH2", "ch2": "CH2",
    "次甲基": "CH", "ch": "CH",
    "甲氧基": "CH3O", "ch3o": "CH3O", "methoxy": "CH3O",
    "甲硫基": "CH3S", "ch3s": "CH3S",
    "甲硫醇": "CH3SH", "ch3sh": "CH3SH",
    "甲酰基自由基": "HCO", "formyl": "HCO", "cho": "HCO", "醛基": "HCO",
    "羧基": "COOH", "羧基自由基": "COOH", "cooh": "COOH", "carboxyl": "COOH", "hoco": "COOH",
    "occho": "OCCHO", "cocho": "OCCHO", "occho中间体": "OCCHO", "*occho": "OCCHO",
    "过氧化氢": "H2O2", "h2o2": "H2O2", "双氧水": "H2O2",
    "肼": "N2H4", "联氨": "N2H4", "n2h4": "N2H4",
    "吡啶": "C5H5N", "c5h5n": "C5H5N", "pyridine": "C5H5N",
    "丙酮": "CH3COCH3", "ch3coch3": "CH3COCH3", "acetone": "CH3COCH3",
    "乙醛": "CH3CHO", "ch3cho": "CH3CHO", "acetaldehyde": "CH3CHO",
    "乙烷": "C2H6", "c2h6": "C2H6", "ethane": "C2H6",
    "丙烷": "C3H8", "c3h8": "C3H8", "propane": "C3H8",
    "甲胺": "CH3NH2", "ch3nh2": "CH3NH2", "ch5n": "CH3NH2", "methylamine": "CH3NH2",
    "乙腈": "CH3CN", "ch3cn": "CH3CN", "acetonitrile": "CH3CN",
    "二硫化碳": "CS2", "cs2": "CS2",
    "羰基硫": "OCS", "ocs": "OCS",
    "氨基": "NH2", "nh2": "NH2",
    "巯基": "SH", "sh": "SH",
    "甲酰基": "HCO", "hco": "HCO",
    "乙酰基": "CH3CO", "ch3co": "CH3CO",
    "氢": "H", "氢原子": "H", "h": "H", "氧": "O", "氧原子": "O", "o": "O",
    "氮": "N", "氮原子": "N", "n": "N", "碳": "C", "碳原子": "C", "c": "C", "硫": "S", "硫原子": "S", "s": "S",
    "氯": "Cl", "cl": "Cl", "氟": "F", "f": "F", "溴": "Br", "br": "Br", "碘": "I", "i": "I",
    "磷": "P", "p": "P", "硅": "Si", "si": "Si", "硼": "B", "b": "B",
}

# 吸附时优先作为锚定原子（靠近表面）的元素
ANCHOR_PREFERENCES: dict[str, str] = {
    "CO": "C", "CO2": "C", "NO": "N", "NO2": "N", "N2O": "N", "HCN": "C",
    "H2O": "O", "OH": "O", "H2O2": "O", "CH3OH": "O", "C2H5OH": "O", "HCOOH": "O",
    "CH3COOH": "O", "H2CO": "C", "CH3CHO": "C", "CH3COCH3": "C", "HCO": "C", "CH3CO": "C",
    "COOH": "C", "OCCHO": "C",
    "SH": "S", "SH2": "S", "CH3S": "S", "CH3SH": "S", "CS2": "S", "OCS": "S",
    "NH3": "N", "NH2": "N", "N2H4": "N", "CH3NH2": "N", "CH3CN": "N", "C5H5N": "N",
    "O2": "O", "H2": "H", "N2": "N", "CH4": "C", "CH3": "C", "C2H6": "C", "C3H8": "C",
}

# 模板原子顺序按“锚定元素优先在前”设计（如 CO 为 C,O；H2O 为 O,H,H；CH3O 为 O,C,H,H,H）
CACHE_FILE_NAME = "molecule_cache.json"


def library_names() -> list[str]:
    """界面下拉框可选的常用分子/吸附物（均为本地模板，离线可用）。"""
    preferred = [
        "H2O", "CO", "CO2", "CH4", "NH3", "H2", "O2", "N2", "NO", "NO2", "N2O", "SO2", "SH2",
        "C2H4", "C2H2", "C2H6", "C3H8", "C6H6", "CH3OH", "C2H5OH", "HCOOH", "CH3COOH", "H2CO", "CH3", "CH2", "CH3O",
        "OH", "SH", "CH3S", "CH3SH", "H2O2", "CH3NH2", "CH3CN", "N2H4", "C5H5N", "CH3CHO", "CH3COCH3",
        "COOH", "CHO", "OCCHO", "HCN", "CS2", "OCS", "HCO", "CH3CO", "NH2", "H", "O", "N", "C", "S",
    ]
    names = [n for n in preferred if n in TEMPLATES_XYZ or resolve_name(n) in TEMPLATES_XYZ]
    names += [n for n in template_names() if n not in names]
    return names


def resolve_name(query: str) -> str | None:
    """把用户输入解析为本地模板名；单元素（含过渡金属）返回元素符号；未知返回 None。"""
    raw = str(query or "").strip()
    if not raw:
        return None
    for suffix in ("分子", "molecule", "分子结构"):
        if raw.endswith(suffix) and len(raw) > len(suffix):
            raw = raw[: -len(suffix)].strip()
    # 催化文献中常见吸附态记号 *COOH / *CHO / *CO 等：去掉首尾星号后再解析
    raw = raw.strip("*＊").strip()
    if not raw:
        return None
    key = raw.lower().replace(" ", "")
    if key in MOLECULE_ALIASES:
        return MOLECULE_ALIASES[key]
    for name in TEMPLATES_XYZ:
        if name.lower() == key:
            return name
    exact = {n.lower(): n for n in TEMPLATES_XYZ}
    if key in exact:
        return exact[key]
    if raw in atomic_numbers:
        return raw
    return None


def template_formula(name: str) -> str:
    """由模板 XYZ 统计化学式（按元素首次出现顺序）。"""
    xyz = get_template_xyz(name)
    if not xyz:
        return ""
    order: list[str] = []
    counts: dict[str, int] = {}
    for line in xyz.strip().splitlines():
        parts = line.split()
        if not parts:
            continue
        sym = parts[0]
        if sym not in counts:
            order.append(sym)
            counts[sym] = 0
        counts[sym] += 1
    return formula_from_counts(order, [counts[s] for s in order])


def anchor_index(atoms: Atoms, name: str | None = None, anchor: str | int | None = None) -> int:
    """返回吸附锚定原子的索引（模板顺序已尽量把锚定元素放在最前，如 CO 的 C、H2O 的 O）。"""
    symbols = atoms.get_chemical_symbols()
    if isinstance(anchor, (int, np.integer)):
        index = int(anchor)
        if not (0 <= index < len(atoms)):
            raise ValueError(f"锚定原子索引 {index} 超出范围")
        return index
    if isinstance(anchor, str) and anchor.strip():
        element = normalize_symbol(anchor.strip())
        if element in symbols:
            return symbols.index(element)
        raise ValueError(f"分子中不存在锚定元素 {element}")
    preferred = None
    if name:
        resolved = resolve_name(name) or name
        preferred = ANCHOR_PREFERENCES.get(resolved)
        if preferred is None:
            preferred = ANCHOR_PREFERENCES.get(str(name).strip().upper())
        if preferred is None:
            preferred = ANCHOR_PREFERENCES.get(str(name).strip())
    if preferred and preferred in symbols:
        return symbols.index(preferred)
    return 0


def parse_atoms_text(text: str) -> tuple[list[str], list[list[float]]]:
    """解析手动原子坐标文本：支持 XYZ 格式或每行 '符号 x y z'（逗号/空格分隔）。"""
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        raise ValueError("坐标文本为空")
    symbols: list[str] = []
    positions: list[list[float]] = []
    start = 0
    try:
        declared = int(lines[0].split()[0])
        if len(lines) >= declared + 2:
            start = 2
    except (ValueError, IndexError):
        start = 0
    for line in lines[start:]:
        parts = re.split(r"[\s,，;]+", line)
        if len(parts) == 4:
            symbol = parts[0]
        elif len(parts) >= 5 and parts[0].isdigit():
            symbol = parts[1]
            parts = [parts[1], parts[2], parts[3], parts[4]]
        else:
            continue
        try:
            symbol = normalize_symbol(symbol)
            coords = [float(parts[1]), float(parts[2]), float(parts[3])]
        except ValueError:
            continue
        symbols.append(symbol)
        positions.append(coords)
    if not symbols:
        raise ValueError("无法解析坐标文本：每行格式应为「元素 x y z」，例如 C 0.0 0.0 0.0")
    return symbols, positions


def raw_molecule(query: str | None = None, atoms_text: str | None = None) -> tuple[Atoms, str]:
    """构建不带晶胞盒子的裸分子（本地模板 / 单元素 / 手动坐标），返回 (Atoms, 名称)。"""
    if atoms_text and str(atoms_text).strip():
        symbols, positions = parse_atoms_text(atoms_text)
        atoms = Atoms(symbols=symbols, positions=np.asarray(positions, dtype=float))
        return atoms, "custom"
    q = str(query or "").strip()
    if not q:
        raise ValueError("请提供分子名称、化学式或坐标")
    name = resolve_name(q)
    if name is None:
        raise ValueError(
            f"本地模板中没有「{q}」。吸附物可用常见模板（{', '.join(library_names()[:18])} 等）或自定义坐标；"
            "任意分子请使用「构建 → 生成分子」由 LLM 生成（参考 MK-MOLE）。"
        )
    if name in atomic_numbers:
        return Atoms(symbols=[name], positions=[[0.0, 0.0, 0.0]]), name
    xyz = get_template_xyz(name)
    if not xyz:
        raise ValueError(f"缺少模板 {name}")
    symbols: list[str] = []
    positions: list[list[float]] = []
    for line in xyz.strip().splitlines():
        parts = line.split()
        if len(parts) >= 4:
            symbols.append(parts[0])
            positions.append([float(parts[1]), float(parts[2]), float(parts[3])])
    return Atoms(symbols=symbols, positions=np.asarray(positions, dtype=float)), name


def _box_atoms(atoms: Atoms, vacuum: float = 10.0) -> tuple[Atoms, list[float]]:
    vacuum = max(2.0, float(vacuum))
    positions = np.asarray(atoms.positions, dtype=float)
    low = positions.min(axis=0)
    high = positions.max(axis=0)
    lengths = (high - low) + 2.0 * vacuum
    centered = positions - low + vacuum
    boxed = Atoms(symbols=atoms.get_chemical_symbols(), positions=centered, cell=np.diag(lengths), pbc=True)
    return boxed, [round(float(v), 3) for v in lengths]


def build_molecule_local(
    query: str | None = None,
    atoms_text: str | None = None,
    *,
    vacuum: float = 10.0,
    payload: dict[str, Any] | None = None,
) -> tuple[Atoms, dict[str, Any]]:
    """离线/本地模板构建带真空盒的分子（不调用 LLM、不使用 ASE 分子库）。"""
    payload = payload or {}
    if not (atoms_text and str(atoms_text).strip()):
        # 优先用 payload 里的名称 / 分子式 / 英文名推断模板
        for candidate in (payload.get("name"), payload.get("formula"), payload.get("english_name")):
            resolved_candidate = resolve_name(str(candidate)) if candidate else None
            if resolved_candidate and (resolved_candidate in atomic_numbers or resolved_candidate in TEMPLATES_XYZ):
                query = str(candidate)
                break
    atoms, name = raw_molecule(query, atoms_text)
    boxed, lengths = _box_atoms(atoms, vacuum=vacuum)
    formula = template_formula(name) if name in TEMPLATES_XYZ else "".join(dict.fromkeys(atoms.get_chemical_symbols()))
    boxed.info["kind"] = "molecule"
    boxed.info["molecule_name"] = name
    elements = list(dict.fromkeys(atoms.get_chemical_symbols()))
    meta = {
        "name": name, "natoms": len(atoms), "elements": elements, "cell": lengths, "vacuum": float(vacuum),
        "note": "本地模板（离线）", "formula": formula or name, "source": "template",
    }
    return boxed, meta


def build_molecule(
    query: str | None = None,
    atoms_text: str | None = None,
    vacuum: float = 10.0,
    optimize: bool = False,
    llm_cfg: dict[str, Any] | None = None,
    payload: dict[str, Any] | None = None,
    on_event: Callable[[str, str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> tuple[Atoms, dict[str, Any]]:
    """构建带真空盒的孤立分子（兼容旧接口）。

    - atoms_text：手动坐标（优先）；
    - 配置了 LLM：走 MK-MOLE 流程（流式生成 POSCAR → 解析校验 → 居中 → 真空盒）；
    - 未配置 LLM：回退本地模板（仅支持 templates 中的常见分子），未知分子报错提示配置 LLM。
    """
    payload = dict(payload or {})
    if query and not any(payload.get(k) for k in ("formula", "name", "smiles", "molfile", "english_name")):
        payload = query_to_payload(str(query))
    if atoms_text and str(atoms_text).strip():
        atoms, meta = build_molecule_local(query, atoms_text, vacuum=vacuum)
        return atoms, meta
    configured = bool(llm_cfg and llm_cfg.get("base_url") and llm_cfg.get("model"))
    if configured:
        atoms, meta, result, structure = generate_molecule_atoms(
            llm_cfg, payload, vacuum=vacuum, on_event=on_event, is_cancelled=is_cancelled,
        )
        # 让 op_build_molecule 可以展示生成日志
        meta["_generation"] = {"result": result, "structure": structure}
        return atoms, meta
    fallback_query = payload.get("name") or payload.get("formula") or payload.get("smiles") or query
    try:
        return build_molecule_local(str(fallback_query or ""), None, vacuum=vacuum, payload=payload)
    except Exception as exc:
        raise MoleculeGenerationError(
            f"尚未配置 LLM，无法生成「{fallback_query or query}」；离线模式仅支持本地模板中的常见小分子。"
            f"请在「设置 → 模型服务」中配置 LLM 后重试（{exc}）"
        ) from exc


def query_to_payload(query: str) -> dict[str, str]:
    """把简单查询（名称/化学式/SMILES）转成 MK-MOLE 风格输入字典。"""
    text = str(query or "").strip()
    payload = {"formula": "", "name": "", "english_name": "", "cas": "", "description": "", "smiles": "", "molfile": "", "structure_source": ""}
    if not text:
        return payload
    lowered = text.lower()
    if lowered.startswith(("smiles:", "smiles：", "smiles=")):
        payload["smiles"] = text.split(":", 1)[-1].split("：", 1)[-1].split("=", 1)[-1].strip()
        payload["structure_source"] = "SMILES（手填）"
        return payload
    template = resolve_name(text)
    if template and template in TEMPLATES_XYZ:
        payload["name"] = text
        payload["structure_source"] = "名称（本地名称解析）"
        if template.lower() != text.lower():
            payload["english_name"] = template
        payload["formula"] = template_formula(template)
        return payload
    if template and template in atomic_numbers:
        payload["formula"] = template
        payload["name"] = text
        payload["structure_source"] = "元素"
        return payload
    # SMILES 特征字符
    if re.search(r"[=#\[\]\(\)@\\/]", text) or (re.fullmatch(r"[A-Za-z0-9@+\-\[\]\(\)=#$/\\%.]+", text) and any(ch.islower() for ch in text) and not re.fullmatch(r"[A-Za-z]+", text)):
        payload["smiles"] = text
        payload["structure_source"] = "SMILES（手填）"
        return payload
    if parse_formula(text):
        payload["formula"] = normalize_formula(text)
        payload["name"] = normalize_formula(text)
        payload["structure_source"] = "分子式"
        return payload
    payload["name"] = text
    payload["structure_source"] = "名称"
    return payload


# --------------------------------------------------------------------------- #
# CAS 检索（PubChem PUG REST，带本地缓存；网络不可用时给出可读错误）
# --------------------------------------------------------------------------- #
def valid_cas(cas: str) -> bool:
    text = str(cas or "").strip()
    parts = text.split("-")
    if len(parts) != 3 or not all(p.isdigit() for p in parts) or len(parts[1]) != 2:
        return False
    digits = parts[0] + parts[1]
    check = int(parts[2])
    total = sum(int(ch) * (i + 1) for i, ch in enumerate(reversed(digits)))
    return total % 10 == check


def _cache_path():
    from ..paths import DATA_DIR, ensure_dirs

    ensure_dirs()
    return DATA_DIR / CACHE_FILE_NAME


def _load_cache() -> dict[str, Any]:
    path = _cache_path()
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def _save_cache(cache: dict[str, Any]) -> None:
    try:
        _cache_path().write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def cas_lookup(cas: str, timeout: float = 15.0) -> dict[str, Any]:
    """CAS 号 → {name, formula, smiles, ...}（PubChem；结果缓存到 data/molecule_cache.json）。"""
    import httpx

    text = str(cas or "").strip()
    if not valid_cas(text):
        raise ValueError(f"CAS 号格式或校验位不正确：{text}（示例：71-43-2）")
    cache = _load_cache()
    entry = cache.get(text)
    if entry and (time.time() - float(entry.get("_ts") or 0)) < 30 * 86400:
        return {k: v for k, v in entry.items() if k != "_ts"}
    url = (
        "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/"
        f"{text}/property/CanonicalSMILES,IsomericSMILES,MolecularFormula,IUPACName,Title/JSON"
    )
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True) as client:
            response = client.get(url)
        if response.status_code != 200:
            raise ValueError(f"PubChem 未找到 CAS {text}（HTTP {response.status_code}）")
        data = response.json()
        props = ((data.get("PropertyTable") or {}).get("Properties") or [{}])[0]
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"无法连接 PubChem 检索 CAS {text}（当前网络可能不可达）：{type(exc).__name__}") from exc
    result = {
        "cas": text,
        "smiles": props.get("SMILES") or props.get("IsomericSMILES") or props.get("CanonicalSMILES") or "",
        "formula": props.get("MolecularFormula") or "",
        "name": props.get("Title") or props.get("IUPACName") or "",
        "iupac_name": props.get("IUPACName") or "",
        "source": "PubChem",
    }
    cache[text] = {**result, "_ts": time.time()}
    _save_cache(cache)
    return result


def rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """返回把单位向量 source 旋转到 target 的 3×3 旋转矩阵。"""
    a = np.asarray(source, dtype=float)
    b = np.asarray(target, dtype=float)
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return np.eye(3)
    a, b = a / na, b / nb
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-10:
        if c > 0:
            return np.eye(3)
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis = axis / np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))


def euler_matrix(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> np.ndarray:
    """按 X→Y→Z 顺序的旋转矩阵（角度，度）。"""
    rx, ry, rz = math.radians(rx), math.radians(ry), math.radians(rz)
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    mx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    my = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    mz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return mz @ my @ mx


def _bonded_neighbors(relative: np.ndarray, symbols: list[str], anchor: int) -> list[tuple[int, np.ndarray]]:
    """返回与锚定原子成键的邻居 [(索引, 相对向量)]（共价半径判据，与建模/审查一致）。"""
    from ase.data import atomic_numbers, covalent_radii

    anchor_symbol = symbols[anchor]
    if anchor_symbol not in atomic_numbers:
        return []
    anchor_radius = float(covalent_radii[atomic_numbers[anchor_symbol]])
    out: list[tuple[int, np.ndarray]] = []
    for j, symbol in enumerate(symbols):
        if j == anchor or symbol not in atomic_numbers:
            continue
        vector = relative[j]
        distance = float(np.linalg.norm(vector))
        limit = 1.25 * (anchor_radius + float(covalent_radii[atomic_numbers[symbol]]))
        if 0.35 < distance <= limit:
            out.append((j, vector))
    return out


def _inplane_direction(normal: np.ndarray, prefer: np.ndarray | None = None) -> np.ndarray:
    """返回垂直于 normal 的单位向量（优先取 prefer 在表面平面内的投影）。"""
    n = np.asarray(normal, dtype=float)
    candidates: list[np.ndarray] = []
    if prefer is not None:
        candidates.append(np.asarray(prefer, dtype=float))
    candidates.extend([np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])])
    for candidate in candidates:
        projected = candidate - float(candidate @ n) * n
        norm = float(np.linalg.norm(projected))
        if norm > 1e-6:
            return projected / norm
    return np.array([1.0, 0.0, 0.0])


def _local_plane_normal(vectors: list[np.ndarray]) -> np.ndarray | None:
    """由锚定原子指向多个邻居的向量求局部成键平面法向（SVD 最小奇异向量）。"""
    if len(vectors) < 2:
        return None
    units = []
    for vector in vectors:
        norm = float(np.linalg.norm(vector))
        if norm > 1e-9:
            units.append(vector / norm)
    if len(units) < 2:
        return None
    matrix = np.asarray(units, dtype=float)
    try:
        # full_matrices=True：m=2 时 vt 仍为 3×3，最后一行才是同时垂直于两向量的法向
        _, singular, vt = np.linalg.svd(matrix, full_matrices=True)
        if len(units) >= 3:
            if float(singular[2]) > 0.35 * max(float(singular[0]), 1e-9):
                return None  # 三个及以上邻居方向不够共面
        else:
            if float(singular[1]) < 0.15 * max(float(singular[0]), 1e-9):
                return None  # 两个邻居方向近乎共线，无法确定成键平面
        normal = vt[-1]
    except Exception:
        return None
    norm = float(np.linalg.norm(normal))
    return normal / norm if norm > 1e-9 else None


def _unique_heavy_neighbor_direction(relative: np.ndarray, symbols: list[str], anchor: int) -> np.ndarray | None:
    """锚定原子若仅与一个非氢原子成键，返回指向该重原子的单位向量（用于确定分子主轴）。"""
    heavy = [vector for j, vector in _bonded_neighbors(relative, symbols, anchor) if symbols[j] != "H"]
    if len(heavy) != 1:
        return None
    norm = float(np.linalg.norm(heavy[0]))
    return heavy[0] / norm if norm > 1e-9 else None


def orient_adsorbate(
    molecule: Atoms,
    anchor: int = 0,
    normal: np.ndarray | list[float] = (0.0, 0.0, 1.0),
    mode: str = "auto",
) -> Atoms:
    """把吸附分子转到合适取向：锚定原子位于原点，分子主体沿 +normal 方向伸展。

    auto 模式规则：
      * 同核双原子分子（H2 / O2 / N2 等）：默认侧躺，键轴平行于表面（两原子等高）；
      * 线性分子：端基锚定时主轴沿法向（如 CO 的 C→O 向上）；锚定原子位于分子中间时
        （如 HCN、CO2、C2H2）分子轴平行于表面侧躺，避免另一端原子顶到表面；
      * 平面分子（≥5 原子，如苯、乙烯、甲酸、羧基、OCCHO 等）：分子平面平行于表面（平躺）；
      * 锚定原子连接多个重原子的非平面分子（如丙酮、乙醛的羰基 C，或 COOH 的羧基 C）：
        锚定原子局部成键平面平行于表面（侧躺，避免取代基/氧原子压向表面）；
      * 其他小分子（H2O、NH3、CH3OH、CH3O、CH3SH、CH3NH2 等）：若锚定原子只与一个重原子
        成键且与质心方向大致一致，沿该键轴竖直放置；否则沿锚定原子→质心方向。
    """
    mol = copy_atoms(molecule)
    symbols = mol.get_chemical_symbols()
    n = np.asarray(normal, dtype=float)
    n = n / max(float(np.linalg.norm(n)), 1e-12)
    positions = np.asarray(mol.positions, dtype=float).copy()
    anchor_pos = positions[anchor].copy()
    positions -= anchor_pos
    relative = positions.copy()
    if mode != "native" and len(mol) > 1:
        if len(mol) == 2 and symbols[0] == symbols[1]:
            # 同核双原子（H2/O2/N2）：侧躺平行于表面，避免垂直取向时另一端原子过高
            length = float(np.linalg.norm(relative[1] - relative[0]))
            inplane = _inplane_direction(n)
            positions = np.zeros_like(relative)
            other = 1 if int(anchor) == 0 else 0
            positions[other] = inplane * length
            return Atoms(symbols=symbols, positions=positions, cell=np.eye(3) * 30.0, pbc=False)
        centroid = relative.mean(axis=0)
        centered = relative - centroid
        cov = centered.T @ centered / len(relative)
        eigvals, eigvecs = np.linalg.eigh(cov)
        extents = np.sqrt(np.maximum(eigvals, 0.0)) * 2.0
        order = np.argsort(extents)
        smallest, middle, largest = float(extents[order[0]]), float(extents[order[1]]), float(extents[order[2]])
        neighbors = _bonded_neighbors(relative, symbols, anchor)
        if middle < 0.35 and largest > 0.8:
            # 线性分子
            axis = eigvecs[:, order[2]]
            proj = relative @ axis
            interior = bool(np.any(proj > 0.35) and np.any(proj < -0.35))
            if interior:
                # 锚定原子在分子链中间（HCN / CO2 / C2H2 等）：分子轴侧躺平行于表面
                target = _inplane_direction(n, axis)
                rot = rotation_between(axis, target)
            else:
                # 端基锚定（CO / OH / N2O / CS2 等）：分子轴沿表面法向
                if float(proj.sum()) < 0:
                    axis = -axis
                rot = rotation_between(axis, n)
            positions = relative @ rot.T
        elif len(mol) >= 5 and smallest < 0.45 and largest > 1.2:
            # 平面分子（苯、乙烯、甲酸、羧基、OCCHO 等 ≥5 原子）：平面法向对齐法向（平躺）
            plane_normal = eigvecs[:, order[0]]
            rot = rotation_between(plane_normal, n)
            positions = relative @ rot.T
        elif len(mol) >= 4 and sum(1 for j, _ in neighbors if symbols[j] != "H") >= 2:
            # 锚定原子连接多个重原子（如羰基/羧基 C 连 O 与碳取代基）：局部成键平面平躺
            local_normal = _local_plane_normal([v for j, v in neighbors if symbols[j] != "H"])
            if local_normal is not None:
                rot = rotation_between(local_normal, n)
                positions = relative @ rot.T
            else:
                direction = centroid
                if float(np.linalg.norm(direction)) > 0.25:
                    rot = rotation_between(direction, n)
                    positions = relative @ rot.T
        else:
            direction = centroid
            if float(np.linalg.norm(direction)) > 0.25:
                # 小分子/三维分子：锚定原子→质心方向对齐法向；若只连一个重原子且方向一致则沿键轴
                orient_dir = direction
                heavy_dir = _unique_heavy_neighbor_direction(relative, symbols, anchor)
                if heavy_dir is not None:
                    dir_unit = direction / float(np.linalg.norm(direction))
                    if float(dir_unit @ heavy_dir) > 0.75:  # 夹角 < ~41°
                        orient_dir = heavy_dir
                rot = rotation_between(orient_dir, n)
                positions = relative @ rot.T
    result = Atoms(symbols=symbols, positions=positions, cell=np.eye(3) * 30.0, pbc=False)
    return result
