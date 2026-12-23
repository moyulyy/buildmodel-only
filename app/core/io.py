"""结构文件读写：POSCAR/CONTCAR（保留 Selective dynamics 固定标记）、CIF、XYZ 等。

内存中的结构统一用 ASE :class:`ase.Atoms` 表示；固定原子用 ASE ``FixAtoms`` 约束保存。
写 POSCAR 时始终按元素首次出现顺序分组（VASP5 格式），并写出 ``F F F`` / ``T T T``。
"""
from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.data import atomic_numbers

ELEMENT_TOKEN = re.compile(r"^([A-Z][a-z]?)(?:[_\-].*|\d*)$")


# --------------------------------------------------------------------------- #
# 固定原子标记
# --------------------------------------------------------------------------- #
def fixed_mask(atoms: Atoms) -> np.ndarray:
    """返回布尔数组：True 表示该原子被固定（F F F）。"""
    mask = np.zeros(len(atoms), dtype=bool)
    for constraint in atoms.constraints:
        if isinstance(constraint, FixAtoms):
            idx = np.asarray(constraint.index, dtype=int).ravel()
            idx = idx[(idx >= 0) & (idx < len(atoms))]
            mask[idx] = True
    return mask


def set_fixed_mask(atoms: Atoms, mask: np.ndarray) -> Atoms:
    """按布尔掩码设置固定原子约束（原地修改并返回 atoms）。"""
    mask = np.asarray(mask, dtype=bool).ravel()
    if len(mask) != len(atoms):
        raise ValueError("固定掩码长度与原子数不一致")
    atoms.set_constraint()
    idx = np.flatnonzero(mask)
    if idx.size:
        atoms.set_constraint(FixAtoms(indices=idx.tolist()))
    return atoms


def clear_constraints(atoms: Atoms) -> Atoms:
    atoms.set_constraint()
    return atoms


def copy_atoms(atoms: Atoms) -> Atoms:
    """复制结构（含约束与 info）。"""
    result = atoms.copy()
    result.info = dict(atoms.info)
    return result


# --------------------------------------------------------------------------- #
# 元素符号规范化
# --------------------------------------------------------------------------- #
def normalize_symbol(token: str) -> str:
    """把 'Cu_pv' / 'Cu1' / 'cu' 之类标签规范为元素符号 'Cu'。"""
    text = str(token).strip()
    if not text:
        raise ValueError("空的元素符号")
    match = ELEMENT_TOKEN.match(text)
    if match:
        symbol = match.group(1)
        if symbol in atomic_numbers:
            return symbol
    guess = text[0].upper() + (text[1].lower() if len(text) > 1 else "")
    if guess in atomic_numbers:
        return guess
    stripped = re.sub(r"[^A-Za-z]", "", text)
    if stripped:
        guess = stripped[0].upper() + (stripped[1].lower() if len(stripped) > 1 else "")
        if guess in atomic_numbers:
            return guess
    raise ValueError(f"无法识别的元素符号：{token}")


# --------------------------------------------------------------------------- #
# POSCAR 解析 / 生成
# --------------------------------------------------------------------------- #
def parse_poscar_text(text: str) -> tuple[Atoms, str]:
    """解析 VASP4/5 POSCAR/CONTCAR 文本，返回 (Atoms, comment)。"""
    lines = text.splitlines()
    if len(lines) < 8:
        raise ValueError("POSCAR 内容过短")
    comment = lines[0].strip()
    scale_tokens = lines[1].split()
    if not scale_tokens:
        raise ValueError("POSCAR 第 2 行缺少缩放因子")
    scales = [float(v) for v in scale_tokens[:3]]
    cell = np.array([[float(x) for x in lines[i].split()[:3]] for i in range(2, 5)], dtype=float)
    if cell.shape != (3, 3):
        raise ValueError("POSCAR 晶格矢量格式错误")
    volume = abs(float(np.linalg.det(cell)))
    if len(scales) == 1:
        factor = scales[0]
        if factor < 0 and volume > 1e-12:
            factor = (abs(factor) / volume) ** (1.0 / 3.0)
        cell = cell * factor
        cart_scale = factor
    else:
        cell = cell * np.array(scales, dtype=float)[:, None]
        cart_scale = 1.0
        factor = 1.0

    idx = 5
    tokens = lines[idx].split()
    symbols: list[str] = []

    def _all_int(values: list[str]) -> bool:
        try:
            [int(v) for v in values]
            return True
        except ValueError:
            return False

    if tokens and not _all_int(tokens):
        symbols = [normalize_symbol(t) for t in tokens]
        idx += 1
        counts = [int(v) for v in lines[idx].split()]
        idx += 1
    else:
        counts = [int(v) for v in tokens]
        idx += 1
        # VASP4：尝试从注释行推断元素（常见 "Cu4" / "Cu O" 形式）
        comment_tokens = re.findall(r"[A-Z][a-z]?", comment)
        unique_comment = []
        for tok in comment_tokens:
            if tok in atomic_numbers and tok not in unique_comment:
                unique_comment.append(tok)
        if len(unique_comment) == len(counts):
            symbols = unique_comment
        else:
            # 最后的兜底：按常见顺序猜测不可靠，直接报错提示转换为 VASP5
            raise ValueError("VASP4 POSCAR 缺少元素行且无法从注释推断元素，请先转换为 VASP5 格式")
    if len(symbols) != len(counts):
        raise ValueError("POSCAR 元素种类行与数量行不匹配")

    selective = False
    if idx < len(lines) and lines[idx].strip().lower().startswith("s"):
        selective = True
        idx += 1
    if idx >= len(lines):
        raise ValueError("POSCAR 缺少坐标模式行（Direct/Cartesian）")
    mode = lines[idx].strip().lower()
    idx += 1
    direct = mode.startswith("d")
    natoms = int(sum(counts))
    species: list[str] = []
    for symbol, count in zip(symbols, counts):
        species.extend([symbol] * count)
    positions: list[list[float]] = []
    fixed: list[bool] = []
    for line_no in range(natoms):
        if idx + line_no >= len(lines):
            raise ValueError(f"POSCAR 原子坐标行不足：需要 {natoms} 行")
        parts = lines[idx + line_no].split()
        if len(parts) < 3:
            raise ValueError(f"POSCAR 第 {idx + line_no + 1} 行坐标格式错误")
        coords = [float(parts[0]), float(parts[1]), float(parts[2])]
        if direct:
            cart = np.asarray(coords, dtype=float) @ cell
        else:
            cart = np.asarray(coords, dtype=float) * cart_scale
        positions.append(cart.tolist())
        if selective and len(parts) >= 6:
            flags = [p.upper() for p in parts[3:6]]
            fixed.append(all(f == "F" for f in flags))
        else:
            fixed.append(False)
    atoms = Atoms(symbols=species, positions=np.asarray(positions, dtype=float), cell=cell, pbc=True)
    if any(fixed):
        set_fixed_mask(atoms, np.asarray(fixed, dtype=bool))
    return atoms, comment


def read_poscar_file(path: str | Path) -> tuple[Atoms, str]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    return parse_poscar_text(text)


def _is_poscar_name(path: Path) -> bool:
    name = path.name.upper()
    if path.suffix.lower() in (".vasp", ".poscar", ".contcar", ".pvcar"):
        return True
    return name.startswith(("POSCAR", "CONTCAR")) and path.suffix.lower() not in (".cif", ".xyz", ".out", ".png")


def formula_counts(symbols: list[str]) -> tuple[list[str], list[int]]:
    order: list[str] = []
    counts: dict[str, int] = {}
    for symbol in symbols:
        if symbol not in counts:
            order.append(symbol)
            counts[symbol] = 0
        counts[symbol] += 1
    return order, [counts[s] for s in order]


def short_formula(symbols: list[str]) -> str:
    order, counts = formula_counts(symbols)
    if not order:
        return ""
    divisor = 0
    for value in counts:
        divisor = math.gcd(divisor, int(value))
    divisor = divisor or 1
    parts = []
    for symbol, count in zip(order, counts):
        reduced = count // divisor
        parts.append(f"{symbol}{reduced if reduced > 1 else ''}")
    return "".join(parts)


def full_formula(symbols: list[str]) -> str:
    order, counts = formula_counts(symbols)
    return "".join(f"{s}{c if c > 1 else ''}" for s, c in zip(order, counts))


def sorted_for_vasp(atoms: Atoms) -> tuple[Atoms, list[int]]:
    """按元素首次出现顺序稳定分组，返回 (重排后的结构, 原索引顺序)。"""
    symbols = atoms.get_chemical_symbols()
    order: list[str] = []
    for symbol in symbols:
        if symbol not in order:
            order.append(symbol)
    buckets: dict[str, list[int]] = {symbol: [] for symbol in order}
    for index, symbol in enumerate(symbols):
        buckets[symbol].append(index)
    permutation: list[int] = []
    for symbol in order:
        permutation.extend(buckets[symbol])
    if permutation == list(range(len(atoms))):
        return atoms.copy(), permutation
    result = atoms[permutation]
    result.set_cell(atoms.cell, scale_atoms=False)
    result.set_pbc(atoms.pbc)
    result.info = dict(atoms.info)
    mask = fixed_mask(atoms)[permutation]
    set_fixed_mask(result, mask)
    return result, permutation


def atoms_to_poscar(atoms: Atoms, comment: str | None = None, wrap: bool = True) -> str:
    """生成 VASP5 POSCAR 文本（带 Selective dynamics）。"""
    ordered, _ = sorted_for_vasp(atoms)
    cell = np.asarray(ordered.cell.array, dtype=float)
    if abs(float(np.linalg.det(cell))) < 1e-8:
        raise ValueError("结构没有有效的 3D 晶胞，无法写出 POSCAR")
    symbols = ordered.get_chemical_symbols()
    order, counts = formula_counts(symbols)
    mask = fixed_mask(ordered)
    frac = np.asarray(ordered.get_scaled_positions(wrap=False), dtype=float)
    if wrap:
        frac = frac - np.floor(frac)
        frac[np.isclose(frac, 1.0, atol=1e-8)] = 0.0
    if comment is None:
        comment = str(ordered.info.get("comment") or f"{short_formula(symbols)} ({len(ordered)} atoms)")
    lines = [comment.strip()[:120] or "structure", "1.0"]
    for row in cell:
        lines.append("  ".join(f"{value:20.12f}" for value in row))
    lines.append("  ".join(order))
    lines.append("  ".join(str(int(c)) for c in counts))
    if mask.any():
        lines.append("Selective dynamics")
    lines.append("Direct")
    for i in range(len(ordered)):
        flag = " F F F" if mask[i] else " T T T"
        lines.append(
            f"  {frac[i, 0]:18.12f}  {frac[i, 1]:18.12f}  {frac[i, 2]:18.12f}{flag if mask.any() else ''}"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- #
# pymatgen / ASE 互转
# --------------------------------------------------------------------------- #
def atoms_to_structure(atoms: Atoms):
    """ASE Atoms → pymatgen Structure（P1，分数坐标不取模）。"""
    from pymatgen.core import Lattice, Structure

    cell = np.asarray(atoms.cell.array, dtype=float)
    if abs(float(np.linalg.det(cell))) < 1e-8:
        raise ValueError("结构没有有效晶胞")
    frac = np.asarray(atoms.get_scaled_positions(wrap=False), dtype=float)
    return Structure(Lattice(cell), list(atoms.get_chemical_symbols()), frac, coords_are_cartesian=False)


def structure_to_atoms(structure, fixed_mask_flags: np.ndarray | None = None) -> Atoms:
    """pymatgen Structure → ASE Atoms。"""
    symbols = [str(site.specie) if hasattr(site, "specie") else str(site.species_string) for site in structure]
    atoms = Atoms(
        symbols=symbols,
        positions=np.asarray(structure.cart_coords, dtype=float),
        cell=np.asarray(structure.lattice.matrix, dtype=float),
        pbc=True,
    )
    if fixed_mask_flags is not None:
        set_fixed_mask(atoms, fixed_mask_flags)
    return atoms


def ensure_cell(atoms: Atoms, padding: float = 5.0) -> Atoms:
    """若结构没有晶胞（如 XYZ 分子），构造一个带真空的正交盒子并居中。"""
    result = copy_atoms(atoms)
    cell = np.asarray(result.cell.array, dtype=float)
    if abs(float(np.linalg.det(cell))) > 1e-6:
        result.set_pbc((True, True, True))
        return result
    positions = np.asarray(result.positions, dtype=float)
    if len(result) == 0:
        result.set_cell(np.eye(3) * 2 * padding)
        return result
    span = positions.max(axis=0) - positions.min(axis=0) + 2.0 * padding
    span = np.maximum(span, 2.0 * padding)
    result.set_cell(np.diag(span))
    result.set_positions(positions - positions.min(axis=0) + padding, apply_constraint=False)
    result.set_pbc((True, True, True))
    return result


# --------------------------------------------------------------------------- #
# 读 / 写
# --------------------------------------------------------------------------- #
def read_structure(path: str | Path) -> tuple[Atoms, dict[str, Any]]:
    """读取任意支持的结构文件，返回 (Atoms, meta)。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"找不到结构文件：{file_path}")
    suffix = file_path.suffix.lower()
    name = file_path.name.upper()
    meta: dict[str, Any] = {"format": suffix.lstrip(".").upper() or "FILE", "comment": ""}
    try:
        if _is_poscar_name(file_path) and not name.startswith("XDATCAR"):
            atoms, comment = read_poscar_file(file_path)
            meta["format"] = "POSCAR"
            meta["comment"] = comment
            return atoms, meta
        if suffix in (".cif", ".mcif"):
            try:
                from pymatgen.io.cif import CifParser

                parser = CifParser(str(file_path))
                structure = parser.parse_structures(primitive=False)[0]
                atoms = structure_to_atoms(structure)
            except Exception:
                from ase.io import read as ase_read

                atoms = ase_read(str(file_path), format="cif")
            meta["format"] = "CIF"
            atoms.set_pbc((True, True, True))
            return atoms, meta
        if suffix == ".xyz" or suffix == ".extxyz":
            from ase.io import read as ase_read

            atoms = ase_read(str(file_path), index=0)
            meta["format"] = "XYZ"
            atoms = ensure_cell(atoms, padding=5.0)
            return atoms, meta
        from ase.io import read as ase_read

        atoms = ase_read(str(file_path), index=0)
        if atoms is None or len(atoms) == 0:
            raise ValueError("文件中没有原子")
        meta["format"] = suffix.lstrip(".").upper() or "ASE"
        return atoms, meta
    except FileNotFoundError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"无法读取结构文件 {file_path.name}：{exc}") from exc


def atoms_to_cif(atoms: Atoms, comment: str | None = None) -> str:
    from pymatgen.io.cif import CifWriter

    structure = atoms_to_structure(atoms)
    text = str(CifWriter(structure, symprec=None))
    if comment:
        text = text.replace("data_", f"# {comment}\ndata_", 1)
    return text


def atoms_to_xyz(atoms: Atoms, comment: str = "") -> str:
    lines = [str(len(atoms)), comment or short_formula(atoms.get_chemical_symbols())]
    for symbol, pos in zip(atoms.get_chemical_symbols(), atoms.get_positions()):
        lines.append(f"{symbol:2s} {pos[0]:16.10f} {pos[1]:16.10f} {pos[2]:16.10f}")
    return "\n".join(lines) + "\n"


def write_structure(atoms: Atoms, path: str | Path, comment: str | None = None) -> Path:
    """按扩展名写出结构文件：POSCAR/.vasp/CONTCAR → POSCAR；.cif → CIF；.xyz → XYZ。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower()
    name = target.name.upper()
    if suffix in (".vasp", ".poscar", ".contcar") or name.startswith(("POSCAR", "CONTCAR")):
        target.write_text(atoms_to_poscar(atoms, comment=comment), encoding="utf-8")
    elif suffix in (".cif", ".mcif"):
        target.write_text(atoms_to_cif(atoms, comment=comment), encoding="utf-8")
    elif suffix in (".xyz", ".extxyz"):
        target.write_text(atoms_to_xyz(atoms, comment=comment or ""), encoding="utf-8")
    else:
        raise ValueError(f"不支持的输出格式：{target.suffix}（支持 POSCAR/.vasp、.cif、.xyz）")
    return target


def detect_structure_suffix(path: str | Path) -> bool:
    """判断文件是否像结构文件（用于文件树过滤）。"""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in (".cif", ".mcif", ".vasp", ".poscar", ".contcar", ".xyz", ".extxyz", ".xsd", ".xsf", ".cell", ".pdb"):
        return True
    return p.name.upper().startswith(("POSCAR", "CONTCAR")) and suffix in ("", ".out", ".txt")
