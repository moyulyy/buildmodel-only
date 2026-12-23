"""晶体结构格式互转：CIF / POSCAR(VASP/CONTCAR) / XSD / CAR(ARC) / XYZ / PDB。

- CIF / POSCAR / XYZ 使用项目内 `app.core.io`（保留 POSCAR Selective dynamics 固定原子标记）；
- XSD（Materials Studio XML）与 CAR/ARC（DMol3）使用 ASE 内置 `xsd` / `dmol-car` / `dmol-arc` 读写器；
- PDB 使用 ASE `proteindatabank` 读写器；
- 读取时自动识别格式与无扩展名文件（POSCAR / CONTCAR 等），并可处理大小写与路径命名差异。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ase import Atoms

from . import io as core_io

SUPPORTED_FORMATS: dict[str, dict[str, Any]] = {
    "cif": {"label": "CIF 晶体学信息文件", "ext": ".cif", "preserves_cell": True, "preserves_fixed": False},
    "poscar": {"label": "VASP POSCAR/CONTCAR", "ext": ".vasp", "preserves_cell": True, "preserves_fixed": True},
    "xsd": {"label": "Materials Studio XSD", "ext": ".xsd", "preserves_cell": True, "preserves_fixed": False},
    "car": {"label": "Materials Studio / DMol3 CAR", "ext": ".car", "preserves_cell": True, "preserves_fixed": False},
    "arc": {"label": "Materials Studio / DMol3 ARC", "ext": ".arc", "preserves_cell": True, "preserves_fixed": False},
    "xyz": {"label": "XYZ 笛卡尔坐标", "ext": ".xyz", "preserves_cell": False, "preserves_fixed": False},
    "pdb": {"label": "PDB 结构文件", "ext": ".pdb", "preserves_cell": True, "preserves_fixed": False},
}

_ALIASES: dict[str, str] = {
    "cif": "cif", "mcif": "cif",
    "poscar": "poscar", "vasp": "poscar", "contcar": "poscar", "vasp5": "poscar", "poscar5": "poscar",
    "xsd": "xsd", "ms-xsd": "xsd",
    "car": "car", "dmol-car": "car", "ms-car": "car",
    "arc": "arc", "dmol-arc": "arc",
    "xyz": "xyz", "pdb": "pdb",
}


def normalize_format(value: str | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower().lstrip(".")
    if not text:
        return None
    if text in _ALIASES:
        return _ALIASES[text]
    if text in ("structure", "json", "cif"):
        return "cif" if text == "cif" else None
    raise ValueError(f"不支持的结构格式：{value}（支持：{', '.join(sorted(set(_ALIASES.values()))) }）")


def detect_format(path: str | Path, fmt: str | None = None) -> str:
    """判断结构文件格式（显式 fmt 优先，其次扩展名/文件名，最后按文件头内容嗅探）。"""
    if fmt:
        norm = normalize_format(fmt)
        if norm:
            return norm
    p = Path(path)
    name_low = p.name.lower()
    suffix = p.suffix.lower()
    if suffix == ".cif":
        return "cif"
    if suffix in (".vasp", ".poscar") or name_low in ("poscar", "contcar") or name_low.startswith(("poscar.", "contcar.", "poscar-", "contcar-")):
        return "poscar"
    if suffix == ".xsd":
        return "xsd"
    if suffix == ".car":
        return "car"
    if suffix == ".arc":
        return "arc"
    if suffix == ".xyz":
        return "xyz"
    if suffix == ".pdb":
        return "pdb"
    # 内容嗅探
    try:
        head = p.read_text(encoding="utf-8", errors="ignore")[:4000]
    except Exception:
        head = ""
    low = head.lower()
    if "!biosym archive" in low:
        return "car"
    if "<xsd" in low or "atomistictreeroot" in low:
        return "xsd"
    if re.search(r"^\s*data_", head, re.M) or "_cell_length_a" in head:
        return "cif"
    if "atom" in low and ("hetatm" in low or "cryst1" in low):
        return "pdb"
    lines = head.splitlines()
    if len(lines) >= 8:
        # POSCAR: 第 2 行是缩放因子，第 3–5 行是三个矢量，第 6 行元素符号，第 7 行数量
        try:
            float(lines[1].split()[0])
            if len(lines[2].split()) >= 3 and len(lines[3].split()) >= 3 and len(lines[4].split()) >= 3:
                return "poscar"
        except Exception:
            pass
        # XYZ: 第一行原子数，第二行注释
        try:
            n = int(lines[0].strip())
            if n > 0 and len(lines) >= n + 2 and len(lines[2].split()) >= 4:
                return "xyz"
        except Exception:
            pass
    return "poscar"


def _ensure_periodic(atoms: Atoms) -> Atoms:
    if atoms is None:
        raise ValueError("未读取到结构")
    lengths = atoms.cell.lengths() if atoms.cell is not None else [0, 0, 0]
    if min(lengths) > 1e-6:
        atoms.set_pbc(True)
    return atoms


def read_structure_any(source: str | Path, fmt: str | None = None) -> tuple[Atoms, dict[str, Any]]:
    """读取任意支持格式的结构文件，返回 (Atoms, 元信息)。"""
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"结构文件不存在：{path}")
    kind = detect_format(path, fmt)
    info: dict[str, Any] = {"format": kind, "path": str(path), "suffix": path.suffix.lower()}
    if kind in ("cif", "poscar", "xyz"):
        try:
            atoms, meta = core_io.read_structure(path)
            info.update({"format": kind, "reader": "app.core.io"})
            return atoms, info
        except Exception:
            # 回退 pymatgen/ase 解析
            pass
    if kind in ("car", "arc", "xsd", "pdb"):
        from ase.io import read as ase_read  # noqa: PLC0415

        ase_fmt = {"car": "dmol-car", "arc": "dmol-arc", "xsd": "xsd", "pdb": "proteindatabank"}[kind]
        atoms = ase_read(str(path), format=ase_fmt)
        atoms = _ensure_periodic(atoms)
        info["reader"] = f"ase:{ase_fmt}"
        return atoms, info
    # 通用回退：ASE 按格式/扩展名读取
    from ase.io import read as ase_read  # noqa: PLC0415

    atoms = ase_read(str(path))
    atoms = _ensure_periodic(atoms)
    info["format"] = kind
    info["reader"] = "ase"
    return atoms, info


def write_structure_any(atoms: Atoms, path: str | Path, fmt: str | None = None, comment: str | None = None) -> Path:
    """把 Atoms 写入指定格式（按显式 fmt 或输出路径扩展名判断格式）。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    kind = detect_format(target, fmt)
    note = comment or "Generated by 建模助手"
    if kind == "cif":
        text = core_io.atoms_to_cif(atoms, comment=note)
        target.write_text(text, encoding="utf-8")
    elif kind == "poscar":
        text = core_io.atoms_to_poscar(atoms, comment=note)
        target.write_text(text, encoding="utf-8")
    elif kind == "xyz":
        text = core_io.atoms_to_xyz(atoms, comment=note)
        target.write_text(text, encoding="utf-8")
    elif kind in ("car", "arc", "xsd", "pdb"):
        from ase.io import write as ase_write  # noqa: PLC0415

        ase_fmt = {"car": "dmol-car", "arc": "dmol-arc", "xsd": "xsd", "pdb": "proteindatabank"}[kind]
        ase_write(str(target), atoms, format=ase_fmt)
    else:
        raise ValueError(f"不支持写入的结构格式：{kind}")
    return target


def convert_structure_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    input_format: str | None = None,
    output_format: str | None = None,
    comment: str | None = None,
) -> dict[str, Any]:
    """在任意支持格式间转换结构文件；返回转换摘要。"""
    src = Path(input_path)
    dst = Path(output_path)
    atoms, meta = read_structure_any(src, input_format)
    src_fmt = meta.get("format") or detect_format(src, input_format)
    dst_fmt = detect_format(dst, output_format)
    if src.resolve() == dst.resolve():
        raise ValueError("输入与输出路径相同；请指定不同的输出文件")
    if dst_fmt == "xyz":
        comment = comment or f"Generated by 建模助手 (converted from {src_fmt})"
    out = write_structure_any(atoms, dst, dst_fmt, comment=comment)
    notes: list[str] = []
    if dst_fmt == "xyz":
        notes.append("XYZ 仅保存元素与笛卡尔坐标，不保留晶胞与固定原子约束")
    if not SUPPORTED_FORMATS[dst_fmt]["preserves_fixed"] and int((core_io.fixed_mask(atoms) if len(atoms) else []).sum()) > 0:
        notes.append(f"{dst_fmt.upper()} 格式不保留 Selective dynamics 固定原子标记")
    return {
        "input": str(src),
        "output": str(out),
        "input_format": src_fmt,
        "output_format": dst_fmt,
        "natoms": len(atoms),
        "formula": core_io.full_formula(atoms.get_chemical_symbols()),
        "cell": [round(float(x), 4) for x in atoms.cell.lengths()] if atoms.cell is not None else [0, 0, 0],
        "fixed_atoms": int(core_io.fixed_mask(atoms).sum()) if len(atoms) else 0,
        "notes": notes,
    }
