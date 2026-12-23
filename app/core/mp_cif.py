"""Materials Project 本地晶体库（MP-cif-data）检索与 CIF 导出封装（完全离线）。

离线数据库已随本项目准备就绪：``<项目>/data/mp_open_data/mp.db``（约 507 MB SQLite 快照，
约 21 万条材料/结构，快照 2026-09-26；原样拷自 D:\\software\\sc\\MP-cif-data 的本地离线库），
配套检索/导出模块已内置在 ``app/core/mp_cif_lib/``（mp_search.py / mp_formula.py / cif_tools.py /
xrd_tools.py，MIT），因此不依赖外部项目目录是否存在，也**不访问任何在线 Materials Project API**。

数据库定位优先级：
  1. 环境变量 ``CATALYST_MP_CIF_DB`` 直接指定 mp.db 文件路径；
  2. 环境变量 ``CATALYST_MP_CIF_DIR`` 指向的项目目录下 ``data/mp_open_data/mp.db``；
  3. 本项目内置离线库 ``<项目>/data/mp_open_data/mp.db``（默认，离线即用）；
  4. 兼容回退到 ``D:\\software\\sc\\MP-cif-data\\data\\mp_open_data\\mp.db``。
"""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path
from typing import Any

from ..paths import DATA_DIR

DEFAULT_MP_CIF_DIR = r"D:\software\sc\MP-cif-data"
LOCAL_MP_DATA_DIR = DATA_DIR / "mp_open_data"
LOCAL_MP_DB_PATH = LOCAL_MP_DATA_DIR / "mp.db"
LIB_DIR = Path(__file__).resolve().parent / "mp_cif_lib"
MP_CIF_DIR = Path(os.environ.get("CATALYST_MP_CIF_DIR") or DEFAULT_MP_CIF_DIR)


def mp_db_path() -> Path:
    """返回当前可用的离线 mp.db 路径（优先项目内置 data/mp_open_data/mp.db）。"""
    env_db = str(os.environ.get("CATALYST_MP_CIF_DB") or "").strip()
    candidates: list[Path] = []
    if env_db:
        candidates.append(Path(env_db).expanduser())
    if os.environ.get("CATALYST_MP_CIF_DIR"):
        candidates.append(Path(os.environ["CATALYST_MP_CIF_DIR"]).expanduser() / "data" / "mp_open_data" / "mp.db")
    candidates.append(LOCAL_MP_DB_PATH)
    candidates.append(Path(DEFAULT_MP_CIF_DIR) / "data" / "mp_open_data" / "mp.db")
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return LOCAL_MP_DB_PATH


# 兼容旧代码/诊断输出：模块级路径（默认指向实际可用库）
MP_DB_PATH = mp_db_path()


def _ensure_import_path() -> None:
    root = str(LIB_DIR)
    if root not in sys.path:
        sys.path.insert(0, root)


def _modules():
    _ensure_import_path()
    try:
        import cif_tools  # noqa: PLC0415
        import mp_search  # noqa: PLC0415

        return mp_search, cif_tools
    except Exception:
        # 极端情况下回退到外部 MP-cif-data 目录中的模块
        root = str(MP_CIF_DIR)
        if root not in sys.path:
            sys.path.insert(0, root)
        import cif_tools  # noqa: PLC0415
        import mp_search  # noqa: PLC0415

        return mp_search, cif_tools


def db_available() -> bool:
    return mp_db_path().is_file()


def db_missing_message() -> str:
    return (
        f"未找到本地离线 MP 晶体库：{LOCAL_MP_DB_PATH}\n"
        "本功能只使用本地 mp.db（离线），不访问在线 Materials Project API；"
        "请确认 data/mp_open_data/mp.db 存在，或用环境变量 CATALYST_MP_CIF_DB / CATALYST_MP_CIF_DIR 指定离线库位置。"
    )


_LIBRARY_INFO_CACHE: dict[tuple[str, int], dict[str, Any]] = {}


def library_info() -> dict[str, Any]:
    db_path = mp_db_path()
    if not db_path.is_file():
        return {"ok": False, "message": db_missing_message()}
    try:
        cache_key = (str(db_path.resolve()), int(db_path.stat().st_mtime_ns))
    except OSError:
        cache_key = (str(db_path), 0)
    cached = _LIBRARY_INFO_CACHE.get(cache_key)
    if cached is not None:
        return copy.deepcopy(cached)
    mp_search, _ = _modules()
    stats = mp_search.database_stats(db_path)
    snapshot = ""
    for flag in (db_path.parent / "fetch_done.flag", LOCAL_MP_DATA_DIR / "fetch_done.flag"):
        try:
            if flag.is_file():
                snapshot = flag.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[0]
                break
        except Exception:
            continue
    info = {"ok": True, "db": str(db_path), "stats": stats, "snapshot": snapshot, "offline": True,
            "bundled": db_path.resolve() == LOCAL_MP_DB_PATH.resolve() if db_path.exists() else False}
    if len(_LIBRARY_INFO_CACHE) > 4:
        _LIBRARY_INFO_CACHE.clear()
    _LIBRARY_INFO_CACHE[cache_key] = copy.deepcopy(info)
    return info


def search(
    query: str = "", *, mode: str = "auto", size: int = 20, page: int = 1,
    sort: str = "default", filters: dict[str, Any] | None = None,
) -> dict[str, Any]:
    db_path = mp_db_path()
    if not db_path.is_file():
        return {"ok": False, "message": db_missing_message()}
    mp_search, _ = _modules()
    result = mp_search.search(
        db_path, q=str(query or ""), mode=str(mode or "auto"),
        filters=filters or None, page=int(page or 1), size=int(size or 20), sort=str(sort or "default"),
    )
    return {"ok": True, **result}


def _pick_cell(structure, kind: str):
    kind = (kind or "conventional").strip().lower()
    if kind not in ("conventional", "primitive"):
        kind = "conventional"
    try:
        out = structure.to_conventional() if kind == "conventional" else structure.get_primitive_structure()
        return out, kind, False
    except Exception:  # noqa: BLE001
        return structure, "database-record", True


def get_structure(material_id: str, cell: str = "conventional") -> dict[str, Any]:
    """按 MP-ID 读取本地结构记录并转换为指定晶胞（返回 pymatgen Structure 对象，不写文件）。"""
    db_path = mp_db_path()
    if not db_path.is_file():
        return {"ok": False, "message": db_missing_message()}
    mid = str(material_id or "").strip()
    if not mid:
        return {"ok": False, "message": "请提供 material_id（如 mp-149）"}
    mp_search, cif_tools = _modules()
    raw = mp_search.get_structure_bytes(db_path, mid)
    if raw is None:
        return {"ok": False, "message": f"本地晶体库中没有材料 {mid}；请先用 mp_search 确认 MP-ID 是否存在。"}
    record = cif_tools.structure_from_bytes(raw)
    structure, kind, fallback = _pick_cell(record, cell)
    try:
        info = cif_tools.structure_info(structure)
    except Exception:  # noqa: BLE001
        info = {
            "formula": structure.composition.reduced_formula, "atoms": len(structure),
            "lattice": [structure.lattice.a, structure.lattice.b, structure.lattice.c],
            "angles": [structure.lattice.alpha, structure.lattice.beta, structure.lattice.gamma],
            "volume": structure.lattice.volume, "density": structure.density,
        }
    material = mp_search.get_material(db_path, mid) or {}
    return {
        "ok": True, "material_id": mid, "structure": structure, "cell": kind, "cell_fallback": fallback,
        "record_atoms": len(record), "info": info, "material": material,
    }


def structure_to_cif(structure) -> str:
    from pymatgen.io.cif import CifWriter  # noqa: PLC0415

    return str(CifWriter(structure, symprec=None))


def export_cif(
    material_id: str, workspace: str | Path, *, cell: str = "conventional", output: str | None = None,
) -> dict[str, Any]:
    """导出指定 MP-ID 的 CIF 到工作区（默认 <workspace>/mp_cif/<mid>_<conv|prim>.cif）。"""
    data = get_structure(material_id, cell)
    if not data.get("ok"):
        return data
    structure = data["structure"]
    kind = data["cell"]
    tag = {"conventional": "conv", "primitive": "prim"}.get(kind, "rec")
    workspace = Path(workspace)
    if output:
        target = Path(str(output))
        if not target.is_absolute():
            target = workspace / target
        if target.suffix.lower() != ".cif":
            target = target.with_suffix(".cif")
    else:
        target = workspace / "mp_cif" / f"{data['material_id']}_{tag}.cif"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(structure_to_cif(structure), encoding="utf-8")
    try:
        rel = str(target.resolve().relative_to(workspace.resolve())).replace("\\", "/")
    except Exception:
        rel = str(target)
    data = dict(data)
    data.pop("structure", None)
    data["cif_path"] = str(target)
    data["relative_path"] = rel
    data["cif_text"] = structure_to_cif(structure)
    return data


def structure_to_atoms(structure):
    """pymatgen Structure → ASE Atoms（保持晶胞、分数坐标与 PBC）。"""
    from ase import Atoms  # noqa: PLC0415

    symbols = [site.specie.symbol if hasattr(site, "specie") else site.species_string for site in structure]
    lattice = structure.lattice
    cell = [list(lattice.matrix[0]), list(lattice.matrix[1]), list(lattice.matrix[2])]
    fracs = [list(site.frac_coords) for site in structure]
    return Atoms(symbols=symbols, scaled_positions=fracs, cell=cell, pbc=True)


def xrd_pattern(material_id: str | None = None, cif_path: str | None = None, *, cell: str = "conventional",
                wavelength: str = "CuKa", two_theta_min: float = 5.0, two_theta_max: float = 90.0) -> dict[str, Any]:
    _ensure_import_path()
    import xrd_tools  # noqa: PLC0415
    from pymatgen.core import Structure  # noqa: PLC0415

    if cif_path:
        structure = Structure.from_file(str(cif_path))
        source = {"kind": "cif", "cif": str(cif_path)}
    elif material_id:
        data = get_structure(str(material_id), cell)
        if not data.get("ok"):
            return data
        structure = data["structure"]
        source = {"kind": "local-db", "material_id": material_id, "cell": data.get("cell")}
    else:
        return {"ok": False, "message": "请提供 material_id 或 cif_path"}
    pattern = xrd_tools.pattern(structure, wavelength, (float(two_theta_min), float(two_theta_max)))
    return {"ok": True, "xrd": pattern, "source": source}
