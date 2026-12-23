"""本地补充晶体结构数据库（data/ 下的 CoRE-COFs_1242-v7.0 与 Crystal_structures-master）。

用于补充本地 MP-CIF 晶体库与 COD 在线检索之外的常见结构（COF / MOF / 无机晶体等）：
- CoRE-COFs_1242-v7.0：1242 个 COF CIF（`1.cif` … `1242.cif`）+ `ALL-COF-1242.xlsx` 元数据
  （名称、类型、拓扑、文献、密度、孔径、比表面积等）；
- Crystal_structures-master：按材料类别组织的 CIF / VASP / POSCAR 结构集（约 80 个结构文件）。

首次检索时扫描目录并建立索引缓存（`data/local_structure_index.json`），之后按签名增量复用。
仅依赖标准库，读取/转换结构文件由 `app.core.format_convert` / `app.core.io` 完成。
"""
from __future__ import annotations

import json
import re
import shutil
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from ..paths import DATA_DIR

CORE_COF_DIR = "CoRE-COFs_1242-v7.0"
CRYSTAL_DIR = "Crystal_structures-master"
INDEX_VERSION = 3
INDEX_CACHE = DATA_DIR / "local_structure_index.json"

_STRUCT_EXTS = {".cif", ".vasp", ".poscar", ".xyz", ".car", ".arc", ".xsd", ".pdb"}
_STRUCT_NAMES = {"poscar", "contcar", "poscar.vasp", "contcar.vasp"}

# 允许的元素符号（用于从名称中识别化学式/元素）
_ELEMENTS = {
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",
    "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce",
    "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir",
    "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm",
}


def _data_root() -> Path:
    return DATA_DIR


def source_dirs() -> dict[str, Path]:
    root = _data_root()
    return {CORE_COF_DIR: root / CORE_COF_DIR, CRYSTAL_DIR: root / CRYSTAL_DIR}


def _is_structure_file(path: Path) -> bool:
    name_low = path.name.lower()
    if name_low in _STRUCT_NAMES or name_low.startswith(("poscar", "contcar")):
        return True
    return path.suffix.lower() in _STRUCT_EXTS


def _normalize_formula_text(formula: str) -> str:
    text = str(formula or "").strip()
    text = text.replace(" ", "")
    try:
        from pymatgen.core import Composition  # noqa: PLC0415

        if text:
            comp = Composition(text)
            return comp.reduced_formula
    except Exception:
        pass
    return text


def formula_elements(formula: str) -> list[str]:
    """从化学式 / 名称中解析元素符号列表（保持出现顺序）。"""
    found: list[str] = []
    text = str(formula or "")
    for m in re.finditer(r"([A-Z][a-z]?)(\d*\.?\d*)", text):
        sym = m.group(1)
        if sym in _ELEMENTS and sym not in found:
            # 过滤常见英文词片段（如 COF 中的 C/O 会被解析，属于合理化学式歧义）
            found.append(sym)
    return found


def _formula_from_cif_text(text: str) -> str:
    m = re.search(r"_chemical_formula_sum\s+['\"]?([^'\"\n]+)", text)
    if m:
        return _normalize_formula_text(m.group(1))
    m = re.search(r"_chemical_formula_structural\s+['\"]?([^'\"\n]+)", text)
    if m:
        return _normalize_formula_text(m.group(1))
    # 解析 atom_site 环中的 type_symbol 列统计原子数（轻量方式，支持多个 loop_）
    lines = text.splitlines()
    counts: dict[str, int] = {}
    idx = 0
    found = False
    while idx < len(lines):
        s = lines[idx].strip()
        if s.lower().startswith("loop_"):
            headers: list[str] = []
            j = idx + 1
            while j < len(lines):
                h = lines[j].strip()
                if not h or h.startswith("#"):
                    j += 1
                    continue
                if h.startswith("_"):
                    headers.append(h.split()[0].lower())
                    j += 1
                else:
                    break
            if "_atom_site_type_symbol" in headers:
                col = headers.index("_atom_site_type_symbol")
                for data_line in lines[j:]:
                    ds = data_line.strip()
                    if not ds or ds.startswith("#"):
                        continue
                    if ds.startswith("_") or ds.lower().startswith("loop_") or ds.startswith("data_"):
                        break
                    parts = ds.split()
                    if col < len(parts):
                        sym = re.sub(r"[^A-Za-z]", "", parts[col])
                        if sym and sym[0].isupper():
                            if sym in _ELEMENTS:
                                counts[sym] = counts.get(sym, 0) + 1
                            elif len(sym) > 1 and sym[0] + sym[1].lower() in _ELEMENTS:
                                key = sym[0] + sym[1].lower()
                                counts[key] = counts.get(key, 0) + 1
                found = True
                break
            idx = j
            continue
        idx += 1
    if counts:
        try:
            from pymatgen.core import Composition  # noqa: PLC0415

            return Composition(counts).reduced_formula
        except Exception:
            return "".join(f"{k}{v if v > 1 else ''}" for k, v in counts.items())
    return ""


def _parse_cif_meta(path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return meta
    for key, pattern, caster in (
        ("a", r"_cell_length_a\s+([0-9.]+)", float),
        ("b", r"_cell_length_b\s+([0-9.]+)", float),
        ("c", r"_cell_length_c\s+([0-9.]+)", float),
        ("alpha", r"_cell_angle_alpha\s+([0-9.]+)", float),
        ("beta", r"_cell_angle_beta\s+([0-9.]+)", float),
        ("gamma", r"_cell_angle_gamma\s+([0-9.]+)", float),
    ):
        m = re.search(pattern, text)
        if m:
            try:
                meta[key] = caster(m.group(1))
            except Exception:
                pass
    m = re.search(r"_symmetry_space_group_name_H-M\s+['\"]?([^'\"\n]+)", text)
    if m:
        meta["spacegroup"] = m.group(1).strip().strip("'\"")
    formula = _formula_from_cif_text(text)
    if formula:
        meta["formula"] = formula
    return meta


def _parse_vasp_meta(path: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return meta
    if len(lines) >= 7:
        try:
            scale = float(lines[1].split()[0]) or 1.0
            vecs = [[float(x) for x in lines[i].split()[:3]] for i in (2, 3, 4)]
            import math  # noqa: PLC0415

            lengths = []
            for v in vecs:
                lengths.append(round(math.sqrt(sum(x * x for x in v)) * scale, 4))
            if lengths:
                meta["a"], meta["b"], meta["c"] = lengths[:3]
            symbols = lines[5].split()
            counts = [int(x) for x in lines[6].split()[:len(symbols)]]
            if symbols and counts and all(c > 0 for c in counts):
                from pymatgen.core import Composition  # noqa: PLC0415

                formula = Composition(dict(zip(symbols, counts))).reduced_formula
                meta["formula"] = formula
                meta["natoms"] = int(sum(counts))
        except Exception:
            pass
    return meta


def _core_cof_xlsx_meta() -> dict[str, dict[str, Any]]:
    """解析 ALL-COF-1242.xlsx，把 Number（对应 <number>.cif）映射到名称/拓扑/文献/性质。"""
    out: dict[str, dict[str, Any]] = {}
    xlsx = _data_root() / CORE_COF_DIR / "ALL-COF-1242.xlsx"
    if not xlsx.is_file():
        return out
    try:
        with zipfile.ZipFile(xlsx) as z:
            names = set(z.namelist())
            if "xl/sharedStrings.xml" not in names or "xl/worksheets/sheet1.xml" not in names:
                return out
            ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            ss_root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = ["".join(si.itertext()) for si in ss_root.findall("m:si", ns)]
            sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
    except Exception:
        return out
    rows = sheet.findall(".//m:sheetData/m:row", ns)
    headers: list[str] = []
    for r_idx, row in enumerate(rows):
        values: dict[int, str] = {}
        for cell in row.findall("m:c", ns):
            ref = str(cell.get("r") or "")
            col_letters = re.match(r"([A-Z]+)", ref)
            if not col_letters:
                continue
            col = 0
            for ch in col_letters.group(1):
                col = col * 26 + (ord(ch) - ord("A") + 1)
            col -= 1
            v = cell.find("m:v", ns)
            raw = "" if v is None else (v.text or "")
            if cell.get("t") == "s" and raw:
                try:
                    raw = shared[int(raw)]
                except Exception:
                    pass
            elif cell.find("m:is", ns) is not None:
                raw = "".join(cell.find("m:is", ns).itertext())
            values[col] = raw.strip()
        if r_idx == 0:
            max_col = max(values.keys()) if values else -1
            headers = [values.get(i, "") for i in range(max_col + 1)]
            continue
        if not headers:
            continue
        rec = {headers[i]: values.get(i, "") for i in range(len(headers)) if headers[i]}
        num = str(rec.get("Number") or "").strip()
        try:
            num = str(int(float(num)))
        except Exception:
            continue
        out[num] = {
            "input_name": rec.get("Input name") or "",
            "name": rec.get("COF name") or rec.get("Input name") or num,
            "type": rec.get("Type") or "",
            "topology": rec.get("Topology") or "",
            "reference": rec.get("reference") or "",
            "density": rec.get("Density (g/cm3)") or "",
            "pld": rec.get("PLD (Å)") or "",
            "lcd": rec.get("LCD (Å)") or "",
            "sacc_vol": rec.get("Sacc (m2/cm-3)") or "",
            "sacc_g": rec.get("Sacc (m2/g-1)") or "",
            "porosity": rec.get("φ") or rec.get("φ".encode("utf-8").decode("utf-8")) or "",
        }
    return out


def _scan_signature() -> dict[str, Any]:
    sig: dict[str, Any] = {"version": INDEX_VERSION, "sources": {}}
    for name, path in source_dirs().items():
        if not path.is_dir():
            sig["sources"][name] = {"exists": False, "files": 0, "size": 0, "mtime": 0.0}
            continue
        files = 0
        size = 0
        mtime = 0.0
        for p in path.rglob("*"):
            if p.is_file():
                files += 1
                try:
                    st = p.stat()
                    size += st.st_size
                    mtime = max(mtime, st.st_mtime)
                except OSError:
                    pass
        sig["sources"][name] = {"exists": True, "files": files, "size": size, "mtime": round(mtime, 3)}
    return sig


def _build_index() -> list[dict[str, Any]]:
    root = _data_root()
    entries: list[dict[str, Any]] = []
    dirs = source_dirs()

    # ---- CoRE-COFs ----
    core_dir = dirs[CORE_COF_DIR]
    if core_dir.is_dir():
        meta_map = _core_cof_xlsx_meta()
        for path in sorted(core_dir.glob("*.cif"), key=lambda p: (int(p.stem) if p.stem.isdigit() else 10 ** 9, p.name)):
            num = path.stem
            meta = meta_map.get(num, {})
            cif_meta = _parse_cif_meta(path)
            formula = cif_meta.get("formula") or ""
            try:
                st = path.stat()
                size = st.st_size
            except OSError:
                size = 0
            name = meta.get("name") or meta.get("input_name") or f"COF-{num}"
            elements = formula_elements(formula)
            entries.append({
                "id": f"core-cof:{num}",
                "source": CORE_COF_DIR,
                "source_short": "core-cof",
                "rel_path": f"{CORE_COF_DIR}/{path.name}",
                "source_rel": path.name,
                "name": name,
                "aliases": [x for x in (meta.get("input_name"), f"COF-{num}", num) if x],
                "formula": formula,
                "elements": elements,
                "category": meta.get("topology") or meta.get("type") or "COF",
                "topology": meta.get("topology") or "",
                "cof_type": meta.get("type") or "",
                "reference": meta.get("reference") or "",
                "spacegroup": cif_meta.get("spacegroup") or "",
                "cell": [cif_meta.get(k) for k in ("a", "b", "c")],
                "density": meta.get("density") or "",
                "pld": meta.get("pld") or "",
                "lcd": meta.get("lcd") or "",
                "natoms": meta.get("natoms"),
                "format": "cif",
                "size": size,
            })

    # ---- Crystal_structures-master ----
    cs_dir = dirs[CRYSTAL_DIR]
    if cs_dir.is_dir():
        for path in sorted(p for p in cs_dir.rglob("*") if p.is_file() and _is_structure_file(p)):
            rel = path.relative_to(cs_dir).as_posix()
            parts = rel.split("/")
            category = parts[0] if len(parts) > 1 else ""
            subcat = "/".join(parts[1:-1]) if len(parts) > 2 else ""
            suffix = path.suffix.lower()
            if suffix == ".cif":
                meta = _parse_cif_meta(path)
                fmt = "cif"
            elif suffix in _STRUCT_EXTS or path.name.lower() in _STRUCT_NAMES or path.name.lower().startswith(("poscar", "contcar")):
                is_vasp = suffix in (".vasp", ".poscar") or suffix == "" or path.name.lower() in _STRUCT_NAMES or path.name.lower().startswith(("poscar", "contcar"))
                meta = _parse_vasp_meta(path) if is_vasp else {}
                fmt = {"": "poscar", ".vasp": "poscar", ".poscar": "poscar"}.get(suffix, suffix.lstrip(".") or "poscar")
                if is_vasp:
                    fmt = "poscar"
            else:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            stem = path.stem if path.suffix else path.name
            name = stem
            formula = meta.get("formula") or ""
            elements = formula_elements(formula)
            if not elements and category:
                elements = formula_elements(category)
            entries.append({
                "id": f"crystal:{rel}",
                "source": CRYSTAL_DIR,
                "source_short": "crystal-structures",
                "rel_path": f"{CRYSTAL_DIR}/{rel}",
                "source_rel": rel,
                "name": name,
                "aliases": [category, subcat, path.name] if subcat else [category, path.name],
                "formula": formula,
                "elements": elements,
                "category": category,
                "subcategory": subcat,
                "spacegroup": meta.get("spacegroup") or "",
                "cell": [meta.get(k) for k in ("a", "b", "c")],
                "natoms": meta.get("natoms"),
                "format": fmt,
                "size": size,
            })
    return entries


def load_index(refresh: bool = False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """加载本地补充结构索引（带签名缓存）。"""
    sig = _scan_signature()
    if not refresh and INDEX_CACHE.is_file():
        try:
            cached = json.loads(INDEX_CACHE.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("signature") == sig and isinstance(cached.get("entries"), list):
                return cached["entries"], {"signature": sig, "cache_hit": True, "cache_path": str(INDEX_CACHE)}
        except Exception:
            pass
    entries = _build_index()
    info = {"signature": sig, "cache_hit": False, "cache_path": str(INDEX_CACHE)}
    try:
        INDEX_CACHE.parent.mkdir(parents=True, exist_ok=True)
        tmp = INDEX_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps({"signature": sig, "entries": entries}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(INDEX_CACHE)
    except Exception as exc:  # noqa: BLE001
        info["cache_error"] = str(exc)
    return entries, info


def library_info() -> dict[str, Any]:
    """返回本地补充结构数据库概况。"""
    dirs = source_dirs()
    entries, info = load_index()
    by_source: dict[str, dict[str, Any]] = {}
    for name, path in dirs.items():
        subset = [e for e in entries if e.get("source") == name]
        by_source[name] = {
            "path": str(path), "exists": path.is_dir(), "count": len(subset),
            "categories": sorted({str(e.get("category")) for e in subset if e.get("category")})[:20],
            "formats": sorted({str(e.get("format")) for e in subset if e.get("format")}),
        }
    return {
        "ok": bool(entries),
        "data_dir": str(_data_root()),
        "cache_path": str(INDEX_CACHE),
        "cache_hit": bool(info.get("cache_hit")),
        "total": len(entries),
        "sources": by_source,
        "message": (
            f"本地补充结构库：共 {len(entries)} 个结构；"
            + "；".join(f"{k} {v['count']} 个（{'存在' if v['exists'] else '缺少目录'}）" for k, v in by_source.items())
        ),
    }


def search_local(
    query: str = "",
    *,
    source: str = "",
    elements: str | list[str] | None = None,
    formula: str = "",
    category: str = "",
    fmt: str = "",
    limit: int = 20,
    offset: int = 0,
    refresh: bool = False,
) -> dict[str, Any]:
    """本地补充结构库检索：按名称/路径/化学式/拓扑/文献关键词、元素组合、来源、类别、格式筛选。"""
    entries, info = load_index(refresh=refresh)
    q = str(query or "").strip().lower()
    source_key = str(source or "").strip().lower()
    cat_key = str(category or "").strip().lower()
    fmt_key = str(fmt or "").strip().lower()
    if elements:
        if isinstance(elements, str):
            els = [e for e in re.split(r"[\s,，、+\-]+", elements.strip()) if e]
        else:
            els = [str(e) for e in elements if e]
        els = [e[0].upper() + e[1:].lower() if len(e) > 1 else e.upper() for e in els]
    else:
        els = []
    formula_key = str(formula or "").strip().lower().replace(" ", "")
    tokens = [t for t in re.split(r"\s+", q) if t]
    scored: list[tuple[int, dict[str, Any]]] = []
    for e in entries:
        if source_key:
            src_l = str(e.get("source") or "").lower()
            short_l = str(e.get("source_short") or "").lower()
            if source_key not in src_l and source_key not in short_l:
                continue
        if cat_key and cat_key not in str(e.get("category") or "").lower() and cat_key not in str(e.get("subcategory") or "").lower() and cat_key not in str(e.get("topology") or "").lower():
            continue
        if fmt_key and fmt_key != str(e.get("format") or "").lower():
            continue
        if els:
            entry_els = set(e.get("elements") or [])
            if not entry_els:
                entry_els = set(formula_elements(f"{e.get('formula','')} {e.get('name','')}"))
            if not set(els).issubset(entry_els):
                continue
        if formula_key:
            ef = str(e.get("formula") or "").lower().replace(" ", "")
            if formula_key not in ef and formula_key not in str(e.get("name") or "").lower().replace(" ", ""):
                continue
        if tokens:
            hay_name = " ".join(str(x or "") for x in (e.get("name"), e.get("formula"), e.get("topology"), e.get("category"), e.get("subcategory"), e.get("spacegroup"), e.get("reference"))).lower()
            hay_all = " ".join([hay_name, str(e.get("rel_path") or "").lower(), " ".join(str(a or "") for a in (e.get("aliases") or [])).lower()])
            if not all(tok in hay_all for tok in tokens):
                continue
            score = 0
            for tok in tokens:
                if tok == str(e.get("name") or "").lower():
                    score += 100
                elif tok in str(e.get("name") or "").lower():
                    score += 40
                if tok in str(e.get("formula") or "").lower():
                    score += 20
                if tok in str(e.get("rel_path") or "").lower():
                    score += 8
                if tok in str(e.get("source_rel") or "").lower():
                    score += 5
            scored.append((score, e))
        else:
            scored.append((0, e))
    scored.sort(key=lambda x: (-x[0], str(x[1].get("source") or ""), str(x[1].get("source_rel") or "")))
    total = len(scored)
    offset = max(0, int(offset or 0))
    limit = max(1, min(100, int(limit or 20)))
    page = [e for _, e in scored[offset:offset + limit]]
    return {
        "ok": True, "query": query, "total_count": total, "offset": offset, "limit": limit,
        "results": page, "cache_hit": bool(info.get("cache_hit")), "cache_path": info.get("cache_path"),
    }


def find_entry(identifier: str, *, refresh: bool = False) -> dict[str, Any]:
    """按 id / 来源相对路径 / 相对路径 / 唯一名称查找条目。"""
    ident = str(identifier or "").strip().replace("\\", "/")
    if not ident:
        raise ValueError("缺少本地结构标识（可使用 local_structure_search 返回的 id 或路径）")
    entries, _ = load_index(refresh=refresh)
    for e in entries:
        if ident in (e.get("id"), e.get("rel_path"), e.get("source_rel")):
            return e
    ident_low = ident.lower()
    exact_name = [e for e in entries if str(e.get("name") or "").lower() == ident_low]
    if len(exact_name) == 1:
        return exact_name[0]
    if len(exact_name) > 1:
        raise ValueError(f"本地结构名称「{identifier}」匹配多个条目，请使用 id 或路径指定")
    partial = [e for e in entries if ident_low in str(e.get("rel_path") or "").lower() or ident_low in str(e.get("name") or "").lower()]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        raise ValueError(f"本地结构标识「{identifier}」匹配多个条目（如 {', '.join(str(x.get('id')) for x in partial[:5])}），请使用完整 id 或路径")
    raise ValueError(f"未找到本地结构：{identifier}")


def resolve_entry_file(entry: dict[str, Any]) -> Path:
    path = (_data_root() / str(entry.get("rel_path") or "")).resolve()
    data_root = _data_root().resolve()
    try:
        path.relative_to(data_root)
    except ValueError as exc:
        raise ValueError(f"本地结构路径越界：{entry.get('rel_path')}") from exc
    if not path.is_file():
        raise FileNotFoundError(f"本地结构文件不存在：{path}")
    return path


def import_local(identifier: str, workspace: str | Path, *, output: str | Path | None = None, target_format: str | None = None) -> dict[str, Any]:
    """把本地补充结构复制/转换到工作区，返回目标路径与条目信息。"""
    entry = find_entry(str(identifier))
    src = resolve_entry_file(entry)
    ws = Path(workspace).expanduser().resolve()
    ws.mkdir(parents=True, exist_ok=True)
    if output:
        target = Path(str(output).strip().strip('"').strip("'")).expanduser()
        if not target.is_absolute():
            target = ws / target
        target = target.resolve()
        try:
            target.relative_to(ws)
        except ValueError as exc:
            raise ValueError(f"输出路径必须位于工作区内：{target}") from exc
    else:
        sub = "core_cof" if entry.get("source") == CORE_COF_DIR else "crystal_structures"
        # 对 Crystal_structures 保留类别子目录，避免同名文件冲突
        source_rel = str(entry.get("source_rel") or src.name)
        target = (ws / "local_structures" / sub / source_rel).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    from . import format_convert  # noqa: PLC0415

    tf = None
    if target_format:
        tf = format_convert.normalize_format(target_format)
    if tf and tf != str(entry.get("format") or "").lower():
        ext = format_convert.SUPPORTED_FORMATS[tf]["ext"]
        if target.suffix.lower() != ext:
            target = target.with_suffix(ext)
        res = format_convert.convert_structure_file(src, target, output_format=tf)
        converted = True
    else:
        if src.resolve() != target.resolve():
            shutil.copy2(src, target)
        res = {
            "input": str(src), "output": str(target),
            "input_format": entry.get("format"), "output_format": entry.get("format"),
            "natoms": entry.get("natoms"), "formula": entry.get("formula"),
            "cell": entry.get("cell"), "notes": [],
        }
        converted = False
    try:
        rel = str(target.relative_to(ws)).replace("\\", "/")
    except Exception:
        rel = str(target)
    return {"entry": entry, "source_path": str(src), "output_path": str(target), "relative_path": rel,
            "converted": converted, "conversion": res}
