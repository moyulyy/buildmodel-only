"""吸附构型候选侧车元数据（`.meta.json` / `summary.json`）读取与文档元数据恢复。

`enumerate_adsorption_configurations` 会为每个候选结构写出同名 `.meta.json` 侧车，
并在目录写 `summary.json`。当用户通过 `open_structure` 或 GUI 重新打开候选文件时，
使用本模块把侧车信息恢复为文档的 `adsorbates` 元数据，使 3D 显示、`audit_model`、
`analyze_structure_topology`、`deduplicate_adsorption_configurations` 等仍能识别吸附物。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def load_candidate_meta(path: str | Path) -> dict[str, Any]:
    """读取结构文件对应的侧车元数据；优先同名 `.meta.json`，其次省略扩展名的 `.meta.json`，最后父目录 `summary.json`。"""
    source = Path(path)
    for candidate in (
        source.with_name(source.name + ".meta.json"),
        source.with_suffix(".meta.json"),
    ):
        if candidate.is_file():
            data = _read_json(candidate)
            if data:
                return data
    summary_path = source.parent / "summary.json"
    if summary_path.is_file():
        summary = _read_json(summary_path)
        for item in summary.get("candidates") or []:
            if not isinstance(item, dict):
                continue
            names = {str(item.get("file_name") or ""), Path(str(item.get("file") or "")).name}
            if source.name in names:
                return item
    return {}


def _parse_added_indices(meta: dict[str, Any], natoms: int | None = None) -> list[int]:
    def _filter(values: Any, offset: int) -> list[int]:
        out: set[int] = set()
        for value in values or []:
            try:
                idx = int(value) + offset
            except (TypeError, ValueError):
                continue
            if idx < 0 or (natoms is not None and idx >= natoms):
                continue
            out.add(idx)
        return sorted(out)

    raw = meta.get("added_indices")
    if raw is None:
        raw = meta.get("added_indices_0based")
    if raw is not None:
        return _filter(raw, 0)
    raw = meta.get("adsorbate_indices_1based")
    if raw is None:
        raw = meta.get("adsorbate_indices")
    if raw is not None:
        return _filter(raw, -1)
    return []


def candidate_to_adsorbate_entry(meta: dict[str, Any], natoms: int | None = None) -> dict[str, Any] | None:
    """把候选侧车/摘要条目转为文档 `meta['adsorbates']` 条目（added_indices 0-based）。"""
    if not isinstance(meta, dict) or not meta:
        return None
    added = _parse_added_indices(meta, natoms)
    if not added:
        return None
    labels = [str(x) for x in (meta.get("site_labels") or []) if str(x).strip()]
    fracs = meta.get("site_fracs") or []
    first_frac = fracs[0] if isinstance(fracs, list) and fracs and isinstance(fracs[0], (list, tuple)) else meta.get("site_frac")
    if isinstance(first_frac, (list, tuple)) and len(first_frac) >= 2:
        first_frac = [float(first_frac[0]), float(first_frac[1])]
    else:
        first_frac = None
    elements = [str(x) for x in (meta.get("anchor_elements") or []) if str(x).strip()]
    anchors = list(meta.get("anchor_atoms") or [])
    name = meta.get("species") or meta.get("species_template") or meta.get("adsorbate_formula") or meta.get("formula") or "adsorbate"
    formula = meta.get("adsorbate_formula") or meta.get("formula") or name
    entry: dict[str, Any] = {
        "name": str(name),
        "formula": str(formula),
        "added_indices": added,
        "n_added": len(added),
        "site_label": labels[0] if labels else meta.get("site_label"),
        "site_frac": first_frac,
        "height": meta.get("height"),
        "anchor_element": elements[0] if elements else meta.get("anchor_element"),
        "binding_mode": meta.get("mode") or meta.get("binding_mode"),
        "site_labels": labels or ([str(meta.get("site_label"))] if meta.get("site_label") else []),
        "anchor_elements": elements,
        "anchor_atoms": anchors,
        "candidate_id": meta.get("candidate_id") or meta.get("id"),
        "priority": meta.get("priority"),
        "chemistry_score": meta.get("chemistry_score"),
        "azimuth_deg": meta.get("azimuth_deg"),
        "roll_deg": meta.get("roll_deg"),
    }
    constraints_ok = meta.get("constraints_ok")
    if constraints_ok is not None:
        entry["constraints"] = {"ok": bool(constraints_ok)}
    return entry


def candidate_doc_meta(meta: dict[str, Any], *, fmt: str = "FILE", natoms: int | None = None) -> dict[str, Any]:
    """把候选侧车元数据转换为新文档的 meta 字典（含吸附物元数据）。"""
    base: dict[str, Any] = {"format": fmt}
    entry = candidate_to_adsorbate_entry(meta, natoms=natoms)
    if entry is None:
        return base
    meta_out: dict[str, Any] = {
        **base,
        "kind": "adsorption",
        "adsorbates": [entry],
        "adsorbate": entry,
    }
    for key in ("candidate_id", "binding_mode", "priority", "chemistry_score"):
        if entry.get(key) is not None:
            meta_out[key] = entry.get(key)
    return meta_out
