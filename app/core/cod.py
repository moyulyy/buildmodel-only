"""Crystallography Open Database (COD) 在线检索与 CIF 下载封装（qiserver.ugr.es）。

用于在本地 MP-CIF 晶体库找不到所需结构时，通过 COD 公开检索服务查找并导入 CIF：
- 检索页面：https://qiserver.ugr.es/cod/search.html
- 数据接口：GET https://qiserver.ugr.es/cod/result?<query>&format=json
- CIF 下载：GET https://qiserver.ugr.es/cod/<cod_id>.cif
仅使用 httpx，无其他外部依赖；不访问除 COD 镜像外的站点。
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import httpx

DEFAULT_COD_BASE = "https://qiserver.ugr.es/cod"
COD_BASE = os.environ.get("CATALYST_COD_URL", DEFAULT_COD_BASE).rstrip("/")
_HEADERS = {"User-Agent": "CatalystBuilder-ModellingAssistant/2.1 (+https://github.com/moyulyy/buildmodel-only)"}
_ELEMENT_RE = re.compile(r"^[A-Z][a-z]?$")


def _base() -> str:
    return os.environ.get("CATALYST_COD_URL", DEFAULT_COD_BASE).rstrip("/")


def _clean_formula(value: Any) -> str:
    text = str(value or "").strip()
    text = text.strip("-").strip()
    return " ".join(text.split())


def normalize_record(rec: dict[str, Any]) -> dict[str, Any]:
    """把 COD result JSON 的单条记录规范化为紧凑字段（便于展示与保存会话）。"""
    rec = dict(rec or {})
    cod_id = str(rec.get("file") or rec.get("id") or "").strip()
    formula = _clean_formula(rec.get("formula") or rec.get("calcformula") or "")
    name_candidates = [rec.get("chemname"), rec.get("mineral"), rec.get("commonname")]
    name = next((str(x).strip() for x in name_candidates if x and str(x).strip()), "")
    cell = {}
    for key in ("a", "b", "c", "alpha", "beta", "gamma", "vol", "Z"):
        raw = rec.get(key)
        if raw in (None, ""):
            cell[key] = None
            continue
        try:
            cell[key] = float(raw)
        except (TypeError, ValueError):
            cell[key] = raw
    sg_number = rec.get("sgNumber")
    try:
        sg_number = int(float(sg_number)) if sg_number not in (None, "") else None
    except (TypeError, ValueError):
        sg_number = None
    return {
        "cod_id": cod_id,
        "formula": formula,
        "name": name,
        "title": str(rec.get("title") or "").strip(),
        "spacegroup": str(rec.get("sg") or "").strip(),
        "spacegroup_number": sg_number,
        "cell": cell,
        "year": str(rec.get("year") or "").strip(),
        "journal": str(rec.get("journal") or "").strip(),
        "doi": str(rec.get("doi") or "").strip(),
        "authors": str(rec.get("authors") or "").strip(),
        "method": str(rec.get("method") or "").strip(),
        "status": str(rec.get("status") or "").strip(),
        "r_all": rec.get("Rall"),
        "url": f"{_base()}/{cod_id}.cif" if cod_id else "",
    }


def _formula_candidates(query: str) -> list[str]:
    """生成 COD formula 字段的候选写法（COD 的 Hill 记法通常带空格，如 `O2 Ti`）。"""
    raw = str(query or "").strip()
    candidates: list[str] = []

    def add(text: str) -> None:
        text = " ".join(str(text).split())
        if text and text not in candidates:
            candidates.append(text)

    add(raw)
    try:
        from pymatgen.core import Composition  # noqa: PLC0415

        comp = Composition(raw)
        symbols = list(comp.elements)
        syms = [s.symbol for s in symbols]
        counts = {s.symbol: comp.get_atomic_fraction(s) * comp.num_atoms for s in symbols}
        # 近似整数化（Composition 的 num_atoms 为最小整数比）
        n_atoms = max(1, int(round(comp.num_atoms)))
        int_counts = {s.symbol: int(round(comp.get_atomic_fraction(s) * n_atoms)) for s in symbols}
        if len(set(int_counts.values())) and sum(int_counts.values()) > 0:
            # Hill 顺序：含 C 时 C、H 在前，其余按字母序；不含 C 时全部按字母序
            if "C" in syms:
                ordered = ["C"] + (["H"] if "H" in syms else []) + sorted(s for s in syms if s not in ("C", "H"))
            else:
                ordered = sorted(syms)
            for sep in (" ", ""):
                parts = [f"{sym}{int_counts[sym] if int_counts[sym] > 1 else ''}" for sym in ordered]
                add(sep.join(parts))
    except Exception:
        pass
    return candidates


def _split_elements(text: str) -> list[str]:
    tokens = [t for t in re.split(r"[\s,，、+\-]+", str(text or "").strip()) if t]
    if len(tokens) >= 2 and all(_ELEMENT_RE.match(t) for t in tokens):
        return tokens
    return []


def build_search_params(query: str = "", mode: str = "auto", filters: dict[str, Any] | None = None) -> dict[str, Any]:
    """把查询词/模式/筛选条件转换为 COD result 接口参数（不发起网络请求）。"""
    query = str(query or "").strip()
    mode = str(mode or "auto").strip().lower()
    params: dict[str, Any] = {}
    for key, value in (filters or {}).items():
        if value is not None and value != "":
            params[str(key)] = value
    if not query and mode == "auto":
        if not params:
            raise ValueError("COD 检索需要提供 query（COD ID / 化学式 / 元素组合 / 名称 / 空间群）或 filters")
        return params

    if mode == "auto":
        if re.fullmatch(r"\d{5,9}", query):
            params["id"] = query
        elif re.match(r"^(sg|spacegroup|space_group)\s*[:：]\s*(.+)$", query, re.I):
            params["space_group_number"] = re.match(r"^(?:sg|spacegroup|space_group)\s*[:：]\s*(.+)$", query, re.I).group(1).strip()
        elif re.match(r"^(doi)\s*[:：]\s*(.+)$", query, re.I):
            params["doi"] = re.match(r"^(?:doi)\s*[:：]\s*(.+)$", query, re.I).group(1).strip()
        elif _split_elements(query):
            for i, el in enumerate(_split_elements(query)[:8], start=1):
                params[f"el{i}"] = el
        else:
            # 先按化学式尝试（真正请求时由 search_cod 处理回退到文本检索）
            params["formula"] = query
            params["_auto_text_fallback"] = query  # type: ignore[assignment]
    elif mode == "id":
        params["id"] = query
    elif mode == "formula":
        params["formula"] = query
    elif mode == "element":
        els = _split_elements(query)
        if not els:
            raise ValueError("element 模式需要 1–8 个元素符号（空格/逗号分隔），例如 'Ti O'")
        for i, el in enumerate(els[:8], start=1):
            params[f"el{i}"] = el
    elif mode == "text":
        params["text1"] = query
    elif mode in ("spacegroup", "sg"):
        params["space_group_number"] = query
    elif mode == "doi":
        params["doi"] = query
    elif mode == "journal":
        params["journal"] = query
    elif mode == "year":
        params["year"] = query
    else:
        raise ValueError(f"不支持的 COD 检索模式：{mode}（可用 auto / id / formula / element / text / spacegroup / doi / journal / year）")
    return params


def _request_json(params: dict[str, Any], timeout: float = 25.0) -> list[dict[str, Any]]:
    url = f"{_base()}/result"
    resp = httpx.get(url, params={**params, "format": "json"}, headers=_HEADERS, timeout=timeout, follow_redirects=True)
    if resp.status_code != 200:
        raise RuntimeError(f"COD 检索接口返回 HTTP {resp.status_code}：{resp.text[:160]}")
    text = resp.text.strip()
    if not text:
        return []
    try:
        data = resp.json()
    except Exception as exc:
        raise RuntimeError(f"COD 检索接口返回非 JSON 内容：{text[:160]}") from exc
    if isinstance(data, dict):
        # 某些镜像可能返回 {results: [...]} 或 {"error": ...}
        if isinstance(data.get("results"), list):
            return data["results"]
        if data.get("error"):
            raise RuntimeError(f"COD 检索错误：{data.get('error')}")
        return [data] if data.get("file") else []
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict)]


def search_cod(
    query: str = "",
    *,
    mode: str = "auto",
    size: int = 15,
    page: int = 1,
    filters: dict[str, Any] | None = None,
    sort: str = "",
    timeout: float = 25.0,
) -> dict[str, Any]:
    """检索 COD 数据库；返回 {'ok', 'query', 'mode', 'total_count', 'page', 'total_pages', 'results', 'params', 'notes'}。"""
    query = str(query or "").strip()
    mode = str(mode or "auto").strip().lower()
    size = max(1, min(50, int(size or 15)))
    page = max(1, int(page or 1))
    params = build_search_params(query, mode, filters)
    fallback_text = params.pop("_auto_text_fallback", None)
    notes: list[str] = []
    rows: list[dict[str, Any]] = []
    used_params: dict[str, Any] = {}

    if params.get("formula") and fallback_text:
        raw_formula = str(params["formula"])
        candidates = _formula_candidates(raw_formula)
        for cand in candidates:
            try:
                trial = _request_json({**params, "formula": cand}, timeout=timeout)
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"COD 检索请求失败：{exc}") from exc
            if trial:
                rows = trial
                used_params = {**params, "formula": cand}
                if cand != raw_formula:
                    notes.append(f"化学式已按 COD Hill 记法规范化为 `{cand}`")
                break
        if not rows:
            # 回退到文本检索（标题/名称/化学式关键词）
            text_params = {k: v for k, v in params.items() if k != "formula"}
            text_params["text1"] = fallback_text.split()[0]
            try:
                rows = _request_json(text_params, timeout=timeout)
                used_params = text_params
                notes.append(f"化学式严格匹配无结果，已回退为文本检索「{fallback_text}」")
            except Exception as exc:  # noqa: BLE001
                raise RuntimeError(f"COD 检索请求失败：{exc}") from exc
    else:
        try:
            rows = _request_json(params, timeout=timeout)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"COD 检索请求失败：{exc}") from exc
        used_params = dict(params)

    total = len(rows)
    normalized = [normalize_record(r) for r in rows]
    sort_key = str(sort or "").strip().lower()
    if sort_key in ("id_desc", "id_asc", "year_desc", "year_asc"):
        reverse = sort_key.endswith("_desc")
        if sort_key.startswith("id"):
            normalized.sort(key=lambda x: int(x["cod_id"]) if str(x["cod_id"]).isdigit() else 0, reverse=reverse)
        else:
            normalized.sort(key=lambda x: str(x.get("year") or ""), reverse=reverse)
    total_pages = max(1, (total + size - 1) // size)
    page = min(page, total_pages)
    start = (page - 1) * size
    page_rows = normalized[start:start + size]
    return {
        "ok": True,
        "query": query,
        "mode": mode,
        "params": used_params,
        "total_count": total,
        "page": page,
        "total_pages": total_pages,
        "results": page_rows,
        "notes": notes,
        "source": "COD (Crystallography Open Database, qiserver.ugr.es)",
    }


def fetch_cif(cod_id: str, timeout: float = 25.0) -> str:
    """按 COD ID 下载 CIF 文本并做基本完整性校验。"""
    cod_id = str(cod_id or "").strip()
    if not re.fullmatch(r"\d{4,9}", cod_id):
        raise ValueError(f"无效的 COD ID：{cod_id!r}（应为数字，如 1011029）")
    url = f"{_base()}/{cod_id}.cif"
    resp = httpx.get(url, headers=_HEADERS, timeout=timeout, follow_redirects=True)
    if resp.status_code != 200:
        raise RuntimeError(f"下载 COD {cod_id} CIF 失败：HTTP {resp.status_code}（{url}）")
    text = resp.text
    if "data_" not in text and "_cell_length_a" not in text:
        raise RuntimeError(f"COD {cod_id} 返回内容不是有效 CIF：{text[:120]!r}")
    return text


def library_info(timeout: float = 10.0) -> dict[str, Any]:
    """返回 COD 服务状态（探测 search.html 是否可达）。"""
    base = _base()
    status: dict[str, Any] = {"ok": False, "base_url": base, "search_page": f"{base}/search.html", "message": ""}
    try:
        resp = httpx.get(f"{base}/search.html", headers=_HEADERS, timeout=timeout, follow_redirects=True)
        if resp.status_code == 200 and "COD" in resp.text:
            status["ok"] = True
            status["message"] = f"COD 在线检索服务可用：{base}（{len(resp.text)} 字节搜索页）"
        else:
            status["message"] = f"COD 搜索页返回 HTTP {resp.status_code}"
    except Exception as exc:  # noqa: BLE001
        status["message"] = f"无法连接 COD 服务：{type(exc).__name__}: {exc}"
    return status
