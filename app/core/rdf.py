"""径向分布函数（RDF）计算：支持立方 / 非立方（三斜、六方、单斜等任意）周期晶胞。

采用 ASE `neighbor_list` 在周期性边界条件下按晶胞矢量平移搜索近邻（对任意三斜晶胞同样适用，
不依赖最小镜像近似，可用于评估非晶/液态结构的短程与中程有序）：
    g(r) = V / (N² · 4π r² dr) · 统计得到的壳层内有序原子对数
并给出平均配位数、第一峰/第一谷位置、第一峰配位数以及按元素对的偏径向分布函数（partial RDF）。
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np
from ase import Atoms
from ase.neighborlist import neighbor_list

from . import structure
from .io import full_formula


def _cell_info(atoms: Atoms) -> dict[str, Any]:
    lat = structure.lattice_parameters(atoms)
    return {
        "a": float(lat["a"]), "b": float(lat["b"]), "c": float(lat["c"]),
        "alpha": float(lat["alpha"]), "beta": float(lat["beta"]), "gamma": float(lat["gamma"]),
        "volume": float(abs(np.linalg.det(np.asarray(atoms.cell.array, dtype=float)))),
        "lengths": [float(x) for x in atoms.cell.lengths()],
    }


def _normalize_pairs(pairs: Any, symbols: Sequence[str]) -> list[tuple[str, str]]:
    """规范化 pairs 参数：None/'all'/字符串或列表（如 'Cu-O'、[['Cu','Cu'], ...]）。"""
    present = list(dict.fromkeys(symbols))
    if pairs is None or pairs == "" or pairs is False:
        return []
    if isinstance(pairs, str):
        text = pairs.strip()
        if text.lower() in ("all", "*", "全部", "all_pairs"):
            return [(a, b) for i, a in enumerate(present) for b in present[i:]]
        raw_items = [x for x in text.replace(";", ",").split(",") if x.strip()]
    elif isinstance(pairs, (list, tuple, set)):
        raw_items = list(pairs)
    else:
        raw_items = [pairs]
    out: list[tuple[str, str]] = []
    for item in raw_items:
        if isinstance(item, str):
            parts = [p.strip() for p in item.replace("–", "-").replace("—", "-").replace("/", "-").replace(":", "-").split("-") if p.strip()]
            if len(parts) == 1:
                parts = [parts[0], parts[0]]
            if len(parts) != 2:
                raise ValueError(f"无法解析元素对：{item!r}（示例：'Cu-Cu'、'Cu-O' 或 [['Cu','O']]）")
            a, b = parts[0].capitalize() if len(parts[0]) > 1 else parts[0].upper(), parts[1].capitalize() if len(parts[1]) > 1 else parts[1].upper()
            # 元素符号规范化：首字母大写其余小写（如 CU -> Cu）；单字母直接大写
            a = a[0].upper() + a[1:].lower()
            b = b[0].upper() + b[1:].lower()
            if a not in present or b not in present:
                raise ValueError(f"元素对 {a}-{b} 中有元素不存在于当前结构中（当前元素：{', '.join(present)}）")
            key = (a, b) if a <= b else (b, a)
            if key not in out:
                out.append(key)
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            key = _normalize_pairs(f"{item[0]}-{item[1]}", symbols)[0]
            if key not in out:
                out.append(key)
        else:
            raise ValueError(f"无法解析元素对：{item!r}")
    return out


def _find_peaks(g: np.ndarray, r: np.ndarray) -> tuple[int | None, int | None]:
    """找第一峰（优先第一个局部极大且 g>1.05）与峰后的第一谷。"""
    n = len(g)
    if n < 3:
        return None, None
    peak_idx: int | None = None
    # 跳过过近的 r（小于约 0.6 Å 通常无物理意义）
    for i in range(1, n - 1):
        if r[i] < 0.6:
            continue
        if g[i] >= g[i - 1] and g[i] > g[i + 1] and g[i] > 1.05:
            peak_idx = i
            break
    if peak_idx is None:
        # 回退到全局最大值（r>0.6）
        valid = np.where(r > 0.6)[0]
        if len(valid):
            peak_idx = int(valid[int(np.argmax(g[valid]))])
    if peak_idx is None:
        return None, None
    valley_idx: int | None = None
    for i in range(peak_idx + 1, n - 1):
        if g[i] <= g[i - 1] and g[i] < g[i + 1]:
            valley_idx = i
            break
    if valley_idx is None and peak_idx < n - 1:
        # 单峰下降段：取下降后的最小值
        tail = g[peak_idx:]
        valley_idx = peak_idx + int(np.argmin(tail))
    return peak_idx, valley_idx


def _rdf_metrics(r: np.ndarray, g: np.ndarray, coord: np.ndarray, r_max: float) -> dict[str, Any]:
    peak_idx, valley_idx = _find_peaks(g, r)
    tail_mask = r >= 0.8 * r_max
    tail_vals = g[tail_mask] if np.any(tail_mask) else g[-max(1, len(g) // 5):]
    metrics: dict[str, Any] = {
        "first_peak_r": float(r[peak_idx]) if peak_idx is not None else None,
        "first_peak_g": float(g[peak_idx]) if peak_idx is not None else None,
        "first_minimum_r": float(r[valley_idx]) if valley_idx is not None else None,
        "first_minimum_g": float(g[valley_idx]) if valley_idx is not None else None,
        "coordination_number_first_shell": float(coord[valley_idx]) if valley_idx is not None else None,
        "tail_mean_g": float(np.nanmean(tail_vals)) if len(tail_vals) else None,
        "tail_std_g": float(np.nanstd(tail_vals)) if len(tail_vals) else None,
        "max_g": float(np.nanmax(g)) if len(g) else None,
    }
    return metrics


def compute_rdf(
    atoms: Atoms,
    r_max: float = 8.0,
    dr: float = 0.05,
    *,
    pairs: Any = None,
    partial: bool = False,
) -> dict[str, Any]:
    """计算径向分布函数 g(r) 与配位数，支持任意周期晶胞（立方/正交/六方/单斜/三斜）。

    参数:
      atoms: ASE Atoms（需含有效晶胞且 pbc=True；非周期结构将报错）
      r_max: 截断半径（Å，>0）
      dr: 直方图 bin 宽度（Å，>0）
      pairs: 可选元素对（如 'Cu-O'、['Cu-Cu','Cu-O']、'all'）；给出时额外计算偏 RDF
      partial: 为 True 且未指定 pairs 时计算全部不重复元素对
    返回 dict：r, g_r, coordination, partial{pair: {g_r, coordination, ...}}, metrics, ...。
    """
    if len(atoms) == 0:
        raise ValueError("结构中没有原子")
    if not structure.has_valid_cell(atoms):
        raise ValueError("RDF 需要有效晶胞（三维周期性边界条件）")
    if not bool(np.any(atoms.pbc)):
        raise ValueError("RDF 需要周期性边界条件（pbc=True）")
    r_max = float(r_max)
    dr = float(dr)
    if not (r_max > 0.5):
        raise ValueError(f"r_max 必须大于 0.5 Å（当前 {r_max}）")
    if r_max > 60.0:
        raise ValueError(f"r_max 过大（{r_max} Å，最多 60 Å）")
    if not (0.005 <= dr <= 1.0):
        raise ValueError(f"dr 必须在 0.005–1.0 Å 之间（当前 {dr}）")
    if dr > r_max:
        raise ValueError("dr 不能大于 r_max")
    n_bins = int(math.ceil(r_max / dr))
    edges = np.arange(n_bins + 1, dtype=float) * dr
    r = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    n = len(atoms)
    symbols = list(atoms.get_chemical_symbols())
    info = _cell_info(atoms)
    volume = float(info["volume"])
    if volume <= 1e-9:
        raise ValueError("晶胞体积为 0，无法计算 RDF")
    density = n / volume
    elements = list(dict.fromkeys(symbols))
    counts = {el: symbols.count(el) for el in elements}

    # 周期性近邻搜索（ASE neighbor_list 对三斜晶胞按晶胞平移正确处理，而非仅最小镜像）
    atoms_p = atoms.copy()
    atoms_p.set_pbc(True)
    try:
        idx_i, idx_j, dists = neighbor_list("ijd", atoms_p, r_max)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"周期性近邻搜索失败：{exc}") from exc
    idx_i = np.asarray(idx_i, dtype=np.int64)
    idx_j = np.asarray(idx_j, dtype=np.int64)
    dists = np.asarray(dists, dtype=float)
    valid = (dists > 1e-9) & (dists <= r_max)
    idx_i, idx_j, dists = idx_i[valid], idx_j[valid], dists[valid]

    def _hist_and_g(sel: np.ndarray, norm_factor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        counts_bin, _ = np.histogram(dists[sel], bins=edges)
        # norm_factor 对应 g(r) = counts * V / (N_A*N_B * shell_vol)
        g = counts_bin * norm_factor / np.where(shell_vol > 0, shell_vol, np.inf)
        # 配位数：对 r_max 内有序目标原子数按中心原子数平均（partial 时按中心原子数）
        coord_bins = np.cumsum(counts_bin) / max(1.0, center_count_for_norm)
        return counts_bin, g, coord_bins

    # 总 RDF：V / (N² * shell_vol) * 有序对数
    center_count_for_norm = float(n)
    _, g_total, coord_total = _hist_and_g(np.ones(len(dists), dtype=bool), volume / (float(n) * float(n)))

    # 偏 RDF
    pairs_list = _normalize_pairs(pairs, symbols)
    if partial and not pairs_list:
        pairs_list = [(a, b) for i, a in enumerate(elements) for b in elements[i:]]
    partials: dict[str, dict[str, Any]] = {}
    if pairs_list:
        sym_arr = np.asarray(symbols)
        for a, b in pairs_list:
            sel_a = sym_arr[idx_i] == a
            sel_b = sym_arr[idx_j] == b
            # A→B 的有序对数
            n_ab_ordered = int(np.sum(sel_a & sel_b))
            if a == b:
                norm = volume / (float(counts[a]) * float(counts[a]))
                center_n = float(counts[a])
            else:
                norm = volume / (float(counts[a]) * float(counts[b]))
                center_n = float(counts[a])
            counts_bin, _ = np.histogram(dists[sel_a & sel_b], bins=edges)
            g_ab = counts_bin * norm / np.where(shell_vol > 0, shell_vol, np.inf)
            coord_ab = np.cumsum(counts_bin) / max(1.0, center_n)
            metrics_ab = _rdf_metrics(r, g_ab, coord_ab, r_max)
            partials[f"{a}-{b}"] = {
                "pair": f"{a}-{b}",
                "g_r": [round(float(x), 6) for x in g_ab],
                "coordination": [round(float(x), 6) for x in coord_ab],
                "metrics": metrics_ab,
                "ordered_pair_count": n_ab_ordered,
            }

    metrics = _rdf_metrics(r, g_total, coord_total, r_max)
    # 非晶/晶态辅助诊断指标
    tail_std = metrics.get("tail_std_g")
    tail_mean = metrics.get("tail_mean_g")
    peak_g = metrics.get("first_peak_g")
    diagnostics: list[str] = []
    if peak_g is not None and peak_g > 2.0:
        diagnostics.append(f"第一峰明显（r={metrics['first_peak_r']:.3f} Å, g={metrics['first_peak_g']:.2f}）")
    if tail_std is not None and tail_mean is not None:
        if tail_std < 0.25 and abs(tail_mean - 1.0) < 0.25:
            diagnostics.append(f"长程尾部 g(r) 趋于 1（尾部均值 {tail_mean:.2f}，标准差 {tail_std:.2f}），呈无序/非晶特征")
        elif tail_std >= 0.25:
            diagnostics.append(f"长程尾部仍存在明显振荡（尾部标准差 {tail_std:.2f}），可能保留晶态有序或需要更大模拟盒/充分熔化淬火")

    return {
        "ok": True,
        "n_atoms": n,
        "formula": full_formula(symbols),
        "elements": elements,
        "element_counts": counts,
        "density_atoms_per_A3": density,
        "cell": info,
        "pbc": True,
        "r_max": r_max,
        "dr": dr,
        "n_bins": n_bins,
        "r": [round(float(x), 6) for x in r],
        "g_r": [round(float(x), 6) for x in g_total],
        "coordination": [round(float(x), 6) for x in coord_total],
        "metrics": metrics,
        "partials": partials,
        "diagnostics": diagnostics,
        "pair_count": int(len(dists)),
        "method": "ASE neighbor_list 三维周期性晶胞平移枚举（支持立方/正交/六方/单斜/三斜任意晶胞，不只最小镜像）",
    }
