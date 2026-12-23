"""显式水盒子（explicit_solvation）构建 —— 纯结构生成，不做任何能量计算。

在给定晶胞（a/b/c + α/β/γ）内均匀铺放刚性的水分子，支持三种参数模式：
  模式 1：a、b、c + 角度 + 水密度 → 求水分子数目
  模式 2：a、b、c + 角度 + 水分子数目 → 求水密度
  模式 3：a、b + 角度 + 水分子数目 + 水密度 → 反推 c
均匀放置算法：目标间距 d=(V/N)^(1/3)，在 ±2 邻域选格点维数（评分：间距均匀 +
乘积贴近 N，优先乘积 ≥ N 以便随机裁减到精确分子数），格点中心 + 小抖动 + 随机取向
（四元数），跨分子任意原子最小间距 ≥ MIN_INTER_ATOM（PBC 最近距离拒绝采样；取向
全失败时重抽 O 位置再试，仍失败用最分散取向兜底，保证分子数精确）；宽高比极端时
格点 + 均匀随机补齐（排除半径 0.7·d）。

约定：
- 所有函数为纯函数（输入数值 / 返回 pymatgen Structure 或 JSON 安全 dict，非法输入
  抛 ValueError，中文错误消息由 router 转 HTTPException）。
- **不调用 remote_energy.py / chgnet.py / torch** —— 只做结构生成。
"""
from __future__ import annotations

import time
import uuid

import numpy as np

# 刚性水分子几何（O 在原点，H1/H2 在 xy 平面）
WATER_MODELS = {
    "TIP3P": {"oh": 0.9572, "hoh": 104.52},
    "SPC": {"oh": 1.0, "hoh": 109.47},
}
M_WATER = 18.01528   # g/mol
N_AV = 6.02214076e23  # mol⁻¹
# 支持范围
MIN_EDGE = 2.0        # Å
MAX_EDGE = 50.0       # Å（页面约定 a/b/c 最大 50 Å）
MIN_DENSITY = 0.2     # g/cm³（低于常温水密度，稀疏盒）
MAX_DENSITY = 1.4     # g/cm³（高于 1.4 时水分子随机取向无法无重叠放置，不现实）
MAX_MOLECULES = 5000  # 分子数上限（原子数 ≤ 15000；50³ 盒子 @1.0 g/cm³ ≈ 4175）
MIN_INTER_ATOM = 1.0  # Å，跨分子任意原子最小间距


def _water_geometry(model: str) -> np.ndarray:
    """水分子相对坐标（O 在原点）：返回 (3,3) 数组，行 = [O, H1, H2]。"""
    m = WATER_MODELS.get(model, WATER_MODELS["TIP3P"])
    d = float(m["oh"])
    theta = np.radians(float(m["hoh"]))
    return np.array([
        [0.0, 0.0, 0.0],
        [d, 0.0, 0.0],
        [d * np.cos(theta), d * np.sin(theta), 0.0],
    ], dtype=float)


def _random_rotation(rng) -> np.ndarray:
    """均匀随机取向的旋转矩阵（单位四元数）。"""
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=float)


def _min_image_dists(lat, f_new, f_arr) -> np.ndarray:
    """f_new (3,) 到 f_arr (n,3)（均为分数坐标）的 PBC 最近距离数组。"""
    d = np.asarray(f_arr, dtype=float) - np.asarray(f_new, dtype=float)
    d = d - np.round(d)  # minimum image：各分量在 [-0.5, 0.5]
    return np.linalg.norm(lat.get_cartesian_coords(d), axis=1)


def _random_o(lat, placed_os, excl: float, rng, max_attempts: int = 4000):
    """在晶胞内均匀随机采样一个与已放 O 的 PBC 间距 ≥ excl 的位置（分数坐标）。"""
    placed_os = np.asarray(placed_os, dtype=float)
    if placed_os.size == 0:
        return rng.uniform(0.0, 1.0, 3)
    for _ in range(max_attempts):
        f = rng.uniform(0.0, 1.0, 3)
        if _min_image_dists(lat, f, placed_os).min() >= excl:
            return f
    return None


def _place(lat, geo, center, placed_frac, rng, n_tries: int):
    """尝试在 center（分数坐标）附近放置一个水分子。

    随机取向，跨分子任意原子最小间距 ≥ MIN_INTER_ATOM（PBC）。返回
    (ff, min_dist) 成功，或 (None, 0.0) 失败。track_best=True 时即使全部失败，
    也返回历次尝试中最小间距最大的取向（供"绝对兜底"保证分子数精确）。
    """
    best_ff, best_md = None, -1.0
    if len(placed_frac) == 0:
        R = _random_rotation(rng)
        ff = center + lat.get_fractional_coords(np.dot(geo, R.T))
        return ff - np.floor(ff), float("inf"), None, -1.0
    for _ in range(n_tries):
        R = _random_rotation(rng)
        ff = center + lat.get_fractional_coords(np.dot(geo, R.T))
        ff = ff - np.floor(ff)
        delta = placed_frac[None, :, :] - ff[:, None, :]
        delta = delta - np.round(delta)
        md = float(np.linalg.norm(lat.get_cartesian_coords(delta.reshape(-1, 3)), axis=1).min())
        if md >= MIN_INTER_ATOM:
            return ff, md, None, -1.0
        if md > best_md:
            best_md, best_ff = md, ff
    return None, 0.0, best_ff, best_md


def _random_fill(lat, cur, need: int, d: float, rng) -> np.ndarray:
    """在晶胞内均匀随机采样 need 个格点（与 cur 的 PBC 距离 ≥ 0.85d）。

    返回合并后的分数坐标数组（可能不足 need，若过于密集）。
    """
    cur = np.asarray(cur, dtype=float)
    if cur.size == 0:
        cur = np.empty((0, 3))
    max_attempts = max(8000, need * 300)
    added = 0
    n_attempts = 0
    while added < need and n_attempts < max_attempts:
        n_attempts += 1
        f = rng.uniform(0.0, 1.0, 3)
        if len(cur):
            if _min_image_dists(lat, f, cur).min() < 0.85 * d:
                continue
        cur = np.vstack([cur, f])
        added += 1
    return cur


def compute_unknown(mode: int, a, b, c, alpha, beta, gamma, density, n_water) -> dict:
    """三种参数模式：解出未知量（分子数 / 密度 / c）与盒子体积，并做范围校验。

    返回 {volume, n_water, density, a, b, c, alpha, beta, gamma}；非法输入抛
    ValueError（中文消息）。mode 1 未知量为 n_water，mode 2 为 density，
    mode 3 为 c。
    """
    from pymatgen.core import Lattice

    a, b = float(a), float(b)
    c = None if c is None else float(c)
    alpha, beta, gamma = float(alpha), float(beta), float(gamma)
    for name, v in (("a", a), ("b", b)):
        if not (MIN_EDGE <= v <= MAX_EDGE):
            raise ValueError(f"{name} 边长需在 {MIN_EDGE:g}–{MAX_EDGE:g} Å 之间（当前 {v:g}）")
    if c is not None and not (MIN_EDGE <= c <= MAX_EDGE):
        raise ValueError(f"c 边长需在 {MIN_EDGE:g}–{MAX_EDGE:g} Å 之间（当前 {c:g}）")
    for name, v in (("α", alpha), ("β", beta), ("γ", gamma)):
        if not (0 < v < 180):
            raise ValueError(f"角度 {name} 需在 0–180° 之间（当前 {v:g}）")

    def _vol():
        lat = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
        v = float(lat.volume)
        if v <= 1e-8:
            raise ValueError("给定的边长与角度组合无法构成有效晶胞（体积为 0 或负值）")
        return v

    if mode == 1:
        if density is None:
            raise ValueError("模式 1 缺少水密度")
        density = float(density)
        if not (MIN_DENSITY <= density <= MAX_DENSITY):
            raise ValueError(f"水密度需在 {MIN_DENSITY}–{MAX_DENSITY} g/cm³ 之间（当前 {density:g}）")
        V = _vol()
        n = int(round(V * density * N_AV / (M_WATER * 1e24)))
        if n < 1:
            raise ValueError("该盒子体积过小，对应的水分子数为 0，请增大盒子或减小密度")
        if n > MAX_MOLECULES:
            raise ValueError(
                f"密度 {density:g} g/cm³ 对应的水分子数约 {n}，超出支持上限 {MAX_MOLECULES} 个，请减小盒子或降低密度"
            )
        return {"volume": V, "n_water": n, "density": density,
                "a": a, "b": b, "c": c, "alpha": alpha, "beta": beta, "gamma": gamma}

    if mode == 2:
        if n_water is None:
            raise ValueError("模式 2 缺少水分子数目")
        n = int(n_water)
        if not (1 <= n <= MAX_MOLECULES):
            raise ValueError(f"水分子数目需在 1–{MAX_MOLECULES} 之间（当前 {n}）")
        V = _vol()
        density = n * M_WATER * 1e24 / (V * N_AV)
        if not (MIN_DENSITY <= density <= MAX_DENSITY):
            raise ValueError(
                f"该盒子与 {n} 个水分子对应的水密度为 {density:.3f} g/cm³，超出支持范围 "
                f"{MIN_DENSITY}–{MAX_DENSITY} g/cm³，请调整盒子大小或分子数"
            )
        return {"volume": V, "n_water": n, "density": density,
                "a": a, "b": b, "c": c, "alpha": alpha, "beta": beta, "gamma": gamma}

    if mode == 3:
        if density is None or n_water is None:
            raise ValueError("模式 3 缺少水密度或水分子数目")
        density = float(density)
        n = int(n_water)
        if not (MIN_DENSITY <= density <= MAX_DENSITY):
            raise ValueError(f"水密度需在 {MIN_DENSITY}–{MAX_DENSITY} g/cm³ 之间（当前 {density:g}）")
        if not (1 <= n <= MAX_MOLECULES):
            raise ValueError(f"水分子数目需在 1–{MAX_MOLECULES} 之间（当前 {n}）")
        ca, cb, cg = np.cos(np.radians([alpha, beta, gamma]))
        t = np.sqrt(max(0.0, 1 - ca * ca - cb * cb - cg * cg + 2 * ca * cb * cg))
        if t <= 1e-12:
            raise ValueError("给定的角度组合无法构成有效晶胞")
        V = n * M_WATER * 1e24 / (density * N_AV)  # 目标体积
        c_new = V / (a * b * t)
        if not (MIN_EDGE <= c_new <= MAX_EDGE):
            raise ValueError(f"反推的 c = {c_new:.3f} Å 超出支持范围 {MIN_EDGE:g}–{MAX_EDGE:g} Å，请调整分子数或密度")
        return {"volume": V, "n_water": n, "density": density,
                "a": a, "b": b, "c": c_new, "alpha": alpha, "beta": beta, "gamma": gamma}

    raise ValueError("未知的水盒子参数模式")


def build_water_box(a, b, c, alpha, beta, gamma, n_water: int,
                    model: str = "TIP3P", seed=None):
    """在晶胞内均匀放置 n_water 个水分子。

    返回 (struct, actual_n, min_inter_atom, n_fallback)：
    - struct：pymatgen Structure（P1，无对称，原子序 = O,H,H × 分子）
    - actual_n：实际放置的分子数（= n_water，兜底保证）
    - min_inter_atom：跨分子任意原子最小 PBC 间距（Å）
    - n_fallback：使用兜底取向放置的分子数（>0 说明部分分子间距偏紧）
    """
    from pymatgen.core import Element, Lattice, Structure

    lat = Lattice.from_parameters(a, b, c, alpha, beta, gamma)
    V = float(lat.volume)
    geo = _water_geometry(model)
    rng = np.random.default_rng(None if seed is None else int(seed))
    la, lb, lc = lat.lengths

    # 目标间距 → 在 ±2 邻域选格点维数。评分同时考虑「间距均匀」与「乘积贴近 n_water」，
    # 并优先乘积 ≥ n_water（保证用裁减、不用补齐——密度 1.0 附近补不进分子）。
    d = (V / n_water) ** (1.0 / 3.0)
    nx0, ny0, nz0 = max(1, int(round(la / d))), max(1, int(round(lb / d))), max(1, int(round(lc / d)))
    best = None
    for i in range(max(1, nx0 - 2), nx0 + 3):
        for j in range(max(1, ny0 - 2), ny0 + 3):
            for k in range(max(1, nz0 - 2), nz0 + 3):
                prod = i * j * k
                spacing = [la / i, lb / j, lc / k]
                uniform = sum(abs(np.log(s / d)) for s in spacing)   # 间距偏离目标
                overshoot = max(0.0, prod - n_water) / n_water       # 乘积超出量
                undershoot = max(0.0, n_water - prod) / n_water * 2.0  # 乘积不足需补齐，代价更高
                sc = uniform + 0.6 * overshoot + undershoot
                if best is None or sc < best[0]:
                    best = (sc, i, j, k, prod)
    nx, ny, nz, grid_count = best[1], best[2], best[3], best[4]

    if grid_count >= n_water:
        # 格点 + 小抖动 → 随机裁减到恰好 n_water
        frac = np.array(
            [((i + 0.5) / nx, (j + 0.5) / ny, (k + 0.5) / nz)
             for i in range(nx) for j in range(ny) for k in range(nz)],
            dtype=float,
        )
        jit = np.array([0.05 / nx, 0.05 / ny, 0.05 / nz])
        frac = frac + rng.uniform(-jit, jit, frac.shape)
        if len(frac) > n_water:
            drop = rng.choice(len(frac), size=len(frac) - n_water, replace=False)
            frac = np.delete(frac, drop, axis=0)
    else:
        # 宽高比极端（窗口内凑不出 ≥ n_water）：格点 + 均匀随机补齐（排除半径 0.7·d）
        frac = np.array(
            [((i + 0.5) / nx, (j + 0.5) / ny, (k + 0.5) / nz)
             for i in range(nx) for j in range(ny) for k in range(nz)],
            dtype=float,
        )
        if len(frac) < n_water:
            frac = _random_fill(lat, frac, n_water - len(frac), 0.7 * d, rng)

    # 逐分子放置：随机取向 + 跨分子最小间距拒绝采样。取向全失败时，重抽一个与已放
    # O 的间距 ≥ 0.8·d 的位置再试（均匀随机 + 排除）。仍失败则用历次尝试中最小间距
    # 最大的取向兜底放置（保证分子数精确，兜底次数写入摘要）。
    placed_frac = np.empty((0, 3))
    placed_os = np.empty((0, 3))
    mol_fracs = []
    min_seen = float("inf")
    n_fallback = 0
    for f in frac:
        if len(mol_fracs) >= n_water:
            break
        ff, md, best_ff, best_md = _place(lat, geo, f, placed_frac, rng, 80)
        if ff is None:
            for _reloc in range(40):
                cand = f if _reloc == 0 else _random_o(lat, placed_os, 0.8 * d, rng)
                if cand is None:
                    break
                cff, cmd, cbf, cbm = _place(lat, geo, cand, placed_frac, rng, 60)
                if cff is not None:
                    ff, md = cff, cmd
                    break
                if cbf is not None and cbm > best_md:
                    best_ff, best_md = cbf, cbm
        if ff is None and best_ff is not None:
            ff, md = best_ff, best_md
            n_fallback += 1
        if ff is None:
            continue
        mol_fracs.append(ff)
        placed_frac = np.vstack([placed_frac, ff]) if len(placed_frac) else ff
        placed_os = np.vstack([placed_os, ff[0]]) if len(placed_os) else ff[0:1]
        if md < min_seen:
            min_seen = md

    if not mol_fracs:
        raise ValueError("水盒子生成失败：未能放置任何水分子（盒子过密或过小）")

    all_frac = np.vstack(mol_fracs)
    elems = []
    for _ in range(len(mol_fracs)):
        elems += [Element("O"), Element("H"), Element("H")]
    struct = Structure(lat, elems, all_frac)
    # 单分子时 min_seen 保持 inf：归一为 0（无可比较的分子间距），避免 JSON 序列化为 Infinity
    if mol_fracs and min_seen == float("inf"):
        min_seen = 0.0
    min_inter = round(float(min_seen), 4) if mol_fracs else 0.0
    return struct, len(mol_fracs), min_inter, n_fallback


def water_box_summary(mode: int, comp: dict, model: str, atom_count: int,
                      min_inter_atom: float, note: str) -> dict:
    """水盒子结果摘要（JSON 安全）。"""
    return {
        "mode": mode,
        "n_water": comp["n_water"],
        "density": round(float(comp["density"]), 6),
        "volume": round(float(comp["volume"]), 4),
        "a": round(float(comp["a"]), 4),
        "b": round(float(comp["b"]), 4),
        "c": round(float(comp["c"]), 4),
        "alpha": round(float(comp["alpha"]), 4),
        "beta": round(float(comp["beta"]), 4),
        "gamma": round(float(comp["gamma"]), 4),
        "model": model,
        "atom_count": atom_count,
        "min_inter_atom": min_inter_atom,
        "note": note,
    }


def to_cif(struct) -> str:
    """结构 → CIF 文本（CifWriter，保留 site 行序）。"""
    from pymatgen.io.cif import CifWriter

    return str(CifWriter(struct))


def make_result(mode: int, label: str, params: dict, summary: dict, cif: str) -> dict:
    """封装一个水盒子结果记录（id + created_at + summary + cif）。"""
    return {
        "id": uuid.uuid4().hex[:8],
        "mode": mode,
        "label": label,
        "created_at": round(time.time(), 3),
        "params": params,
        "summary": summary,
        "cif": cif,
    }
