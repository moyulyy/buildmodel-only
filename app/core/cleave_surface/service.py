"""Sci-Circle 侧的「构建表面」服务层。

把 :mod:`cleave_surface.domain` 的算法（pymatgen ``SlabGenerator`` + Material
Studio 表面网格 + 正交化自检）组织成工作台直接可用的接口：

* :func:`build_slabs` —— 读体相结构、按 Miller 指数切面，可选枚举全部终端，
  再做面内超胞 / 加帽 / 固定底部层数，返回待写盘的 slab 列表。

本文件只依赖 domain 的公开函数，便于上游 ``cleave-surface`` 更新时只替换
``domain/`` 目录。
"""
from __future__ import annotations

import io
import math
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import write as ase_write

from .domain.core import (
    CleaveError, cap_surface, cleave, has_valid_cell, load_bulk, mesh_info,
)
from .domain.engine import SlabError
from .domain.lattice import (
    LatticeError, orient_atoms, redefine_crystal_preview, reduced_lattice_matrix,
    supercell_crystal, supercell_surface, transform_lattice,
)

# 同一原子层内允许的法向坐标差（Å）；层间距通常 > 1 Å，层内起伏 < 0.3 Å
_LAYER_TOL = 0.35
# 枚举终端时的 Top 扫描步数（覆盖 0 ~ 1 的分数坐标）
_TERMINATION_STEPS = 24
# 计量比不成立时用于微调 Top 的偏移量（Top 落在原子层内部会切出残层，破坏化学计量）
_TOP_NUDGES = (0.01, -0.01, 0.02, -0.02, 0.05, -0.05, 0.1, -0.1, 0.2)


def _as_int_triple(hkl):
    values = [int(v) for v in (hkl if isinstance(hkl, (list, tuple)) else str(hkl).replace(',', ' ').split())]
    if len(values) != 3:
        raise CleaveError('Miller 指数需要 3 个整数，例如 1 1 1')
    if all(v == 0 for v in values):
        raise CleaveError('Miller 指数不能全为 0')
    return tuple(values)


def _surface_normal(atoms: Atoms) -> np.ndarray:
    cell = np.asarray(atoms.cell.array, dtype=float)
    normal = np.cross(cell[0], cell[1])
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        raise CleaveError('slab 晶胞的面内矢量退化，无法确定表面法向')
    return normal / norm


def _normal_coords(atoms: Atoms) -> np.ndarray:
    return np.asarray(atoms.positions, dtype=float) @ _surface_normal(atoms)


def _composition(atoms: Atoms, indices) -> str:
    """把一组原子压成 ``Cu:4 O:2`` 这样的组成字符串（按元素符号排序）。"""
    counts = {}
    for index in indices:
        symbol = atoms[index].symbol
        counts[symbol] = counts.get(symbol, 0) + 1
    if not counts:
        return '-'
    return ' '.join(f'{symbol}:{counts[symbol]}' for symbol in sorted(counts))


def _element_counts(atoms: Atoms) -> dict:
    counts = {}
    for atom in atoms:
        symbol = str(atom.symbol)
        counts[symbol] = counts.get(symbol, 0) + 1
    return counts


def stoichiometry_factor(slab_atoms: Atoms, bulk_atoms: Atoms):
    """slab 组成是否为原胞组成的整数倍；返回倍数 n（n ≥ 1），否则 None。

    表面模型必须保持体相的化学计量比（每个元素都是同一个整数倍），否则
    后续 VASP 计算得到的能量不可比。
    """
    slab_counts = _element_counts(slab_atoms)
    bulk_counts = _element_counts(bulk_atoms)
    if set(slab_counts) != set(bulk_counts):
        return None
    factor = None
    for symbol, count in bulk_counts.items():
        ratio = slab_counts[symbol] / float(count)
        if abs(ratio - round(ratio)) > 1e-9:
            return None
        value = int(round(ratio))
        if value < 1:
            return None
        if factor is None:
            factor = value
        elif factor != value:
            return None
    return factor


def _layer_groups(atoms: Atoms, tol: float = _LAYER_TOL):
    """沿表面法向把原子聚成原子层，返回按 z 从低到高排序的索引分组。"""
    if len(atoms) == 0:
        return []
    positions = _normal_coords(atoms)
    order = np.argsort(positions)
    groups = [[int(order[0])]]
    for index in order[1:]:
        index = int(index)
        if positions[index] - positions[groups[-1][-1]] <= tol:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def _bottom_face(atoms: Atoms) -> str:
    groups = _layer_groups(atoms)
    return _composition(atoms, groups[0]) if groups else '-'


def _top_face(atoms: Atoms) -> str:
    groups = _layer_groups(atoms)
    return _composition(atoms, groups[-1]) if groups else '-'


def _fixed_indices(atoms: Atoms, layers: int):
    if layers <= 0:
        return []
    groups = _layer_groups(atoms)
    picked = []
    for group in groups[:layers]:
        picked.extend(group)
    return sorted(picked)


def _extend_fixed_with_caps(atoms: Atoms, fixed_indices, n_substrate: int):
    """加帽后把键连到已固定基底原子的帽子原子也纳入固定集合（避免底帽单独成层被误固定或漏固定）。"""
    if not fixed_indices or len(atoms) <= n_substrate:
        return sorted(int(i) for i in fixed_indices)
    fixed_set = {int(i) for i in fixed_indices}
    substrate = list(range(n_substrate))
    result = sorted(fixed_set)
    for cap_index in range(n_substrate, len(atoms)):
        try:
            distances = atoms.get_distances(cap_index, substrate, mic=True)
            nearest = substrate[int(np.argmin(distances))]
        except Exception:
            continue
        if nearest in fixed_set and cap_index not in result:
            result.append(cap_index)
    return sorted(result)


def _scan_termination_slabs(bulk: Atoms, indices, thickness: float, vacuum: float,
                            engine: str):
    """按 Top 扫描枚举终端。

    与 ``pymatgen.get_slabs()`` 相比，复用 :func:`cleave` 同一条代码路径，厚度、
    重定基与自检行为完全一致（``get_slabs`` 会少取一层，厚度与按 Top 切对不上）。
    单次切面约 40 ms，24 步足够覆盖常见晶面的终端数量。
    """
    slabs = []
    errors = []
    for step in range(_TERMINATION_STEPS):
        top = step / _TERMINATION_STEPS
        try:
            slabs.append(cleave(bulk, indices, thickness, top=top, vacuum=vacuum, engine=engine))
        except CleaveError as error:
            errors.append(str(error))
    if not slabs:
        raise CleaveError(errors[0] if errors else '没有生成任何 slab')
    return slabs


def _signature(atoms: Atoms):
    """终端去重用的结构签名。

    沿表面法向比较「元素堆叠序列 + 相邻层间距」：整体周期平移不改变层间距，
    因此同一终端在 Top 扫描中产生的平移副本会归并为一个；Top 切掉或增加一层时
    元素序列或层间距变化，保留为不同终端。
    """
    cell = np.round(np.asarray(atoms.cell.array, dtype=float), 3)
    positions = np.asarray(atoms.get_scaled_positions(), dtype=float)
    order = np.argsort(positions[:, 2], kind='stable')
    symbols = tuple(str(atoms[int(index)].symbol) for index in order)
    heights = positions[order][:, 2]
    spacing = tuple(np.round(np.diff(heights), 3)) if len(heights) > 1 else ()
    return (symbols, spacing, tuple(cell.flatten()))


def build_slabs(input_path, hkl, thickness: float = 10.0, vacuum: float = 18.0,
                top: float = 0.0, supercell=(1, 1), cap_element: str | None = None,
                cap_faces=('top', 'bottom'), all_terminations: bool = False,
                fix_layers: int = 0, engine: str = 'ms') -> dict:
    """按 cleave-surface 的语义生成表面 slab。

    参数
    ----
    input_path : str | Path
        体相结构文件（CIF / POSCAR / CONTCAR / XSD / XSF / XYZ）。
    hkl : 三元组或字符串
        Miller 指数。
    thickness : float
        slab 厚度（Å，pymatgen ``min_slab_size``；实际厚度取整数个表面周期）。
    vacuum : float
        真空层厚度（Å）。
    top : float
        顶部切面的位置（单位：晶面周期 = MS 网格的 H）。允许 0~1 之外的任意实数：
        晶体沿法向周期重复，超出部分按周期等价换算（1.35 与 0.35 指同一位置），
        控制暴露的终端；``all_terminations`` 时忽略。
    supercell : (int, int)
        面内 U×V 超胞。
    cap_element : str | None
        加帽元素（如 ``H``），``None`` / 空串表示不加帽。
    all_terminations : bool
        枚举 pymatgen 给出的全部等价终端（默认只按 ``top`` 切一个）。
    fix_layers : int
        固定底部原子层数（写入 POSCAR 的 Selective dynamics）。
    engine : {"ms", "pymatgen"}
        表面网格引擎，``ms`` 为 Material Studio 规则（默认）。

    Returns
    -------
    dict
        ``{'mesh': {...}, 'slabs': [{'atoms', 'thickness', 'top', 'n_atoms',
        'bottom', 'top_face', 'fixed', 'termination'}]}``
    """
    indices = _as_int_triple(hkl)
    thickness = float(thickness)
    vacuum = float(vacuum)
    top = float(top)
    u, v = (int(supercell[0]), int(supercell[1])) if supercell else (1, 1)
    if not math.isfinite(thickness) or thickness <= 0:
        raise CleaveError('厚度必须为正数（Å）')
    if not math.isfinite(vacuum) or vacuum < 0:
        raise CleaveError('真空层厚度不能为负')
    if not math.isfinite(top):
        raise CleaveError('Top 必须是有限数值')
    if u < 1 or v < 1 or u > 10 or v > 10:
        raise CleaveError('面内超胞 U×V 需在 1×1 ~ 10×10 之间')
    if fix_layers < 0:
        raise CleaveError('固定层数不能为负')

    bulk = load_bulk(str(input_path))
    if not has_valid_cell(bulk):
        raise CleaveError('体相结构需要三个线性无关的晶胞矢量')
    if len(bulk) == 0:
        raise CleaveError('体相结构为空')

    info = mesh_info(bulk, indices, engine=engine)

    # 与 cleave() 保持一致：MS 网格下厚度取整数个表面周期（H）的倍数，
    # 否则 get_slabs 与 get_slab 会给出不同层数，枚举与单终端的厚度对不上。
    effective_thickness = thickness
    period = float(info.get('H') or 0.0)
    if engine == 'ms' and info.get('engine') == 'material-studio' and period > 1e-9:
        layers = max(1, int(math.ceil(thickness / period - 1e-9)))
        effective_thickness = layers * period

    auto_top_adjust = None
    prepared = []      # [(atoms, actual_thickness, top_value)]
    if all_terminations:
        scanned = _scan_termination_slabs(bulk, indices, effective_thickness, vacuum, engine)
        for slab, step_top in zip(scanned, [i / _TERMINATION_STEPS for i in range(_TERMINATION_STEPS)]):
            cleave_info = slab.info.get('cleave', {})
            prepared.append((slab, float(cleave_info.get('actual_thickness', thickness)), step_top))
    else:
        slab = cleave(bulk, indices, thickness, top=top, vacuum=vacuum, engine=engine)
        # Top 若恰好切在原子层内部，会带出残缺的一层，破坏原胞计量比。这里保持厚度不变，
        # 微调 Top 到最近的完整层边界（与 Material Studio 一致：Thickness 只决定层数）。
        if not cap_element and stoichiometry_factor(slab, bulk) is None:
            for delta in _TOP_NUDGES:
                candidate_top = (float(top) + delta) % 1.0
                try:
                    candidate = cleave(bulk, indices, thickness, top=candidate_top,
                                       vacuum=vacuum, engine=engine)
                except CleaveError:
                    continue
                if stoichiometry_factor(candidate, bulk) is not None:
                    auto_top_adjust = (float(top), candidate_top)
                    slab = candidate
                    top = candidate_top
                    break
        cleave_info = slab.info.get('cleave', {})
        prepared.append((slab, float(cleave_info.get('actual_thickness', thickness)), top))

    results = []
    seen = set()
    for slab, actual_thickness, top_value in prepared:
        if (u, v) != (1, 1):
            slab = supercell_surface(slab, u, v)
        # 固定层必须在加帽前按基底 slab 判定；加帽后仅把键连到已固定基底原子的帽子原子一并固定
        base_fixed = _fixed_indices(slab, int(fix_layers))
        n_substrate = len(slab)
        if cap_element:
            slab = cap_surface(slab, cap_element, faces=cap_faces)
            fixed_indices = _extend_fixed_with_caps(slab, base_fixed, n_substrate)
        else:
            fixed_indices = base_fixed
        signature = _signature(slab)
        if signature in seen:
            continue
        seen.add(signature)
        bulk_counts = _element_counts(bulk)
        results.append({
            'atoms': slab,
            'thickness': float(actual_thickness),
            'top': float(top_value),
            'n_atoms': len(slab),
            'bottom': _bottom_face(slab),
            'top_face': _top_face(slab),
            'fixed': fixed_indices,
            'termination': _termination_label(slab),
            'counts': _element_counts(slab),
            'bulk_counts': bulk_counts,
            # 加帽会引入额外元素，此时不做计量比判定
            'stoichiometry': None if cap_element else stoichiometry_factor(slab, bulk),
        })

    if not results:
        raise CleaveError('没有生成任何 slab（全部终端判为重复）')

    mesh = {
        'u': [round(float(value), 6) for value in info.get('u', [])],
        'v': [round(float(value), 6) for value in info.get('v', [])],
        'u_text': info.get('u_text') or [],
        'v_text': info.get('v_text') or [],
        'H': float(info.get('H') or 0.0),
        'd': float(info.get('d') or 0.0),
        'engine': info.get('engine') or engine,
        'requested_thickness': thickness,
        'effective_thickness': float(effective_thickness),
    }
    return {'mesh': mesh, 'slabs': results, 'auto_top_adjust': auto_top_adjust}


def _termination_label(atoms: Atoms) -> str:
    return f'{_bottom_face(atoms)} | {_top_face(atoms)}'


def surface_terminations(input_path, hkl, thickness: float = 10.0, vacuum: float = 18.0,
                         engine: str = 'ms', cap_element: str | None = None,
                         cap_faces=('top', 'bottom'), steps: int = 36) -> dict:
    """枚举当前晶面 / 厚度下所有不同的表面终端，返回 Top 候选。

    与等距扫描不同：先按终端签名分组（同一终端因周期平移产生的重复合并），
    再取每组连续区间的中点作为候选 Top，避免恰好切在原子层内部产生残层。
    返回的候选可直接作为前端「Top 终端」下拉的选项。
    """
    indices = _as_int_triple(hkl)
    thickness = float(thickness)
    vacuum = float(vacuum)
    if not math.isfinite(thickness) or thickness <= 0:
        raise CleaveError('厚度必须为正数（Å）')
    if not math.isfinite(vacuum) or vacuum < 0:
        raise CleaveError('真空层厚度不能为负')
    steps = max(8, min(int(steps), 72))

    bulk = load_bulk(str(input_path))
    if not has_valid_cell(bulk):
        raise CleaveError('体相结构需要三个线性无关的晶胞矢量')
    if len(bulk) == 0:
        raise CleaveError('体相结构为空')

    info = mesh_info(bulk, indices, engine=engine)
    period = float(info.get('H') or 0.0)
    effective = thickness
    if engine == 'ms' and info.get('engine') == 'material-studio' and period > 1e-9:
        layers = max(1, int(math.ceil(thickness / period - 1e-9)))
        effective = layers * period

    entries = []
    for step in range(steps):
        top = step / steps
        try:
            slab = cleave(bulk, indices, effective, top=top, vacuum=vacuum, engine=engine)
        except CleaveError:
            continue
        if cap_element:
            slab = cap_surface(slab, cap_element, faces=cap_faces)
        if len(slab) == 0:
            continue
        top_face = _top_face(slab)
        bottom_face = _bottom_face(slab)
        entries.append({
            'top': top,
            # 终端签名按「顶层/底层组成 + 层数」分组：同一终端因周期平移产生的
            # 重复会合并，而顶层组成不同的真实终端保留。
            'sig': (top_face, bottom_face, len(_layer_groups(slab))),
            'top_face': top_face,
            'bottom': bottom_face,
            'termination': _termination_label(slab),
            'n_atoms': len(slab),
            'counts': _element_counts(slab),
            'stoichiometry': None if cap_element else stoichiometry_factor(slab, bulk),
        })

    groups: dict = {}
    for item in entries:
        groups.setdefault(item['sig'], []).append(item)

    candidates = []
    for items in groups.values():
        tops = sorted(item['top'] for item in items)
        ranges = []
        start = prev = tops[0]
        for value in tops[1:]:
            if value - prev <= 1.0 / steps + 1e-9:
                prev = value
            else:
                ranges.append((start, prev))
                start = prev = value
        ranges.append((start, prev))
        start, end = max(ranges, key=lambda pair: pair[1] - pair[0])
        middle = (start + end) / 2.0
        representative = min(items, key=lambda item: abs(item['top'] - middle))
        candidates.append({
            'top': round(middle, 6),
            'top_sample': round(representative['top'], 6),
            'top_face': representative['top_face'],
            'bottom_face': representative['bottom'],
            'termination': representative['termination'],
            'n_atoms': representative['n_atoms'],
            'counts': representative['counts'],
            'stoichiometry': representative['stoichiometry'],
        })

    candidates.sort(key=lambda item: item['top'])
    return {
        'period': round(period, 6),
        'thickness': round(effective, 6),
        'requested_thickness': round(thickness, 6),
        'steps': steps,
        'terminations': candidates,
    }


def build_supercell(input_path, ranges, max_atoms: int = 20000) -> dict:
    """按 A×B×C 整数倍扩胞（Material Studio 的 Supercell）。

    参数
    ----
    input_path : str | Path
        体相结构文件（CIF / POSCAR / CONTCAR / XSD / XSF / XYZ）。
    ranges : (int, int, int)
        a / b / c 三个方向的整数倍数，均需 ≥ 1。
    max_atoms : int
        扩胞后原子数上限，超过时直接报错，避免误操作把内存打满。

    Returns
    -------
    dict
        ``{'atoms', 'ranges', 'source_atoms', 'formula', 'cell'}``
    """
    try:
        triple = tuple(int(float(value)) for value in ranges)
    except (TypeError, ValueError):
        raise CleaveError('扩胞倍数需要三个整数（A B C）') from None
    if len(triple) != 3:
        raise CleaveError('扩胞倍数需要三个整数（A B C）')
    if any(value < 1 for value in triple):
        raise CleaveError('扩胞倍数必须是正整数')
    if any(value > 20 for value in triple):
        raise CleaveError('单个方向的扩胞倍数不能超过 20')

    atoms = load_bulk(str(input_path))
    if not has_valid_cell(atoms):
        raise CleaveError('体相结构需要三个线性无关的晶胞矢量')
    if len(atoms) == 0:
        raise CleaveError('体相结构为空')

    factor = triple[0] * triple[1] * triple[2]
    if len(atoms) * factor > max_atoms:
        raise CleaveError(
            f'扩胞后原子数 {len(atoms) * factor} 超过上限 {max_atoms}，请减小倍数')

    expanded = supercell_crystal(atoms, triple)

    counts = {}
    for atom in atoms:
        symbol = str(atom.symbol)
        counts[symbol] = counts.get(symbol, 0) + 1
    divisor = 0
    for value in counts.values():
        divisor = math.gcd(divisor, int(value))
    divisor = divisor or 1
    formula = ''.join(
        f'{symbol}{counts[symbol] // divisor if counts[symbol] // divisor > 1 else ""}'
        for symbol in sorted(counts)
    )

    return {
        'atoms': expanded,
        'ranges': triple,
        'source_atoms': len(atoms),
        'factor': factor,
        'formula': formula,
        'cell': np.asarray(expanded.cell.array, dtype=float).tolist(),
    }


def redefine_lattice(input_path, matrix, reorient: str = 'none') -> dict:
    """按整数矩阵重定义晶格矢量（Material Studio 的 Redefine Lattice）。

    ``new_cell = M @ old_cell``，``M`` 为 3×3 整数矩阵（行列式 = 体积倍数，
    也决定原子数倍数）。``reorient`` 为 ``'a_along_x'`` 时，重定义后再把结构
    旋转到「a 沿 X、b 在 XY 平面」的标准取向。
    """
    try:
        rows = [list(row) for row in matrix]
    except TypeError:
        raise CleaveError('晶格矢量矩阵需要 3×3 整数') from None
    if len(rows) != 3 or any(len(row) != 3 for row in rows):
        raise CleaveError('晶格矢量矩阵需要 3×3 整数')
    try:
        integer_matrix = [[int(float(value)) for value in row] for row in rows]
    except (TypeError, ValueError):
        raise CleaveError('晶格矢量矩阵的每个分量都必须是整数') from None

    atoms = load_bulk(str(input_path))
    if not has_valid_cell(atoms):
        raise CleaveError('体相结构需要三个线性无关的晶胞矢量')
    if len(atoms) == 0:
        raise CleaveError('结构为空')

    try:
        preview = redefine_crystal_preview(atoms, integer_matrix)
    except LatticeError as error:
        raise CleaveError(str(error)) from error
    if int(preview['factor']) < 1:
        raise CleaveError('该矩阵的行列式为 0，无法作为晶格变换')

    try:
        result = transform_lattice(atoms, integer_matrix)
    except LatticeError as error:
        raise CleaveError(str(error)) from error

    mode = str(reorient or 'none')
    if mode in ('a_along_x', 'v_along_y'):
        try:
            result = orient_atoms(result, mode)
        except LatticeError as error:
            raise CleaveError(str(error)) from error

    counts = _element_counts(atoms)
    divisor = 0
    for value in counts.values():
        divisor = math.gcd(divisor, int(value))
    divisor = divisor or 1
    formula = ''.join(
        f'{symbol}{counts[symbol] // divisor if counts[symbol] // divisor > 1 else ""}'
        for symbol in sorted(counts)
    )

    return {
        'atoms': result,
        'matrix': [row[:] for row in integer_matrix],
        'parameters': preview['parameters'],
        'factor': int(preview['factor']),
        'old_volume': float(preview['old_volume']),
        'source_atoms': len(atoms),
        'formula': formula,
        'reorient': mode,
        'cell': np.asarray(result.cell.array, dtype=float).tolist(),
    }


def suggest_reduced_matrix(input_path) -> list:
    """Niggli 约化胞对应的整数变换矩阵（面板上的 Suggest 按钮）。"""
    atoms = load_bulk(str(input_path))
    if not has_valid_cell(atoms):
        raise CleaveError('体相结构需要三个线性无关的晶胞矢量')
    try:
        matrix = reduced_lattice_matrix(atoms)
    except LatticeError as error:
        raise CleaveError(str(error)) from error
    return [[int(value) for value in row] for row in np.asarray(matrix, dtype=int).tolist()]


def poscar_text(atoms: Atoms, comment: str = '') -> str:
    """把结构写成 VASP5 POSCAR 文本（用于弹窗里的实时预览，不落盘）。"""
    buffer = io.StringIO()
    ase_write(buffer, atoms, format='vasp', direct=True, vasp5=True, sort=False)
    text = buffer.getvalue()
    if comment:
        lines = text.splitlines()
        if lines:
            lines[0] = comment[:120]
            text = '\n'.join(lines) + '\n'
    return text


def write_poscar(path, atoms: Atoms, fixed_indices=(), comment: str = '') -> Path:
    """写出 VASP5 POSCAR；``fixed_indices`` 非空时带 Selective dynamics。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    output = atoms.copy()
    output.set_pbc((True, True, True))
    if comment:
        output.info['comment'] = comment
    if fixed_indices:
        output.set_constraint(FixAtoms(indices=list(fixed_indices)))
    ase_write(str(target), output, format='vasp', direct=True, vasp5=True, sort=False)
    if comment:
        # ASE 的 vasp writer 把首行注释固定写成化学式，这里替换成可读说明
        lines = target.read_text(encoding='utf-8').splitlines()
        if lines:
            lines[0] = comment[:120]
            target.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return target


__all__ = ['build_slabs', 'build_supercell', 'redefine_lattice', 'suggest_reduced_matrix',
           'poscar_text', 'write_poscar', 'load_bulk', 'mesh_info', 'stoichiometry_factor',
           'CleaveError', 'SlabError', 'LatticeError']
