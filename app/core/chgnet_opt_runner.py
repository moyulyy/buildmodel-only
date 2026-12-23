#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CHGNet 结构弛豫 / 单点能 内置运行器（已集成进本项目，不依赖任何外部脚本路径）。

参考 ChgNet 结构优化脚本的参数与 VASP 风格输出格式，并做以下集成修复：
- 三种模式：`relax`（固定晶胞、仅优化原子，保留 Selective dynamics 固定原子）、
  `bulk`（变胞优化晶胞与原子）、`single_point`（固定结构单点能/受力/应力，不移动原子）；
- 默认力收敛阈值 `fmax = 0.05 eV/Å`；`relax` 模式把结构转为 ASE Atoms 并施加 `FixAtoms` 约束，
  保证 POSCAR 中 F F F 固定原子在优化中保持不动，输出保留 Selective dynamics 标记；
- 设备自动选择：`--device auto`（CUDA 可用则 cuda，否则 cpu），也支持显式 cuda/cpu；
- 所有输出写入输入结构所在目录：
  - relax → CONTCAR_relax；bulk → CONTCAR；single_point → CONTCAR_sp（均可用 --output 覆盖）
  - OSZICAR / XDATCAR（relax/bulk）/ OUTCAR / relax.pkl（relax/bulk）/ `chgnet_result.json`
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
import traceback
import warnings
from datetime import datetime

import sys as _sys
from pathlib import Path as _Path
if __package__ in (None, ""):
    _ROOT = str(_Path(__file__).resolve().parent.parent.parent)
    if _ROOT not in _sys.path:
        _sys.path.insert(0, _ROOT)

warnings.filterwarnings("ignore")

RESULT_JSON = "chgnet_result.json"


class OutputLogger:
    """把标准输出同时写到终端（任务日志）与 OUTCAR 文件。"""

    def __init__(self, filename: str) -> None:
        self.filename = filename
        self.terminal = sys.stdout
        self.log_file = None

    def __enter__(self):
        self.log_file = open(self.filename, "w", encoding="utf-8", errors="replace")
        sys.stdout = self
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        sys.stdout = self.terminal
        try:
            if self.log_file is not None:
                self.log_file.flush()
                self.log_file.close()
        finally:
            self.log_file = None

    def write(self, message: str) -> None:
        if message:
            if self.terminal is not None:
                try:
                    self.terminal.write(message)
                except Exception:
                    pass
            if self.log_file is not None:
                try:
                    self.log_file.write(message)
                    self.log_file.flush()
                except Exception:
                    pass

    def flush(self) -> None:
        if self.terminal is not None:
            try:
                self.terminal.flush()
            except Exception:
                pass
        if self.log_file is not None:
            try:
                self.log_file.flush()
            except Exception:
                pass


def pick_device(requested: str = "auto") -> str:
    """解析设备：auto 自动探测（cuda 可用则 cuda），cuda 不可用时回退 cpu。"""
    req = str(requested or "auto").strip().lower()
    try:
        import torch  # noqa: PLC0415

        cuda = bool(torch.cuda.is_available())
        if req == "cpu":
            return "cpu"
        if req == "cuda":
            if cuda:
                return "cuda"
            print("  [警告] CUDA 不可用，自动回退 CPU（较慢）。", flush=True)
            return "cpu"
        return "cuda" if cuda else "cpu"
    except Exception:
        return "cpu"


def parse_args():
    parser = argparse.ArgumentParser(description="CHGNet 结构弛豫（relax/bulk）与单点能（single_point）")
    parser.add_argument("--type", dest="calc_type", choices=["relax", "bulk", "single_point", "singlepoint", "sp"], default="relax")
    parser.add_argument("--input", dest="input_file", default="POSCAR")
    parser.add_argument("--output", dest="output_file", default=None)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--device", dest="device", default="auto", choices=["auto", "cuda", "cpu"])
    return parser.parse_args()


def _format_vasp_energy(energy: float) -> str:
    if energy == 0:
        return ".00000000E+00"
    sign = "-" if energy < 0 else ""
    abs_energy = abs(float(energy))
    exponent = int(math.floor(math.log10(abs_energy)))
    mantissa = abs_energy / (10 ** exponent)
    if mantissa >= 1.0:
        exponent += 1
        mantissa = abs_energy / (10 ** exponent)
    mantissa_str = f"{mantissa:.8f}"[1:]
    return f"{sign}{mantissa_str}E{exponent:+03d}"


def _write_oszicar(work_dir: str, energies: list[float], temperatures: list[float] | None = None) -> str:
    path = os.path.join(work_dir, "OSZICAR")
    with open(path, "w", encoding="utf-8") as f:
        for i, energy in enumerate(energies, start=1):
            d_energy = 0.0 if i == 1 else float(energy) - float(energies[i - 2])
            e_str = _format_vasp_energy(float(energy))
            de_str = _format_vasp_energy(float(d_energy))
            line = f"{i:4d} F= {e_str} E0= {e_str}  d E ={de_str}"
            if temperatures is not None and i - 1 < len(temperatures):
                line += f"  T={float(temperatures[i - 1]):8.2f}"
            f.write(line + "\n")
    return path


def _element_counts_from_numbers(atomic_numbers) -> tuple[list[str], list[int]]:
    from pymatgen.core import Element  # noqa: PLC0415

    numbers = [int(z) for z in atomic_numbers]
    if not numbers:
        return [], []
    elements = [Element.from_Z(z).symbol for z in numbers]
    unique_elements: list[str] = []
    element_counts: list[int] = []
    current = elements[0]
    count = 1
    for element in elements[1:]:
        if element == current:
            count += 1
        else:
            unique_elements.append(current)
            element_counts.append(count)
            current = element
            count = 1
    unique_elements.append(current)
    element_counts.append(count)
    return unique_elements, element_counts


def _as_sequence(value) -> list:
    if value is None or isinstance(value, (str, bytes)):
        return []
    try:
        return list(value)
    except TypeError:
        return []


def _load_trajectory(work_dir: str, trajectory=None, atoms=None) -> dict:
    import numpy as np  # noqa: PLC0415

    energies: list[float] = []
    positions: list = []
    cells: list = []
    forces: list = []
    atomic_numbers: list[int] = []
    if trajectory is not None:
        try:
            energies = [float(e) for e in _as_sequence(getattr(trajectory, "energies", None))]
        except Exception:
            energies = []
        try:
            positions = [np.asarray(p, dtype=float) for p in _as_sequence(getattr(trajectory, "atom_positions", None))]
        except Exception:
            positions = []
        try:
            cells = [np.asarray(c, dtype=float) for c in _as_sequence(getattr(trajectory, "cells", None))]
        except Exception:
            cells = []
        try:
            forces = [np.asarray(f, dtype=float) for f in _as_sequence(getattr(trajectory, "forces", None))]
        except Exception:
            forces = []
    relax_pkl = os.path.join(work_dir, "relax.pkl")
    if (not energies or not positions or not cells or not atomic_numbers) and os.path.isfile(relax_pkl):
        try:
            with open(relax_pkl, "rb") as f:
                data = pickle.load(f)
            if not energies:
                raw_e = data.get("energy")
                if raw_e is None:
                    raw_e = data.get("energies")
                energies = [float(e) for e in _as_sequence(raw_e)]
            if not positions:
                raw_p = data.get("atom_positions")
                if raw_p is None:
                    raw_p = data.get("positions")
                positions = [np.asarray(p, dtype=float) for p in _as_sequence(raw_p)]
            if not cells:
                raw_c = data.get("cell")
                if raw_c is None:
                    raw_c = data.get("cells")
                cells = [np.asarray(c, dtype=float) for c in _as_sequence(raw_c)]
            if not atomic_numbers:
                raw_z = data.get("atomic_number")
                if raw_z is None:
                    raw_z = data.get("atomic_numbers")
                atomic_numbers = [int(z) for z in _as_sequence(raw_z)]
        except Exception as exc:  # noqa: BLE001
            print(f"警告：读取 relax.pkl 轨迹失败：{exc}", flush=True)
    if not atomic_numbers and atoms is not None:
        try:
            atomic_numbers = [int(z) for z in _as_sequence(atoms.get_atomic_numbers())]
        except Exception:
            atomic_numbers = []
    norm_pos: list = []
    for p in positions:
        arr = np.asarray(p, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == 3:
            norm_pos.append(arr)
    norm_cells: list = []
    for c in cells:
        arr = np.asarray(c, dtype=float)
        if arr.size == 9:
            norm_cells.append(arr.reshape(3, 3))
    return {"energies": energies, "positions": norm_pos, "cells": norm_cells, "forces": forces, "atomic_numbers": atomic_numbers}


def _write_xdatcar(work_dir: str, traj: dict, cfg_note: str = "CHGNet Relax") -> str:
    import numpy as np  # noqa: PLC0415

    energies = list(traj.get("energies") or [])
    positions = list(traj.get("positions") or [])
    cells = list(traj.get("cells") or [])
    atomic_numbers = list(traj.get("atomic_numbers") or [])
    n_frames = min(len(positions), len(cells))
    if len(energies) < n_frames:
        n_frames = len(energies)
    unique_elements, element_counts = _element_counts_from_numbers(atomic_numbers)
    path = os.path.join(work_dir, "XDATCAR")
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Generated by {cfg_note}\n1.0\n")
        if not unique_elements or n_frames <= 0:
            return path
        cell0 = np.asarray(cells[0], dtype=float)
        for j in range(3):
            f.write(f"  {cell0[j][0]:.10f}  {cell0[j][1]:.10f}  {cell0[j][2]:.10f}\n")
        f.write("  " + "  ".join(unique_elements) + "\n")
        f.write("  " + "  ".join(map(str, element_counts)) + "\n")
        for i in range(n_frames):
            cell = np.asarray(cells[i], dtype=float)
            pos = np.asarray(positions[i], dtype=float)
            f.write(f"Direct configuration= {i + 1:6d}\n")
            det = float(np.linalg.det(cell))
            for p in pos:
                try:
                    frac = np.linalg.solve(cell.T, p) if abs(det) > 1e-12 else np.linalg.solve(np.eye(3), p)
                except Exception:
                    frac = np.zeros(3)
                f.write(f"  {frac[0]:.10f}  {frac[1]:.10f}  {frac[2]:.10f}\n")
    return path


def _read_input_any(input_file: str):
    """读取输入结构（支持 POSCAR/CONTCAR 及 CIF/XSD/CAR/XYZ 等）；返回 (pymatgen Structure, selective_dynamics)。"""
    from pymatgen.io.ase import AseAtomsAdaptor  # noqa: PLC0415
    from pymatgen.io.vasp import Poscar  # noqa: PLC0415

    name_low = os.path.basename(input_file).lower()
    suffix = os.path.splitext(input_file)[1].lower()
    if suffix in (".vasp", ".poscar") or name_low in ("poscar", "contcar") or name_low.startswith(("poscar.", "contcar.", "poscar-", "contcar-")):
        poscar = Poscar.from_file(input_file)
        return poscar.structure, poscar.selective_dynamics
    from app.core import format_convert  # noqa: PLC0415

    atoms, _meta = format_convert.read_structure_any(input_file)
    structure = AseAtomsAdaptor.get_structure(atoms)
    fixed = None
    try:
        from ase.constraints import FixAtoms  # noqa: PLC0415

        fixed_idx: set[int] = set()
        for c in atoms.constraints:
            if isinstance(c, FixAtoms):
                fixed_idx.update(int(i) for i in c.get_indices())
        if fixed_idx:
            fixed = [[i not in fixed_idx] * 3 for i in range(len(atoms))]
    except Exception:
        fixed = None
    return structure, fixed


def _write_result_json(work_dir: str, payload: dict) -> str:
    path = os.path.join(work_dir, RESULT_JSON)
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception as exc:  # noqa: BLE001
        print(f"警告：写入 {RESULT_JSON} 失败：{exc}", flush=True)
    return path


def _run_single_point(args, input_file: str, work_dir: str, output_file: str) -> int:
    import numpy as np  # noqa: PLC0415
    from chgnet.model.model import CHGNet  # noqa: PLC0415
    from pymatgen.io.vasp import Poscar  # noqa: PLC0415

    t0 = time.perf_counter()
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] CHGNet 单点能计算开始", flush=True)
    print(f"输入结构：{input_file}", flush=True)
    structure, selective = _read_input_any(input_file)
    print(f"化学式：{structure.composition.reduced_formula}；原子数：{len(structure)}；体积：{structure.lattice.volume:.6f} Å³", flush=True)
    device = pick_device(args.device)
    print(f"设备：{device}", flush=True)
    model = CHGNet.load(use_device=device)
    model.eval()
    print("开始单点计算（结构固定，不弛豫）...", flush=True)
    pred = model.predict_structure(structure)
    energy = float(np.asarray(pred["e"]).reshape(-1)[0])

    def _to_numpy(x):
        if x is None:
            return None
        if hasattr(x, "detach"):
            x = x.detach()
        if hasattr(x, "cpu"):
            x = x.cpu()
        return np.asarray(x, dtype=float)

    f_mat = _to_numpy(pred.get("f"))
    if f_mat is not None:
        f_mat = f_mat.reshape(-1, 3)
    s_vec = _to_numpy(pred.get("s"))
    if s_vec is not None:
        s_vec = s_vec.reshape(-1)
    fmax = float(np.abs(f_mat).max()) if f_mat is not None and f_mat.size else None
    frms = float(np.sqrt((f_mat ** 2).mean())) if f_mat is not None and f_mat.size else None
    print(f"Total energy = {energy:.8f} eV", flush=True)
    if fmax is not None:
        print(f"Max |force| = {fmax:.6f} eV/A", flush=True)
        print(f"RMS force   = {frms:.6f} eV/A", flush=True)
    if s_vec is not None:
        print(f"Stress      = {s_vec.tolist()}", flush=True)

    poscar_out = Poscar(structure, selective_dynamics=selective, comment="CHGNet single point (structure unchanged)", true_names=True, velocities=None)
    poscar_out.write_file(output_file)
    oszicar_path = _write_oszicar(work_dir, [energy])
    outcar_path = os.path.join(work_dir, "OUTCAR")
    elapsed = time.perf_counter() - t0
    result = {
        "mode": "single_point", "success": True, "input": input_file, "output": output_file,
        "formula": structure.composition.reduced_formula, "natoms": len(structure), "device": device,
        "energy": energy, "total_energy": energy, "max_force": fmax, "rms_force": frms,
        "stress": s_vec.tolist() if s_vec is not None else None,
        "elapsed_seconds": round(elapsed, 3),
        "files": {"output": output_file, "OSZICAR": oszicar_path, "OUTCAR": outcar_path, RESULT_JSON: os.path.join(work_dir, RESULT_JSON)},
    }
    _write_result_json(work_dir, result)
    print("Generated files:", flush=True)
    for label, path in (("CONTCAR", output_file), ("OSZICAR", oszicar_path), ("OUTCAR", outcar_path)):
        print(f"  {label}: {path}", flush=True)
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] CHGNet 单点能计算结束（{elapsed:.2f} s）", flush=True)
    return 0


def _run_relax(args, calc_type: str, max_steps: int, fmax: float, input_file: str,
               work_dir: str, output_file: str) -> int:
    import numpy as np  # noqa: PLC0415
    from chgnet.model import StructOptimizer  # noqa: PLC0415
    from pymatgen.io.ase import AseAtomsAdaptor  # noqa: PLC0415
    from pymatgen.io.vasp import Poscar  # noqa: PLC0415

    t0 = time.perf_counter()
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] CHGNet 结构优化开始（{calc_type}）", flush=True)
    print(f"输入结构：{input_file}", flush=True)
    print(f"工作目录：{work_dir}", flush=True)
    print(f"输出结构：{output_file}", flush=True)
    structure, selective = _read_input_any(input_file)
    atoms = AseAtomsAdaptor.get_atoms(structure)
    fixed: list[int] = []
    if selective is not None:
        fixed = [i for i, sd in enumerate(selective) if not any(sd)]
    print(f"化学式：{structure.composition.reduced_formula}；原子数：{len(structure)}；初始体积：{structure.lattice.volume:.4f} Å³", flush=True)
    if selective is not None:
        print(f"Selective dynamics：可动原子 {len(structure) - len(fixed)} 个，固定原子 {len(fixed)} 个", flush=True)
    relax_cell = calc_type == "bulk"
    if calc_type == "relax" and fixed:
        from ase.constraints import FixAtoms  # noqa: PLC0415

        atoms.set_constraint(FixAtoms(indices=fixed))
        print(f"已施加 FixAtoms 约束：{len(fixed)} 个固定原子在优化中保持不动", flush=True)
    elif calc_type == "bulk" and fixed:
        print("提示：bulk（变胞）模式优化晶胞与全部原子，将忽略 Selective dynamics 固定标记（体相优化通常不应固定原子）", flush=True)

    device = pick_device(args.device)
    print(f"CHGNet 优化类型：{calc_type}（relax_cell={relax_cell}），device={device}，max_steps={max_steps}，fmax={fmax:g} eV/Å", flush=True)
    relax_pkl = os.path.join(work_dir, "relax.pkl")
    relaxer = StructOptimizer(use_device=device)
    result = relaxer.relax(
        atoms=atoms, fmax=fmax, steps=max_steps, relax_cell=relax_cell,
        save_path=relax_pkl, verbose=True,
    )
    final_structure = result["final_structure"]
    trajectory = result.get("trajectory")
    traj = _load_trajectory(work_dir, trajectory=trajectory, atoms=atoms)
    energies: list[float] = traj["energies"]
    if not energies:
        try:
            energies = [float(e) for e in result["trajectory"].energies]
        except Exception:
            energies = []
    if not os.path.isfile(relax_pkl) and trajectory is not None:
        try:
            trajectory.save(relax_pkl)
        except Exception as exc:  # noqa: BLE001
            print(f"警告：写入 relax.pkl 失败：{exc}", flush=True)
    max_force = None
    if traj.get("forces"):
        try:
            max_force = float(np.abs(np.asarray(traj["forces"][-1], dtype=float)).max())
        except Exception:
            max_force = None
    if energies:
        print(f"Initial energy: {energies[0]:.6f} eV", flush=True)
        print(f"Final energy: {energies[-1]:.6f} eV", flush=True)
        print(f"Energy change: {energies[-1] - energies[0]:+.6f} eV", flush=True)
        print(f"Steps: {len(energies)}", flush=True)
    if max_force is not None:
        print(f"Final max |force|: {max_force:.6f} eV/Å", flush=True)
    print(f"Final volume: {final_structure.lattice.volume:.6f} A^3", flush=True)
    poscar_out = Poscar(
        final_structure, selective_dynamics=selective, comment=f"CHGNet {calc_type} relaxed",
        true_names=True, velocities=None,
    )
    poscar_out.write_file(output_file)
    oszicar_path = _write_oszicar(work_dir, energies)
    if not traj["positions"] or not traj["cells"]:
        try:
            cell = np.asarray(final_structure.lattice.matrix, dtype=float)
            pos = np.asarray([site.coords for site in final_structure], dtype=float)
            traj["positions"] = [pos]
            traj["cells"] = [cell]
            if not traj["energies"]:
                traj["energies"] = energies[-1:] if energies else []
            if not traj["atomic_numbers"]:
                traj["atomic_numbers"] = [int(site.specie.Z) for site in final_structure]
        except Exception as exc:  # noqa: BLE001
            print(f"警告：构造最终帧轨迹失败：{exc}", flush=True)
    xdatcar_path = _write_xdatcar(work_dir, traj, cfg_note="CHGNet Relax Bulk" if calc_type == "bulk" else "CHGNet Relax")
    outcar_path = os.path.join(work_dir, "OUTCAR")
    elapsed = time.perf_counter() - t0
    result_payload = {
        "mode": calc_type, "success": True, "input": input_file, "output": output_file,
        "formula": final_structure.composition.reduced_formula, "natoms": len(final_structure),
        "device": device, "fmax": fmax, "max_steps": max_steps, "fixed_atoms": len(fixed) if calc_type == "relax" else 0,
        "initial_energy": energies[0] if energies else None,
        "final_energy": energies[-1] if energies else None,
        "energy_change": (energies[-1] - energies[0]) if energies else None,
        "steps": len(energies), "max_force": max_force,
        "final_volume": float(final_structure.lattice.volume), "elapsed_seconds": round(elapsed, 3),
        "files": {
            "output": output_file, "OSZICAR": oszicar_path, "XDATCAR": xdatcar_path,
            "OUTCAR": outcar_path, "relax.pkl": relax_pkl, RESULT_JSON: os.path.join(work_dir, RESULT_JSON),
        },
    }
    _write_result_json(work_dir, result_payload)
    print(f"写入优化后结构：{output_file}", flush=True)
    print(f"写入 OSZICAR：{oszicar_path}", flush=True)
    print(f"写入 XDATCAR：{xdatcar_path}（{min(len(traj['positions']), len(traj['cells']))} 帧）", flush=True)
    print(f"写入 OUTCAR：{outcar_path}", flush=True)
    print(f"写入 relax.pkl：{relax_pkl}" + ("" if os.path.isfile(relax_pkl) else "（⚠ 未生成）"), flush=True)
    print("Generated files:", flush=True)
    for label, path in (
        ("CONTCAR", output_file), ("OSZICAR", oszicar_path), ("OUTCAR", outcar_path),
        ("XDATCAR", xdatcar_path), ("relax.pkl", relax_pkl),
    ):
        exists = os.path.isfile(path)
        print(f"  {label}: {path}" + ("" if exists else " (MISSING)"), flush=True)
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] CHGNet 结构优化结束（{elapsed:.2f} s）", flush=True)
    return 0


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = parse_args()
    calc_type = "single_point" if args.calc_type in ("single_point", "singlepoint", "sp") else ("bulk" if args.calc_type == "bulk" else "relax")
    input_file = os.path.abspath(args.input_file)
    if not os.path.isfile(input_file):
        print(f"Error: 输入结构不存在：{input_file}", flush=True)
        return 1
    work_dir = os.path.dirname(input_file) or "."
    os.chdir(work_dir)
    if args.output_file:
        output_name = args.output_file
    else:
        output_name = {"relax": "CONTCAR_relax", "bulk": "CONTCAR", "single_point": "CONTCAR_sp"}[calc_type]
    output_file = output_name if os.path.isabs(output_name) else os.path.join(work_dir, output_name)
    outcar_path = os.path.join(work_dir, "OUTCAR")
    err_payload: dict = {"mode": calc_type, "success": False, "input": input_file, "output": output_file}
    with OutputLogger(outcar_path):
        try:
            if calc_type == "single_point":
                return _run_single_point(args, input_file, work_dir, output_file)
            max_steps = int(args.max_steps)
            fmax = float(args.fmax)
            if max_steps <= 0:
                print("Error: --max-steps 必须大于 0", flush=True)
                err_payload["error"] = "max_steps <= 0"
                _write_result_json(work_dir, err_payload)
                return 1
            if fmax <= 0:
                print("Error: --fmax 必须大于 0", flush=True)
                err_payload["error"] = "fmax <= 0"
                _write_result_json(work_dir, err_payload)
                return 1
            max_steps = max(1, min(5000, max_steps))
            fmax = max(1e-4, fmax)
            return _run_relax(args, calc_type, max_steps, fmax, input_file, work_dir, output_file)
        except Exception as exc:  # noqa: BLE001
            print(f"Error: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc(file=sys.stdout)
            err_payload["error"] = f"{type(exc).__name__}: {exc}"
            _write_result_json(work_dir, err_payload)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
