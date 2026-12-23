#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CHGNet AIMD 内置运行器（集成进本项目，不依赖外部脚本）：五段首尾连接非晶熔融-淬火协议 + 单段 NVT。

非晶构建流程（五段首尾连接）：
  1. Preparation：低温恒温准备（默认 300 K）
  2. Melting：线性升温至熔化温度（默认 1500 K，按 ramp_chunks 分成多个子段控温）
  3. Melting plateau：高温恒温熔化平台
  4. Quenching：线性降温淬火回低温（按 ramp_chunks 分成多个子段控温）
  5. Equilibration：低温平衡
每段/子段严格以上一段最终 ASE Atoms（位置、晶胞与速度/momenta）为初始条件，不重新初始化速度，
并在每段边界记录连续性校验（位置/动量一致），保证温度曲线与动力学轨迹首尾连接。

输出（写入输入结构所在目录）：
  CONTCAR_amorphous（可用 --output 覆盖）：最终非晶结构
  OSZICAR / XDATCAR / OUTCAR / log.dat / md_out.traj / md_out.log / protocol.json / chgnet_result.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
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


def _load_protocol(value: str) -> dict:
    text = str(value or "").strip()
    if not text:
        raise ValueError("缺少 --protocol")
    if os.path.isfile(text):
        with open(text, "r", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(text)


def _load_input_atoms(input_file: str):
    from app.core import format_convert  # noqa: PLC0415

    atoms, meta = format_convert.read_structure_any(input_file)
    atoms = atoms.copy()
    if len(atoms) == 0:
        raise ValueError("输入结构不包含任何原子")
    lengths = atoms.cell.lengths()
    if min(float(x) for x in lengths) <= 1e-6:
        raise ValueError("输入结构没有有效晶胞（AIMD 需要三维周期性晶胞）")
    atoms.set_pbc(True)
    atoms.set_constraint([])
    return atoms, meta


def _write_outputs(work_dir: str, output_file: str, traj_path: str, protocol_or_none: dict | None,
                   execution: dict, extra: dict | None = None) -> dict:
    """根据 md_out.traj 写出 XDATCAR / OSZICAR / log.dat / CONTCAR / protocol.json / chgnet_result.json。"""
    import numpy as np  # noqa: PLC0415
    from ase.io.trajectory import Trajectory  # noqa: PLC0415

    from app.core import format_convert  # noqa: PLC0415
    from app.core.amorphous import validate_protocol  # noqa: PLC0415

    frames = []
    if os.path.isfile(traj_path):
        try:
            traj = Trajectory(traj_path, mode="r")
            frames = list(traj)
            traj.close()
        except Exception as exc:  # noqa: BLE001
            print(f"警告：读取轨迹 {traj_path} 失败：{exc}", flush=True)
    if not frames:
        raise RuntimeError("AIMD 轨迹为空，无法写出结果")

    # 收集帧级能量与温度
    energies: list[float] = []
    temps: list[float] = []
    for atoms in frames:
        try:
            e = float(atoms.get_potential_energy())
        except Exception:
            e = float("nan")
        try:
            t = float(atoms.get_temperature())
        except Exception:
            t = float("nan")
        energies.append(e)
        temps.append(t)

    # XDATCAR（标准：头只写一次；逐帧 Direct configuration）
    xdatcar_path = os.path.join(work_dir, "XDATCAR")
    symbols0 = frames[0].get_chemical_symbols()
    unique_elements: list[str] = []
    element_counts: list[int] = []
    current = symbols0[0]
    cnt = 1
    for sym in symbols0[1:]:
        if sym == current:
            cnt += 1
        else:
            unique_elements.append(current)
            element_counts.append(cnt)
            current = sym
            cnt = 1
    unique_elements.append(current)
    element_counts.append(cnt)
    with open(xdatcar_path, "w", encoding="utf-8") as f:
        f.write("Generated by CHGNet AIMD (amorphous 5-stage protocol)\n1.0\n")
        cell0 = np.asarray(frames[0].get_cell(), dtype=float)
        for j in range(3):
            f.write(f"  {cell0[j][0]:.10f}  {cell0[j][1]:.10f}  {cell0[j][2]:.10f}\n")
        f.write("  " + "  ".join(unique_elements) + "\n")
        f.write("  " + "  ".join(str(c) for c in element_counts) + "\n")
        for i, atoms in enumerate(frames, start=1):
            if atoms.get_chemical_symbols() != symbols0:
                raise RuntimeError(f"第 {i} 帧原子顺序与首帧不一致，无法写入 XDATCAR")
            f.write(f"Direct configuration= {i:6d}\n")
            for pos in atoms.get_scaled_positions(wrap=True):
                f.write(f"  {pos[0]:.10f}  {pos[1]:.10f}  {pos[2]:.10f}\n")

    # OSZICAR / log.dat
    dt = float((protocol_or_none or {}).get("timestep_fs") or execution.get("timestep_fs") or 1.0)
    loginterval = int((protocol_or_none or {}).get("loginterval") or execution.get("loginterval") or 1)
    oszicar_path = os.path.join(work_dir, "OSZICAR")
    log_dat_path = os.path.join(work_dir, "log.dat")
    times_fs: list[float] = []
    with open(oszicar_path, "w", encoding="utf-8") as f:
        prev = None
        for i, energy in enumerate(energies, start=1):
            if prev is None or not math.isfinite(energy) or not math.isfinite(prev):
                d_e = 0.0
            else:
                d_e = energy - prev
            if math.isfinite(energy):
                prev = energy
            e_str = _format_vasp_energy(energy if math.isfinite(energy) else 0.0)
            de_str = _format_vasp_energy(d_e if math.isfinite(d_e) else 0.0)
            t_text = f"  T={temps[i - 1]:8.2f}" if math.isfinite(temps[i - 1]) else ""
            f.write(f"{i:4d} F= {e_str} E0= {e_str}  d E ={de_str}{t_text}\n")
    with open(log_dat_path, "w", encoding="utf-8") as f:
        f.write("# CHGNet AIMD Log (five-stage melt-quench protocol)\n")
        f.write("# Frame    Time(fs)      Energy(eV)    Temperature(K)\n")
        for i, (energy, temp) in enumerate(zip(energies, temps)):
            t_fs = i * dt * max(1, loginterval)
            times_fs.append(t_fs)
            e_txt = f"{energy:14.6f}" if math.isfinite(energy) else f"{'nan':>14}"
            t_txt = f"{temp:12.2f}" if math.isfinite(temp) else f"{'nan':>12}"
            f.write(f"{i + 1:8d}  {t_fs:12.2f}  {e_txt}  {t_txt}\n")

    # 最终结构
    final_atoms = frames[-1]
    comment = "CHGNet AIMD amorphous (5-stage melt-quench)"
    out_path = format_convert.write_structure_any(final_atoms, output_file, fmt="poscar", comment=comment)
    outcar_path = os.path.join(work_dir, "OUTCAR")
    result_payload: dict = {
        "mode": "amorphous" if protocol_or_none else "aimd",
        "success": True,
        "input": execution.get("input_file"),
        "output": str(out_path),
        "formula": final_atoms.get_chemical_formula(),
        "natoms": len(final_atoms),
        "device": execution.get("device"),
        "total_steps": execution.get("total_steps_run", 0),
        "total_duration_ps": execution.get("total_duration_ps"),
        "n_frames": len(frames),
        "initial_energy": energies[0] if energies else None,
        "final_energy": energies[-1] if energies else None,
        "energy_change": (energies[-1] - energies[0]) if len(energies) > 1 and math.isfinite(energies[0]) and math.isfinite(energies[-1]) else None,
        "final_temperature": temps[-1] if temps else None,
        "elapsed_seconds": execution.get("elapsed_seconds"),
        "continuity": execution.get("continuity_checks", []),
        "stages": execution.get("stage_records", []),
        "files": {
            "output": str(out_path), "OSZICAR": oszicar_path, "XDATCAR": xdatcar_path,
            "OUTCAR": outcar_path, "md_out.traj": traj_path, "md_out.log": os.path.join(work_dir, "md_out.log"),
            "log.dat": log_dat_path,
            "protocol.json": os.path.join(work_dir, "protocol.json") if protocol_or_none else None,
            RESULT_JSON: os.path.join(work_dir, RESULT_JSON),
        },
    }
    if extra:
        result_payload.update(extra)
    if protocol_or_none:
        try:
            validation = validate_protocol(protocol_or_none)
            result_payload["protocol_validation"] = validation
        except Exception:
            pass
        with open(os.path.join(work_dir, "protocol.json"), "w", encoding="utf-8") as f:
            json.dump(dict(protocol_or_none, execution=execution), f, ensure_ascii=False, indent=2)
    with open(os.path.join(work_dir, RESULT_JSON), "w", encoding="utf-8") as f:
        json.dump(result_payload, f, ensure_ascii=False, indent=2)
    return result_payload


def _run_protocol(args, protocol: dict, input_file: str, work_dir: str, output_file: str) -> int:
    import numpy as np  # noqa: PLC0415
    from ase.io.trajectory import Trajectory  # noqa: PLC0415
    from chgnet.model.dynamics import MolecularDynamics  # noqa: PLC0415
    from chgnet.model.model import CHGNet  # noqa: PLC0415

    from app.core.amorphous import format_protocol_markdown, validate_protocol  # noqa: PLC0415

    t_all = time.perf_counter()
    validation = validate_protocol(protocol)
    print(format_protocol_markdown(protocol, validation), flush=True)
    print("", flush=True)
    atoms0, meta = _load_input_atoms(input_file)
    print(f"输入结构：{input_file}（{meta.get('format')}，{atoms0.get_chemical_formula()}，{len(atoms0)} 原子，体积 {atoms0.get_volume():.3f} Å³）", flush=True)
    device = pick_device(args.device)
    print(f"计算设备：{device}", flush=True)
    seed = int(protocol.get("seed") if protocol.get("seed") is not None else 42)
    try:
        np.random.seed(seed)
        random.seed(seed)
        import torch  # noqa: PLC0415

        torch.manual_seed(seed)
    except Exception:
        pass
    print(f"随机种子：{seed}；加载 CHGNet 模型 ...", flush=True)
    model = CHGNet.load(use_device=device)
    model.eval()

    dt = float(protocol["timestep_fs"])
    loginterval = int(protocol.get("loginterval") or 10)
    ensemble = str(protocol.get("ensemble") or "nvt")
    default_thermostat = str(protocol.get("thermostat") or "Nose-Hoover")
    traj_path = os.path.join(work_dir, "md_out.traj")
    log_path = os.path.join(work_dir, "md_out.log")
    trajectory = Trajectory(traj_path, mode="w", atoms=atoms0)
    log_fh = open(log_path, "w", encoding="utf-8")

    current_atoms = atoms0
    stage_records: list[dict] = []
    continuity_checks: list[dict] = []
    total_steps_run = 0
    current_time_ps = 0.0
    prev_final_positions = None
    prev_final_momenta = None
    prev_final_cell = None
    prev_stage_name = None
    try:
        segments = list(protocol.get("segments") or [])
        total_segments = len(segments)
        for seg_idx, seg in enumerate(segments, start=1):
            stage_name = str(seg.get("stage_name") or "stage")
            stage_label = str(seg.get("stage_label") or stage_name)
            steps_seg = int(seg.get("steps") or 0)
            target_t = float(seg.get("target_temperature"))
            seg_dt = float(seg.get("timestep_fs") or dt)
            thermostat = str(protocol.get("thermostat") or default_thermostat)
            # 连续性校验（除第一段外：起始位置/动量/晶胞必须等于上一段最终帧）
            if prev_final_positions is not None:
                pos_ok = bool(np.allclose(np.asarray(current_atoms.positions, dtype=float), prev_final_positions, atol=1e-10))
                mom_now = np.asarray(current_atoms.get_momenta(), dtype=float) if current_atoms.has("momenta") else None
                mom_ok = bool(mom_now is not None and prev_final_momenta is not None and np.allclose(mom_now, prev_final_momenta, atol=1e-8))
                cell_ok = bool(np.allclose(np.asarray(current_atoms.cell.array, dtype=float), prev_final_cell, atol=1e-10))
                continuity_checks.append({
                    "boundary": f"{prev_stage_name} → {stage_name}",
                    "positions_identical": pos_ok, "momenta_identical": mom_ok, "cell_identical": cell_ok,
                    "steps_checked": total_steps_run,
                })
                if not (pos_ok and cell_ok):
                    raise RuntimeError(f"结构连续性校验失败：{prev_stage_name} → {stage_name} 起始原子位置/晶胞与上一段最终帧不一致")
                print(
                    f"[连续性校验] {prev_stage_name} → {stage_name}：原子位置一致={pos_ok}、晶胞一致={cell_ok}、"
                    f"速度/momenta 一致={mom_ok}（共 {len(current_atoms)} 原子）",
                    flush=True,
                )
            # 时间/温度连续性记录
            seg_t0 = float(seg.get("start_time_ps", current_time_ps))
            seg_t1 = float(seg.get("end_time_ps", seg_t0 + steps_seg * seg_dt / 1000.0))
            print(
                f"\n=== [{seg_idx}/{total_segments}] 阶段 {seg.get('stage_index')} {stage_label} "
                f"子段 {seg.get('chunk_index', 1)}/{seg.get('chunk_total', 1)} | 温度 {seg.get('start_temperature'):g} → {seg.get('end_temperature', target_t):g} K "
                f"（控温目标 {target_t:g} K）| {steps_seg} 步 × {seg_dt:g} fs = {steps_seg * seg_dt / 1000.0:g} ps | 时间 {seg_t0:g} → {seg_t1:g} ps ===",
                flush=True,
            )
            log_fh.write(
                f"\n# === stage {seg.get('stage_index')} {stage_label} chunk {seg.get('chunk_index', 1)}/{seg.get('chunk_total', 1)} "
                f"T={target_t:g}K steps={steps_seg} time={seg_t0:g}-{seg_t1:g}ps ===\n"
            )
            log_fh.flush()
            md_kwargs = dict(
                atoms=current_atoms,
                model=model,
                ensemble=ensemble,
                thermostat=thermostat,
                temperature=target_t,
                timestep=seg_dt,
                trajectory=trajectory,
                logfile=log_fh,
                loginterval=loginterval,
                append_trajectory=True,
                use_device=device,
            )
            if total_steps_run == 0:
                # 第一段以低温 Maxwell-Boltzmann 初始化速度
                md = MolecularDynamics(starting_temperature=float(protocol["low_temperature"]), **md_kwargs)
            else:
                # 后续段：starting_temperature=None → 沿用当前 ASE Atoms 携带的动量/速度
                md = MolecularDynamics(starting_temperature=None, **md_kwargs)
            # 分小段运行以便打印进度（同一 MD 对象、不重置速度）
            progress_every = max(20, min(200, loginterval * 5 if loginterval > 1 else 50))
            remaining = steps_seg
            seg_t0_wall = time.perf_counter()
            while remaining > 0:
                take = min(remaining, progress_every)
                md.run(take)
                remaining -= take
                done_steps = steps_seg - remaining
                elapsed_seg = time.perf_counter() - seg_t0_wall
                try:
                    cur_e = float(md.atoms.get_potential_energy())
                except Exception:
                    cur_e = float("nan")
                try:
                    cur_t = float(md.atoms.get_temperature())
                except Exception:
                    cur_t = float("nan")
                cur_time = seg_t0 + done_steps * seg_dt / 1000.0
                print(
                    f"  [{stage_label} {seg.get('chunk_index', 1)}/{seg.get('chunk_total', 1)}] "
                    f"step {done_steps}/{steps_seg}（总时间 {cur_time:.4f} ps）E={cur_e:.4f} eV T={cur_t:.1f} K（{elapsed_seg:.1f} s）",
                    flush=True,
                )
            current_atoms = md.atoms
            total_steps_run += steps_seg
            current_time_ps = seg_t1
            # 记录本段最终状态用于下一段连续性校验
            prev_final_positions = np.asarray(current_atoms.positions, dtype=float).copy()
            prev_final_momenta = np.asarray(current_atoms.get_momenta(), dtype=float).copy() if current_atoms.has("momenta") else None
            prev_final_cell = np.asarray(current_atoms.cell.array, dtype=float).copy()
            prev_stage_name = f"{stage_name}#{seg.get('chunk_index', 1)}"
            stage_records.append({
                "stage_index": seg.get("stage_index"), "stage_name": stage_name, "stage_label": stage_label,
                "chunk_index": seg.get("chunk_index", 1), "chunk_total": seg.get("chunk_total", 1),
                "target_temperature": target_t, "start_temperature": seg.get("start_temperature"),
                "end_temperature": seg.get("end_temperature"), "steps": steps_seg, "timestep_fs": seg_dt,
                "start_time_ps": seg_t0, "end_time_ps": seg_t1, "end_step": total_steps_run,
                "elapsed_seconds": round(time.perf_counter() - seg_t0_wall, 3),
                "final_energy": float(md.atoms.get_potential_energy()) if current_atoms.calc is not None else None,
            })
            if seg_idx == 1:
                print(f"  （第一段已完成 Preparation 初始 Maxwell-Boltzmann 速度初始化 @ {protocol['low_temperature']:g} K）", flush=True)
    finally:
        try:
            trajectory.close()
        except Exception:
            pass
        try:
            log_fh.close()
        except Exception:
            pass

    execution = {
        "input_file": input_file,
        "device": device,
        "timestep_fs": dt,
        "loginterval": loginterval,
        "total_steps_run": total_steps_run,
        "total_duration_ps": round(current_time_ps, 6),
        "elapsed_seconds": round(time.perf_counter() - t_all, 3),
        "continuity_checks": continuity_checks,
        "stage_records": stage_records,
        "structure_continuity": "每段直接复用上一段最终 ASE Atoms（位置/晶胞/速度/momenta 不重置）",
    }
    result = _write_outputs(work_dir, output_file, traj_path, protocol, execution)
    print("\nAIMD 非晶构建完成。输出文件：", flush=True)
    for label, path in (
        ("最终结构", result["output"]), ("OSZICAR", os.path.join(work_dir, "OSZICAR")),
        ("XDATCAR", os.path.join(work_dir, "XDATCAR")), ("OUTCAR", os.path.join(work_dir, "OUTCAR")),
        ("log.dat", os.path.join(work_dir, "log.dat")), ("md_out.traj", traj_path),
        ("md_out.log", log_path), ("protocol.json", os.path.join(work_dir, "protocol.json")),
        ("chgnet_result.json", os.path.join(work_dir, RESULT_JSON)),
    ):
        print(f"  {label}: {path}", flush=True)
    print(
        f"总步数 {total_steps_run}，总时长 {current_time_ps:g} ps，帧数 {result.get('n_frames')}，"
        f"初/末能量 {result.get('initial_energy')} / {result.get('final_energy')} eV，耗时 {execution['elapsed_seconds']} s",
        flush=True,
    )
    return 0


def _run_single_stage(args, input_file: str, work_dir: str, output_file: str) -> int:
    """兼容参考脚本的单段 AIMD 模式（固定温度 NVT）。"""
    import numpy as np  # noqa: PLC0415
    from ase.io.trajectory import Trajectory  # noqa: PLC0415
    from chgnet.model.dynamics import MolecularDynamics  # noqa: PLC0415
    from chgnet.model.model import CHGNet  # noqa: PLC0415

    t_all = time.perf_counter()
    atoms0, meta = _load_input_atoms(input_file)
    device = pick_device(args.device)
    temperature = float(args.temperature)
    timestep = float(args.timestep)
    steps = int(args.steps)
    if temperature <= 0 or timestep <= 0 or steps <= 0:
        raise ValueError("temperature / timestep / steps 必须为正数")
    print(f"单段 CHGNet AIMD：{input_file}（{len(atoms0)} 原子），T={temperature} K，timestep={timestep} fs，steps={steps}，device={device}", flush=True)
    model = CHGNet.load(use_device=device)
    traj_path = os.path.join(work_dir, "md_out.traj")
    log_path = os.path.join(work_dir, "md_out.log")
    trajectory = Trajectory(traj_path, mode="w", atoms=atoms0)
    log_fh = open(log_path, "w", encoding="utf-8")
    try:
        md = MolecularDynamics(
            atoms=atoms0, model=model, ensemble=args.ensemble, thermostat=args.thermostat,
            temperature=temperature, starting_temperature=temperature, timestep=timestep,
            trajectory=trajectory, logfile=log_fh, loginterval=int(args.loginterval),
            append_trajectory=True, use_device=device,
        )
        md.run(steps)
    finally:
        try:
            trajectory.close()
        except Exception:
            pass
        try:
            log_fh.close()
        except Exception:
            pass
    execution = {
        "input_file": input_file, "device": device, "timestep_fs": timestep, "loginterval": int(args.loginterval),
        "total_steps_run": steps, "total_duration_ps": round(steps * timestep / 1000.0, 6),
        "elapsed_seconds": round(time.perf_counter() - t_all, 3), "continuity_checks": [], "stage_records": [],
    }
    result = _write_outputs(work_dir, output_file, traj_path, None, execution)
    print(f"单段 AIMD 完成：{result['output']}（{result['n_frames']} 帧，耗时 {execution['elapsed_seconds']} s）", flush=True)
    return 0


def parse_args():
    parser = argparse.ArgumentParser(description="CHGNet AIMD 内置运行器（五段非晶熔融-淬火协议）")
    parser.add_argument("--input", dest="input_file", default="POSCAR")
    parser.add_argument("--output", dest="output_file", default=None)
    parser.add_argument("--protocol", dest="protocol", default=None, help="五段非晶协议 JSON 文件路径或 JSON 字符串")
    parser.add_argument("--device", dest="device", default="auto", choices=["auto", "cuda", "cpu"])
    # 单段 AIMD 兼容参数
    parser.add_argument("--temperature", dest="temperature", type=float, default=300.0)
    parser.add_argument("--timestep", dest="timestep", type=float, default=1.0)
    parser.add_argument("--steps", dest="steps", type=int, default=1000)
    parser.add_argument("--loginterval", dest="loginterval", type=int, default=1)
    parser.add_argument("--ensemble", dest="ensemble", default="nvt")
    parser.add_argument("--thermostat", dest="thermostat", default="Nose-Hoover")
    return parser.parse_args()


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    args = parse_args()
    input_file = os.path.abspath(args.input_file)
    if not os.path.isfile(input_file):
        print(f"Error: 输入结构不存在：{input_file}", flush=True)
        return 1
    work_dir = os.path.dirname(input_file) or "."
    os.chdir(work_dir)
    is_protocol = bool(args.protocol)
    output_name = args.output_file or ("CONTCAR_amorphous" if is_protocol else "CONTCAR")
    output_file = output_name if os.path.isabs(output_name) else os.path.join(work_dir, output_name)
    outcar_path = os.path.join(work_dir, "OUTCAR")
    err_payload: dict = {"mode": "amorphous" if is_protocol else "aimd", "success": False, "input": input_file, "output": output_file}
    with OutputLogger(outcar_path):
        try:
            if is_protocol:
                protocol = _load_protocol(args.protocol)
                return _run_protocol(args, protocol, input_file, work_dir, output_file)
            return _run_single_stage(args, input_file, work_dir, output_file)
        except Exception as exc:  # noqa: BLE001
            print(f"Error: {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc(file=sys.stdout)
            err_payload["error"] = f"{type(exc).__name__}: {exc}"
            try:
                with open(os.path.join(work_dir, RESULT_JSON), "w", encoding="utf-8") as f:
                    json.dump(err_payload, f, ensure_ascii=False, indent=2)
            except Exception:
                pass
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
