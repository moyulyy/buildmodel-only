"""CHGNet 计算工具（项目内置运行器）：结构弛豫 / 体相变胞优化 / 单点能 / 非晶结构构建。

- 三个 CHGNet 计算器工具：`chgnet_relax`（固定晶胞弛豫，保留 Selective dynamics 固定原子）、
  `chgnet_bulk`（变胞体相优化）、`chgnet_single_point`（固定结构单点能）；
  默认弛豫力收敛阈值 `fmax=0.05 eV/Å`；输出写在输入结构所在目录。
- 非晶构建智能体工具：`plan_amorphous_protocol`（五段首尾连接协议规划与参数校验）、
  `build_amorphous_structure`（五段熔融-淬火 AIMD 构建非晶结构，支持 dry_run 仅规划）。
- 任务由 `app.core.chgnet_jobs.JobManager` 严格串行 FIFO 后台执行；ChatPanel 自动异步轮询等待，
  GUI 不阻塞，可通过 `poll_async_job` / `job_progress` 查询。
"""
from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .tools import _bool, _float, _int, _s, fail, ok, tool
from ..core import amorphous, chgnet_jobs

ASYNC_CHGNET_TOOLS = frozenset({"chgnet_relax", "chgnet_bulk", "chgnet_single_point", "build_amorphous_structure"})
CHGNET_LAUNCH_TOOLS = frozenset({"chgnet_relax", "chgnet_bulk", "chgnet_single_point", "build_amorphous_structure"})

# 只有用户明确要求 CHGNet 计算/结构弛豫/单点能/非晶 AIMD 时才允许真正提交计算；
# 枚举/生成/审查模型等建模任务绝不自动触发 CHGNet（dry_run 仅规划不提交）。
CHGNET_INTENT_RE = re.compile(
    r"chgnet|弛豫|结构优化|优化结构|relax|单点|single[\s_-]?point|变胞|体相优化|bulk\s*优化|"
    r"非晶|amorphous|\baimd\b|熔融|淬火|吸附能|结合能|"
    r"计算.{0,8}(?:能量|力|应力)|(?:能量|力|应力).{0,4}计算",
    re.IGNORECASE,
)


def text_requests_chgnet(text: str) -> bool:
    """根据用户消息文本判断是否明确要求 CHGNet 系列计算。"""
    return bool(CHGNET_INTENT_RE.search(str(text or "")))


def _chgnet_launch_guard(controller) -> dict[str, Any] | None:
    """未检测到用户明确 CHGNet 计算请求时阻止启动（返回 fail dict）；明确请求时返回 None。"""
    if bool(getattr(controller, "chgnet_explicit_request", False)):
        return None
    return fail(
        "已阻止启动 CHGNet 计算：本次任务未明确要求使用 CHGNet（如明确提到 CHGNet、结构弛豫/relax、"
        "单点能/受力/应力、体相变胞优化或非晶 AIMD）。当前仅生成/检查模型，不会自动启动任何 CHGNet 计算；"
        "如确需计算，请明确说明“使用 CHGNet 弛豫/单点能/非晶 AIMD …”（dry_run 规划不启动计算，仍可使用）。"
    )


_STATUS_CN = {"queued": "排队中", "running": "运行中", "done": "已完成", "failed": "失败", "cancelled": "已取消"}


def _workspace(controller) -> Path:
    ws = Path(getattr(controller, "workspace_dir", Path.cwd())).expanduser()
    if not ws.is_absolute():
        ws = Path.cwd() / ws
    ws.mkdir(parents=True, exist_ok=True)
    return ws.resolve()


def _rel(path: str | Path, root: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        return str(path)


def _ws_structure(controller, raw: Any, what: str = "输入结构文件") -> Path:
    ws = _workspace(controller)
    text = str(raw or "").strip().strip('"').strip("'")
    if not text:
        raise ValueError(f"缺少 {what} 路径（相对工作区或工作区内的绝对路径；可先用 save_structure 保存当前结构）")
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = ws / path
    path = path.resolve()
    try:
        path.relative_to(ws)
    except ValueError as exc:
        raise ValueError(f"{what}必须位于当前工作区内：{path}（请先保存到工作区）") from exc
    if not path.is_file():
        raise FileNotFoundError(f"{what}不存在：{path}（相对路径基于工作区 {ws}）")
    return path


def _ws_target(controller, raw: Any, default_rel: str) -> tuple[Path, str]:
    ws = _workspace(controller)
    text = str(raw or "").strip().strip('"').strip("'")
    path = Path(text).expanduser() if text else ws / default_rel
    if not path.is_absolute():
        path = ws / path
    path = path.resolve()
    try:
        rel = str(path.relative_to(ws)).replace("\\", "/")
    except ValueError as exc:
        raise ValueError(f"输出路径必须位于当前工作区内：{path}") from exc
    return path, rel


def _existing_files(files: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, value in (files or {}).items():
        if not value:
            continue
        try:
            p = Path(str(value))
            if p.is_file():
                out[str(key)] = str(p)
        except Exception:
            continue
    return out


def format_job_status(controller, status: dict[str, Any]) -> dict[str, Any]:
    """把 ChgnetJobManager.status() 转为统一工具结果 dict。"""
    if not status.get("ok", True):
        return fail(str(status.get("error") or "查询 CHGNet 任务失败"))
    job_id = str(status.get("job_id") or "")
    state = str(status.get("status") or "")
    state_cn = _STATUS_CN.get(state, state)
    title = str(status.get("title") or "CHGNet 任务")
    elapsed = float(status.get("elapsed") or 0.0)
    ws = _workspace(controller)
    work_dir = str(status.get("work_dir") or "")
    work_rel = _rel(work_dir, ws) if work_dir else ""
    if state in ("queued", "running"):
        msg = f"CHGNet 任务 `{job_id}`：{title}，当前状态 **{state_cn}**（已耗时 {elapsed:.1f} s）。"
        if state == "queued":
            msg += "\nCHGNet 任务严格串行执行，当前在队列中等待；完成后会自动返回结果。"
        else:
            msg += f"\n工作目录：`{work_rel}`；等待任务完成（界面保持可操作，可点「停止」结束等待）。"
        return ok(
            msg, job_id=job_id, status=state, kind=status.get("kind"), title=title, elapsed=elapsed,
            work_dir=work_dir, relative_work_dir=work_rel, log_path=status.get("log_path"),
        )
    result = status.get("result") if isinstance(status.get("result"), dict) else {}
    if state != "done":
        err = str(status.get("error") or result.get("error") or "未知错误")
        tail = str(status.get("tail") or "").strip().splitlines()[-6:]
        msg = f"CHGNet 任务 `{job_id}` {state_cn}：{err}"
        if tail:
            msg += "\n最近日志：\n```text\n" + "\n".join(tail) + "\n```"
        return {"ok": False, "message": msg, "data": {"job_id": job_id, "status": state, "kind": status.get("kind"), "error": err}}

    kind = str(status.get("kind") or result.get("mode") or "")
    files = _existing_files(result.get("files"))
    lines: list[str] = []
    if kind in ("relax", "bulk"):
        mode_label = "固定晶胞弛豫 relax" if kind == "relax" else "变胞体相优化 bulk"
        lines.append(f"CHGNet {mode_label} 完成（任务 `{job_id}`，耗时 {elapsed:.1f} s）")
        lines.append(f"- 结构：{result.get('formula')}，{result.get('natoms')} 原子；输入 `{_rel(status.get('meta', {}).get('input', ''), ws)}`")
        lines.append(f"- 参数：fmax={result.get('fmax', 0.05)} eV/Å，max_steps={result.get('max_steps')}，device={result.get('device')}")
        if kind == "relax":
            lines.append(f"- 固定原子（Selective dynamics F F F）：{result.get('fixed_atoms', 0)} 个")
        ie, fe, de = result.get("initial_energy"), result.get("final_energy"), result.get("energy_change")
        if ie is not None and fe is not None:
            lines.append(f"- 能量：初始 {float(ie):.6f} eV → 最终 {float(fe):.6f} eV（ΔE = {float(de):+.6f} eV）；步数 {result.get('steps')}")
        if result.get("max_force") is not None:
            lines.append(f"- 最终最大力：{float(result['max_force']):.6f} eV/Å")
        if result.get("final_volume") is not None:
            lines.append(f"- 最终体积：{float(result['final_volume']):.6f} Å³")
    elif kind == "single_point":
        lines.append(f"CHGNet 单点能计算完成（任务 `{job_id}`，耗时 {elapsed:.1f} s）")
        lines.append(f"- 结构：{result.get('formula')}，{result.get('natoms')} 原子；输入 `{_rel(status.get('meta', {}).get('input', ''), ws)}`；device={result.get('device')}")
        lines.append(f"- **总能量：{float(result.get('energy')):.8f} eV**（结构固定，不移动原子）")
        if result.get("max_force") is not None:
            lines.append(f"- 最大力：{float(result['max_force']):.6f} eV/Å；RMS 力：{float(result.get('rms_force') or 0):.6f} eV/Å")
        if result.get("stress") is not None:
            lines.append(f"- 应力：{result.get('stress')}")
    elif kind == "amorphous" or result.get("mode") == "amorphous":
        lines.append(f"CHGNet 非晶熔融-淬火 AIMD 完成（任务 `{job_id}`，耗时 {elapsed:.1f} s）")
        lines.append(f"- 最终结构：{result.get('formula')}，{result.get('natoms')} 原子；device={result.get('device')}")
        lines.append(
            f"- 协议：preset={status.get('meta', {}).get('preset')}，总时长 {result.get('total_duration_ps')} ps，"
            f"总步数 {result.get('total_steps')}，轨迹帧数 {result.get('n_frames')}"
        )
        ie, fe = result.get("initial_energy"), result.get("final_energy")
        if ie is not None and fe is not None:
            lines.append(f"- 能量：初始 {float(ie):.6f} eV → 最终 {float(fe):.6f} eV（ΔE = {float(fe) - float(ie):+.6f} eV）")
        checks = result.get("continuity") or []
        if checks:
            ok_count = sum(1 for c in checks if c.get("positions_identical") and c.get("cell_identical"))
            lines.append(f"- 五段首尾连接执行校验：{len(checks)} 个段边界中 {ok_count} 个位置/晶胞连续；速度/momenta 一致 {sum(1 for c in checks if c.get('momenta_identical'))} 个")
        stages = result.get("stages") or []
        if stages:
            lines.append("- 阶段执行记录：")
            grouped: dict[tuple, dict[str, Any]] = {}
            for item in stages:
                key = (item.get("stage_index"), item.get("stage_name"))
                g = grouped.setdefault(key, {"chunks": 0, "steps": 0, "t0": item.get("start_time_ps"), "t1": item.get("end_time_ps"), "temps": set()})
                g["chunks"] += 1
                g["steps"] += int(item.get("steps") or 0)
                g["t1"] = item.get("end_time_ps")
                g["temps"].add(item.get("target_temperature"))
            for (idx, name), g in sorted(grouped.items(), key=lambda kv: kv[0][0] or 0):
                tvals = sorted(g["temps"])
                t_text = f"{tvals[0]:g}–{tvals[-1]:g} K" if len(tvals) > 1 else f"{tvals[0]:g} K"
                lines.append(f"  - {idx}. {name}：{g['chunks']} 子段，{g['steps']} 步，时间 {g['t0']} → {g['t1']} ps，目标温度 {t_text}")
    else:
        lines.append(f"CHGNet 任务 `{job_id}` 完成（耗时 {elapsed:.1f} s）")
    output_path = str(result.get("output") or status.get("output_path") or "")
    if output_path:
        lines.append(f"- 最终结构：`{_rel(output_path, ws)}`（工作目录 `{work_rel}`）")
    if files:
        lines.append("- 输出文件（实际存在）：")
        for key, path in files.items():
            lines.append(f"  - {key}: `{_rel(path, ws)}`")
    lines.append("- 下一步：可用 `open_structure` 打开最终结构，再 `audit_model` / `inspect_slab` 等检查。")
    data = {
        "job_id": job_id, "status": state, "kind": kind, "output_path": output_path,
        "relative_output": _rel(output_path, ws) if output_path else "", "files": files,
        "result": result, "elapsed": elapsed,
    }
    return ok("\n".join(lines), **data)


def job_progress(job_id: str) -> dict[str, Any]:
    return chgnet_jobs.JOB_MANAGER.status(str(job_id))


def poll_async_job(job_id: str) -> dict[str, Any] | None:
    """轮询异步任务：未结束时返回 None，结束时返回最终工具结果（由 ChatPanel 传入 controller 调用 format_job_status）。"""
    status = chgnet_jobs.JOB_MANAGER.status(str(job_id))
    if not status.get("ok", True):
        return {"ok": False, "message": str(status.get("error") or "任务查询失败")}
    if str(status.get("status") or "") in ("queued", "running"):
        return None
    return status


# --------------------------------------------------------------------------- #
# CHGNet 计算器工具（三个）
# --------------------------------------------------------------------------- #
@tool(
    "chgnet_relax",
    "CHGNet 固定晶胞结构弛豫（relax：仅优化原子位置，保留 POSCAR Selective dynamics 中 F F F 固定原子不动）。"
    "默认力收敛阈值 fmax=0.05 eV/Å，默认 max_steps=300。使用项目内置 CHGNet 运行器（不引用外部脚本）；"
    "输入结构必须位于当前工作区内（未保存的当前文档请先 save_structure）；输出全部写入输入结构所在目录："
    "CONTCAR_relax / OSZICAR / XDATCAR / OUTCAR / relax.pkl / chgnet_relax.log / chgnet_result.json。"
    "任务进入 CHGNet 串行后台队列，对话中自动等待完成并返回结果。"
    "注意：只有用户明确要求使用 CHGNet 计算（如明确提到 CHGNet/弛豫）时才允许调用；仅生成/枚举/审查模型时不得调用。",
    {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "输入结构文件路径（相对工作区，如 task-files/Cu111/ads_CO/relax/POSCAR）"},
            "fmax": {"type": "number", "description": "力收敛阈值（eV/Å），默认 0.05"},
            "max_steps": {"type": "integer", "description": "最大离子步数（1–5000），默认 300"},
            "output": {"type": "string", "description": "输出结构文件名（默认 CONTCAR_relax，写入输入文件同目录）"},
            "device": {"type": "string", "enum": ["auto", "cuda", "cpu"], "description": "计算设备，默认 auto（CUDA 可用则 cuda）"},
        },
        "required": ["input"],
    },
)
def t_chgnet_relax(controller, args):
    try:
        guard = _chgnet_launch_guard(controller)
        if guard is not None:
            return guard
        input_file = _ws_structure(controller, _s(args, "input", ""))
        fmax = float(_float(args, "fmax", 0.05))
        max_steps = int(_int(args, "max_steps", 300))
        device = str(_s(args, "device", "auto") or "auto")
        job = chgnet_jobs.start_opt(controller.workspace_dir, input_file, mode="relax", fmax=fmax, max_steps=max_steps,
                                    output=_s(args, "output"), device=device)
        return format_job_status(controller, chgnet_jobs.JOB_MANAGER.status(job.id))
    except Exception as exc:  # noqa: BLE001
        return fail(f"提交 CHGNet 结构弛豫失败：{exc}")


@tool(
    "chgnet_bulk",
    "CHGNet 体相变胞优化（bulk：同时优化晶胞与原子位置；忽略 Selective dynamics 固定标记，适合体相晶体）。"
    "默认力收敛阈值 fmax=0.05 eV/Å，默认 max_steps=300。使用项目内置 CHGNet 运行器；"
    "输入结构必须位于当前工作区内；输出写入输入结构所在目录：CONTCAR / OSZICAR / XDATCAR / OUTCAR / relax.pkl / chgnet_bulk.log。"
    "任务严格串行后台执行，对话中自动等待完成。"
    "注意：只有用户明确要求使用 CHGNet 计算（如明确提到 CHGNet/体相优化）时才允许调用。",
    {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "输入体相结构文件路径（相对工作区）"},
            "fmax": {"type": "number", "description": "力收敛阈值（eV/Å），默认 0.05"},
            "max_steps": {"type": "integer", "description": "最大离子步数（1–5000），默认 300"},
            "output": {"type": "string", "description": "输出结构文件名（默认 CONTCAR，写入输入文件同目录）"},
            "device": {"type": "string", "enum": ["auto", "cuda", "cpu"], "description": "计算设备，默认 auto"},
        },
        "required": ["input"],
    },
)
def t_chgnet_bulk(controller, args):
    try:
        guard = _chgnet_launch_guard(controller)
        if guard is not None:
            return guard
        input_file = _ws_structure(controller, _s(args, "input", ""))
        fmax = float(_float(args, "fmax", 0.05))
        max_steps = int(_int(args, "max_steps", 300))
        device = str(_s(args, "device", "auto") or "auto")
        job = chgnet_jobs.start_opt(controller.workspace_dir, input_file, mode="bulk", fmax=fmax, max_steps=max_steps,
                                    output=_s(args, "output"), device=device)
        return format_job_status(controller, chgnet_jobs.JOB_MANAGER.status(job.id))
    except Exception as exc:  # noqa: BLE001
        return fail(f"提交 CHGNet 体相优化失败：{exc}")


@tool(
    "chgnet_single_point",
    "CHGNet 单点能计算（固定结构，不移动任何原子）：返回总能量、原子受力（最大力/RMS 力）与应力。"
    "使用项目内置 CHGNet 运行器；输入结构必须位于当前工作区内；输出写入输入结构所在目录："
    "CONTCAR_sp / OSZICAR / OUTCAR / chgnet_single_point.log。任务严格串行后台执行，对话中自动等待完成。"
    "注意：只有用户明确要求使用 CHGNet 计算（如明确提到 CHGNet/单点能/能量/受力）时才允许调用。",
    {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "输入结构文件路径（相对工作区）"},
            "output": {"type": "string", "description": "输出结构文件名（默认 CONTCAR_sp，原样回写）"},
            "device": {"type": "string", "enum": ["auto", "cuda", "cpu"], "description": "计算设备，默认 auto"},
        },
        "required": ["input"],
    },
)
def t_chgnet_single_point(controller, args):
    try:
        guard = _chgnet_launch_guard(controller)
        if guard is not None:
            return guard
        input_file = _ws_structure(controller, _s(args, "input", ""))
        device = str(_s(args, "device", "auto") or "auto")
        job = chgnet_jobs.start_single_point(controller.workspace_dir, input_file, output=_s(args, "output"), device=device)
        return format_job_status(controller, chgnet_jobs.JOB_MANAGER.status(job.id))
    except Exception as exc:  # noqa: BLE001
        return fail(f"提交 CHGNet 单点能计算失败：{exc}")


# --------------------------------------------------------------------------- #
# 非晶结构构建智能体工具
# --------------------------------------------------------------------------- #
def _protocol_from_args(args: dict[str, Any]) -> dict[str, Any]:
    preset = str(_s(args, "preset", amorphous.DEFAULT_PRESET) or amorphous.DEFAULT_PRESET)
    stages = args.get("stages")
    if isinstance(stages, str) and stages.strip():
        import json as _json

        try:
            stages = _json.loads(stages)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"stages 需要是 5 个阶段对象的数组（JSON 解析失败：{exc}）") from exc
    durations = args.get("durations_ps")
    steps = args.get("steps")
    prep_t = args.get("preparation_temperature")
    eq_t = args.get("equilibration_temperature")
    return amorphous.build_protocol(
        preset=preset,
        durations_ps=durations,
        steps=steps,
        stages=stages if isinstance(stages, list) and stages else None,
        timestep_fs=float(_float(args, "timestep_fs", amorphous.DEFAULT_TIMESTEP_FS)),
        low_temperature=float(_float(args, "low_temperature", amorphous.DEFAULT_LOW_TEMPERATURE)),
        preparation_temperature=None if prep_t in (None, "") else float(prep_t),
        melting_temperature=float(_float(args, "melting_temperature", amorphous.DEFAULT_MELTING_TEMPERATURE)),
        equilibration_temperature=None if eq_t in (None, "") else float(eq_t),
        ramp_chunks=int(_int(args, "ramp_chunks", amorphous.DEFAULT_RAMP_CHUNKS)),
        thermostat=str(_s(args, "thermostat", amorphous.DEFAULT_THERMOSTAT) or amorphous.DEFAULT_THERMOSTAT),
        ensemble=str(_s(args, "ensemble", "nvt") or "nvt"),
        loginterval=int(_int(args, "loginterval", amorphous.DEFAULT_LOGINTERVAL)),
        seed=int(_int(args, "seed", amorphous.DEFAULT_SEED)),
    )


_STAGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "description": "单个阶段参数（可自定义起止温度、步数或时长、子段数）",
    "properties": {
        "name": {"type": "string", "enum": list(amorphous.STAGE_ORDER), "description": "阶段名（按顺序可省略，默认 preparation / melting / melting_plateau / quenching / equilibration）"},
        "start_temperature": {"type": "number", "description": "起始温度 K（必须等于上一阶段结束温度以实现首尾连接）"},
        "end_temperature": {"type": "number", "description": "结束温度 K"},
        "steps": {"type": "integer", "description": "该阶段总步数（与 duration_ps 二选一；优先使用 steps）"},
        "duration_ps": {"type": "number", "description": "该阶段时长 ps（与 steps 二选一；换算为整数步）"},
        "ramp_chunks": {"type": "integer", "description": "可选：该段为升温/降温斜坡时拆分的子段数"},
    },
}

_AMORPHOUS_PROPS: dict[str, Any] = {
    "preset": {"type": "string", "enum": ["standard", "image", "quick", "custom"], "description": "参考预设（仅作基线，参数可按需覆盖）：standard（默认 26 ps）/ image（示意图 260 ps：0-20-75-125-185-260 ps）/ quick（2.6 ps 测试）/ custom（自定义时长/步数/stages）"},
    "stages": {"type": "array", "items": _STAGE_SCHEMA, "description": "可选：完整自定义 5 个阶段（顺序 preparation → melting → melting_plateau → quenching → equilibration）；每段给 start_temperature / end_temperature 与 steps（或 duration_ps），相邻段温度必须首尾相连（前段结束=后段起始）；提供 stages 时忽略 durations_ps/steps/温度节点与预设"},
    "durations_ps": {"type": "array", "items": {"type": "number"}, "description": "可选：五段时长（ps）[preparation, melting, melting_plateau, quenching, equilibration]；每个阶段 >0，且与 timestep 换算为整数步（否则请用 steps）"},
    "steps": {"type": "array", "items": {"type": "integer"}, "description": "可选：五段步数（正整数）[preparation, melting, melting_plateau, quenching, equilibration]；直接指定每段步数（时长=steps×timestep/1000 ps），优先于 durations_ps"},
    "timestep_fs": {"type": "number", "description": "统一时间步长 fs（0.25–2.0，可修改；默认 1.0；含 H 体系建议 ≤1.0）"},
    "low_temperature": {"type": "number", "description": "低温基线 K（默认 300；未单独给 preparation_temperature / equilibration_temperature 时用于 Preparation 与 Equilibration，并作为 Quenching 终点）"},
    "preparation_temperature": {"type": "number", "description": "可选：Preparation 恒温温度 K（默认等于 low_temperature）"},
    "melting_temperature": {"type": "number", "description": "熔化平台温度 K（默认 1500，可修改；需高于 Preparation 温度）"},
    "equilibration_temperature": {"type": "number", "description": "可选：Equilibration 恒温（及 Quenching 终点）温度 K（默认等于 low_temperature）"},
    "ramp_chunks": {"type": "integer", "description": "升温/淬火斜坡默认拆分的子段数（默认 10，可修改）"},
    "thermostat": {"type": "string", "description": "恒温器：Nose-Hoover（默认）/ Berendsen / Berendsen_inhomogeneous"},
    "loginterval": {"type": "integer", "description": "轨迹/日志记录间隔步数（默认 10）"},
    "seed": {"type": "integer", "description": "随机种子（默认 42）"},
}


@tool(
    "plan_amorphous_protocol",
    "规划并严格校验五段首尾连接非晶构建协议（只读，不提交计算）："
    "Preparation（准备）→ Melting（升温熔化）→ Melting plateau（熔化平台）→ Quenching（降温淬火）→ Equilibration（平衡）。"
    "注意：温度、步长、步数/时长参数均可修改，不要求与示意图完全一致——可用 stages 逐段给出起止温度与 steps/duration_ps，"
    "或用 preparation_temperature / low_temperature / melting_temperature / equilibration_temperature + timestep_fs + steps 或 durations_ps 组合；"
    "preset（standard/image/quick）仅作参考基线。校验内容：5 段顺序、相邻段温度首尾连接（前段结束温度=后段起始温度）、时间轴/步数连续累计、"
    "统一 timestep 下每段 steps × timestep_fs = duration_ps、升温/淬火子段线性拆分且子段温度/时间/步数守恒、总步数上限；"
    "返回 Markdown 参数表、校验项与完整协议 JSON（含 warnings 语义提示）。",
    {"type": "object", "properties": _AMORPHOUS_PROPS},
)
def t_plan_amorphous_protocol(controller, args):
    try:
        protocol = _protocol_from_args(args)
        validation = amorphous.validate_protocol(protocol)
    except Exception as exc:  # noqa: BLE001
        return fail(f"非晶协议参数校验失败：{exc}")
    md = amorphous.format_protocol_markdown(protocol, validation)
    md += (
        "\n\n参数说明：温度与时长单位分别为 K 与 ps；步长与每段步数/时长、各段起止温度均可按材料与算力自由修改（不要求与示意图完全一致）；"
        "升温/淬火阶段各拆分为 "
        f"{protocol.get('ramp_chunks')} 个子段线性控温；执行时每段直接复用上一段最终结构/速度（不重置速度），"
        "因此时间与温度曲线首尾连接。确认参数后调用 build_amorphous_structure 提交计算；"
        "建议先用 preset=quick 或小体系短步数测试后再跑完整 protocol。"
    )
    return ok(md, protocol=protocol, validation=validation)


@tool(
    "build_amorphous_structure",
    "构建非晶结构（非晶构建智能体核心工具）：按五段首尾连接熔融-淬火协议运行 CHGNet AIMD（Preparation → Melting → Melting plateau → Quenching → Equilibration）。"
    "参考非晶形成动力学：高温熔化使原子高度无序，快速降温淬火使无序结构被冻结，再低温平衡得到非晶结构。"
    "温度、步长（timestep_fs）、每段步数/时长（steps / durations_ps / stages）均可修改，不必与示意图一致；"
    "必须仔细设置参数：协议校验温度首尾连接、时间/步数连续、每段 steps×timestep=duration；"
    "每段直接以上一段最终原子位置/晶胞/速度作为初态（不重置速度），并在运行中逐一校验连续性。"
    "输入可指定工作区内结构文件 input；省略 input 时自动保存当前活动文档到工作区 amorphous_run/<名称>_<时间>/POSCAR。"
    "输出全部写入输入结构所在目录：CONTCAR_amorphous / OSZICAR / XDATCAR / OUTCAR / log.dat / md_out.traj / md_out.log / protocol.json。"
    "dry_run=true 时只检查输入与协议并返回规划表，不提交计算；任务进入 CHGNet 串行后台队列，界面保持可操作并自动等待完成。"
    "注意：AIMD 计算量较大，建议先确认体系原子数、时长与总步数（可用 preset=quick 测试后再跑完整协议）。"
    "只有用户明确要求非晶 AIMD/CHGNet 计算时才允许非 dry_run 提交；dry_run 规划不启动计算。",
    {
        "type": "object",
        "properties": {
            "input": {"type": "string", "description": "可选：输入结构文件路径（相对工作区）；省略则使用当前活动文档并自动保存"},
            "output": {"type": "string", "description": "最终结构文件名（默认 CONTCAR_amorphous，写入输入结构同目录）"},
            "device": {"type": "string", "enum": ["auto", "cuda", "cpu"], "description": "计算设备，默认 auto"},
            "dry_run": {"type": "boolean", "description": "为 true 时只校验协议/输入并返回规划，不提交计算"},
            **_AMORPHOUS_PROPS,
        },
    },
)
def t_build_amorphous_structure(controller, args):
    dry_run = _bool(args, "dry_run", False)
    if not dry_run:
        guard = _chgnet_launch_guard(controller)
        if guard is not None:
            return guard
    try:
        protocol = _protocol_from_args(args)
        validation = amorphous.validate_protocol(protocol)
    except Exception as exc:  # noqa: BLE001
        return fail(f"非晶协议参数校验失败：{exc}")
    raw_input = _s(args, "input", "")
    try:
        if raw_input not in (None, ""):
            input_file = _ws_structure(controller, raw_input)
        else:
            # 使用当前活动文档：自动保存到工作区 amorphous_run/<安全名称>_<时间>/POSCAR
            from ..core import format_convert  # noqa: PLC0415

            doc = controller.active_doc() if hasattr(controller, "active_doc") else None
            if doc is None:
                return fail("缺少 input 且当前没有打开的结构文档；请先用 open_structure / 建模生成结构，或提供工作区内结构文件路径 input")
            atoms = getattr(doc, "atoms", None)
            if atoms is None or len(atoms) == 0:
                return fail("当前活动文档没有原子，无法构建非晶结构")
            ws = _workspace(controller)
            safe_title = re.sub(r'[\\/:*?"<>|\s]+', "_", str(getattr(doc, "title", "structure") or "structure")).strip("_")[:40] or "structure"
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            out_dir = ws / "amorphous_run" / f"{safe_title}_{stamp}"
            out_dir.mkdir(parents=True, exist_ok=True)
            input_file = out_dir / "POSCAR"
            format_convert.write_structure_any(atoms, input_file, fmt="poscar", comment=f"Amorphous input ({safe_title})")
        if dry_run:
            md = amorphous.format_protocol_markdown(protocol, validation)
            rel_in = _rel(input_file, _workspace(controller))
            return ok(
                f"非晶构建计划（dry_run，未提交计算）：\n- 输入结构：`{rel_in}`\n" + md,
                dry_run=True, input=str(input_file), relative_input=rel_in, protocol=protocol, validation=validation,
            )
        device = str(_s(args, "device", "auto") or "auto")
        job = chgnet_jobs.start_amorphous(controller.workspace_dir, input_file, protocol, output=_s(args, "output"), device=device)
        result = format_job_status(controller, chgnet_jobs.JOB_MANAGER.status(job.id))
        if result.get("ok"):
            result["message"] = (
                f"已提交非晶构建 AIMD 任务（五段首尾连接协议，{protocol['total_duration_ps']} ps / {protocol['total_steps']} 步，"
                f"输入 `{_rel(input_file, _workspace(controller))}`）。\n" + str(result.get("message") or "")
            )
        return result
    except Exception as exc:  # noqa: BLE001
        return fail(f"提交非晶结构构建失败：{exc}")
