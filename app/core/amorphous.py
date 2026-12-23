"""非晶结构构建协议（五段首尾连接熔融-淬火 AIMD 协议）与参数校验。

参考非晶形成的动力学/热力学过程：
  制备（Preparation）→ 升温熔化（Melting ramp）→ 高温熔化平台（Melting plateau）→
  降温淬火（Quenching ramp）→ 低温平衡（Equilibration）
五段温度曲线**首尾连接**：后一段的起始温度 = 前一段的结束温度（温度连续性），
并且 AIMD 执行时后一段直接以上一段最后一帧的原子位置、晶胞与速度（momenta）作为初始条件
（结构/动力学连续性，不重新初始化速度），整条时间轴连续累计。

`preset="image"` 使用示意图时间轴：0–20–75–125–185–260 ps，300 → 1500 → 1500 → 300 → 300 K；
`preset="standard"`（默认）为按相同比例缩放 1/10 的 26 ps 版本；`preset="quick"` 为 2.6 ps 快速测试版。
"""
from __future__ import annotations

import copy
from typing import Any

STAGE_ORDER = ("preparation", "melting", "melting_plateau", "quenching", "equilibration")
STAGE_LABELS = {
    "preparation": "Preparation",
    "melting": "Melting",
    "melting_plateau": "Melting (plateau)",
    "quenching": "Quenching",
    "equilibration": "Equilibration",
}
PRESETS_PS: dict[str, list[float]] = {
    # 对应示意图 0–20–75–125–185–260 ps（总 260 ps）
    "image": [20.0, 55.0, 50.0, 60.0, 75.0],
    # 按示意图比例缩放 1/10（总 26 ps，适合常规 CHGNet 演示）
    "standard": [2.0, 5.5, 5.0, 6.0, 7.5],
    # 快速测试版（总 2.6 ps）
    "quick": [0.2, 0.55, 0.5, 0.6, 0.75],
}
DEFAULT_PRESET = "standard"
DEFAULT_TIMESTEP_FS = 1.0
DEFAULT_LOW_TEMPERATURE = 300.0
DEFAULT_MELTING_TEMPERATURE = 1500.0
DEFAULT_RAMP_CHUNKS = 10
DEFAULT_THERMOSTAT = "Nose-Hoover"
DEFAULT_LOGINTERVAL = 10
DEFAULT_SEED = 42
MAX_TOTAL_STEPS_DEFAULT = 500000


def _normalize_durations(raw: Any = None, preset: str = DEFAULT_PRESET) -> dict[str, float]:
    preset_key = str(preset or DEFAULT_PRESET).strip().lower()
    if raw is None:
        if preset_key not in PRESETS_PS:
            raise ValueError(f"未知的非晶协议预设：{preset}（可用：image / standard / quick / custom）")
        values = PRESETS_PS[preset_key]
    else:
        if isinstance(raw, dict):
            missing = [k for k in STAGE_ORDER if k not in raw]
            if missing:
                raise ValueError(f"durations_ps 字典缺少阶段：{', '.join(missing)}")
            values = [raw[k] for k in STAGE_ORDER]
        elif isinstance(raw, (list, tuple)):
            if len(raw) != 5:
                raise ValueError("durations_ps 列表必须恰好包含 5 个阶段时长（ps）：preparation, melting, melting_plateau, quenching, equilibration")
            values = list(raw)
        else:
            raise ValueError("durations_ps 必须是长度为 5 的列表或包含 5 个阶段键的字典")
    out: dict[str, float] = {}
    for name, value in zip(STAGE_ORDER, values):
        try:
            v = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"阶段 {name} 的时长不是有效数字：{value!r}") from exc
        if not (v > 0):
            raise ValueError(f"阶段 {name} 的时长必须大于 0 ps（当前 {v}）")
        out[name] = round(v, 6)
    return out


def build_protocol(
    *,
    preset: str = DEFAULT_PRESET,
    durations_ps: Any = None,
    timestep_fs: float = DEFAULT_TIMESTEP_FS,
    low_temperature: float = DEFAULT_LOW_TEMPERATURE,
    melting_temperature: float = DEFAULT_MELTING_TEMPERATURE,
    ramp_chunks: int = DEFAULT_RAMP_CHUNKS,
    thermostat: str = DEFAULT_THERMOSTAT,
    ensemble: str = "nvt",
    loginterval: int = DEFAULT_LOGINTERVAL,
    seed: int = DEFAULT_SEED,
    max_total_steps: int = MAX_TOTAL_STEPS_DEFAULT,
) -> dict[str, Any]:
    """构造五段首尾连接协议并完成参数校验（返回含 stages / segments 的可执行协议）。"""
    dt = float(timestep_fs)
    if not (0.25 <= dt <= 2.0):
        raise ValueError(f"timestep_fs 必须在 0.25–2.0 fs 之间（当前 {dt}；含 H 体系建议 0.5–1.0 fs）")
    low_t = float(low_temperature)
    melt_t = float(melting_temperature)
    if not (low_t > 0):
        raise ValueError(f"low_temperature 必须大于 0 K（当前 {low_t}）")
    if not (melt_t > low_t):
        raise ValueError(f"melting_temperature（{melt_t} K）必须高于 low_temperature（{low_t} K）")
    if melt_t < 800.0:
        raise ValueError(f"melting_temperature={melt_t} K 偏低，难以实现非晶熔化；建议 ≥ 1000–1500 K（依材料熔点调整）")
    chunks = int(ramp_chunks)
    if chunks < 1:
        raise ValueError("ramp_chunks 必须 ≥ 1")
    if chunks > 200:
        raise ValueError("ramp_chunks 过大（最多 200），否则段数过多")
    logint = int(loginterval)
    if logint < 1:
        raise ValueError("loginterval 必须 ≥ 1")
    thermostat_name = str(thermostat or DEFAULT_THERMOSTAT).strip()
    if thermostat_name.lower() not in ("nose-hoover", "berendsen", "berendsen_inhomogeneous"):
        raise ValueError(f"不支持的恒温器：{thermostat_name}（可用 Nose-Hoover / Berendsen / Berendsen_inhomogeneous）")
    ensemble_name = str(ensemble or "nvt").strip().lower()
    if ensemble_name not in ("nvt", "nve"):
        raise ValueError("非晶熔融-淬火协议仅支持 nvt（或 nve）；推荐 nvt")
    durations = _normalize_durations(durations_ps, preset)

    specs = [
        ("preparation", "hold", low_t, low_t),
        ("melting", "ramp", low_t, melt_t),
        ("melting_plateau", "hold", melt_t, melt_t),
        ("quenching", "ramp", melt_t, low_t),
        ("equilibration", "hold", low_t, low_t),
    ]
    stages: list[dict[str, Any]] = []
    segments: list[dict[str, Any]] = []
    time_cursor = 0.0
    step_cursor = 0
    for i, (name, mode, start_t, end_t) in enumerate(specs):
        dur = durations[name]
        exact_steps = dur * 1000.0 / dt
        steps = int(round(exact_steps))
        if steps < 1:
            raise ValueError(f"阶段 {name} 的时长 {dur} ps 在 timestep={dt} fs 下不足 1 步（至少需要 {dt / 1000.0} ps）")
        if abs(steps * dt / 1000.0 - dur) > 1e-4:
            raise ValueError(f"阶段 {name} 的时长 {dur} ps 无法被 timestep={dt} fs 整除（steps×dt/1000={steps * dt / 1000.0} ps）")
        stage = {
            "index": i + 1,
            "name": name,
            "label": STAGE_LABELS[name],
            "mode": mode,
            "start_temperature": float(start_t),
            "end_temperature": float(end_t),
            "duration_ps": dur,
            "steps": steps,
            "timestep_fs": dt,
            "start_time_ps": round(time_cursor, 6),
            "end_time_ps": round(time_cursor + steps * dt / 1000.0, 6),
            "start_step": step_cursor + 1,
            "end_step": step_cursor + steps,
            "thermostat": thermostat_name,
            "ramp_chunks": chunks if mode == "ramp" else 1,
        }
        stages.append(stage)
        if mode == "hold":
            segments.append({
                "stage_index": i + 1,
                "stage_name": name,
                "stage_label": STAGE_LABELS[name],
                "chunk_index": 1,
                "chunk_total": 1,
                "target_temperature": float(start_t),
                "start_temperature": float(start_t),
                "end_temperature": float(end_t),
                "steps": steps,
                "timestep_fs": dt,
                "start_time_ps": round(time_cursor, 6),
                "end_time_ps": round(time_cursor + steps * dt / 1000.0, 6),
                "start_step": step_cursor + 1,
                "end_step": step_cursor + steps,
            })
        else:
            c = min(chunks, steps)
            base, rem = divmod(steps, c)
            chunk_steps = [base + (1 if k < rem else 0) for k in range(c)]
            seg_step_cursor = step_cursor
            consumed = 0
            for k in range(c):
                n_k = chunk_steps[k]
                prev_frac = consumed / steps
                consumed += n_k
                frac = consumed / steps
                t_start_k = start_t + (end_t - start_t) * prev_frac
                t_end_k = end_t if k == c - 1 else start_t + (end_t - start_t) * frac
                seg_t0 = time_cursor + (seg_step_cursor - step_cursor) * dt / 1000.0
                seg_t1 = seg_t0 + n_k * dt / 1000.0
                segments.append({
                    "stage_index": i + 1,
                    "stage_name": name,
                    "stage_label": STAGE_LABELS[name],
                    "chunk_index": k + 1,
                    "chunk_total": c,
                    "target_temperature": round(float(t_end_k), 6),
                    "start_temperature": round(float(t_start_k), 6),
                    "end_temperature": round(float(t_end_k), 6),
                    "steps": n_k,
                    "timestep_fs": dt,
                    "start_time_ps": round(seg_t0, 6),
                    "end_time_ps": round(seg_t1, 6),
                    "start_step": seg_step_cursor + 1,
                    "end_step": seg_step_cursor + n_k,
                })
                seg_step_cursor += n_k
        time_cursor += steps * dt / 1000.0
        step_cursor += steps

    total_steps = step_cursor
    if total_steps > int(max_total_steps):
        raise ValueError(
            f"协议总步数 {total_steps} 超过上限 max_total_steps={max_total_steps}；"
            "请缩短时长/增大 timestep 或提高 max_total_steps（注意 AIMD 计算耗时）"
        )
    protocol = {
        "name": "amorphous-5stage",
        "preset": str(preset or ("custom" if durations_ps is not None else DEFAULT_PRESET)).lower(),
        "description": "五段首尾连接非晶熔融-淬火协议：Preparation → Melting → Melting plateau → Quenching → Equilibration",
        "ensemble": ensemble_name,
        "thermostat": thermostat_name,
        "timestep_fs": dt,
        "loginterval": logint,
        "seed": int(seed),
        "low_temperature": low_t,
        "melting_temperature": melt_t,
        "durations_ps": durations,
        "ramp_chunks": chunks,
        "total_duration_ps": round(time_cursor, 6),
        "total_steps": total_steps,
        "max_total_steps": int(max_total_steps),
        "stages": stages,
        "segments": segments,
        "continuity": {
            "temperature_head_to_tail": True,
            "structure_head_to_tail": True,
            "time_cumulative": True,
            "description": "每段起始温度=上一段结束温度；AIMD 执行时每段以上一段最终原子位置/晶胞/速度作为初始条件（不重置速度）。",
        },
    }
    validate_protocol(protocol)
    return protocol


def validate_protocol(protocol: dict[str, Any]) -> dict[str, Any]:
    """严格校验五段首尾连接协议；返回校验摘要，参数不合法时抛出带原因的 ValueError。"""
    if not isinstance(protocol, dict):
        raise ValueError("协议必须是对象")
    stages = protocol.get("stages")
    if not isinstance(stages, list) or len(stages) != 5:
        raise ValueError("非晶协议必须恰好包含 5 个阶段（preparation / melting / melting_plateau / quenching / equilibration）")
    names = tuple(str(s.get("name") or "") for s in stages)
    if names != STAGE_ORDER:
        raise ValueError(f"阶段顺序/名称必须为 {STAGE_ORDER}，当前为 {names}")
    dt = float(protocol.get("timestep_fs") or 0)
    if not (0.25 <= dt <= 2.0):
        raise ValueError(f"timestep_fs 不合法：{dt}")
    tol_t = 1e-4
    tol_time = 1e-3
    time_cursor = 0.0
    step_cursor = 0
    warnings: list[str] = []
    for i, st in enumerate(stages):
        name = st["name"]
        for key in ("start_temperature", "end_temperature", "duration_ps", "steps"):
            if key not in st:
                raise ValueError(f"阶段 {name} 缺少字段 {key}")
        start_t = float(st["start_temperature"])
        end_t = float(st["end_temperature"])
        dur = float(st["duration_ps"])
        steps = int(st["steps"])
        if start_t <= 0 or end_t <= 0:
            raise ValueError(f"阶段 {name} 温度必须 > 0 K（当前 {start_t} → {end_t}）")
        if dur <= 0 or steps < 1:
            raise ValueError(f"阶段 {name} 时长/步数必须为正（duration_ps={dur}, steps={steps}）")
        if abs(steps * dt / 1000.0 - dur) > tol_time:
            raise ValueError(
                f"阶段 {name} 的步骤与时间不匹配：steps={steps} × timestep={dt} fs = {steps * dt / 1000.0:.6f} ps ≠ duration_ps={dur}"
            )
        mode = str(st.get("mode") or ("hold" if abs(end_t - start_t) < tol_t else "ramp"))
        if mode == "hold" and abs(end_t - start_t) > tol_t:
            raise ValueError(f"阶段 {name} 为 hold 但 start_temperature != end_temperature")
        if mode == "ramp" and abs(end_t - start_t) <= tol_t:
            raise ValueError(f"阶段 {name} 为 ramp 但起止温度相同")
        if i > 0:
            prev = stages[i - 1]
            prev_end = float(prev["end_temperature"])
            if abs(start_t - prev_end) > tol_t:
                raise ValueError(
                    f"温度曲线未首尾连接：阶段 {prev['name']} 结束温度 {prev_end} K ≠ 阶段 {name} 起始温度 {start_t} K"
                )
            if abs(float(st.get("start_time_ps", time_cursor)) - time_cursor) > tol_time:
                raise ValueError(f"时间轴不连续：阶段 {name} 起始时间与上一阶段结束时间不一致")
        if abs(float(st.get("start_time_ps", time_cursor)) - time_cursor) > tol_time:
            raise ValueError(f"阶段 {name} 起始时间 {st.get('start_time_ps')} 与累计时间 {time_cursor} 不一致")
        if abs(float(st.get("end_time_ps", time_cursor + dur)) - (time_cursor + dur)) > tol_time:
            raise ValueError(f"阶段 {name} 结束时间 {st.get('end_time_ps')} 与累计时间 {time_cursor + dur} 不一致")
        if int(st.get("start_step", step_cursor + 1)) != step_cursor + 1:
            raise ValueError(f"阶段 {name} 起始步数与上一阶段不连续")
        if int(st.get("end_step", step_cursor + steps)) != step_cursor + steps:
            raise ValueError(f"阶段 {name} 结束步数不连续")
        time_cursor += dur
        step_cursor += steps
    # 5 段形态校验
    s0, s1, s2, s3, s4 = stages
    if abs(float(s0["start_temperature"]) - float(s0["end_temperature"])) > tol_t:
        raise ValueError("Preparation 阶段应为恒温保持（start=end）")
    if not (float(s0["end_temperature"]) < float(s1["end_temperature"])):
        raise ValueError("Melting 阶段应为升温（end_temperature > start_temperature）")
    if abs(float(s1["end_temperature"]) - float(s2["start_temperature"])) > tol_t or abs(float(s2["start_temperature"]) - float(s2["end_temperature"])) > tol_t:
        raise ValueError("Melting plateau 阶段应恒温保持且温度等于 Melting 结束温度")
    if not (float(s3["start_temperature"]) > float(s3["end_temperature"])):
        raise ValueError("Quenching 阶段应为降温（end_temperature < start_temperature）")
    if abs(float(s3["end_temperature"]) - float(s4["start_temperature"])) > tol_t or abs(float(s4["start_temperature"]) - float(s4["end_temperature"])) > tol_t:
        raise ValueError("Equilibration 阶段应恒温保持且温度等于 Quenching 结束温度")
    if abs(float(s4["end_temperature"]) - float(s0["start_temperature"])) > tol_t:
        warnings.append("Equilibration 温度与 Preparation 温度不同（非对称循环），请确认是否符合预期")

    total_steps = step_cursor
    if "total_steps" in protocol and int(protocol["total_steps"]) != total_steps:
        raise ValueError(f"total_steps 不一致：{protocol['total_steps']} ≠ 各阶段之和 {total_steps}")
    if "total_duration_ps" in protocol and abs(float(protocol["total_duration_ps"]) - time_cursor) > tol_time:
        raise ValueError(f"total_duration_ps 不一致：{protocol['total_duration_ps']} ≠ 各阶段之和 {time_cursor}")
    max_total = int(protocol.get("max_total_steps") or MAX_TOTAL_STEPS_DEFAULT)
    if total_steps > max_total:
        raise ValueError(f"总步数 {total_steps} 超过 max_total_steps={max_total}")

    segments = protocol.get("segments")
    if isinstance(segments, list) and segments:
        seg_time = 0.0
        seg_step = 0
        seg_t_prev = float(segments[0].get("start_temperature", s0["start_temperature"]))
        for seg in segments:
            n = int(seg.get("steps") or 0)
            if n < 1:
                raise ValueError("segments 中存在非正步数")
            t0 = float(seg.get("start_temperature"))
            t1 = float(seg.get("end_temperature"))
            if abs(t0 - seg_t_prev) > tol_t:
                raise ValueError(f"子段温度未首尾连接：{t0} ≠ 上一子段结束温度 {seg_t_prev}")
            if abs(float(seg.get("end_time_ps")) - (seg_time + n * dt / 1000.0)) > tol_time:
                raise ValueError("子段时间轴不连续")
            if abs(float(seg.get("start_time_ps")) - seg_time) > tol_time:
                raise ValueError("子段起始时间不连续")
            seg_time += n * dt / 1000.0
            seg_step += n
            seg_t_prev = t1
        if seg_step != total_steps:
            raise ValueError(f"segments 步数之和 {seg_step} ≠ stages 总步数 {total_steps}")
        if abs(seg_time - time_cursor) > tol_time:
            raise ValueError("segments 总时长与 stages 不一致")
        if abs(seg_t_prev - float(s4["end_temperature"])) > tol_t:
            raise ValueError("segments 最终温度与 Equilibration 结束温度不一致")

    if dt > 1.5:
        warnings.append(f"timestep_fs={dt} fs 偏大，含轻元素（H/C/N/O）的高温 AIMD 建议 ≤ 1.0 fs")
    if any("H" in str(st.get("formula", "")) for st in []):
        pass
    return {
        "valid": True,
        "stages": 5,
        "total_steps": total_steps,
        "total_duration_ps": round(time_cursor, 6),
        "timestep_fs": dt,
        "temperature_path": [float(s["start_temperature"]) for s in stages] + [float(stages[-1]["end_temperature"])],
        "time_boundaries_ps": [float(s["start_time_ps"]) for s in stages] + [round(time_cursor, 6)],
        "warnings": warnings,
        "checks": {
            "five_stages_in_order": True,
            "temperature_head_to_tail": True,
            "time_cumulative": True,
            "steps_match_duration": True,
            "structure_continuity_required": True,
        },
    }


def format_protocol_markdown(protocol: dict[str, Any], validation: dict[str, Any] | None = None) -> str:
    """把协议格式化为易读的 Markdown 表格（供智能体/用户核对参数）。"""
    val = validation or validate_protocol(protocol)
    lines = [
        "## 五段首尾连接非晶 AIMD 协议",
        f"- 总时长：**{protocol['total_duration_ps']} ps**（{protocol['total_steps']} 步）；时间步长：{protocol['timestep_fs']} fs；"
        f"系综：{protocol.get('ensemble', 'nvt')}；恒温器：{protocol.get('thermostat')}；日志间隔：{protocol.get('loginterval')} 步",
        f"- 温度路径：{protocol['low_temperature']:g} K → 熔化 {protocol['melting_temperature']:g} K（平台）→ {protocol['low_temperature']:g} K（平衡）；"
        f"升温/淬火各分 {protocol.get('ramp_chunks')} 个子段线性控温",
        "",
        "| 阶段 | 模式 | 起始温度 (K) | 结束温度 (K) | 时长 (ps) | 步数 | 时间段 (ps) |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for st in protocol["stages"]:
        lines.append(
            f"| {st['index']}. {st['name']}（{st['label']}） | {st['mode']} | {st['start_temperature']:g} | {st['end_temperature']:g} | "
            f"{st['duration_ps']:g} | {st['steps']} | {st['start_time_ps']:g} → {st['end_time_ps']:g} |"
        )
    lines.append("")
    lines.append("首尾连接校验：")
    for key, label in (
        ("five_stages_in_order", "5 个阶段顺序正确（Preparation → Melting → Melting plateau → Quenching → Equilibration）"),
        ("temperature_head_to_tail", "相邻阶段温度首尾相连（前段结束温度 = 后段起始温度）"),
        ("time_cumulative", "时间轴与步数连续累计（无重叠/无空隙）"),
        ("steps_match_duration", "每阶段 steps × timestep = duration_ps"),
        ("structure_continuity_required", "执行时每段以上一段最终结构/速度作为初态（不重置速度）"),
    ):
        if key in val.get("checks", {}):
            lines.append(f"- ✓ {label}")
    for w in val.get("warnings") or []:
        lines.append(f"- ⚠ {w}")
    return "\n".join(lines)
