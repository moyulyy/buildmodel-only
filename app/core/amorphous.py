"""非晶结构构建协议（五段首尾连接熔融-淬火 AIMD 协议）与参数校验。

五段温度曲线**首尾连接**：后一段的起始温度 = 前一段的结束温度（温度连续性），
并且 AIMD 执行时后一段直接以上一段最后一帧的原子位置、晶胞与速度（momenta）作为初始条件
（结构/动力学连续性，不重新初始化速度），整条时间轴连续累计。

参数完全可自定义（并非固定为示意图数值）：
- 温度：`preparation_temperature` / `low_temperature`、`melting_temperature`、
  `equilibration_temperature`（默认等于 low_temperature），或通过 `stages` 逐段给出起止温度；
- 步长：`timestep_fs`（0.25–2.0 fs；全阶段统一，含 H 体系建议 ≤1.0 fs）；
- 步数 / 时长：每段可用 `durations_ps`（5 段时长 ps）或 `steps`（5 段步数）指定，
  或直接传 `stages`（每段 start_temperature / end_temperature / steps 或 duration_ps）；
- 升温/淬火斜坡按 `ramp_chunks` 拆成子段线性控温。

`preset="image"` 仅是把示意图时间轴（0–20–75–125–185–260 ps，300 → 1500 → 1500 → 300 → 300 K）
作为参考预设；`preset="standard"`（默认，按比例缩放 1/10 的 26 ps 版本）与 `preset="quick"`（2.6 ps）
同样只是参考基线，可按实际材料与算力自由修改上述参数。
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
    # 示意图参考时间轴 0–20–75–125–185–260 ps（总 260 ps）
    "image": [20.0, 55.0, 50.0, 60.0, 75.0],
    # 参考基线：按示意图比例缩放 1/10（总 26 ps，适合常规演示）
    "standard": [2.0, 5.5, 5.0, 6.0, 7.5],
    # 快速测试参考（总 2.6 ps）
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


def _validate_timestep(value: Any) -> float:
    try:
        dt = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"timestep_fs 不是有效数字：{value!r}") from exc
    if not (0.25 <= dt <= 2.0):
        raise ValueError(f"timestep_fs 必须在 0.25–2.0 fs 之间（当前 {dt}；含 H 体系建议 0.5–1.0 fs）")
    return dt


def _validate_thermostat(value: Any) -> str:
    name = str(value or DEFAULT_THERMOSTAT).strip()
    if name.lower() not in ("nose-hoover", "berendsen", "berendsen_inhomogeneous"):
        raise ValueError(f"不支持的恒温器：{name}（可用 Nose-Hoover / Berendsen / Berendsen_inhomogeneous）")
    return name


def _normalize_durations(raw: Any = None, preset: str = DEFAULT_PRESET) -> dict[str, float]:
    preset_key = str(preset or DEFAULT_PRESET).strip().lower()
    if raw is None:
        if preset_key not in PRESETS_PS:
            raise ValueError(f"未知的非晶协议预设：{preset}（可用：image / standard / quick / custom；自定义请提供 durations_ps / steps / stages）")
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


def _normalize_steps(raw: Any) -> dict[str, int] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        missing = [k for k in STAGE_ORDER if k not in raw]
        if missing:
            raise ValueError(f"steps 字典缺少阶段：{', '.join(missing)}")
        values = [raw[k] for k in STAGE_ORDER]
    elif isinstance(raw, (list, tuple)):
        if len(raw) != 5:
            raise ValueError("steps 列表必须恰好包含 5 个阶段步数：preparation, melting, melting_plateau, quenching, equilibration")
        values = list(raw)
    else:
        # 单个整数：五段均分/统一每段步数（不推荐，仅兼容）
        values = [raw] * 5
    out: dict[str, int] = {}
    for name, value in zip(STAGE_ORDER, values):
        try:
            v = float(value)
            iv = int(round(v))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"阶段 {name} 的步数不是有效整数：{value!r}") from exc
        if abs(v - iv) > 1e-9 or iv < 1:
            raise ValueError(f"阶段 {name} 的步数必须为正整数（当前 {value!r}）")
        out[name] = iv
    return out


def _build_segments(
    stages: list[dict[str, Any]], dt: float, ramp_chunks_default: int,
    start_time_ps: float = 0.0, start_step: int = 0,
) -> list[dict[str, Any]]:
    segments: list[dict[str, Any]] = []
    time_cursor = start_time_ps
    step_cursor = start_step
    for i, st in enumerate(stages):
        steps = int(st["steps"])
        start_t = float(st["start_temperature"])
        end_t = float(st["end_temperature"])
        mode = st.get("mode") or ("hold" if abs(end_t - start_t) < 1e-6 else "ramp")
        stage_chunks = max(1, int(st.get("ramp_chunks") or ramp_chunks_default))
        stage_dt = float(st.get("timestep_fs") or dt)
        if mode == "hold":
            segments.append({
                "stage_index": i + 1, "stage_name": st["name"], "stage_label": STAGE_LABELS.get(st["name"], st["name"]),
                "chunk_index": 1, "chunk_total": 1,
                "target_temperature": float(start_t), "start_temperature": float(start_t), "end_temperature": float(end_t),
                "steps": steps, "timestep_fs": stage_dt,
                "start_time_ps": round(time_cursor, 6), "end_time_ps": round(time_cursor + steps * stage_dt / 1000.0, 6),
                "start_step": step_cursor + 1, "end_step": step_cursor + steps,
            })
        else:
            c = min(stage_chunks, steps)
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
                seg_t0 = time_cursor + (seg_step_cursor - step_cursor) * stage_dt / 1000.0
                seg_t1 = seg_t0 + n_k * stage_dt / 1000.0
                segments.append({
                    "stage_index": i + 1, "stage_name": st["name"], "stage_label": STAGE_LABELS.get(st["name"], st["name"]),
                    "chunk_index": k + 1, "chunk_total": c,
                    "target_temperature": round(float(t_end_k), 6),
                    "start_temperature": round(float(t_start_k), 6), "end_temperature": round(float(t_end_k), 6),
                    "steps": n_k, "timestep_fs": stage_dt,
                    "start_time_ps": round(seg_t0, 6), "end_time_ps": round(seg_t1, 6),
                    "start_step": seg_step_cursor + 1, "end_step": seg_step_cursor + n_k,
                })
                seg_step_cursor += n_k
        time_cursor += steps * stage_dt / 1000.0
        step_cursor += steps
    return segments


def build_protocol_from_stages(
    stages: Any,
    *,
    timestep_fs: float = DEFAULT_TIMESTEP_FS,
    ramp_chunks: int = DEFAULT_RAMP_CHUNKS,
    thermostat: str = DEFAULT_THERMOSTAT,
    ensemble: str = "nvt",
    loginterval: int = DEFAULT_LOGINTERVAL,
    seed: int = DEFAULT_SEED,
    max_total_steps: int = MAX_TOTAL_STEPS_DEFAULT,
) -> dict[str, Any]:
    """从自定义 5 段阶段参数构造协议（每段可独立修改温度、步数/时长；步长统一）。"""
    dt_default = _validate_timestep(timestep_fs)
    chunks = int(ramp_chunks)
    if chunks < 1 or chunks > 200:
        raise ValueError("ramp_chunks 必须在 1–200 之间")
    logint = int(loginterval)
    if logint < 1:
        raise ValueError("loginterval 必须 ≥ 1")
    thermostat_name = _validate_thermostat(thermostat)
    ensemble_name = str(ensemble or "nvt").strip().lower()
    if ensemble_name not in ("nvt", "nve"):
        raise ValueError("非晶熔融-淬火协议仅支持 nvt（或 nve）；推荐 nvt")
    if not isinstance(stages, (list, tuple)) or len(stages) != 5:
        raise ValueError("stages 必须恰好包含 5 个阶段对象（Preparation/Melting/Melting plateau/Quenching/Equilibration 顺序）")
    stage_defs: list[dict[str, Any]] = []
    seen_dt: float | None = None
    for i, raw in enumerate(stages):
        if not isinstance(raw, dict):
            raise ValueError(f"stages[{i}] 必须是对象")
        default_name = STAGE_ORDER[i]
        given_name = str(raw.get("name") or default_name).strip()
        if given_name != default_name:
            raise ValueError(f"stages[{i}] 阶段名必须为 {default_name}（收到 {given_name}）")
        if "start_temperature" not in raw or "end_temperature" not in raw:
            raise ValueError(f"阶段 {default_name} 必须提供 start_temperature 与 end_temperature")
        start_t = float(raw["start_temperature"])
        end_t = float(raw["end_temperature"])
        if start_t <= 0 or end_t <= 0:
            raise ValueError(f"阶段 {default_name} 温度必须 > 0 K（当前 {start_t} → {end_t}）")
        dt = _validate_timestep(raw.get("timestep_fs") if raw.get("timestep_fs") not in (None, "") else dt_default)
        if seen_dt is None:
            seen_dt = dt
        elif abs(seen_dt - dt) > 1e-9:
            raise ValueError("五个阶段必须使用相同的 timestep_fs（支持统一修改步长，不支持逐段不同步长）")
        has_dur = raw.get("duration_ps") not in (None, "")
        has_steps = raw.get("steps") not in (None, "")
        if not has_dur and not has_steps:
            raise ValueError(f"阶段 {default_name} 必须提供 steps 或 duration_ps")
        if has_steps:
            try:
                sv = float(raw["steps"])
                steps = int(round(sv))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"阶段 {default_name} 的 steps 不是有效整数：{raw['steps']!r}") from exc
            if abs(sv - steps) > 1e-9 or steps < 1:
                raise ValueError(f"阶段 {default_name} 的 steps 必须为正整数（当前 {raw['steps']!r}）")
            dur = steps * dt / 1000.0
            if has_dur:
                given_dur = float(raw["duration_ps"])
                if given_dur <= 0 or abs(dur - given_dur) > 1e-3:
                    raise ValueError(
                        f"阶段 {default_name} 的 steps×timestep={dur:.6f} ps 与 duration_ps={given_dur} ps 不一致"
                    )
                dur = given_dur if abs(given_dur - steps * dt / 1000.0) <= 1e-3 else dur
        else:
            dur = float(raw["duration_ps"])
            if not (dur > 0):
                raise ValueError(f"阶段 {default_name} 的 duration_ps 必须大于 0 ps（当前 {dur}）")
            exact = dur * 1000.0 / dt
            steps = int(round(exact))
            if steps < 1:
                raise ValueError(f"阶段 {default_name} 的时长 {dur} ps 在 timestep={dt} fs 下不足 1 步（至少需要 {dt / 1000.0} ps）")
            if abs(steps * dt / 1000.0 - dur) > 1e-4:
                raise ValueError(
                    f"阶段 {default_name} 的 duration_ps={dur} 无法被 timestep={dt} fs 整除为整数步"
                    f"（steps×timestep/1000={steps * dt / 1000.0:.6f} ps）；请直接给 steps 或调整时长"
                )
            dur = steps * dt / 1000.0
        mode = "hold" if abs(end_t - start_t) <= 1e-9 else "ramp"
        stage_defs.append({
            "index": i + 1, "name": default_name, "label": STAGE_LABELS[default_name], "mode": mode,
            "start_temperature": start_t, "end_temperature": end_t,
            "duration_ps": round(dur, 6), "steps": steps, "timestep_fs": dt,
            "thermostat": str(raw.get("thermostat") or thermostat_name),
            "ramp_chunks": int(raw.get("ramp_chunks") or chunks),
        })
    protocol = _assemble_protocol(
        stage_defs, dt=seen_dt or dt_default, ensemble=ensemble_name, thermostat=thermostat_name,
        loginterval=logint, seed=int(seed), max_total_steps=int(max_total_steps),
        ramp_chunks=chunks, preset="custom", durations_ps=None,
        low_temperature=prep_t_min(stage_defs), melting_temperature=max(float(s["end_temperature"]) for s in stage_defs),
    )
    return protocol


def prep_t_min(stage_defs: list[dict[str, Any]]) -> float:
    return float(stage_defs[0]["start_temperature"]) if stage_defs else 0.0


def _assemble_protocol(
    stages: list[dict[str, Any]],
    *,
    dt: float,
    ensemble: str,
    thermostat: str,
    loginterval: int,
    seed: int,
    max_total_steps: int,
    ramp_chunks: int,
    preset: str,
    durations_ps: dict[str, float] | None,
    low_temperature: float,
    melting_temperature: float,
    equilibration_temperature: float | None = None,
) -> dict[str, Any]:
    stages = copy.deepcopy(stages)
    segments = _build_segments(stages, dt, ramp_chunks)
    time_cursor = 0.0
    step_cursor = 0
    for i, st in enumerate(stages):
        steps = int(st["steps"])
        dur = steps * float(st.get("timestep_fs") or dt) / 1000.0
        st["index"] = i + 1
        st["duration_ps"] = round(dur, 6)
        st["start_time_ps"] = round(time_cursor, 6)
        st["end_time_ps"] = round(time_cursor + dur, 6)
        st["start_step"] = step_cursor + 1
        st["end_step"] = step_cursor + steps
        st.setdefault("mode", "hold" if abs(float(st["end_temperature"]) - float(st["start_temperature"])) <= 1e-9 else "ramp")
        time_cursor += dur
        step_cursor += steps
    total_steps = step_cursor
    if total_steps > int(max_total_steps):
        raise ValueError(
            f"协议总步数 {total_steps} 超过上限 max_total_steps={max_total_steps}；"
            "请缩短时长/步数、增大 timestep 或提高 max_total_steps（注意 AIMD 计算耗时）"
        )
    duration_map = durations_ps or {st["name"]: st["duration_ps"] for st in stages}
    protocol = {
        "name": "amorphous-5stage",
        "preset": str(preset or "custom").lower(),
        "description": "五段首尾连接非晶熔融-淬火协议：Preparation → Melting → Melting plateau → Quenching → Equilibration（温度/步长/步数/时长均可自定义）",
        "ensemble": ensemble,
        "thermostat": thermostat,
        "timestep_fs": float(dt),
        "loginterval": int(loginterval),
        "seed": int(seed),
        "low_temperature": float(low_temperature),
        "melting_temperature": float(melting_temperature),
        "durations_ps": duration_map,
        "ramp_chunks": int(ramp_chunks),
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


def build_protocol(
    *,
    preset: str = DEFAULT_PRESET,
    durations_ps: Any = None,
    steps: Any = None,
    stages: Any = None,
    timestep_fs: float = DEFAULT_TIMESTEP_FS,
    low_temperature: float = DEFAULT_LOW_TEMPERATURE,
    preparation_temperature: float | None = None,
    melting_temperature: float = DEFAULT_MELTING_TEMPERATURE,
    equilibration_temperature: float | None = None,
    ramp_chunks: int = DEFAULT_RAMP_CHUNKS,
    thermostat: str = DEFAULT_THERMOSTAT,
    ensemble: str = "nvt",
    loginterval: int = DEFAULT_LOGINTERVAL,
    seed: int = DEFAULT_SEED,
    max_total_steps: int = MAX_TOTAL_STEPS_DEFAULT,
) -> dict[str, Any]:
    """构造五段首尾连接协议并完成参数校验（返回含 stages / segments 的可执行协议）。

    支持多种自定义方式（优先级：stages > steps > durations_ps > preset）：
    - `stages`：5 段完整自定义对象（start_temperature/end_temperature/steps 或 duration_ps/ramp_chunks）；
    - `durations_ps`：5 段时长（ps，列表或字典）；
    - `steps`：5 段步数（列表或字典；与 timestep_fs 相乘得到各段时长）；
    - `preparation_temperature` / `low_temperature`、`melting_temperature`、`equilibration_temperature`
      控制五段温度节点；`timestep_fs` 统一控制步长。
    """
    if stages is not None:
        if steps is not None or durations_ps is not None:
            raise ValueError("提供 stages 时不要再同时提供 steps / durations_ps")
        return build_protocol_from_stages(
            stages, timestep_fs=timestep_fs, ramp_chunks=ramp_chunks, thermostat=thermostat,
            ensemble=ensemble, loginterval=loginterval, seed=seed, max_total_steps=max_total_steps,
        )
    dt = _validate_timestep(timestep_fs)
    try:
        low_t = float(low_temperature)
        prep_t = float(low_temperature if preparation_temperature is None else preparation_temperature)
        melt_t = float(melting_temperature)
        eq_t = float(low_temperature if equilibration_temperature is None else equilibration_temperature)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"温度参数不是有效数字：{exc}") from exc
    if prep_t <= 0 or melt_t <= 0 or eq_t <= 0:
        raise ValueError(f"所有温度必须大于 0 K（preparation={prep_t}, melting={melt_t}, equilibration={eq_t}）")
    if not (melt_t > prep_t):
        raise ValueError(f"melting_temperature（{melt_t} K）必须高于 preparation/low_temperature（{prep_t} K）")
    chunks = int(ramp_chunks)
    if chunks < 1 or chunks > 200:
        raise ValueError("ramp_chunks 必须在 1–200 之间")
    logint = int(loginterval)
    if logint < 1:
        raise ValueError("loginterval 必须 ≥ 1")
    thermostat_name = _validate_thermostat(thermostat)
    ensemble_name = str(ensemble or "nvt").strip().lower()
    if ensemble_name not in ("nvt", "nve"):
        raise ValueError("非晶熔融-淬火协议仅支持 nvt（或 nve）；推荐 nvt")

    steps_map = _normalize_steps(steps)
    durations_map: dict[str, float] | None = None
    if durations_ps is not None:
        durations_map = _normalize_durations(durations_ps, preset)
    if steps_map is not None:
        # 若同时给了 durations_ps，校验一致性
        if durations_map is not None:
            for name in STAGE_ORDER:
                computed = steps_map[name] * dt / 1000.0
                if abs(computed - durations_map[name]) > 1e-4:
                    raise ValueError(
                        f"阶段 {name} 的 steps×timestep={computed:.6f} ps 与 durations_ps={durations_map[name]} ps 不一致"
                    )
        durations_map = {name: round(steps_map[name] * dt / 1000.0, 6) for name in STAGE_ORDER}
    if durations_map is None:
        durations_map = _normalize_durations(None, preset)
    steps_resolved: list[int] = []
    for name in STAGE_ORDER:
        dur = float(durations_map[name])
        if steps_map is not None:
            st_n = steps_map[name]
        else:
            exact = dur * 1000.0 / dt
            st_n = int(round(exact))
            if st_n < 1:
                raise ValueError(f"阶段 {name} 的时长 {dur} ps 在 timestep={dt} fs 下不足 1 步（至少需要 {dt / 1000.0} ps）")
            if abs(st_n * dt / 1000.0 - dur) > 1e-4:
                raise ValueError(
                    f"阶段 {name} 的时长 {dur} ps 无法被 timestep={dt} fs 整除为整数步"
                    f"（steps×timestep/1000={st_n * dt / 1000.0:.6f} ps）；请改用 steps 直接指定步数或调整时长"
                )
        steps_resolved.append(int(st_n))

    specs = [
        ("preparation", "hold", prep_t, prep_t),
        ("melting", "ramp", prep_t, melt_t),
        ("melting_plateau", "hold", melt_t, melt_t),
        ("quenching", "ramp", melt_t, eq_t),
        ("equilibration", "hold", eq_t, eq_t),
    ]
    stage_defs: list[dict[str, Any]] = []
    for i, (name, _mode, start_t, end_t) in enumerate(specs):
        stage_defs.append({
            "index": i + 1, "name": name, "label": STAGE_LABELS[name],
            "mode": "hold" if abs(end_t - start_t) <= 1e-9 else "ramp",
            "start_temperature": float(start_t), "end_temperature": float(end_t),
            "duration_ps": round(steps_resolved[i] * dt / 1000.0, 6), "steps": steps_resolved[i],
            "timestep_fs": dt, "thermostat": thermostat_name,
            "ramp_chunks": chunks if abs(end_t - start_t) > 1e-9 else 1,
        })
    preset_label = str(preset or ("custom" if (durations_ps is not None or steps is not None) else DEFAULT_PRESET)).lower()
    if durations_ps is not None or steps is not None:
        preset_label = "custom"
    return _assemble_protocol(
        stage_defs, dt=dt, ensemble=ensemble_name, thermostat=thermostat_name, loginterval=logint,
        seed=int(seed), max_total_steps=int(max_total_steps), ramp_chunks=chunks, preset=preset_label,
        durations_ps={st["name"]: st["duration_ps"] for st in stage_defs},
        low_temperature=prep_t, melting_temperature=melt_t, equilibration_temperature=eq_t,
    )


def validate_protocol(protocol: dict[str, Any]) -> dict[str, Any]:
    """严格校验五段首尾连接协议；参数不合法时抛出带原因的 ValueError，返回校验摘要与提示。"""
    if not isinstance(protocol, dict):
        raise ValueError("协议必须是对象")
    stages = protocol.get("stages")
    if not isinstance(stages, list) or len(stages) != 5:
        raise ValueError("非晶协议必须恰好包含 5 个阶段（preparation / melting / melting_plateau / quenching / equilibration）")
    names = tuple(str(s.get("name") or "") for s in stages)
    if names != STAGE_ORDER:
        raise ValueError(f"阶段顺序/名称必须为 {STAGE_ORDER}，当前为 {names}")
    dt = _validate_timestep(protocol.get("timestep_fs"))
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
        st_dt = float(st.get("timestep_fs") if st.get("timestep_fs") not in (None, "") else dt)
        if abs(st_dt - dt) > 1e-9:
            raise ValueError(
                f"阶段 {name} 的 timestep_fs={st_dt} 与协议统一步长 {dt} 不一致（五个阶段必须使用相同步长）"
            )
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
            raise ValueError(f"阶段 {name} 标记为 hold 但 start_temperature != end_temperature")
        if mode == "ramp" and abs(end_t - start_t) <= tol_t:
            raise ValueError(f"阶段 {name} 标记为 ramp 但起止温度相同")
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

    # 语义提示（不强制锁定为示意图数值；参数可自由修改，仅对明显偏离常规熔融-淬火流程给警告）
    s0, s1, s2, s3, s4 = stages
    if abs(float(s0["start_temperature"]) - float(s0["end_temperature"])) > tol_t:
        warnings.append("Preparation 阶段不是恒温保持（start != end），请确认是否符合预期")
    if not (float(s1["end_temperature"]) > float(s1["start_temperature"])):
        warnings.append("Melting 阶段未升温（end_temperature <= start_temperature），请确认是否符合预期")
    if abs(float(s2["start_temperature"]) - float(s2["end_temperature"])) > tol_t:
        warnings.append("Melting plateau 阶段不是恒温保持，请确认是否符合预期")
    if not (float(s3["end_temperature"]) < float(s3["start_temperature"])):
        warnings.append("Quenching 阶段未降温（end_temperature >= start_temperature），请确认是否为淬火过程")
    if abs(float(s4["start_temperature"]) - float(s4["end_temperature"])) > tol_t:
        warnings.append("Equilibration 阶段不是恒温保持，请确认是否符合预期")
    if abs(float(s4["end_temperature"]) - float(s0["start_temperature"])) > tol_t:
        warnings.append(
            f"Equilibration 结束温度 {float(s4['end_temperature']):g} K 与 Preparation 起始温度 {float(s0['start_temperature']):g} K 不同（非对称循环），请确认是否符合预期"
        )
    max_temp = max(float(s["end_temperature"]) for s in stages)
    if max_temp < 800.0:
        warnings.append(f"最高温度仅 {max_temp:g} K（<800 K），可能难以充分熔化；请按材料熔点调整 melting_temperature")
    if dt > 1.5:
        warnings.append(f"timestep_fs={dt} fs 偏大，含轻元素（H/C/N/O）的高温 AIMD 建议 ≤ 1.0 fs")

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
            seg_dt = float(seg.get("timestep_fs") if seg.get("timestep_fs") not in (None, "") else dt)
            if abs(seg_dt - dt) > 1e-9:
                raise ValueError("segments 中存在与协议步长不一致的 timestep_fs")
            t0 = float(seg.get("start_temperature"))
            t1 = float(seg.get("end_temperature"))
            if abs(t0 - seg_t_prev) > tol_t:
                raise ValueError(f"子段温度未首尾连接：{t0} ≠ 上一子段结束温度 {seg_t_prev}")
            if abs(float(seg.get("end_time_ps")) - (seg_time + n * seg_dt / 1000.0)) > tol_time:
                raise ValueError("子段时间轴不连续")
            if abs(float(seg.get("start_time_ps")) - seg_time) > tol_time:
                raise ValueError("子段起始时间不连续")
            seg_time += n * seg_dt / 1000.0
            seg_step += n
            seg_t_prev = t1
        if seg_step != total_steps:
            raise ValueError(f"segments 步数之和 {seg_step} ≠ stages 总步数 {total_steps}")
        if abs(seg_time - time_cursor) > tol_time:
            raise ValueError("segments 总时长与 stages 不一致")
        if abs(seg_t_prev - float(s4["end_temperature"])) > tol_t:
            raise ValueError("segments 最终温度与 Equilibration 结束温度不一致")

    return {
        "valid": True,
        "stages": 5,
        "total_steps": total_steps,
        "total_duration_ps": round(time_cursor, 6),
        "timestep_fs": dt,
        "temperature_path": [float(s["start_temperature"]) for s in stages] + [float(stages[-1]["end_temperature"])],
        "time_boundaries_ps": [float(s["start_time_ps"]) for s in stages] + [round(time_cursor, 6)],
        "step_boundaries": [int(s["end_step"]) for s in stages],
        "warnings": warnings,
        "checks": {
            "five_stages_in_order": True,
            "temperature_head_to_tail": True,
            "time_cumulative": True,
            "steps_match_duration": True,
            "uniform_timestep": True,
            "structure_continuity_required": True,
        },
    }


def format_protocol_markdown(protocol: dict[str, Any], validation: dict[str, Any] | None = None) -> str:
    """把协议格式化为易读的 Markdown 表格（供智能体/用户核对参数）。"""
    val = validation or validate_protocol(protocol)
    lines = [
        "## 五段首尾连接非晶 AIMD 协议",
        f"- 总时长：**{protocol['total_duration_ps']} ps**（{protocol['total_steps']} 步）；统一时间步长：{protocol['timestep_fs']} fs；"
        f"系综：{protocol.get('ensemble', 'nvt')}；恒温器：{protocol.get('thermostat')}；日志间隔：{protocol.get('loginterval')} 步",
        f"- 温度路径：{' → '.join(f'{float(t):g} K' for t in val.get('temperature_path', []))}"
        f"；升温/淬火斜坡各按 ramp_chunks={protocol.get('ramp_chunks')} 子段线性控温",
        "- 参数可自由修改：温度（各段起止温度）、步长（timestep_fs）、每段步数/时长（steps 或 durations_ps / stages）、"
        "子段数（ramp_chunks）；预设 image / standard / quick 仅作参考基线，不要求与示意图完全一致。",
        "",
        "| 阶段 | 模式 | 起始温度 (K) | 结束温度 (K) | 步长 (fs) | 步数 | 时长 (ps) | 时间段 (ps) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for st in protocol["stages"]:
        lines.append(
            f"| {st['index']}. {st['name']}（{st['label']}） | {st['mode']} | {st['start_temperature']:g} → {st['end_temperature']:g} | "
            f"{st.get('timestep_fs', protocol['timestep_fs']):g} | {st['steps']} | {st['duration_ps']:g} | "
            f"{st['start_time_ps']:g} → {st['end_time_ps']:g} |"
        )
    lines.append("")
    lines.append("首尾连接校验：")
    for key, label in (
        ("five_stages_in_order", "5 个阶段顺序正确（Preparation → Melting → Melting plateau → Quenching → Equilibration）"),
        ("temperature_head_to_tail", "相邻阶段温度首尾相连（前段结束温度 = 后段起始温度）"),
        ("time_cumulative", "时间轴与步数连续累计（无重叠/无空隙）"),
        ("steps_match_duration", "每阶段 steps × timestep = duration_ps"),
        ("uniform_timestep", "五阶段使用统一时间步长 timestep_fs（可修改）"),
        ("structure_continuity_required", "执行时每段以上一段最终结构/速度作为初态（不重置速度）"),
    ):
        if key in val.get("checks", {}):
            lines.append(f"- ✓ {label}")
    for w in val.get("warnings") or []:
        lines.append(f"- ⚠ {w}")
    return "\n".join(lines)
