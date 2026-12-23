"""CHGNet 内置计算任务管理（结构弛豫 / 体相变胞优化 / 单点能 / 五段非晶 AIMD）。

所有计算运行器均位于本项目 `app/core/` 下（`chgnet_opt_runner.py`、`chgnet_aimd_runner.py`），
不引用任何外部项目或绝对路径脚本。任务以子进程方式在后台执行，由 `ChgnetJobManager`
的唯一工作线程**严格串行 FIFO** 调度（同一时间只运行一个 CHGNet 任务，避免并发占满显存）。
"""
from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

RESULT_JSON = "chgnet_result.json"


def _python_exe() -> str:
    """子进程使用的 Python 解释器（GUI 由 pythonw 启动时优先兄弟 python.exe 以正常捕获 stdout）。"""
    exe = str(sys.executable or "python")
    p = Path(exe)
    if p.name.lower() == "pythonw.exe":
        cand = p.with_name("python.exe")
        if cand.is_file():
            return str(cand)
    return exe


def _creationflags() -> int:
    if os.name == "nt":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) | int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
    return 0


def check_environment(force: bool = False) -> dict[str, Any]:
    """检查集成在本项目内的 CHGNet 运行器、Python 环境、chgnet / torch 与 CUDA。"""
    import importlib.util  # noqa: PLC0415

    lines: list[str] = []
    ok = True
    opt_runner = Path(__file__).with_name("chgnet_opt_runner.py")
    aimd_runner = Path(__file__).with_name("chgnet_aimd_runner.py")
    for label, p in (("弛豫/单点能运行器", opt_runner), ("AIMD 非晶运行器", aimd_runner)):
        if p.is_file():
            lines.append(f"✓ 内置{label}：{p.name}（项目内集成，不依赖外部路径）")
        else:
            ok = False
            lines.append(f"✗ 缺少内置{label}：{p}")
    lines.append(f"Python 解释器：{_python_exe()}")
    cuda = False
    versions: dict[str, str] = {}
    try:
        if importlib.util.find_spec("chgnet") is None or importlib.util.find_spec("torch") is None:
            ok = False
            lines.append("✗ 当前解释器未安装 chgnet 或 torch（请安装与本机 CUDA 匹配的 torch 与 chgnet）")
        else:
            import chgnet  # noqa: PLC0415
            import torch  # noqa: PLC0415

            versions = {"chgnet": str(getattr(chgnet, "__version__", "")), "torch": str(torch.__version__)}
            cuda = bool(torch.cuda.is_available())
            lines.append(f"✓ chgnet {versions['chgnet']}，torch {versions['torch']}")
            if cuda:
                try:
                    lines.append(f"✓ CUDA 可用：{torch.cuda.get_device_name(0)}")
                except Exception:  # noqa: BLE001
                    lines.append("✓ CUDA 可用")
            else:
                lines.append("⚠ CUDA 不可用：将自动使用 CPU（较慢）")
    except Exception as exc:  # noqa: BLE001
        ok = False
        lines.append(f"✗ 环境探测失败：{type(exc).__name__}: {exc}")
    return {"ok": ok, "cuda": cuda, "versions": versions, "python": _python_exe(), "message": "\n".join(lines)}


@dataclass
class ChgnetJob:
    id: str
    kind: str                 # relax / bulk / single_point / amorphous
    title: str
    work_dir: str
    argv: list[str]
    script: str
    status: str = "queued"    # queued / running / done / failed / cancelled
    returncode: int | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    ended_at: float | None = None
    meta: dict[str, Any] = field(default_factory=dict)
    log_path: str = ""
    tail: list[str] = field(default_factory=list)
    result: dict[str, Any] | None = None
    cancel_requested: bool = False
    _proc: Any = field(default=None, repr=False)
    _error: str = ""

    @property
    def output_path(self) -> str:
        if isinstance(self.result, dict) and self.result.get("output"):
            return str(self.result["output"])
        return str(self.meta.get("output_path") or "")


def _summarize_log_error(tail: list[str]) -> str:
    for line in reversed(tail):
        text = line.strip()
        if text and any(k in text.lower() for k in ("error", "traceback", "exception", "失败")):
            return text[:300]
    for line in reversed(tail):
        if line.strip():
            return line.strip()[:300]
    return ""


class ChgnetJobManager:
    """严格串行 FIFO 的 CHGNet 后台任务管理器。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, ChgnetJob] = {}
        self._queue: "queue.Queue[ChgnetJob | None]" = queue.Queue()
        self._worker = threading.Thread(target=self._worker_loop, daemon=True, name="chgnet-serial-worker")
        self._worker.start()

    def submit(self, job: ChgnetJob) -> ChgnetJob:
        with self._lock:
            job.status = "queued"
            self._jobs[job.id] = job
        self._queue.put(job)
        return job

    def _worker_loop(self) -> None:
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                with self._lock:
                    if job.status == "cancelled" or job.cancel_requested:
                        job.status = "cancelled"
                        job.ended_at = job.ended_at or time.time()
                        continue
                    job.status = "running"
                    job.started_at = time.time()
                self._execute(job)
            finally:
                try:
                    self._queue.task_done()
                except Exception:
                    pass

    def _execute(self, job: ChgnetJob) -> None:
        work_dir = Path(job.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        log_path = Path(job.log_path) if job.log_path else work_dir / f"chgnet_{job.kind}.log"
        with self._lock:
            if job.status == "cancelled" or job.cancel_requested:
                job.status = "cancelled"
                job.ended_at = job.ended_at or time.time()
                return
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        command = [_python_exe(), job.script, *job.argv]
        try:
            log_file = open(log_path, "w", encoding="utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            with self._lock:
                job.status = "failed"
                job.ended_at = time.time()
                job._error = f"无法写入任务日志：{exc}"
                job.tail.append(job._error)
            return
        try:
            proc = subprocess.Popen(
                command, cwd=str(work_dir), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                bufsize=1, env=env, creationflags=_creationflags(),
            )
        except Exception as exc:  # noqa: BLE001
            log_file.write(f"启动 CHGNet 进程失败：{exc}\n")
            log_file.close()
            with self._lock:
                job.status = "failed"
                job.ended_at = time.time()
                job._error = f"启动 CHGNet 进程失败：{exc}"
                job.tail.append(job._error)
            return
        with self._lock:
            job._proc = proc
        cancelled = False
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                text = line.rstrip("\r\n")
                try:
                    log_file.write(text + "\n")
                    log_file.flush()
                except Exception:
                    pass
                with self._lock:
                    job.tail.append(text)
                    if len(job.tail) > 400:
                        job.tail = job.tail[-400:]
                    if job.cancel_requested:
                        cancelled = True
            returncode = proc.wait()
        except Exception as exc:  # noqa: BLE001
            returncode = -1
            with self._lock:
                job._error = f"读取 CHGNet 进程输出失败：{exc}"
        finally:
            try:
                log_file.close()
            except Exception:
                pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass
        with self._lock:
            job.returncode = returncode
            job.ended_at = time.time()
            job._proc = None
            if cancelled or job.cancel_requested:
                job.status = "cancelled"
                job._error = "任务已被取消"
            elif returncode == 0:
                job.status = "done"
            else:
                job.status = "failed"
                job._error = job._error or _summarize_log_error(job.tail) or f"进程退出码 {returncode}"
        result = self.parse_result(job)
        with self._lock:
            job.result = result
            if job.status == "done" and isinstance(result, dict):
                if result.get("success") is False:
                    job.status = "failed"
                    job._error = str(result.get("error") or job._error or "任务执行失败")

    def parse_result(self, job: ChgnetJob) -> dict[str, Any]:
        work_dir = Path(job.work_dir)
        result_path = work_dir / RESULT_JSON
        if result_path.is_file():
            try:
                data = json.loads(result_path.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {
            "mode": job.kind, "success": job.status == "done", "input": job.meta.get("input"),
            "output": job.meta.get("output_path"), "work_dir": str(work_dir),
            "error": job._error or None,
        }

    def get(self, job_id: str) -> ChgnetJob | None:
        with self._lock:
            return self._jobs.get(str(job_id))

    def is_finished(self, job: ChgnetJob) -> bool:
        return job.status in ("done", "failed", "cancelled")

    def wait(self, job_id: str, timeout: float | None = None, on_tick: Callable[[], None] | None = None) -> dict[str, Any]:
        job = self.get(job_id)
        if job is None:
            return {"ok": False, "error": f"未找到 CHGNet 任务 {job_id}"}
        deadline = None if timeout is None else time.time() + max(0.0, float(timeout))
        while not self.is_finished(job):
            if deadline is not None and time.time() >= deadline:
                break
            if on_tick is not None:
                try:
                    on_tick()
                except Exception:
                    pass
            time.sleep(0.1)
        return self.status(job_id)

    def status(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job is None:
            return {"ok": False, "error": f"未找到 CHGNet 任务 {job_id}"}
        now = time.time()
        elapsed = (job.ended_at or now) - (job.started_at or job.created_at)
        with self._lock:
            tail = "\n".join(job.tail[-25:])
        payload: dict[str, Any] = {
            "ok": True,
            "job_id": job.id, "kind": job.kind, "title": job.title, "status": job.status,
            "returncode": job.returncode, "elapsed": round(max(0.0, elapsed), 2),
            "work_dir": job.work_dir, "log_path": job.log_path, "tail": tail,
            "created_at": job.created_at, "started_at": job.started_at, "ended_at": job.ended_at,
            "error": job._error, "meta": dict(job.meta),
        }
        if job.result is not None:
            payload["result"] = job.result
            payload["output_path"] = job.output_path
        return payload

    def list_jobs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)[:max(1, int(limit))]
        out = []
        for job in jobs:
            now = time.time()
            out.append({
                "job_id": job.id, "kind": job.kind, "title": job.title, "status": job.status,
                "elapsed": round(max(0.0, (job.ended_at or now) - (job.started_at or job.created_at)), 2),
                "work_dir": job.work_dir, "output_path": job.output_path,
            })
        return out

    def cancel(self, job_id: str) -> dict[str, Any]:
        job = self.get(job_id)
        if job is None:
            return {"ok": False, "error": f"未找到 CHGNet 任务 {job_id}"}
        with self._lock:
            if job.status in ("done", "failed", "cancelled"):
                return self.status(job_id)
            job.cancel_requested = True
            if job.status == "queued":
                job.status = "cancelled"
                job.ended_at = time.time()
                job._error = "任务在排队时被取消"
                return self.status(job_id)
            proc = job._proc
        if proc is not None:
            try:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True, timeout=15, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                else:
                    proc.kill()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        return self.status(job_id)


JOB_MANAGER = ChgnetJobManager()


def _new_job_id(prefix: str) -> str:
    return f"{prefix}_{int(time.time())}_{uuid.uuid4().hex[:6]}"


def _resolve_input(workspace: str | Path, input_path: str | Path) -> Path:
    ws = Path(workspace).expanduser().resolve()
    p = Path(str(input_path).strip().strip('"').strip("'")).expanduser()
    if not p.is_absolute():
        p = ws / p
    p = p.resolve()
    if not p.is_file():
        raise FileNotFoundError(f"输入结构文件不存在：{p}")
    return p


def start_opt(
    workspace: str | Path, input_path: str | Path, *,
    mode: str = "relax", fmax: float = 0.05, max_steps: int = 300,
    output: str | None = None, device: str = "auto",
) -> ChgnetJob:
    """提交 CHGNet 结构弛豫（relax 固定晶胞 / bulk 变胞）任务。"""
    mode = str(mode or "relax").strip().lower()
    if mode not in ("relax", "bulk"):
        raise ValueError("mode 必须是 relax（固定晶胞）或 bulk（变胞）")
    fmax = float(fmax)
    if not (fmax > 0):
        raise ValueError("fmax 必须大于 0 eV/Å")
    max_steps = int(max_steps)
    if not (1 <= max_steps <= 5000):
        raise ValueError("max_steps 必须在 1–5000 之间")
    device = str(device or "auto").strip().lower()
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("device 只能是 auto / cuda / cpu")
    input_file = _resolve_input(workspace, input_path)
    work_dir = input_file.parent
    script = Path(__file__).with_name("chgnet_opt_runner.py")
    output_name = str(output or "").strip() or ("CONTCAR" if mode == "bulk" else "CONTCAR_relax")
    output_path = Path(output_name).expanduser()
    if not output_path.is_absolute():
        output_path = work_dir / output_name
    argv = [
        "--type", mode, "--input", input_file.name, "--output", str(output_path),
        "--max-steps", str(max_steps), "--fmax", f"{fmax:g}", "--device", device,
    ]
    return JOB_MANAGER.submit(ChgnetJob(
        id=_new_job_id(mode), kind=mode,
        title=f"CHGNet 结构优化（{'变胞 bulk' if mode == 'bulk' else '固定晶胞 relax'}，fmax={fmax:g} eV/Å）",
        work_dir=str(work_dir), argv=argv, script=str(script),
        meta={"input": str(input_file), "output_path": str(output_path), "fmax": fmax, "max_steps": max_steps, "device": device},
        log_path=str(work_dir / f"chgnet_{mode}.log"),
    ))


def start_single_point(
    workspace: str | Path, input_path: str | Path, *,
    output: str | None = None, device: str = "auto",
) -> ChgnetJob:
    """提交 CHGNet 单点能计算任务（固定结构，不移动原子）。"""
    device = str(device or "auto").strip().lower()
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("device 只能是 auto / cuda / cpu")
    input_file = _resolve_input(workspace, input_path)
    work_dir = input_file.parent
    script = Path(__file__).with_name("chgnet_opt_runner.py")
    output_name = str(output or "").strip() or "CONTCAR_sp"
    output_path = Path(output_name).expanduser()
    if not output_path.is_absolute():
        output_path = work_dir / output_name
    argv = ["--type", "single_point", "--input", input_file.name, "--output", str(output_path), "--device", device]
    return JOB_MANAGER.submit(ChgnetJob(
        id=_new_job_id("sp"), kind="single_point", title="CHGNet 单点能计算（结构固定）",
        work_dir=str(work_dir), argv=argv, script=str(script),
        meta={"input": str(input_file), "output_path": str(output_path), "device": device},
        log_path=str(work_dir / "chgnet_single_point.log"),
    ))


def start_amorphous(
    workspace: str | Path, input_path: str | Path, protocol: dict[str, Any], *,
    output: str | None = None, device: str = "auto",
) -> ChgnetJob:
    """提交五段首尾连接非晶 AIMD 任务。"""
    device = str(device or "auto").strip().lower()
    if device not in ("auto", "cuda", "cpu"):
        raise ValueError("device 只能是 auto / cuda / cpu")
    from .amorphous import validate_protocol  # noqa: PLC0415

    validate_protocol(protocol)
    input_file = _resolve_input(workspace, input_path)
    work_dir = input_file.parent
    script = Path(__file__).with_name("chgnet_aimd_runner.py")
    protocol_path = work_dir / "amorphous_protocol.json"
    protocol_path.write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    output_name = str(output or "").strip() or "CONTCAR_amorphous"
    output_path = Path(output_name).expanduser()
    if not output_path.is_absolute():
        output_path = work_dir / output_name
    argv = [
        "--input", input_file.name, "--output", str(output_path),
        "--protocol", str(protocol_path), "--device", device,
    ]
    return JOB_MANAGER.submit(ChgnetJob(
        id=_new_job_id("amorphous"), kind="amorphous",
        title=f"CHGNet 非晶熔融-淬火 AIMD（{protocol.get('total_duration_ps')} ps / {protocol.get('total_steps')} 步）",
        work_dir=str(work_dir), argv=argv, script=str(script),
        meta={
            "input": str(input_file), "output_path": str(output_path), "protocol": protocol,
            "preset": protocol.get("preset"), "total_steps": protocol.get("total_steps"),
            "total_duration_ps": protocol.get("total_duration_ps"), "device": device,
        },
        log_path=str(work_dir / "chgnet_amorphous.log"),
    ))
