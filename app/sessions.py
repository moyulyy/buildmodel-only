"""会话持久化：data/sessions/<id>.json，支持新建 / 列出 / 搜索 / 读取 / 重命名 / 删除。"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Any

from .paths import DATA_DIR, ensure_dirs

DEFAULT_TITLE = "新会话"


def sessions_dir() -> Path:
    ensure_dirs()
    path = DATA_DIR / "sessions"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _session_path(session_id: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_\-]", "", str(session_id))
    if not safe:
        raise ValueError("无效的会话 ID")
    return sessions_dir() / f"{safe}.json"


def _now() -> float:
    return time.time()


def _event_text(event: dict[str, Any]) -> str:
    kind = event.get("type")
    if kind in ("user", "assistant", "narration", "notice", "footer"):
        return str(event.get("text") or "")
    if kind == "thinking":
        return str(event.get("text") or "")
    if kind == "tool":
        return " ".join(str(x) for x in (event.get("name"), event.get("args"), (event.get("result") or {}).get("message") if isinstance(event.get("result"), dict) else ""))
    if kind == "question":
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
        parts = [str(payload.get("title") or ""), str(payload.get("reason") or "")]
        for q in payload.get("questions") or []:
            if isinstance(q, dict):
                parts.append(str(q.get("header") or ""))
                parts.append(str(q.get("question") or ""))
                parts.extend(str(o.get("label") or "") for o in (q.get("options") or []) if isinstance(o, dict))
        parts.append(str(event.get("answer_summary") or ""))
        return " ".join(x for x in parts if x)
    if kind == "error":
        return f"{event.get('title', '')} {event.get('message', '')}"
    return ""


def summarize_session(data: dict[str, Any]) -> dict[str, Any]:
    events = data.get("events") or []
    preview = ""
    count = 0
    for event in events:
        if event.get("type") == "user":
            count += 1
            if not preview:
                preview = " ".join(str(event.get("text") or "").split())[:60]
    if not preview:
        for event in events:
            text = " ".join(_event_text(event).split())
            if text:
                preview = text[:60]
                break
    return {
        "id": data.get("id", ""),
        "title": data.get("title") or DEFAULT_TITLE,
        "created_at": float(data.get("created_at") or 0.0),
        "updated_at": float(data.get("updated_at") or 0.0),
        "turns": count,
        "event_count": len(events),
        "preview": preview,
    }


def create_session(title: str = DEFAULT_TITLE) -> dict[str, Any]:
    now = _now()
    data: dict[str, Any] = {
        "id": "s" + uuid.uuid4().hex[:12],
        "title": (title or DEFAULT_TITLE).strip() or DEFAULT_TITLE,
        "mode": "plan",
        "agent": "orchestrator",
        "created_at": now,
        "updated_at": now,
        "events": [],
        "llm_history": [],
    }
    save_session(data)
    return data


def save_session(data: dict[str, Any]) -> dict[str, Any]:
    session_id = str(data.get("id") or "")
    if not session_id:
        session_id = "s" + uuid.uuid4().hex[:12]
        data["id"] = session_id
    path = _session_path(session_id)
    existing: dict[str, Any] = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    mode = str(data.get("mode") or existing.get("mode") or "plan").strip().lower()
    payload = {
        "id": session_id,
        "title": str(data.get("title") or existing.get("title") or DEFAULT_TITLE).strip() or DEFAULT_TITLE,
        "mode": "execute" if mode == "execute" else "plan",
        "agent": "orchestrator",
        "created_at": float(data.get("created_at") or existing.get("created_at") or _now()),
        "updated_at": float(data.get("updated_at") or _now()),
        "events": data.get("events") or [],
        "llm_history": data.get("llm_history") or [],
    }
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    tmp.replace(path)
    return payload


def load_session(session_id: str) -> dict[str, Any] | None:
    try:
        path = _session_path(session_id)
    except ValueError:
        return None
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    data.setdefault("id", session_id)
    data.setdefault("title", DEFAULT_TITLE)
    data.setdefault("mode", "plan")
    data.setdefault("agent", "orchestrator")
    data.setdefault("events", [])
    data.setdefault("llm_history", [])
    return data


def list_sessions() -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    try:
        for path in sessions_dir().glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict) and data.get("id"):
                summaries.append(summarize_session(data))
    except Exception:
        return []
    summaries.sort(key=lambda s: (-float(s.get("updated_at") or 0.0), -float(s.get("created_at") or 0.0)))
    return summaries


def search_sessions(query: str) -> list[dict[str, Any]]:
    """按标题与全部消息文本搜索会话，返回摘要列表。"""
    text = (query or "").strip().lower()
    if not text:
        return list_sessions()
    results: list[dict[str, Any]] = []
    for path in sessions_dir().glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict) or not data.get("id"):
            continue
        haystack = [str(data.get("title") or "").lower()]
        haystack.extend(_event_text(ev).lower() for ev in (data.get("events") or []) if isinstance(ev, dict))
        if any(text in part for part in haystack):
            summary = summarize_session(data)
            if summary["preview"]:
                summary["match_preview"] = _matching_preview(data, text)
            results.append(summary)
    results.sort(key=lambda s: (-float(s.get("updated_at") or 0.0), -float(s.get("created_at") or 0.0)))
    return results


def _matching_preview(data: dict[str, Any], needle: str, limit: int = 56) -> str:
    for event in data.get("events") or []:
        if not isinstance(event, dict):
            continue
        text = " ".join(_event_text(event).split())
        if needle in text.lower():
            idx = text.lower().find(needle)
            start = max(0, idx - limit // 3)
            snippet = text[start:start + limit]
            return ("…" if start > 0 else "") + snippet
    return ""


def delete_session(session_id: str) -> bool:
    try:
        path = _session_path(session_id)
    except ValueError:
        return False
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError:
        pass
    return False


def rename_session(session_id: str, title: str) -> dict[str, Any] | None:
    data = load_session(session_id)
    if data is None:
        return None
    data["title"] = (title or "").strip() or DEFAULT_TITLE
    data["updated_at"] = _now()
    return save_session(data)


def touch_session(session_id: str, **updates: Any) -> None:
    data = load_session(session_id)
    if data is None:
        return
    data.update(updates)
    data["updated_at"] = _now()
    save_session(data)


# --------------------------------------------------------------------------- #
# 会话导出（Markdown 可读报告 / JSON 原始数据）
# --------------------------------------------------------------------------- #
def _fmt_time(ts: Any) -> str:
    try:
        value = float(ts or 0.0)
    except (TypeError, ValueError):
        return ""
    if value <= 0:
        return ""
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(value))


def _md_code_block(text: str, lang: str = "") -> str:
    value = str(text or "").rstrip()
    if not value:
        return "（空）"
    return f"```{lang}\n{value}\n```"


def _md_tool_event(event: dict[str, Any]) -> str:
    name = str(event.get("name") or "tool")
    args = event.get("args") if isinstance(event.get("args"), dict) else {}
    result = event.get("result") if isinstance(event.get("result"), dict) else {}
    ok = bool(result.get("ok", True))
    seconds = event.get("seconds")
    status = "成功" if ok else "失败"
    try:
        sec_text = f"{float(seconds):.2f} s"
    except (TypeError, ValueError):
        sec_text = ""
    meta = " · ".join(x for x in (status, sec_text) if x)
    parts = [f"### 工具调用 · `{name}`（{meta}）", ""]
    if args:
        try:
            args_text = json.dumps(args, ensure_ascii=False, indent=2, default=str)
        except Exception:
            args_text = str(args)
        parts += ["**参数**", "", _md_code_block(args_text, "json"), ""]
    message = str(result.get("message") or "").strip()
    if message:
        parts += ["**结果**", "", _md_code_block(message), ""]
    data = result.get("data") if isinstance(result.get("data"), dict) else {}
    extras: list[str] = []
    for key in ("output", "relative_path", "image_path"):
        val = data.get(key) or result.get(key)
        if val and key != "relative_path":
            extras.append(f"- `{key}`：`{val}`")
        elif key == "relative_path" and val and key not in ("image_path",):
            extras.append(f"- 相对路径：`{val}`")
    if data.get("image_attached"):
        extras.append("- 图像已附加给多模态模型查看")
    if extras:
        parts += list(dict.fromkeys(extras)) + [""]
    return "\n".join(parts).rstrip() + "\n"


def _md_question_event(event: dict[str, Any]) -> str:
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    title = str(payload.get("title") or "需要确认")
    status_cn = {"answered": "已回答", "cancelled": "已取消", "pending": "等待回答", "expired": "未回答（历史会话）"}
    status = status_cn.get(str(event.get("status") or "pending"), str(event.get("status") or "pending"))
    parts = [f"### 交互提问：{title}（{status}）", ""]
    reason = str(payload.get("reason") or "").strip()
    if reason:
        parts += [reason, ""]
    answers = {str(a.get("id") or ""): a for a in (event.get("answers") or []) if isinstance(a, dict)}
    for idx, q in enumerate(payload.get("questions") or [], start=1):
        if not isinstance(q, dict):
            continue
        qid = str(q.get("id") or f"q{idx}")
        header = str(q.get("header") or "").strip()
        text = str(q.get("question") or "").strip()
        parts.append(f"{idx}. **{header + '：' if header else ''}{text}**")
        options = [o for o in (q.get("options") or []) if isinstance(o, dict)]
        if options:
            parts.append("   - 选项：" + "；".join(str(o.get("label") or "") for o in options))
        ans = answers.get(qid)
        if ans:
            selected = [str(x) for x in (ans.get("selected") or []) if str(x).strip()]
            custom = str(ans.get("custom") or "").strip()
            val_parts = []
            if selected:
                val_parts.append("、".join(selected))
            if custom:
                val_parts.append(f"自定义：{custom}")
            parts.append("   - 回答：" + ("；".join(val_parts) if val_parts else "（未回答）"))
    return "\n".join(parts).rstrip() + "\n"


def _md_workflow_event(event: dict[str, Any]) -> str:
    payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
    title = str(payload.get("title") or "流程图")
    steps = [s for s in (payload.get("steps") or []) if isinstance(s, dict)]
    type_cn = {"start": "开始", "end": "结束", "process": "处理/计算", "decision": "判断", "io": "输入/输出", "loop": "循环"}
    status_cn = {"pending": "待执行", "running": "进行中", "done": "已完成", "failed": "失败", "skipped": "已跳过"}
    parts = [f"### 流程图：{title}", ""]
    caption = str(payload.get("caption") or "").strip()
    if caption:
        parts += [caption, ""]
    if steps:
        parts += ["| # | 泳道 | 步骤 | 类型 | 状态 | 说明 | 依赖 / 分支 |", "|---|---|---|---|---|---|---|"]
        for i, step in enumerate(steps, start=1):
            title_text = str(step.get("title") or step.get("id") or "").replace("|", "\\|").replace("\n", " ")
            lane = str(step.get("agent") or step.get("lane") or "通用").replace("|", "\\|")
            typ = type_cn.get(str(step.get("type") or ""), str(step.get("type") or ""))
            st = status_cn.get(str(step.get("status") or "pending"), str(step.get("status") or "pending"))
            detail = str(step.get("detail") or step.get("result") or "").replace("|", "\\|").replace("\n", " ")
            deps = step.get("depends_on") or []
            if isinstance(deps, (str, int)):
                deps = [deps]
            extra = []
            if deps:
                extra.append("依赖 " + ",".join(str(d) for d in deps))
            if step.get("true"):
                extra.append(f"是→{step.get('true')}")
            if step.get("false"):
                extra.append(f"否→{step.get('false')}")
            if step.get("loop_back"):
                extra.append(f"循环→{step.get('loop_back')}")
            parts.append(
                f"| {i} | {lane} | {title_text} | {typ} | {st} | {detail} | {'；'.join(extra)} |"
            )
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def export_session_markdown(data: dict[str, Any]) -> str:
    """把会话记录导出为可读的 Markdown 报告（用户/助手正文、思考、流程图、工具调用与结果、通知/错误）。"""
    data = data if isinstance(data, dict) else {}
    title = str(data.get("title") or DEFAULT_TITLE)
    mode = "执行模式" if str(data.get("mode") or "plan").lower() == "execute" else "计划模式"
    events = [ev for ev in (data.get("events") or []) if isinstance(ev, dict)]
    lines: list[str] = [f"# {title}", ""]
    meta = [f"- 会话 ID：`{data.get('id') or ''}`", f"- 默认/确认模式：{mode}"]
    created = _fmt_time(data.get("created_at"))
    updated = _fmt_time(data.get("updated_at"))
    exported = time.strftime("%Y-%m-%d %H:%M:%S")
    if created:
        meta.append(f"- 创建时间：{created}")
    if updated:
        meta.append(f"- 最近更新：{updated}")
    meta.append(f"- 导出时间：{exported}")
    meta.append(f"- 事件数：{len(events)}")
    lines += meta + ["", "---", ""]
    for ev in events:
        kind = ev.get("type")
        if kind == "user":
            stamp = f"（{ev.get('time')}）" if ev.get("time") else ""
            lines += [f"## 用户{stamp}", "", str(ev.get("text") or "").strip(), ""]
            attachments = [a for a in (ev.get("attachments") or []) if isinstance(a, dict)]
            if attachments:
                refs = []
                for att in attachments:
                    tag = "图像" if att.get("kind") == "image" else "文件"
                    refs.append(f"[{tag}] `{att.get('rel') or att.get('path')}`")
                lines += ["引用附件：" + "；".join(refs), ""]
        elif kind == "thinking":
            text = str(ev.get("text") or "").strip()
            if text:
                try:
                    sec = f"{float(ev.get('seconds') or 0.0):.2f} s"
                except (TypeError, ValueError):
                    sec = ""
                summary = "思考过程" + (f" · {sec}" if sec else "")
                lines += [f"<details><summary>{summary}</summary>", "", text, "", "</details>", ""]
        elif kind == "narration":
            text = str(ev.get("text") or "").strip()
            if text:
                lines += ["### 过程说明", "", text, ""]
        elif kind == "assistant":
            text = str(ev.get("text") or "").strip()
            if text:
                lines += ["## 智能体", "", text, ""]
        elif kind == "tool":
            lines.append(_md_tool_event(ev))
        elif kind == "question":
            lines.append(_md_question_event(ev))
        elif kind == "workflow":
            lines.append(_md_workflow_event(ev))
        elif kind == "notice":
            text = str(ev.get("text") or "").strip()
            if text:
                lines += [f"> ℹ️ **通知**：{text}", ""]
        elif kind == "error":
            title_text = str(ev.get("title") or "错误")
            message = str(ev.get("message") or "").strip()
            hint = str(ev.get("hint") or "").strip()
            block = [f"> ❌ **{title_text}**"]
            if message:
                block.append("> " + message.replace("\n", "\n> "))
            if hint:
                block.append("> ")
                block.append("> " + hint.replace("\n", "\n> "))
            lines += block + [""]
        elif kind == "footer":
            text = str(ev.get("text") or "").strip()
            if text:
                lines += ["---", "", f"*{text}*", ""]
    if not events:
        lines += ["（本会话暂无消息记录）", ""]
    return "\n".join(lines).rstrip() + "\n"


def export_session_json(data: dict[str, Any]) -> str:
    """把会话记录导出为缩进美化的 JSON 文本（含 llm_history 原始数据）。"""
    return json.dumps(data if isinstance(data, dict) else {}, ensure_ascii=False, indent=2, default=str) + "\n"
