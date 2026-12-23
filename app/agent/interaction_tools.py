"""交互式提问工具：在会话中弹出单选/多选/自定义输入问题组件，等待用户确认后继续执行。"""
from __future__ import annotations

import json
import uuid
from typing import Any

from .tools import _bool, _s, fail, tool


def _normalize_options(raw: Any) -> list[dict[str, str]]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        # 支持 JSON 数组、换行或分号分隔的字符串列表
        try:
            parsed = json.loads(text)
        except Exception:
            parsed = None
        if isinstance(parsed, list):
            raw = parsed
        else:
            raw = [x.strip() for x in text.replace("；", ";").replace("\n", ";").split(";") if x.strip()]
    if not isinstance(raw, (list, tuple)):
        raw = [raw]
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for item in raw[:20]:
        if isinstance(item, dict):
            label = str(item.get("label") or item.get("text") or item.get("value") or "").strip()
            desc = str(item.get("description") or item.get("desc") or item.get("detail") or "").strip()
            value = str(item.get("value") if item.get("value") is not None else label).strip()
        else:
            label = str(item or "").strip()
            desc = ""
            value = label
        if not label or label in seen:
            continue
        seen.add(label)
        option: dict[str, str] = {"label": label, "value": value or label}
        if desc:
            option["description"] = desc
        out.append(option)
    return out


def _normalize_default(raw: Any, options: list[dict[str, str]], multiple: bool) -> list[str]:
    if raw is None or raw == "":
        return []
    if isinstance(raw, (list, tuple)):
        vals = [str(x).strip() for x in raw if str(x).strip()]
    else:
        text = str(raw).strip()
        try:
            parsed = json.loads(text)
            if isinstance(parsed, list):
                vals = [str(x).strip() for x in parsed if str(x).strip()]
            else:
                vals = [text] if text else []
        except Exception:
            vals = [text] if text else []
    if not multiple and len(vals) > 1:
        vals = vals[:1]
    mapped: list[str] = []
    for val in vals:
        match = next((o["label"] for o in options if val in (o["label"], o.get("value"))), None)
        if match and match not in mapped:
            mapped.append(match)
    return mapped


def normalize_questions(raw_questions: Any) -> list[dict[str, Any]]:
    """规范化交互问题列表（供工具与 GUI 组件共用）。"""
    if isinstance(raw_questions, str):
        text = raw_questions.strip()
        if not text:
            raise ValueError("questions 不能为空")
        try:
            raw_questions = json.loads(text)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"questions 字符串解析失败：{exc}") from exc
    if isinstance(raw_questions, dict):
        raw_questions = [raw_questions]
    if not isinstance(raw_questions, (list, tuple)) or not raw_questions:
        raise ValueError("请提供至少一个需要用户确认的问题（questions 数组，最多 6 个）")
    if len(raw_questions) > 6:
        raise ValueError("单次交互提问最多 6 个问题，请合并或分步询问")
    out: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for idx, item in enumerate(raw_questions):
        if isinstance(item, str):
            item = {"question": item}
        if not isinstance(item, dict):
            raise ValueError(f"第 {idx + 1} 个问题格式无效（应为对象）")
        question = str(item.get("question") or item.get("text") or item.get("prompt") or "").strip()
        if not question:
            raise ValueError(f"第 {idx + 1} 个问题缺少 question 文本")
        qid = str(item.get("id") or f"q{idx + 1}").strip() or f"q{idx + 1}"
        base_id = qid
        k = 2
        while qid in used_ids:
            qid = f"{base_id}_{k}"
            k += 1
        used_ids.add(qid)
        options = _normalize_options(item.get("options") or item.get("choices"))
        multiple = bool(item.get("multiple", False))
        allow_custom = bool(item.get("allow_custom", True))
        if not options and not allow_custom:
            raise ValueError(f"问题「{question[:30]}」没有任何选项且禁止自定义输入；请提供 options 或允许 allow_custom")
        required = bool(item.get("required", True))
        default = _normalize_default(item.get("default"), options, multiple)
        if not options and default:
            # 无选项纯填空：default 作为自定义文本预填
            pass
        q: dict[str, Any] = {
            "id": qid,
            "question": question,
            "header": str(item.get("header") or item.get("label") or "").strip(),
            "options": options,
            "multiple": multiple,
            "allow_custom": allow_custom,
            "required": required,
            "placeholder": str(item.get("placeholder") or item.get("hint") or "可输入自定义内容…").strip(),
            "default": default,
            "custom_default": str(item.get("custom_default") or ("" if options else (item.get("default") or ""))).strip(),
        }
        out.append(q)
    return out


def build_interaction_payload(args: dict[str, Any]) -> dict[str, Any]:
    questions = normalize_questions(args.get("questions") if args.get("questions") is not None else args.get("question"))
    title = str(_s(args, "title", "") or "需要与您确认").strip() or "需要与您确认"
    reason = str(_s(args, "reason", "") or args.get("context") or args.get("description") or "").strip()
    return {
        "interaction_id": "ask_" + uuid.uuid4().hex[:12],
        "title": title,
        "reason": reason,
        "questions": questions,
        "allow_cancel": bool(args.get("allow_cancel", True)),
        "confirm_label": str(_s(args, "confirm_label", "") or "确认并继续").strip() or "确认并继续",
        "cancel_label": str(_s(args, "cancel_label", "") or "取消并停止").strip() or "取消并停止",
    }


def answers_to_summary(answers: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    for idx, ans in enumerate(answers or [], start=1):
        q = str(ans.get("question") or ans.get("id") or f"问题 {idx}")
        selected = [str(x) for x in (ans.get("selected") or []) if str(x).strip()]
        custom = str(ans.get("custom") or "").strip()
        parts: list[str] = []
        if selected:
            parts.append("、".join(selected))
        if custom:
            parts.append(f"自定义：{custom}")
        text = "；".join(parts) if parts else "（未回答/跳过）"
        lines.append(f"{idx}. {q} → {text}")
    return "\n".join(lines)


@tool(
    "ask_user",
    "向用户发起结构化交互式提问（会话中显示可点击的单选/多选/自定义输入问题卡片），用于关键参数不明确、存在多种合理方案、需用户确认后再继续后续步骤的场景。"
    "调用后本轮会暂停等待；用户提交答案后工具返回其选择/填写内容，随后必须按回答继续执行后续建模/审查/保存步骤，不要重复提问。"
    "不要用于已有明确参数或可合理默认的常规步骤；普通文本提问无法继续流程，需要用户决定时必须用本工具。"
    "支持一次 1–6 个问题，每个问题可设 options（选项标签/说明）、multiple（多选）、allow_custom（允许自定义输入）、required（必答）、default（默认选中）。",
    {
        "type": "object",
        "properties": {
            "title": {"type": "string", "description": "问题卡片标题（简短，如「吸附构型参数确认」）"},
            "reason": {"type": "string", "description": "可选：向用户说明为何需要确认（背景/影响/建议）"},
            "questions": {
                "type": "array",
                "description": "需要用户确认的问题列表（1–6 个）",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string", "description": "问题唯一 id（可选，默认 q1/q2…）"},
                        "header": {"type": "string", "description": "可选短标题（显示在问题前）"},
                        "question": {"type": "string", "description": "问题正文（必填）"},
                        "options": {
                            "type": "array",
                            "description": "可选选项列表；每个选项可为字符串或 {label, description, value} 对象",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "label": {"type": "string", "description": "选项显示文本（将作为回答值）"},
                                    "description": {"type": "string", "description": "选项补充说明（可选）"},
                                    "value": {"type": "string", "description": "可选：内部值（省略等于 label）"},
                                },
                                "required": ["label"],
                            },
                        },
                        "multiple": {"type": "boolean", "description": "是否允许多选，默认 false"},
                        "allow_custom": {"type": "boolean", "description": "是否允许自定义输入（填空/其他），默认 true"},
                        "required": {"type": "boolean", "description": "是否必答，默认 true"},
                        "default": {"description": "可选：默认选中项（标签字符串或标签列表）"},
                        "placeholder": {"type": "string", "description": "自定义输入框占位提示"},
                    },
                    "required": ["question"],
                },
            },
            "allow_cancel": {"type": "boolean", "description": "是否允许取消本次提问并停止当前执行，默认 true"},
            "confirm_label": {"type": "string", "description": "提交按钮文本，默认「确认并继续」"},
            "cancel_label": {"type": "string", "description": "取消按钮文本，默认「取消并停止」"},
        },
        "required": ["questions"],
    },
)
def t_ask_user(controller, args):
    try:
        payload = build_interaction_payload(args)
    except Exception as exc:  # noqa: BLE001
        return fail(f"创建交互式问题失败：{exc}")
    count = len(payload["questions"])
    return {
        "ok": True,
        "message": f"已向用户发出交互式问题「{payload['title']}」（共 {count} 个问题），等待用户选择/填写后继续。",
        "data": {"pending_interaction": True, **payload},
    }
