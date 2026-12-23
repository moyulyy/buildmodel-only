"""OpenAI 兼容 Chat Completions 客户端：流式（SSE，支持 thinking/reasoning 与 tool_calls）与非流式。"""
from __future__ import annotations

import base64
import copy
import json
from pathlib import Path
from typing import Any, Callable

import httpx


class LlmError(RuntimeError):
    """LLM 调用失败（带用户可读信息）。"""


class LlmCancelled(Exception):
    """用户主动停止了生成。"""


# --------------------------------------------------------------------------- #
# 多模态消息辅助（结构截图等图像输入）
# --------------------------------------------------------------------------- #
def messages_have_images(messages: list[dict[str, Any]]) -> bool:
    """消息列表中是否包含 image_url 类型的图像内容块。"""
    for message in messages or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list):
            for part in content:
                if isinstance(part, dict) and part.get("type") in ("image_url", "image_path"):
                    return True
    return False


def expand_history_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把历史消息中紧凑存储的 ``{"type":"image_path","path":...}`` 展开为 OpenAI 兼容的 image_url(data URL)。

    会话文件与 ChatPanel._history 中只保存文件路径，避免 base64 撑大 session JSON；
    真正发送给 LLM 前再读取文件并转成 data URL。文件缺失时降级为文本说明。
    """
    expanded: list[dict[str, Any]] = []
    cache: dict[str, str | None] = {}
    for message in messages or []:
        if not isinstance(message, dict):
            expanded.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, list):
            expanded.append(message)
            continue
        new_parts: list[dict[str, Any]] = []
        for part in content:
            if not isinstance(part, dict):
                new_parts.append({"type": "text", "text": str(part)})
                continue
            if part.get("type") != "image_path":
                new_parts.append(part)
                continue
            path_text = str(part.get("path") or "")
            data_url: str | None = None
            if path_text not in cache:
                data_url = None
                try:
                    path = Path(path_text)
                    if path.is_file():
                        raw = path.read_bytes()
                        suffix = path.suffix.lower()
                        mime = "image/jpeg" if suffix in (".jpg", ".jpeg") else "image/webp" if suffix == ".webp" else "image/png"
                        data_url = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
                except Exception:
                    data_url = None
                cache[path_text] = data_url
            else:
                data_url = cache[path_text]
            if data_url:
                new_parts.append({"type": "image_url", "image_url": {"url": data_url}})
            else:
                new_parts.append({"type": "text", "text": f"[截图文件不存在或无法读取：{part.get('alt') or path_text}]"})
        new_message = dict(message)
        new_message["content"] = new_parts
        expanded.append(new_message)
    return expanded


def strip_images_from_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把含图像的消息降级为纯文本（供不支持视觉/多模态的模型重试）。"""
    stripped: list[dict[str, Any]] = []
    for message in messages or []:
        if not isinstance(message, dict):
            stripped.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, list):
            stripped.append(message)
            continue
        texts: list[str] = []
        for part in content:
            if isinstance(part, dict):
                if part.get("type") == "text":
                    value = str(part.get("text") or "")
                    if value:
                        texts.append(value)
                elif part.get("type") in ("image_url", "image_path"):
                    texts.append("[已移除截图图像：当前模型不支持图像输入，截图文件已保存在工作区，可查看工具结果中的路径]")
            elif part is not None:
                texts.append(str(part))
        new_message = dict(message)
        new_message["content"] = "\n".join(texts) if texts else "[已移除图像内容]"
        stripped.append(new_message)
    return stripped


def _clean_base(base_url: str) -> str:
    text = (base_url or "").strip().rstrip("/")
    if not text:
        raise LlmError("未配置 LLM 的 Base URL")
    if not text.startswith(("http://", "https://")):
        text = "https://" + text
    if text.endswith("/chat/completions"):
        return text[: -len("/chat/completions")]
    return text


def endpoint(base_url: str) -> str:
    return _clean_base(base_url) + "/chat/completions"


def _headers(api_key: str, stream: bool = False) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if stream:
        headers["Accept"] = "text/event-stream"
    return headers


def _normalize_response(data: dict[str, Any]) -> dict[str, Any]:
    choices = data.get("choices") or []
    if not choices:
        raise LlmError(f"LLM 返回中没有 choices：{str(data)[:300]}")
    choice = choices[0]
    message = choice.get("message") or {}
    content = message.get("content")
    if isinstance(content, list):
        text_parts = []
        for part in content:
            if isinstance(part, dict):
                text_parts.append(str(part.get("text") or ""))
            else:
                text_parts.append(str(part))
        content = "".join(text_parts)
    content = content or ""
    reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
    tool_calls = []
    for index, call in enumerate(message.get("tool_calls") or []):
        function = call.get("function") or {}
        arguments = function.get("arguments")
        if isinstance(arguments, dict):
            arguments = json.dumps(arguments, ensure_ascii=False)
        tool_calls.append({
            "id": call.get("id") or f"call_{index}",
            "name": function.get("name") or call.get("name") or "",
            "arguments": arguments or "{}",
        })
    return {
        "content": content, "reasoning": reasoning, "tool_calls": tool_calls,
        "finish_reason": choice.get("finish_reason") or "", "raw": data, "tools_disabled": False,
    }


def _short_error_body(text: str) -> str:
    try:
        data = json.loads(text)
        error = data.get("error")
        if isinstance(error, dict):
            return str(error.get("message") or error)
        if error:
            return str(error)
    except Exception:
        pass
    return text[:600]


def _status_error(status: int, body: str, url: str) -> LlmError:
    message = _short_error_body(body)
    if status == 401:
        return LlmError(f"LLM 鉴权失败（401）：请检查 API Key。{message}")
    if status == 402:
        return LlmError(f"LLM 账户余额不足（402）：{message}")
    if status == 404:
        return LlmError(f"LLM 接口不存在（404）：请检查 Base URL（{url}）与模型名称。{message}")
    if status == 429:
        return LlmError(f"LLM 请求过于频繁或额度不足（429）：{message}")
    return LlmError(f"LLM 调用失败（HTTP {status}）：{message}")


def chat_completion(
    llm: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    timeout: float | None = None,
) -> dict[str, Any]:
    """非流式 chat/completions，返回 {'content', 'reasoning', 'tool_calls', 'finish_reason'}。"""
    if not llm or not (llm.get("base_url") and llm.get("model")):
        raise LlmError("尚未配置 LLM（请在「设置 → 模型服务」中填写 Base URL、API Key 与模型名称）")
    url = endpoint(str(llm["base_url"]))
    api_key = str(llm.get("api_key") or "")
    timeout_value = float(timeout or llm.get("timeout") or 180)
    temperature = float(llm.get("temperature", 0.2) if llm.get("temperature") not in (None, "") else 0.2)
    max_tokens = int(llm.get("max_tokens", 8192) or 8192)
    use_tools = bool(tools)
    for _attempt in range(4):
        payload: dict[str, Any] = {
            "model": str(llm["model"]), "messages": messages, "temperature": temperature,
            "max_tokens": max_tokens, "stream": False,
        }
        if tools and use_tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        try:
            with httpx.Client(timeout=timeout_value) as client:
                response = client.post(url, headers=_headers(api_key), json=payload)
        except httpx.TimeoutException as exc:
            raise LlmError(f"LLM 请求超时（{timeout_value:.0f} 秒）：{url}") from exc
        except httpx.HTTPError as exc:
            raise LlmError(f"无法连接 LLM 服务：{exc}") from exc
        if response.status_code < 400:
            try:
                data = response.json()
            except Exception as exc:  # noqa: BLE001
                raise LlmError(f"LLM 返回不是合法 JSON：{response.text[:300]}") from exc
            result = _normalize_response(data)
            result["tools_disabled"] = not use_tools and bool(tools)
            return result
        body = response.text
        lowered = (body or "").lower()
        if response.status_code in (400, 422):
            changed = False
            if ("temperature" in lowered or "top_p" in lowered) and temperature != 1.0:
                temperature, changed = 1.0, True
            if ("max_tokens" in lowered or "max tokens" in lowered) and max_tokens > 8192:
                max_tokens, changed = 8192, True
            if tools and use_tools and any(word in lowered for word in ("tool", "function", "tool_choice")):
                use_tools, changed = False, True
            if changed:
                continue
        raise _status_error(response.status_code, body, url)
    raise LlmError("LLM 调用失败：未知错误")


def stream_chat_completion(
    llm: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    timeout: float | None = None,
    on_thinking: Callable[[str], None] | None = None,
    on_content: Callable[[str], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    max_tokens: int | None = None,
    reasoning_effort: str | None = None,
    thinking: bool | None = None,
    temperature: float | None = None,
) -> dict[str, Any]:
    """流式 chat/completions（SSE）。

    - on_thinking / on_content：增量回调（reasoning_content / content）
    - tools：OpenAI function calling（流式 tool_calls 增量会被聚合）
    - reasoning_effort / thinking：DeepSeek 风格思考参数（none/low/high/max 或 enabled/disabled）；
      若服务端不支持这些参数，会自动去掉后重试，保证兼容其他 OpenAI 兼容服务
    - is_cancelled：返回 True 时抛出 LlmCancelled
    返回 {'content', 'reasoning', 'tool_calls', 'finish_reason', 'model', 'tools_disabled'}
    """
    if not llm or not (llm.get("base_url") and llm.get("model")):
        raise LlmError("尚未配置 LLM（请在「设置 → 模型服务」中填写 Base URL、API Key 与模型名称）")
    url = endpoint(str(llm["base_url"]))
    api_key = str(llm.get("api_key") or "")
    timeout_value = float(timeout or llm.get("timeout") or 180)
    max_tokens_value = int(max_tokens or llm.get("max_tokens", 8192) or 8192)
    default_temperature = float(temperature if temperature is not None else (llm.get("temperature", 0.2) if llm.get("temperature") not in (None, "") else 0.2))
    effort = (reasoning_effort or "").strip().lower() or None
    use_thinking = thinking
    if use_thinking is None and effort is not None:
        use_thinking = effort != "none"
    use_special = bool(effort) or use_thinking is not None
    use_tools = bool(tools)
    use_stream = True
    temp_value = default_temperature
    api_messages = messages

    for _attempt in range(6):
        payload: dict[str, Any] = {
            "model": str(llm["model"]), "messages": api_messages, "stream": use_stream,
            "max_tokens": max_tokens_value,
        }
        if use_tools and tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if use_special:
            if effort:
                payload["reasoning_effort"] = effort
            if use_thinking is not None:
                payload["thinking"] = {"type": "enabled" if use_thinking else "disabled"}
            # 思考模式开启时部分服务不接受自定义 temperature；仅在关闭思考/普通模式时携带
            if not (use_special and effort and effort != "none"):
                payload["temperature"] = temp_value
        else:
            payload["temperature"] = temp_value

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        tool_acc: dict[int, dict[str, str]] = {}
        finish_reason = ""
        try:
            with httpx.Client(timeout=httpx.Timeout(timeout_value, connect=min(30.0, timeout_value))) as client:
                with client.stream("POST", url, headers=_headers(api_key, stream=use_stream), json=payload) as response:
                    if response.status_code >= 400:
                        body = response.read().decode("utf-8", "replace")
                        lowered = body.lower()
                        if response.status_code in (400, 422):
                            changed = False
                            if use_special and any(w in lowered for w in ("thinking", "reasoning_effort", "reasoning", "unknown", "extra", "unrecognized", "invalid")):
                                # 服务端不认识 DeepSeek 思考参数：去掉后重试
                                use_special, use_thinking, effort = False, None, None
                                temp_value = default_temperature
                                changed = True
                            if ("temperature" in lowered or "top_p" in lowered) and temp_value != 1.0:
                                temp_value, changed = 1.0, True
                            if ("max_tokens" in lowered or "max tokens" in lowered) and max_tokens_value > 8192:
                                max_tokens_value, changed = 8192, True
                            if use_tools and tools and any(w in lowered for w in ("tool", "function", "tool_choice")):
                                use_tools, changed = False, True
                            if messages_have_images(api_messages) and any(w in lowered for w in (
                                "image", "vision", "multimodal", "image_url", "invalid content", "unsupported content",
                                "content type", "must be a string", "expected a string",
                            )):
                                # 当前模型不支持图像/多模态输入：把截图消息降级为文本后重试
                                api_messages = strip_images_from_messages(api_messages)
                                changed = True
                            if changed:
                                continue
                        raise _status_error(response.status_code, body, url)
                    content_type = (response.headers.get("Content-Type") or "").lower()
                    if "text/event-stream" not in content_type or not use_stream:
                        # 少数代理忽略 stream 参数，直接返回完整 JSON
                        body = response.read().decode("utf-8", "replace")
                        try:
                            data = json.loads(body)
                        except Exception as exc:  # noqa: BLE001
                            raise LlmError(f"LLM 返回无法解析：{body[:300]}") from exc
                        result = _normalize_response(data)
                        if result["reasoning"] and on_thinking:
                            on_thinking(result["reasoning"])
                        if result["content"] and on_content:
                            on_content(result["content"])
                        result["model"] = str(llm["model"])
                        result["tools_disabled"] = not use_tools and bool(tools)
                        return result
                    for raw_line in response.iter_lines():
                        if is_cancelled is not None and is_cancelled():
                            raise LlmCancelled()
                        if not raw_line:
                            continue
                        line = raw_line.strip() if isinstance(raw_line, str) else raw_line.decode("utf-8", "replace").strip()
                        if not line or line.startswith(":"):
                            continue
                        if line.startswith("data:"):
                            line = line[5:].strip()
                        if line == "[DONE]":
                            break
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        for choice in chunk.get("choices") or []:
                            delta = choice.get("delta") or choice.get("message") or {}
                            if choice.get("finish_reason"):
                                finish_reason = str(choice["finish_reason"])
                            rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                            if rc:
                                reasoning_parts.append(rc)
                                if on_thinking:
                                    on_thinking(rc)
                            text = delta.get("content")
                            if isinstance(text, list):
                                text = "".join(str(p.get("text") or "") if isinstance(p, dict) else str(p) for p in text)
                            if text:
                                content_parts.append(text)
                                if on_content:
                                    on_content(text)
                            for tc in delta.get("tool_calls") or []:
                                index = int(tc.get("index", 0))
                                slot = tool_acc.setdefault(index, {"id": "", "name": "", "arguments": ""})
                                if tc.get("id"):
                                    slot["id"] = str(tc["id"])
                                fn = tc.get("function") or {}
                                if fn.get("name") and not slot["name"]:
                                    slot["name"] = str(fn["name"])
                                args_piece = fn.get("arguments")
                                if isinstance(args_piece, dict):
                                    args_piece = json.dumps(args_piece, ensure_ascii=False)
                                if args_piece:
                                    slot["arguments"] += str(args_piece)
        except LlmCancelled:
            raise
        except httpx.TimeoutException as exc:
            raise LlmError(f"LLM 请求超时（{timeout_value:.0f} 秒）：{url}") from exc
        except httpx.HTTPError as exc:
            if is_cancelled is not None and is_cancelled():
                raise LlmCancelled() from exc
            raise LlmError(f"无法连接 LLM 服务：{exc}") from exc

        if is_cancelled is not None and is_cancelled():
            raise LlmCancelled()
        calls = [
            {"id": slot["id"] or f"call_{index}", "name": slot["name"], "arguments": slot["arguments"] or "{}"}
            for index, slot in sorted(tool_acc.items()) if slot["name"]
        ]
        return {
            "content": "".join(content_parts),
            "reasoning": "".join(reasoning_parts),
            "tool_calls": calls,
            "finish_reason": finish_reason or ("tool_calls" if calls else "stop"),
            "model": str(llm["model"]),
            "tools_disabled": not use_tools and bool(tools),
        }
    raise LlmError("LLM 调用失败：未知错误")


def test_connection(llm: dict[str, Any]) -> str:
    """发送一条极短消息测试连接，返回模型回复文本；失败抛出 LlmError。"""
    result = chat_completion(
        llm, [{"role": "user", "content": "请只回复 OK"}], tools=None,
        timeout=min(float(llm.get("timeout") or 60), 60.0),
    )
    return (result.get("content") or "").strip() or "（模型已响应）"
