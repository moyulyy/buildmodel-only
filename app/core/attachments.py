"""输入框文件 / 图像引用辅助（@引用、附件元数据、只读文本提取、多模态内容构造）。

- 支持在输入框中直接输入 `@相对路径` 或 `@"带空格路径"` 引用工作区文件/外部文件；
- 支持点击回形针 / 图像按钮、拖拽文件到输入框、粘贴剪贴板图像；
- 图像附件以紧凑 `{"type": "image_path", "path": ...}` 存入 LLM 历史（发送前由 expand_history_images 展开为
  image_url），会话 JSON 不保存 base64；文本类附件按预算只读提取内容拼接到用户消息；
- 纯函数模块，无 Qt 依赖，可单元测试。
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tif", ".tiff", ".svg"}
MAX_TEXT_PER_FILE = 6000
MAX_FILES = 8
_AT_RE = re.compile(r'(?<![\w.])@(?:"([^"]+)"|\'([^\']+)\'|([^\s，。；;、,<>]+))')


def is_image_path(path: str | Path) -> bool:
    try:
        return Path(path).suffix.lower() in IMAGE_EXTS
    except Exception:
        return False


def _resolve(raw: str | Path, workspace: str | Path | None) -> Path:
    p = Path(str(raw).strip().strip('"').strip("'")).expanduser()
    if not p.is_absolute() and workspace:
        p = Path(workspace).expanduser() / p
    return p.resolve()


def prepare_attachment(path: str | Path, workspace: str | Path | None = None) -> dict[str, Any]:
    """把文件/图像路径规范化为附件元数据；文件不存在或不是文件时抛出 ValueError。"""
    p = _resolve(path, workspace)
    if not p.exists():
        raise FileNotFoundError(f"引用的文件不存在：{path}")
    if not p.is_file():
        raise ValueError(f"引用路径不是文件：{path}")
    rel = str(p)
    if workspace:
        try:
            rel = str(p.relative_to(Path(workspace).expanduser().resolve())).replace("\\", "/")
        except Exception:
            rel = str(p)
    kind = "image" if is_image_path(p) else "file"
    try:
        size = p.stat().st_size
    except OSError:
        size = 0
    return {
        "path": str(p), "name": p.name, "rel": rel, "kind": kind,
        "size": int(size), "ext": p.suffix.lower(),
    }


def parse_at_references(text: str, workspace: str | Path | None = None) -> list[dict[str, Any]]:
    """从文本中解析 `@path` / `@"path with space"` 引用；仅返回实际存在的文件。"""
    refs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for m in _AT_RE.finditer(str(text or "")):
        raw = next((g for g in m.groups() if g), "")
        raw = raw.strip().rstrip(".,;:!?)]}）】》”’")
        if not raw:
            continue
        try:
            att = prepare_attachment(raw, workspace)
        except Exception:
            continue
        if att["path"] in seen:
            continue
        seen.add(att["path"])
        refs.append(att)
    return refs


def _decode_text(raw: bytes) -> str:
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    for enc in ("utf-8", "gb18030", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_reference_text(path: str | Path, max_chars: int = MAX_TEXT_PER_FILE) -> str:
    """只读提取附件文本内容（预算受限）；图像返回空串；无法读取的二进制返回空串。"""
    p = Path(path)
    if not p.is_file() or is_image_path(p):
        return ""
    suffix = p.suffix.lower()
    if suffix == ".pdf" or suffix in {".docx", ".pptx", ".xlsx", ".doc", ".ppt", ".xls"}:
        # 专注建模版本不含文档解析/知识库组件：Office/PDF 文件仅作为路径引用，不提取正文
        return ""
    try:
        size = p.stat().st_size
    except OSError:
        return ""
    truncated_large = False
    tail_raw = b""
    try:
        if size > 1_500_000:
            # 超大文件（如数 MB 的 OUTCAR/OSZICAR/日志）只读取头部与尾部，避免一次性读入内存导致界面卡顿
            with p.open("rb") as fh:
                raw = fh.read(160_000)
                fh.seek(max(0, size - 120_000))
                tail_raw = fh.read(120_000)
            truncated_large = True
        else:
            raw = p.read_bytes()
    except OSError:
        return ""
    if b"\x00" in raw[:4096] and suffix not in (".utf16", ".bin"):
        return ""
    if truncated_large and tail_raw:
        head_text = _decode_text(raw)
        tail_text = _decode_text(tail_raw)
        budget = max(200, int(max_chars))
        head_budget = max(80, int(budget * 0.58))
        tail_budget = max(60, int(budget * 0.34))
        combined = (
            f"{head_text[:head_budget]}\n…[文件较大（{format_size(size)}），中间内容已省略]…\n"
            f"{tail_text[-tail_budget:]}"
        )
        return combined[: budget + 90]
    text = _decode_text(raw)
    if suffix in (".html", ".htm"):
        text = re.sub(r"<(script|style)\b[^>]*>.*?</\1>", " ", text, flags=re.I | re.S)
        text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) <= max_chars:
        return text
    head = text[: int(max_chars * 0.72)]
    tail = text[-int(max_chars * 0.22):]
    return f"{head}\n…[中间内容已截断，共 {len(text)} 字符]…\n{tail}"


def format_size(size: int) -> str:
    n = float(max(0, int(size or 0)))
    if n < 1024:
        return f"{int(n)} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


def build_llm_user_content(
    text: str,
    attachments: list[dict[str, Any]] | None,
    workspace: str | Path | None = None,
    context: str = "",
) -> str | list[dict[str, Any]]:
    """构造发给 LLM 的用户消息内容（字符串或 OpenAI 多模态内容块列表）。"""
    body = str(text or "").strip()
    atts = []
    seen: set[str] = set()
    for a in attachments or []:
        if not isinstance(a, dict):
            continue
        p = str(a.get("path") or "")
        if not p or p in seen:
            continue
        try:
            att = prepare_attachment(p, workspace)
        except Exception:
            att = dict(a)
        att["kind"] = "image" if att.get("kind") == "image" or is_image_path(p) else "file"
        seen.add(p)
        atts.append(att)
    if not body and not atts:
        body = ""
    elif not body:
        body = "请查看以下引用的文件/图像并协助分析。"
    file_blocks: list[str] = []
    image_parts: list[dict[str, Any]] = []
    ref_lines: list[str] = []
    for i, att in enumerate(atts[: MAX_FILES * 2]):
        label = att.get("rel") or att.get("name") or att.get("path")
        if att["kind"] == "image":
            ref_lines.append(f"- [图像] {label}（{att.get('path')}）")
            image_parts.append({"type": "image_path", "path": str(att.get("path")), "alt": str(att.get("rel") or att.get("name") or "image")})
        else:
            ref_lines.append(f"- [文件] {label}（{att.get('path')}，{format_size(int(att.get('size') or 0))}）")
            if len(file_blocks) < MAX_FILES:
                content = read_reference_text(str(att.get("path")), max_chars=MAX_TEXT_PER_FILE)
                if content:
                    file_blocks.append(f"### 引用文件：{label}\n{content}")
                else:
                    file_blocks.append(f"### 引用文件：{label}\n（二进制或不可直接提取文本的文件，仅提供路径引用：{att.get('path')}）")
    parts: list[str] = [body]
    if ref_lines:
        parts.append("【用户引用的附件】\n" + "\n".join(ref_lines))
    if file_blocks:
        parts.append("【引用文件内容（只读参考，按用户要求使用）】\n" + "\n\n".join(file_blocks))
    ctx = str(context or "").strip()
    if ctx:
        parts.append(ctx)
    full_text = "\n\n".join(p for p in parts if p)
    if image_parts:
        return [{"type": "text", "text": full_text}] + image_parts
    return full_text
