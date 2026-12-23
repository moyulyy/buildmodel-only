"""LLM 流式生成分子结构（移植/改写自 D:\\software\\sc\\MK-MOLE\\mk_mole\\services\\deepseek.py，MIT）。

流程：装配提示词（分子式 / 名称 / SMILES / 结构文件 / 补充说明）→ 流式请求（thinking + reasoning_effort，
实时回调思考与正文增量）→ 从回复中提取并严格校验 VASP5 POSCAR → 居中 → 若首轮没有完整 POSCAR 则关闭思考
重试一次 → 解析为 StructureData / ASE Atoms。
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

from ase import Atoms

from ..agent.llm import LlmCancelled, LlmError, stream_chat_completion
from .molecule_poscar import (
    POSCAR_RETRY_HINT,
    PoscarError,
    StructureData,
    center_poscar_in_cell,
    extract_poscar,
    normalize_formula,
)

EventCallback = Callable[[str, str], None]  # (kind, text), kind: status/thinking/content

DEFAULT_REASONING_EFFORT = "high"
REASONING_EFFORT_CHOICES = ("none", "low", "high", "max")
THINKING_MAX_TOKENS = 65536


class MoleculeGenerationError(RuntimeError):
    pass


@dataclass
class GenerationResult:
    poscar: str
    reply: str
    content: str
    reasoning: str
    content_chars: int
    thinking_chars: int
    finish_reason: str
    elapsed: float
    model: str
    effort: str


# 系统提示词来自 MK-MOLE（mk_mole/services/deepseek.py），保持同样的输入优先级、化学规则与输出纪律
MOLECULE_SYSTEM_PROMPT = """你是计算材料学结构建模助手。你的唯一任务：根据用户提供的结构信息，构建一个合理的三维分子结构，并输出**唯一一个**完整、可解析的 VASP5 POSCAR。

【输入优先级（冲突时严格按此顺序）】
1. 结构编辑器 / 结构文件：molfile、用户提供的 SDF / MOL / XYZ / PDB。它们的连接表、原子种类、电荷和立体信息最精确，必须严格保留。
2. SMILES：严格按 SMILES 的连接、环、芳香性、顺反与手性标记建模；SMILES 与名称/分子式冲突时，以 SMILES 为准。
3. 名称 / CAS / 英文名 / 分子式 / 补充说明：只用于校验和补全，不得覆盖上面更明确的连接信息。
如果信息不足或存在歧义：选择最常见、中性、闭壳层的合理结构，并在代码块外的正文中明确说明你的假设。

【化学与立体化学规则】
- 原子守恒：每个元素的原子数必须与分子式/SMILES/molfile 严格一致；例如 C22H23NO7 必须是 22 个 C、23 个 H、1 个 N、7 个 O，共 53 个原子。
- 价态：H=1；B=3；C=4；N=3（铵/质子化为 4）；O=2；F=1；P=3 或 5；S=2、4 或 6；Cl/Br/I=1；Si=4。自由基、离子、配位化合物按其实际价态处理。
- 必须显式包含所有氢原子；不要省略 H，也不要用隐式氢。
- 芳香环（苯、吡啶、吡咯等）应为平面或近平面，C-C 约 1.39 Å；不要把芳香环画成非平面的扭曲结构。
- 立体化学：若 SMILES/molfile 给出顺反、R/S、E/Z 或手性中心，必须保持；若未给出，选择合理构型并在正文说明。
- 电荷与自旋：若用户给出电荷/自由基/氧化态，保持总电荷与未成对电子数合理；POSCAR 没有电荷字段，在注释行标注（如 "C6H6 cation +1"）。
- 2D molfile 可能所有 z=0：只把它当作连接表和相对平面位置，必须推断出合理的三维构象；除非分子本身确实是平面分子（苯、CO2、乙烯等），不要把三维分子简单压平。
- 不要把二维键线图中的线段长度直接当作键长；使用下面的典型键长和合理键角。

【典型键长（Å，初始结构用，后续优化会修正）】
C-H 1.09，N-H 1.01，O-H 0.96，S-H 1.34；
C-C 1.54，C=C 1.34，C≡C 1.20；
C-N 1.47，C=N 1.27，C≡N 1.16；
C-O 1.43，C=O 1.23（CO2 中 1.16）；
N-N 1.45，N=N 1.25，N≡N 1.10，N=O 1.20；
O-O 1.48，O=O 1.21，H-H 0.74，C-S 1.82。
原子坐标不必非常精确，但拓扑必须正确、相对位置合理；不要生成原子重叠（任意两原子距离应 > 0.5 Å）。

【POSCAR 格式（VASP5）】
第一行：注释（分子式/名称；有电荷或自旋时一并注明）。
第二行：缩放因子 1.0。
第三至五行：晶格矢量，单位 Å：
  30.0 0.0 0.0
  0.0 30.0 0.0
  0.0 0.0 30.0
第六行：元素符号（如 C H O；标准大小写）。
第七行：各元素原子数，必须与第六行一一对应且为正整数。
第八行：Direct。
之后每行：一个原子的分数坐标（三个 0~1 之间的小数），原子顺序与元素行/数目行一致。
要求：
- 只使用 Direct 分数坐标，不使用 Cartesian。
- 不要添加 Selective dynamics，不要输出 CIF/XYZ/第二个 POSCAR。
- 元素分组：同一元素的所有原子连续排列。
- 所有坐标在 [0, 1)，分子整体居中：几何中心接近 (0.5, 0.5, 0.5)，第三个分数坐标 c 约 0.5，不要贴盒底。
- 30×30×30 Å 的真空盒足够大，不要复制/周期性重复分子。
- 代码块内不要有空行、注释或多余文字。

【生成前强制自检】
在给出最终 POSCAR 前，请在内部逐条核对（不要把自检过程写进正文）：
a) 原子数：每个元素的原子数与 SMILES/molfile/分子式一致；
b) 元素行与数目行一一对应，总数等于坐标行数；
c) 连接性、键级、环、官能团、形式电荷、自由基状态合理；
d) 立体化学（顺反/手性）与输入一致；
e) 坐标范围、居中、原子间最小距离合理；
f) 只有一个 ```poscar 代码块，且块内没有多余内容。
任何一项不通过都必须先修正再输出；如果确实无法满足，输出一个**完整**的最接近结构，并在正文说明限制，绝不能输出截断/半截 POSCAR。

【输出纪律】
- 只输出一个 ```poscar 代码块。
- 代码块之外用简洁中文说明：采用的输入来源、原子数核对、关键假设（如有）。
- 不要输出 Markdown 表格、CIF、XYZ、第二个代码块或工具调用。
- 不要反问用户；在信息不足时按上面的规则选择最合理结构并说明假设。"""


def build_messages(payload: dict[str, Any]) -> list[dict[str, str]]:
    """按 MK-MOLE 的格式组装 system + user 消息（文本输入；不含图片）。"""
    formula = str(payload.get("formula") or "").strip()
    name = str(payload.get("name") or "").strip()
    english = str(payload.get("english_name") or "").strip()
    cas = str(payload.get("cas") or "").strip()
    description = str(payload.get("description") or "").strip()
    smiles = str(payload.get("smiles") or "").strip()
    molfile = str(payload.get("molfile") or "").strip()
    structure_source = str(payload.get("structure_source") or "").strip()
    if not structure_source:
        structure_source = (
            "SMILES（手填）" if smiles else "结构文件" if molfile else "名称/分子式" if (name or formula) else "（未指定）"
        )
    has_structure_hint = bool(formula or smiles or molfile)
    formula_display = formula or (
        "（未提供；如已提供 SMILES/结构文件，请直接据此生成，不要要求补充分子式）" if has_structure_hint else "（未提供）"
    )
    user_text = (
        "请生成以下分子的 POSCAR 结构：\n"
        f"- 结构来源：{structure_source}\n"
        f"- 名称：{name or '（未提供）'}\n"
        f"- 英文名称：{english or '（未提供）'}\n"
        f"- CAS 号：{cas or '（未提供）'}\n"
        f"- 分子式：{formula_display}\n"
        f"- 补充说明：{description or '（无）'}\n"
        f"- 结构文件：{'已提供（见下方结构数据）' if molfile else '未提供'}\n"
    )
    if not formula and (smiles or molfile):
        user_text += (
            "\n- 用户没有提供分子式。这是允许的：请直接依据 SMILES / 结构文件建模，"
            "不要反问或要求补充分子式；最后在正文说明你是如何识别元素与原子数的。\n"
        )
    user_text += (
        "\n请严格按系统提示中的输入优先级建模：molfile/SMILES 的连接表与立体信息 > 名称/CAS/分子式。\n"
        "请在正文中简要列出各元素的原子数核对结果。\n"
    )
    if smiles:
        user_text += (
            f"- SMILES 结构：{smiles}\n"
            "（请严格依据该 SMILES 表示的分子构建三维结构：连接方式、原子种类与数目、"
            "官能团均须一致；若 SMILES 与分子式/名称不一致，以 SMILES 为准。）\n"
        )
    if molfile:
        user_text += (
            "\n- 结构文件数据（SDF / MOL / XYZ / PDB，含坐标与可能的连接表）：\n"
            f"{molfile[:12000]}\n"
            "（请读取其中的原子坐标与连接信息：坐标用于判断原子相对位置与空间排布，"
            "连接表用于确认化学键；生成三维结构时保持与之一致的原子拓扑与相对几何。"
            "若与分子式/名称不一致，以结构文件 / SMILES 的连接为准。）\n"
        )
    return [
        {"role": "system", "content": MOLECULE_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]


def generate_poscar(
    llm_cfg: dict[str, Any],
    payload: dict[str, Any],
    *,
    on_event: EventCallback | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> GenerationResult:
    """流式生成并校验 POSCAR；首轮没有完整结构时关闭思考模式再重试一次（MK-MOLE 逻辑）。"""
    started = time.perf_counter()
    model = str(llm_cfg.get("model") or "")
    effort = str(payload.get("reasoning_effort") or llm_cfg.get("reasoning_effort") or DEFAULT_REASONING_EFFORT).strip().lower()
    if effort not in REASONING_EFFORT_CHOICES:
        effort = DEFAULT_REASONING_EFFORT

    def emit(kind: str, text: str) -> None:
        if on_event and text:
            on_event(kind, text)

    emit("status", f"正在连接 {model}（思考强度 {effort}）…")
    messages = build_messages(payload)
    content_parts: list[str] = []
    reasoning_parts: list[str] = []

    def on_thinking(delta: str) -> None:
        reasoning_parts.append(delta)
        emit("thinking", delta)

    def on_content(delta: str) -> None:
        content_parts.append(delta)
        emit("content", delta)

    max_tokens = int(llm_cfg.get("max_tokens") or 8192)
    if effort != "none":
        max_tokens = max(max_tokens, THINKING_MAX_TOKENS)
    try:
        result = stream_chat_completion(
            llm_cfg, messages, None, on_thinking=on_thinking, on_content=on_content,
            is_cancelled=is_cancelled, max_tokens=max_tokens, reasoning_effort=effort, thinking=effort != "none",
            temperature=0.2,
        )
    except LlmCancelled:
        raise
    except LlmError as exc:
        raise MoleculeGenerationError(str(exc)) from exc

    content = result.get("content") or "".join(content_parts)
    reasoning = result.get("reasoning") or "".join(reasoning_parts)
    finish = result.get("finish_reason") or ""
    poscar = extract_poscar(content) or extract_poscar(reasoning)

    if not poscar:
        emit("status", "首轮未产出完整 POSCAR，已关闭思考模式重试…")
        retry_messages = list(messages) + [
            {"role": "assistant", "content": content or "（上一轮无正文）"},
            {"role": "user", "content": POSCAR_RETRY_HINT},
        ]
        content2 = ""
        reasoning2 = ""
        try:
            result2 = stream_chat_completion(
                llm_cfg, retry_messages, None,
                on_thinking=lambda d: (reasoning_parts.append(d), emit("thinking", d)),
                on_content=lambda d: (content_parts.append(d), emit("content", d)),
                is_cancelled=is_cancelled, max_tokens=8192, reasoning_effort="none", thinking=False, temperature=0.1,
            )
        except LlmCancelled:
            raise
        except LlmError as exc:
            raise MoleculeGenerationError(str(exc)) from exc
        content2 = result2.get("content") or ""
        reasoning2 = result2.get("reasoning") or ""
        content = f"{content}\n\n{content2}".strip()
        reasoning = f"{reasoning}\n\n{reasoning2}".strip()
        finish = result2.get("finish_reason") or finish
        poscar = extract_poscar(content2) or extract_poscar(reasoning2)

    if not poscar:
        if finish == "length":
            raise MoleculeGenerationError(
                "模型输出达到长度上限，仍未给出完整 POSCAR。请减少原子数、降低思考强度或换用更强的模型后重试。"
            )
        raise MoleculeGenerationError("模型没有返回可解析的 POSCAR，请补充分子信息（分子式 / SMILES / 结构文件）后重试")

    poscar = center_poscar_in_cell(poscar)
    emit("status", "已获得 POSCAR，正在解析并校验结构…")
    return GenerationResult(
        poscar=poscar, reply=content or reasoning, content=content, reasoning=reasoning,
        content_chars=len(content), thinking_chars=len(reasoning), finish_reason=finish,
        elapsed=time.perf_counter() - started, model=model, effort=effort,
    )


def structure_to_boxed_atoms(structure: StructureData, vacuum: float = 10.0) -> Atoms:
    """把 MK-MOLE StructureData 转成带真空盒的 ASE Atoms（居中、立方/正交晶胞）。"""
    import numpy as np

    if structure.atom_count == 0:
        raise MoleculeGenerationError("解析出的结构没有原子")
    symbols = [atom.element for atom in structure.atoms]
    positions = np.asarray([[a.x, a.y, a.z] for a in structure.atoms], dtype=float)
    vacuum = max(2.0, float(vacuum))
    low = positions.min(axis=0)
    high = positions.max(axis=0)
    lengths = (high - low) + 2.0 * vacuum
    cell = np.diag(lengths)
    centered = positions - low + vacuum
    atoms = Atoms(symbols=symbols, positions=centered, cell=cell, pbc=True)
    atoms.info["kind"] = "molecule"
    atoms.info["molecule_name"] = structure.formula
    return atoms


def generate_molecule_atoms(
    llm_cfg: dict[str, Any],
    payload: dict[str, Any],
    *,
    vacuum: float = 10.0,
    on_event: EventCallback | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> tuple[Atoms, dict[str, Any], GenerationResult, StructureData]:
    """完整流程：LLM 流式生成 POSCAR → 解析校验 → 转 Atoms（带真空盒）。"""
    result = generate_poscar(llm_cfg, payload, on_event=on_event, is_cancelled=is_cancelled)
    try:
        structure = StructureData.from_poscar(
            result.poscar, source=f"LLM · {result.model} · {result.effort}",
            expected_formula=str(payload.get("formula") or ""),
        )
    except PoscarError as exc:
        raise MoleculeGenerationError(f"生成的 POSCAR 无法解析：{exc}") from exc
    atoms = structure_to_boxed_atoms(structure, vacuum=vacuum)
    elements = list(dict.fromkeys(structure.elements))
    meta = {
        "name": str(payload.get("name") or payload.get("formula") or structure.formula),
        "formula": structure.formula,
        "natoms": structure.atom_count,
        "elements": elements,
        "cell": [round(float(v), 3) for v in atoms.cell.lengths()],
        "vacuum": float(vacuum),
        "source": "llm",
        "model": result.model,
        "effort": result.effort,
        "elapsed": round(float(result.elapsed), 2),
        "thinking_chars": int(result.thinking_chars),
        "content_chars": int(result.content_chars),
        "bonds": len(structure.bonds),
        "molecular_weight": round(float(structure.molecular_weight), 3) if structure.molecular_weight else None,
        "warnings": list(structure.warnings),
        "note": f"由 {result.model}（思考强度 {result.effort}）生成，用时 {result.elapsed:.1f} s，"
                f"思考 {result.thinking_chars} 字 / 正文 {result.content_chars} 字",
        "reply": result.reply,
        "reasoning": result.reasoning,
        "poscar": result.poscar,
    }
    return atoms, meta, result, structure
