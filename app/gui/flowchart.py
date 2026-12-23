"""工作流 / 流程图卡片与缩放查看器（参考 vasp-agent 的泳道流程图样式）。

布局（泳道 / 序列图风格）：
  * 横坐标 = 操作次序（按依赖自动分层的步骤列 01, 02, ...，可用 column 显式指定）；
  * 纵坐标 = 各智能体或工具泳道（步骤的 agent / lane 字段；缺省归入「通用」泳道）；
  * 同一泳道同一列有多个步骤时在卡片格内上下排列；回边 / 循环走底部虚线；
  * 底部显示智能体 / 工具资源池与各泳道完成进度。
节点状态颜色：done #34c759 / running #ff9500 / failed #ff3b30 / pending #8e8e93 / skipped #aeaeb2；
分支路线颜色：是/成立 绿色、否/不成立 红色、循环 橙色、其他分支按配色轮换。
"""
from __future__ import annotations

import heapq
import math
from typing import Any

from PySide6.QtCore import QByteArray, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QFrame, QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView, QHBoxLayout, QLabel,
    QProgressBar, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget,
)

from . import icons
from .frame import DragArea, SheetDialog, make_passthrough
from .theme import COLORS

WF_STATUS = {"done": "#34c759", "running": "#ff9500", "failed": "#ff3b30", "pending": "#8e8e93", "skipped": "#aeaeb2"}
WF_STATUS_CN = {"done": "已完成", "running": "进行中", "failed": "失败", "skipped": "已跳过", "pending": "待执行"}
FC_ICON = {"start": "▶ 开始", "end": "■ 结束", "decision": "◆ 判断", "io": "⇄ 输入/输出", "loop": "↻ 循环", "process": ""}
ROUTE_PALETTE = ["#0a84ff", "#34c759", "#ff9f0a", "#af52de", "#ff375f", "#5ac8fa", "#ffd60a", "#30d158"]
LANE_PALETTE = [
    ("#E3EEFF", "#0A5FCC"), ("#E4F6EA", "#1B7F3B"), ("#FFF0DB", "#B25E00"),
    ("#F0E8FF", "#6B3FBF"), ("#FFE5E9", "#B7282E"), ("#E2F5FA", "#0B7C93"),
    ("#FFF8D6", "#8A6A00"), ("#E8E8F5", "#4C4C8A"),
]
MISC_LANE = "通用"


def _esc(text: Any) -> str:
    s = str(text if text is not None else "")
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;").replace("'", "&apos;")


def _text_lines(text: Any, max_chars: int, max_lines: int) -> list[str]:
    s = str(text or "").replace("\n", " ").strip()
    if not s:
        return [""]
    if len(s) <= max_chars:
        return [s]
    lines: list[str] = []
    i = 0
    while i < len(s) and len(lines) < max_lines:
        chunk = s[i:i + max_chars]
        if i + max_chars < len(s) and " " in chunk.strip():
            cut = chunk.rfind(" ")
            if 2 <= cut < len(chunk) - 1:
                chunk = chunk[:cut]
        lines.append(chunk)
        i += max(1, len(chunk))
    if len(lines) == max_lines and i < len(s):
        last = lines[-1]
        lines[-1] = (last[:max(1, max_chars - 1)] + "…") if len(last) >= max_chars else (last + "…")
    return lines or [""]


def _rounded_polyline(points: list[tuple[float, float]], radius: float = 22.0) -> str:
    """把正交折线转为圆润的三次贝塞尔圆角折线（拐角不生硬、近似连续曲率过渡）。"""
    if len(points) < 2:
        return ""
    d = f"M {points[0][0]:.2f} {points[0][1]:.2f}"
    for i in range(1, len(points) - 1):
        px, py = points[i - 1]
        cx, cy = points[i]
        nx, ny = points[i + 1]
        in_len = math.hypot(cx - px, cy - py)
        out_len = math.hypot(nx - cx, ny - cy)
        if in_len == 0 or out_len == 0:
            d += f" L {cx:.2f} {cy:.2f}"
            continue
        # 圆角半径不超过相邻线段长度的 42%，避免短线段处拐角重叠
        r = min(radius, in_len * 0.42, out_len * 0.42)
        if r <= 0.5:
            d += f" L {cx:.2f} {cy:.2f}"
            continue
        ux1, uy1 = (cx - px) / in_len, (cy - py) / in_len
        ux2, uy2 = (nx - cx) / out_len, (ny - cy) / out_len
        p0x, p0y = cx - ux1 * r, cy - uy1 * r
        p3x, p3y = cx + ux2 * r, cy + uy2 * r
        # 三次贝塞尔控制点沿切线方向向端点回撤，形成舒展的弧形转角
        k = 0.62
        c1x, c1y = p0x + ux1 * r * k, p0y + uy1 * r * k
        c2x, c2y = p3x - ux2 * r * k, p3y - uy2 * r * k
        d += (
            f" L {p0x:.2f} {p0y:.2f} C {c1x:.2f} {c1y:.2f} {c2x:.2f} {c2y:.2f} "
            f"{p3x:.2f} {p3y:.2f}"
        )
    last = points[-1]
    d += f" L {last[0]:.2f} {last[1]:.2f}"
    return d


def _route_color(edge: dict[str, Any], out_index: int) -> str:
    label = str(edge.get("label") or "").strip()
    if edge.get("loop") or label == "循环":
        return "#ff9500"
    if label in ("是", "成立") or label.lower() in ("true", "yes", "y"):
        return "#34c759"
    if label in ("否", "不成立") or label.lower() in ("false", "no", "n"):
        return "#ff3b30"
    return ROUTE_PALETTE[out_index % len(ROUTE_PALETTE)]


def _status(s: dict[str, Any]) -> tuple[str, str, str]:
    st = str(s.get("status") or "pending").lower()
    if st not in WF_STATUS:
        st = "pending"
    return WF_STATUS[st], WF_STATUS_CN[st], st


def normalize_workflow(payload: dict[str, Any] | None) -> dict[str, Any]:
    """规范化工作流 payload：步骤、连边、泳道（lanes）、列标题（columns）。"""
    payload = payload if isinstance(payload, dict) else {}
    raw_steps = payload.get("steps") or []
    steps: list[dict[str, Any]] = []
    for i, item in enumerate(raw_steps if isinstance(raw_steps, list) else []):
        if not isinstance(item, dict):
            item = {"title": str(item)}
        step = dict(item)
        step["id"] = str(step.get("id") or f"n{i}")
        step["type"] = str(step.get("type") or "process").lower()
        step["title"] = str(step.get("title") or step["id"])
        step["status"] = str(step.get("status") or "pending").lower()
        if step.get("agent") is not None:
            step["agent"] = str(step["agent"]).strip()
        if step.get("lane") is not None:
            step["lane"] = str(step["lane"]).strip()
        steps.append(step)
    edges: list[dict[str, Any]] = []
    raw_edges = payload.get("edges") or []
    if isinstance(raw_edges, list):
        for e in raw_edges:
            if isinstance(e, (list, tuple)) and len(e) >= 2:
                edges.append({"from": str(e[0]), "to": str(e[1]), "label": str(e[2] if len(e) > 2 else "")})
            elif isinstance(e, dict):
                edges.append({"from": str(e.get("from") or ""), "to": str(e.get("to") or ""), "label": str(e.get("label") or "")})
    ids = {s["id"] for s in steps}
    edges = [e for e in edges if e["from"] in ids and e["to"] in ids]

    def has(a: str, b: str, label: str = "") -> bool:
        return any(e["from"] == a and e["to"] == b and (e.get("label") or "") == (label or "") for e in edges)

    for step in steps:
        deps = step.get("depends_on") or []
        if isinstance(deps, (str, int)):
            deps = [deps]
        for dep in deps:
            dep = str(dep)
            if dep in ids and not has(dep, step["id"]):
                edges.append({"from": dep, "to": step["id"], "label": ""})
    for step in steps:
        for key, label in (("true", "是"), ("false", "否")):
            target = step.get(key)
            if target and str(target) in ids and not has(step["id"], str(target), label):
                edges.append({"from": step["id"], "to": str(target), "label": label})
        loop_back = step.get("loop_back")
        if loop_back and str(loop_back) in ids and not has(step["id"], str(loop_back), "循环"):
            edges.append({"from": step["id"], "to": str(loop_back), "label": "循环", "loop": True})
    if not edges and len(steps) > 1:
        for i in range(len(steps) - 1):
            edges.append({"from": steps[i]["id"], "to": steps[i + 1]["id"], "label": ""})
    seen: set[tuple[str, str, str]] = set()
    deduped: list[dict[str, Any]] = []
    for e in edges:
        key = (e["from"], e["to"], e.get("label") or "")
        if key in seen:
            continue
        seen.add(key)
        deduped.append(e)
    # 显式泳道定义（可选）：字符串或 {id,title,avatar,color,role}
    lanes: list[dict[str, Any]] = []
    lane_seen: set[str] = set()
    raw_lanes = payload.get("lanes") or []
    if isinstance(raw_lanes, list):
        for item in raw_lanes:
            if isinstance(item, str):
                lane = {"id": item, "title": item, "avatar": "", "color": "", "role": ""}
            elif isinstance(item, dict):
                lid = str(item.get("id") or item.get("title") or "").strip()
                if not lid:
                    continue
                lane = {
                    "id": lid, "title": str(item.get("title") or lid), "avatar": str(item.get("avatar") or ""),
                    "color": str(item.get("color") or ""), "role": str(item.get("role") or ""),
                }
            else:
                continue
            if lane["id"] in lane_seen:
                continue
            lane_seen.add(lane["id"])
            lanes.append(lane)
    for step in steps:
        lid = str(step.get("lane") or step.get("agent") or MISC_LANE).strip() or MISC_LANE
        step["_lane"] = lid
        if lid not in lane_seen:
            lane_seen.add(lid)
            lanes.append({"id": lid, "title": lid, "avatar": "", "color": "", "role": ""})
    if not lanes:
        lanes.append({"id": MISC_LANE, "title": MISC_LANE, "avatar": "", "color": "", "role": ""})
    raw_cols = payload.get("columns") or []
    columns: list[str] = []
    if isinstance(raw_cols, list):
        for item in raw_cols:
            if isinstance(item, str):
                columns.append(item)
            elif isinstance(item, dict):
                columns.append(str(item.get("title") or ""))
            else:
                columns.append("")
    return {
        "title": str(payload.get("title") or "工作流"), "caption": str(payload.get("caption") or ""),
        "steps": steps, "edges": deduped, "lanes": lanes, "columns": columns,
    }


def _analyze(payload: dict[str, Any] | None) -> dict[str, Any]:
    wf = normalize_workflow(payload)
    steps, edges, lanes = wf["steps"], wf["edges"], wf["lanes"]
    if not steps:
        return {**wf, "by_id": {}, "back": set(), "cols": 0, "lane_map": {}, "col_titles": []}
    by_id = {s["id"]: s for s in steps}
    adj: dict[str, list[int]] = {s["id"]: [] for s in steps}
    for idx, e in enumerate(edges):
        adj.setdefault(e["from"], []).append(idx)
    # 迭代 DFS 检测回边
    color: dict[str, int] = {}
    back: set[int] = set()
    for start in steps:
        sid = start["id"]
        if color.get(sid):
            continue
        color[sid] = 1
        stack: list[tuple[str, int]] = [(sid, 0)]
        while stack:
            node, pos = stack[-1]
            out = adj.get(node, [])
            if pos < len(out):
                stack[-1] = (node, pos + 1)
                edge_idx = out[pos]
                edge = edges[edge_idx]
                nxt = edge["to"]
                state = color.get(nxt)
                if state == 1:
                    back.add(edge_idx)
                elif not state:
                    color[nxt] = 1
                    stack.append((nxt, 0))
            else:
                color[node] = 2
                stack.pop()
    forward = [e for idx, e in enumerate(edges) if idx not in back and not e.get("loop")]
    level = {s["id"]: 0 for s in steps}
    for _ in range(len(steps)):
        changed = False
        for e in forward:
            if level[e["to"]] < level[e["from"]] + 1:
                level[e["to"]] = level[e["from"]] + 1
                changed = True
        if not changed:
            break
    col_of: dict[str, int] = {}
    for s in steps:
        raw_col = s.get("column")
        if isinstance(raw_col, bool):
            raw_col = None
        if isinstance(raw_col, (int, float)):
            col = max(0, int(raw_col))
        elif isinstance(raw_col, str) and raw_col.strip().lstrip("-").isdigit():
            col = max(0, int(raw_col.strip()))
        else:
            col = level.get(s["id"], 0)
        col_of[s["id"]] = col
        s["_col"] = col
    max_col = max(col_of.values()) if col_of else 0
    cols = max_col + 1
    col_titles: list[str] = []
    for c in range(cols):
        if c < len(wf["columns"]) and wf["columns"][c]:
            col_titles.append(wf["columns"][c])
        else:
            first = next((s for s in steps if s["_col"] == c), None)
            col_titles.append(_text_lines(first["title"], 12, 1)[0] if first else "")
    lane_map = {l["id"]: l for l in lanes}
    return {**wf, "by_id": by_id, "back": back, "cols": cols, "col_of": col_of, "lane_map": lane_map, "col_titles": col_titles}


def flowchart_summary(payload: dict[str, Any] | None) -> dict[str, Any]:
    """返回流程图概览（步骤数 / 泳道数 / 列数），供卡片标题展示。"""
    a = _analyze(payload)
    return {"steps": len(a["steps"]), "lanes": len(a["lanes"]), "cols": a["cols"], "title": a["title"]}


def _lane_colors(lane: dict[str, Any], index: int) -> tuple[str, str]:
    default_bg, default_fg = LANE_PALETTE[index % len(LANE_PALETTE)]
    color = str(lane.get("color") or "").strip()
    if color and color.startswith("#") and len(color) in (4, 7):
        try:
            c = QColor(color)
            if c.isValid():
                lum = (0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue()) / 255.0
                return color, ("#FFFFFF" if lum < 0.55 else "#1F2937")
        except Exception:
            pass
    return default_bg, default_fg


def _approx_text_width(text: str, size: float = 10.0) -> float:
    return sum(size if ord(ch) > 127 else size * 0.56 for ch in text)


def _clean_route_points(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """去除重复点与水平/垂直共线中间点，保证正交折线路径简洁。"""
    out: list[tuple[float, float]] = []
    for x, y in points:
        if out and abs(x - out[-1][0]) < 0.05 and abs(y - out[-1][1]) < 0.05:
            continue
        out.append((float(x), float(y)))
    if len(out) <= 2:
        return out
    cleaned: list[tuple[float, float]] = [out[0]]
    for i in range(1, len(out) - 1):
        px, py = cleaned[-1]
        cx, cy = out[i]
        nx, ny = out[i + 1]
        if (abs(px - cx) < 0.05 and abs(cx - nx) < 0.05) or (abs(py - cy) < 0.05 and abs(cy - ny) < 0.05):
            continue
        cleaned.append(out[i])
    cleaned.append(out[-1])
    return cleaned


def flowchart_geometry(payload: dict[str, Any] | None) -> dict[str, Any]:
    """计算泳道流程图布局几何（SVG 坐标）：卡片矩形、动态列间距、通道轨道、边路由、总宽高。

    为避免连线重叠：
      * 每列之间的间距按经过该间隙的连线数量动态加宽，每条连线在间隙中拥有独立垂直轨道；
      * 每个节点的右侧/左侧按连线数量分配独立端口，多个分支或并行标签边不再共用同一起点/终点；
      * 同间隙内同一水平高度的“出发段”和“到达段”按拓扑顺序强制分离（出发轨道在左、到达轨道在右），
        避免同一直线上首尾线段互相压线；
      * 跨列边、回边与自环经底部独立水平走廊轨道绕行，不穿过节点卡片、不与其它水平线重叠；
      * 线/箭头/标签仍作为最上层绘制（见 _flowchart_svg_data / build_flowchart_layers）。

    供 SVG 渲染、对话卡片点击命中测试与放大查看器点击弹窗共用，保证三处坐标一致。
    """
    a = _analyze(payload)
    steps: list[dict[str, Any]] = a["steps"]
    result: dict[str, Any] = {
        "analysis": a, "steps": steps, "empty": not steps, "pos": {}, "width": 460.0, "height": 110.0,
        "header_h": 50.0, "lane_head": 150.0, "col_w": 180.0, "card_w": 148.0, "body_h": 0.0,
        "corridor_h": 0.0, "corridor_top": 50.0, "footer_top": 50.0,
        "col_left": {}, "gap_w": {}, "gap_tracks": {}, "edge_routes": [],
        "chip_labels": [], "chip_widths": [],
    }
    if not steps:
        return result
    lanes, cols, col_of = a["lanes"], a["cols"], a["col_of"]
    edges, back = a["edges"], a["back"]
    LANE_HEAD, CARD_W = 150.0, 148.0
    CARD_GAP, LANE_PAD, HEADER_H = 9.0, 11.0, 50.0
    MIN_GAP, TRACK_SPACING = 32.0, 10.0
    CORRIDOR_PAD, CORRIDOR_SPACING = 14.0, 18.0

    def card_info(s: dict[str, Any]) -> str:
        raw = s.get("result") or s.get("detail") or ""
        return _text_lines(raw, 18, 1)[0] if raw else ""

    def card_h(s: dict[str, Any]) -> float:
        n_lines = len(_text_lines(s.get("title") or s["id"], 11, 2))
        return 17.0 + n_lines * 13.5 + (13.5 if card_info(s) else 0.0) + 11.0

    grid: dict[str, dict[int, list[dict[str, Any]]]] = {l["id"]: {} for l in lanes}
    for s in steps:
        grid.setdefault(s["_lane"], {}).setdefault(s["_col"], []).append(s)

    lane_h: dict[str, float] = {}
    for lane in lanes:
        max_cell = 0.0
        for c in range(cols):
            arr = grid.get(lane["id"], {}).get(c, [])
            if not arr:
                continue
            total = sum(card_h(s) for s in arr) + CARD_GAP * (len(arr) - 1)
            max_cell = max(max_cell, total)
        lane_h[lane["id"]] = max(max_cell, 64.0) + LANE_PAD * 2

    # 1) 节点 y 坐标与高度（与列间距无关，先算出来用于端口和轨道排序）
    pos: dict[str, dict[str, float]] = {}
    lane_top: dict[str, float] = {}
    y0 = HEADER_H
    for lane in lanes:
        lane_top[lane["id"]] = y0
        inner = lane_h[lane["id"]] - LANE_PAD * 2
        for c in range(cols):
            arr = grid.get(lane["id"], {}).get(c, [])
            if not arr:
                continue
            stack_h = sum(card_h(s) for s in arr) + CARD_GAP * (len(arr) - 1)
            cy = y0 + LANE_PAD + (inner - stack_h) / 2.0
            for s in arr:
                h = card_h(s)
                pos[s["id"]] = {"x": 0.0, "y": cy, "w": CARD_W, "h": h}
                cy += h + CARD_GAP
        y0 += lane_h[lane["id"]]
    body_h = sum(lane_h[l["id"]] for l in lanes)
    corridor_top = HEADER_H + body_h

    def node_cy(sid: str) -> float:
        p = pos.get(sid) or {}
        return float(p.get("y", 0.0)) + float(p.get("h", 0.0)) / 2.0

    # 2) 规划每条边的走线类型与通道占用（相邻列 / 底部走廊）
    plans: list[dict[str, Any]] = []
    corridor_order: list[int] = []
    for idx, e in enumerate(edges):
        A = pos.get(e["from"])
        B = pos.get(e["to"])
        if not A or not B:
            plans.append({"skip": True, "edge": e})
            continue
        ca = int(col_of.get(e["from"], 0))
        cb = int(col_of.get(e["to"], 0))
        is_back = (idx in back) or bool(e.get("loop"))
        if is_back or ca == cb or cb < ca:
            kind = "corridor"
        elif cb == ca + 1:
            kind = "adjacent"
        else:
            kind = "corridor"
        if kind == "adjacent":
            gap = ca + 1
            plans.append({
                "skip": False, "edge": e, "kind": "adjacent", "ca": ca, "cb": cb, "gap": gap,
                "slots": [("adj", gap)], "dashed": bool(is_back or cb < ca),
            })
        else:
            out_gap = ca + 1
            in_gap = cb
            cidx = len(corridor_order)
            corridor_order.append(idx)
            plans.append({
                "skip": False, "edge": e, "kind": "corridor", "ca": ca, "cb": cb,
                "out_gap": out_gap, "in_gap": in_gap, "corridor_idx": cidx,
                "slots": [("out", out_gap), ("in", in_gap)],
                "dashed": bool(is_back or cb <= ca),
            })

    # 3) 节点端口：右侧出边、左侧入边按另一端位置排序后均匀分布，避免共用同一点导致线重叠
    out_edges: dict[str, list[int]] = {s["id"]: [] for s in steps}
    in_edges: dict[str, list[int]] = {s["id"]: [] for s in steps}
    for idx, pl in enumerate(plans):
        if pl.get("skip"):
            continue
        out_edges.setdefault(pl["edge"]["from"], []).append(idx)
        in_edges.setdefault(pl["edge"]["to"], []).append(idx)

    def allocate_ports(node_id: str, edge_ids: list[int], other_key: str) -> dict[int, float]:
        if not edge_ids:
            return {}
        p = pos.get(node_id)
        if not p:
            return {ei: 0.0 for ei in edge_ids}
        pad = min(10.0, max(5.0, p["h"] * 0.15))
        top = p["y"] + pad
        bottom = p["y"] + p["h"] - pad
        ordered = sorted(
            edge_ids,
            key=lambda ei: (node_cy(plans[ei]["edge"][other_key]), ei),
        )
        k = len(ordered)
        return {ei: top + (i + 1) * (bottom - top) / (k + 1) for i, ei in enumerate(ordered)}

    out_ports: dict[int, float] = {}
    in_ports: dict[int, float] = {}
    for sid, ids in out_edges.items():
        out_ports.update(allocate_ports(sid, ids, "to"))
    for sid, ids in in_edges.items():
        in_ports.update(allocate_ports(sid, ids, "from"))

    # 4) 通道占用：记录每个间隙里的出发段/到达段水平高度，用于轨道排序避免同高线段重叠
    gap_uses: dict[int, list[dict[str, Any]]] = {g: [] for g in range(cols + 1)}
    for idx, pl in enumerate(plans):
        if pl.get("skip"):
            continue
        e = pl["edge"]
        if pl["kind"] == "adjacent":
            dep_y = out_ports.get(idx)
            arr_y = in_ports.get(idx)
            sort_key = (node_cy(e["from"]) + node_cy(e["to"])) / 2.0
            gap_uses[pl["gap"]].append({"edge_idx": idx, "role": "adj", "dep_y": dep_y, "arr_y": arr_y,
                                        "sort_key": sort_key, "gap": pl["gap"]})
        else:
            gap_uses[pl["out_gap"]].append({
                "edge_idx": idx, "role": "out", "dep_y": out_ports.get(idx), "arr_y": None,
                "sort_key": node_cy(e["from"]), "gap": pl["out_gap"],
            })
            gap_uses[pl["in_gap"]].append({
                "edge_idx": idx, "role": "in", "dep_y": None, "arr_y": in_ports.get(idx),
                "sort_key": node_cy(e["to"]), "gap": pl["in_gap"],
            })

    # 对每个间隙建立约束：同高出发段必须先于到达段（x_出发 < x_到达），再做拓扑排序分配轨道
    gap_orders: dict[int, list[dict[str, Any]]] = {}
    for g in range(cols + 1):
        uses = gap_uses[g]
        n = len(uses)
        # 初始顺序按 y 排序；同高时出发段优先排在到达段左侧（更稳定）
        def _use_sort_key(u: dict[str, Any]) -> tuple[float, int, int]:
            if u.get("dep_y") is not None and u.get("arr_y") is None:
                role_rank = 0
            elif u.get("role") == "adj":
                role_rank = 1
            else:
                role_rank = 2
            return (float(u.get("sort_key") or 0.0), role_rank, int(u["edge_idx"]))

        uses.sort(key=_use_sort_key)
        adj: dict[int, set[int]] = {i: set() for i in range(n)}
        indeg = [0] * n
        for i in range(n):
            dy = uses[i].get("dep_y")
            if dy is None:
                continue
            for j in range(n):
                if i == j:
                    continue
                ay = uses[j].get("arr_y")
                if ay is None:
                    continue
                if abs(float(dy) - float(ay)) < 0.25 and j not in adj[i]:
                    adj[i].add(j)
                    indeg[j] += 1
        # Kahn 拓扑排序（同层按原顺序），保证约束满足；若有环则剩余按原顺序追加
        heap: list[int] = [i for i in range(n) if indeg[i] == 0]
        heapq.heapify(heap)
        order_idx: list[int] = []
        while heap:
            i = heapq.heappop(heap)
            order_idx.append(i)
            for j in adj[i]:
                indeg[j] -= 1
                if indeg[j] == 0:
                    heapq.heappush(heap, j)
        if len(order_idx) < n:
            seen = set(order_idx)
            order_idx.extend(i for i in range(n) if i not in seen)
        gap_orders[g] = [uses[i] for i in order_idx]

    gap_w: dict[int, float] = {}
    for g in range(cols + 1):
        n = len(gap_orders[g])
        gap_w[g] = max(MIN_GAP, 28.0 + max(0, n - 1) * TRACK_SPACING)

    col_left: dict[int, float] = {}
    x = LANE_HEAD + gap_w[0]
    for c in range(cols):
        col_left[c] = x
        if c < cols - 1:
            x += CARD_W + gap_w[c + 1]
    width = col_left[cols - 1] + CARD_W + gap_w[cols]
    for s in steps:
        p = pos.get(s["id"])
        if p is not None:
            p["x"] = col_left.get(int(col_of.get(s["id"], 0)), LANE_HEAD + gap_w[0])

    def gap_bounds(g: int) -> tuple[float, float]:
        if g == 0:
            return LANE_HEAD, col_left[0]
        if g == cols:
            return col_left[cols - 1] + CARD_W, width
        return col_left[g - 1] + CARD_W, col_left[g]

    gap_tracks: dict[int, dict[tuple[int, str], float]] = {}
    for g in range(cols + 1):
        gs, ge = gap_bounds(g)
        gc = (gs + ge) / 2.0
        ordered = gap_orders[g]
        n = len(ordered)
        mapping: dict[tuple[int, str], float] = {}
        for i, u in enumerate(ordered):
            offset = 0.0 if n <= 1 else (i - (n - 1) / 2.0) * TRACK_SPACING
            mapping[(int(u["edge_idx"]), str(u["role"]))] = gc + offset
        gap_tracks[g] = mapping

    # 5) 底部走廊轨道 y（每条走廊边独占一条水平轨道）
    n_corr = len(corridor_order)
    corridor_h = (n_corr * CORRIDOR_SPACING + 10.0) if n_corr else 0.0
    corridor_y: dict[int, float] = {}
    for i, eidx in enumerate(corridor_order):
        corridor_y[eidx] = corridor_top + CORRIDOR_PAD + i * CORRIDOR_SPACING

    # 6) 计算资源池/页脚（依赖总宽度），得到总高度后再做标签避让
    chip_labels: list[tuple[dict[str, Any], str]] = []
    for lane in lanes:
        arr = [s for s in steps if s["_lane"] == lane["id"]]
        done = sum(1 for s in arr if s["status"] == "done")
        chip_labels.append((lane, f"{lane['title']}  {done}/{len(arr)}"))
    footer_rows = 1
    acc = 14.0
    chip_widths: list[float] = []
    for _, label in chip_labels:
        w = _approx_text_width(label, 10.0) + 20.0
        chip_widths.append(w)
        if acc + w > width - 20 and acc > 14.0:
            footer_rows += 1
            acc = 14.0
        acc += w + 7.0
    footer_h = 28.0 + footer_rows * 22.0 + 6.0
    footer_top = HEADER_H + body_h + corridor_h
    height = footer_top + footer_h + 4.0

    # 7) 生成每条边的正交路径与标签中心点
    routes: list[dict[str, Any]] = []
    for idx, pl in enumerate(plans):
        if pl.get("skip"):
            routes.append({"skip": True, "edge": pl["edge"]})
            continue
        e = pl["edge"]
        A, B = pos[e["from"]], pos[e["to"]]
        sx, sy = A["x"] + A["w"], out_ports.get(idx, A["y"] + A["h"] / 2.0)
        tx, ty = B["x"], in_ports.get(idx, B["y"] + B["h"] / 2.0)
        if pl["kind"] == "adjacent":
            cx = gap_tracks[pl["gap"]].get((idx, "adj"))
            if cx is None:
                cx = B["x"] - 16.0
            if abs(sy - ty) < 0.05:
                raw_points = [(sx, sy), (tx, ty)]
                label_center = ((sx + tx) / 2.0, sy)
            else:
                raw_points = [(sx, sy), (cx, sy), (cx, ty), (tx, ty)]
                label_center = (cx, (sy + ty) / 2.0)
        else:
            out_cx = gap_tracks[pl["out_gap"]].get((idx, "out"))
            in_cx = gap_tracks[pl["in_gap"]].get((idx, "in"))
            if out_cx is None:
                out_cx = A["x"] + A["w"] + 16.0
            if in_cx is None:
                in_cx = B["x"] - 16.0
            track_y = corridor_y[idx]
            raw_points = [(sx, sy), (out_cx, sy), (out_cx, track_y), (in_cx, track_y), (in_cx, ty), (tx, ty)]
            label_center = ((out_cx + in_cx) / 2.0, track_y)
        points = _clean_route_points(raw_points)
        if len(points) < 2:
            points = [(sx, sy), (tx, ty)]
        routes.append({
            "skip": False, "edge": e, "kind": pl["kind"], "points": points,
            "label_center": label_center, "dashed": bool(pl.get("dashed")),
        })

    # 8) 标签避让：同间隙/同走廊的标签若重叠则上下错开
    placed_boxes: list[tuple[float, float, float, float]] = []

    def overlaps(box: tuple[float, float, float, float]) -> bool:
        x0, y0, x1, y1 = box
        for bx0, by0, bx1, by1 in placed_boxes:
            if x0 < bx1 + 2.0 and x1 + 2.0 > bx0 and y0 < by1 + 2.0 and y1 + 2.0 > by0:
                return True
        return False

    for route in routes:
        if route.get("skip"):
            continue
        label = str(route["edge"].get("label") or "").strip()
        if not label:
            route["label_center"] = None
            continue
        lx, lcy = route["label_center"]
        bw = _approx_text_width(label, 10.0) + 14.0
        bh = 16.0
        chosen = None
        for dy in (0.0, -18.0, 18.0, -36.0, 36.0, -54.0, 54.0):
            cy = max(bh / 2.0 + 6.0, min(height - bh / 2.0 - 6.0, lcy + dy))
            box = (lx - bw / 2.0, cy - bh / 2.0, lx + bw / 2.0, cy + bh / 2.0)
            if not overlaps(box):
                chosen = (lx, cy, box)
                break
        if chosen is None:
            cy = max(bh / 2.0 + 6.0, min(height - bh / 2.0 - 6.0, lcy))
            chosen = (lx, cy, (lx - bw / 2.0, cy - bh / 2.0, lx + bw / 2.0, cy + bh / 2.0))
        route["label_center"] = (chosen[0], chosen[1])
        placed_boxes.append(chosen[2])

    result.update({
        "pos": pos, "lane_top": lane_top, "lane_h": lane_h, "width": width, "height": height,
        "header_h": HEADER_H, "lane_head": LANE_HEAD, "col_w": CARD_W + MIN_GAP, "card_w": CARD_W,
        "body_h": body_h, "corridor_h": corridor_h, "corridor_top": corridor_top, "footer_top": footer_top,
        "col_left": col_left, "gap_w": gap_w, "gap_tracks": gap_tracks, "edge_routes": routes,
        "chip_labels": chip_labels, "chip_widths": chip_widths,
    })
    return result


def _flowchart_svg_data(payload: dict[str, Any] | None) -> dict[str, Any]:
    """计算流程图 SVG 的分层绘制数据：base = 背景/泳道/节点/资源池，edges = 连线/箭头/分支标签（最上层）。"""
    geom = flowchart_geometry(payload)
    a = geom["analysis"]
    steps: list[dict[str, Any]] = geom["steps"]
    FONT = "Microsoft YaHei UI, Microsoft YaHei, Segoe UI, Arial, sans-serif"
    if not steps:
        width, height = 460.0, 110.0
        return {
            "font": FONT, "width": width, "height": height,
            "clip": f'<clipPath id="wf-clip"><rect x="0.5" y="0.5" width="{width - 1:.1f}" height="{height - 1:.1f}" rx="14"/></clipPath>',
            "markers": "", "edge_colors": [],
            "base": [
                '<rect x="0.5" y="0.5" width="459" height="109" rx="14" fill="#FFFFFF" stroke="#E3E3E8"/>',
                '<text x="230" y="63" text-anchor="middle" font-size="13" fill="#8E8E93">（空流程：未提供步骤）</text>',
            ],
            "edges": [],
        }
    lanes = a["lanes"]
    lane_map, col_titles = a["lane_map"], a["col_titles"]
    LANE_HEAD, CARD_W = geom["lane_head"], geom["card_w"]
    HEADER_H = geom["header_h"]
    width, height, body_h = geom["width"], geom["height"], geom["body_h"]
    corridor_h = float(geom.get("corridor_h") or 0.0)
    corridor_top = float(geom.get("corridor_top") or (HEADER_H + body_h))
    footer_top = float(geom.get("footer_top") or (HEADER_H + body_h + corridor_h))
    footer_chip_y = footer_top + 38.0
    pos, lane_top = geom["pos"], geom["lane_top"]
    col_left = geom.get("col_left") or {}
    chip_labels, chip_widths = geom["chip_labels"], geom["chip_widths"]
    cols = int(a["cols"])
    routes = list(geom.get("edge_routes") or [])

    def card_lines(s: dict[str, Any]) -> list[str]:
        return _text_lines(s.get("title") or s["id"], 11, 2)

    def card_info(s: dict[str, Any]) -> str:
        raw = s.get("result") or s.get("detail") or ""
        return _text_lines(raw, 18, 1)[0] if raw else ""

    def approx_text_width(text: str, size: float = 10.0) -> float:
        return _approx_text_width(text, size)

    clip = f'<clipPath id="wf-clip"><rect x="0.5" y="0.5" width="{width - 1:.1f}" height="{height - 1:.1f}" rx="16"/></clipPath>'

    # 先确定每条边的颜色（按同一源节点出边顺序轮换），再生成对应颜色的开放式 V 形箭头 marker
    route_draw: list[dict[str, Any]] = []
    out_count: dict[str, int] = {}
    for r in routes:
        if r.get("skip"):
            continue
        e = r["edge"]
        out_idx = out_count.get(e["from"], 0)
        out_count[e["from"]] = out_idx + 1
        route_draw.append({"route": r, "edge": e, "stroke": _route_color(e, out_idx)})
    marker_colors: list[str] = []
    for item in route_draw:
        c = item["stroke"]
        if c not in marker_colors:
            marker_colors.append(c)
    if not marker_colors:
        marker_colors = ["#8e8e93"]
    marker_parts: list[str] = []
    for c in marker_colors:
        marker_parts.append(
            f'<marker id="arrow-{c.lstrip("#")}" viewBox="0 0 12 12" refX="10.6" refY="6" markerWidth="7.2" markerHeight="7.2" orient="auto-start-reverse">'
            f'<path d="M 2.3 1.9 L 10.6 6 L 2.3 10.1" fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></marker>'
        )

    # ------------------------------ 底层：背景 / 泳道 / 列标题 / 节点卡片 / 资源池
    base_parts: list[str] = []
    base_parts.append(f'<rect x="0" y="0" width="{width:.1f}" height="{height:.1f}" fill="#FFFFFF"/>')
    base_parts.append(f'<rect x="0" y="0" width="{LANE_HEAD:.1f}" height="{height:.1f}" fill="#F7F7F9"/>')
    base_parts.append(f'<rect x="0" y="0" width="{width:.1f}" height="{HEADER_H:.1f}" fill="#F7F7F9"/>')
    # 列标题（横轴 = 操作次序）；竖向分隔线放在动态列间隙中央
    for c in range(cols):
        cx = float(col_left.get(c, LANE_HEAD + 18.0)) + CARD_W / 2.0
        if c:
            gs = float(col_left.get(c - 1, 0.0)) + CARD_W
            ge = float(col_left.get(c, gs + 32.0))
            sep_x = (gs + ge) / 2.0
            base_parts.append(
                f'<line x1="{sep_x:.1f}" y1="{HEADER_H:.1f}" x2="{sep_x:.1f}" y2="{corridor_top:.1f}" stroke="#ECEDF0" stroke-width="1"/>'
            )
        base_parts.append(
            f'<text x="{cx:.1f}" y="21" text-anchor="middle" font-size="10" font-weight="700" fill="#8e8e93">{c + 1:02d}</text>'
        )
        title_txt = _text_lines(col_titles[c] if c < len(col_titles) else "", 11, 1)[0]
        base_parts.append(
            f'<text x="{cx:.1f}" y="39" text-anchor="middle" font-size="11" font-weight="600" fill="#4b5563">{_esc(title_txt)}</text>'
        )
    # 泳道标题（纵轴 = 智能体 / 工具）
    for idx, lane in enumerate(lanes):
        ly = lane_top[lane["id"]]
        arr = [s for s in steps if s["_lane"] == lane["id"]]
        done = sum(1 for s in arr if s["status"] == "done")
        bg, fg = _lane_colors(lane, idx)
        base_parts.append(f'<line x1="0" y1="{ly:.1f}" x2="{width:.1f}" y2="{ly:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
        base_parts.append(f'<circle cx="22" cy="{ly + 26:.1f}" r="12" fill="{bg}"/>')
        avatar = str(lane.get("avatar") or "").strip()
        avatar_text = avatar[:2] if avatar else (lane["title"][:1] if lane["title"] else "·")
        base_parts.append(
            f'<text x="22" y="{ly + 30:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="{fg}">{_esc(avatar_text)}</text>'
        )
        lane_title = _text_lines(lane["title"], 9, 1)[0]
        base_parts.append(
            f'<text x="41" y="{ly + 24:.1f}" font-size="11.5" font-weight="700" fill="#1f2937">{_esc(lane_title)}</text>'
        )
        sub = f"{done}/{len(arr)} 完成"
        role = _text_lines(lane.get("role") or "", 8, 1)[0]
        if role:
            sub += f" · {role}"
        base_parts.append(f'<text x="41" y="{ly + 39:.1f}" font-size="9.5" fill="#6b7280">{_esc(sub)}</text>')
    # 节点卡片（略带透明度，避免完全遮挡穿过的线；连线/箭头随后在独立最上层绘制）
    for s in steps:
        p = pos.get(s["id"])
        if not p:
            continue
        stroke, status_cn, status_key = _status(s)
        x, y, w, h = p["x"], p["y"], p["w"], p["h"]
        fill = "#FFF8EE" if status_key == "running" else "#FFFFFF"
        g = [f'<g data-node="{_esc(s["id"])}">']
        g.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="9" fill="{fill}" '
            f'fill-opacity="0.85" stroke="#E5E7EB" stroke-width="1"/>'
        )
        g.append(f'<rect x="{x:.1f}" y="{y + 6:.1f}" width="4" height="{max(8.0, h - 12):.1f}" rx="2" fill="{stroke}"/>')
        lines = card_lines(s)
        cy = y + 18.0
        for line in lines:
            g.append(f'<text x="{x + 11:.1f}" y="{cy:.1f}" font-size="11" font-weight="600" fill="#1f2937">{_esc(line)}</text>')
            cy += 13.5
        info = card_info(s)
        if info:
            g.append(f'<text x="{x + 11:.1f}" y="{cy:.1f}" font-size="9.2" fill="#6b7280">{_esc(info)}</text>')
            cy += 13.5
        sub = " · ".join(p for p in (FC_ICON.get(s["type"], ""), status_cn) if p)
        g.append(f'<text x="{x + 11:.1f}" y="{cy:.1f}" font-size="8.8" fill="#9ca3af">{_esc(sub)}</text>')
        g.append(f'<circle cx="{x + w - 10:.1f}" cy="{y + 11:.1f}" r="4" fill="{stroke}"/>')
        g.append("</g>")
        base_parts.append("".join(g))
    # 底部：智能体 / 工具资源池（位于底部走线走廊之后）
    fy = footer_top
    base_parts.append(f'<line x1="0" y1="{fy:.1f}" x2="{width:.1f}" y2="{fy:.1f}" stroke="#E5E7EB" stroke-width="1"/>')
    base_parts.append(f'<text x="14" y="{fy + 18:.1f}" font-size="11" font-weight="700" fill="#4b5563">智能体 / 工具资源池</text>')
    fx, fyy = 14.0, footer_chip_y
    for idx, (lane, label) in enumerate(chip_labels):
        w = chip_widths[idx]
        if fx + w > width - 12 and fx > 14.0:
            fx = 14.0
            fyy += 22.0
        bg, fg = _lane_colors(lane, idx)
        base_parts.append(f'<rect x="{fx:.1f}" y="{fyy - 13:.1f}" width="{w:.1f}" height="19" rx="9.5" fill="#F1F2F4" stroke="#E5E7EB"/>')
        base_parts.append(f'<circle cx="{fx + 10:.1f}" cy="{fyy - 3.5:.1f}" r="4.5" fill="{bg}"/>')
        base_parts.append(f'<text x="{fx + 19:.1f}" y="{fyy + 1:.1f}" font-size="10" fill="#4b5563">{_esc(label)}</text>')
        fx += w + 7.0
    base_parts.append(f'<rect x="0.5" y="0.5" width="{width - 1:.1f}" height="{height - 1:.1f}" rx="16" fill="none" stroke="#E3E3E8"/>')

    # ------------------------------ 最上层：连线 / 箭头 / 分支标签
    edge_parts: list[str] = []
    for item in route_draw:
        route = item["route"]
        e = item["edge"]
        stroke = item["stroke"]
        points = route.get("points") or []
        if len(points) < 2:
            continue
        d = _rounded_polyline([(float(px), float(py)) for px, py in points], 22.0)
        if not d:
            continue
        dash = ' stroke-dasharray="6 5"' if route.get("dashed") else ""
        # 白色描边衬底 + 彩色线条：与节点/文字重叠时仍清晰可辨
        edge_parts.append(
            f'<path d="{d}" fill="none" stroke="#FFFFFF" stroke-width="4.4" stroke-opacity="0.9" '
            f'stroke-linejoin="round" stroke-linecap="round"{dash}/>'
        )
        edge_parts.append(
            f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="2" stroke-opacity="1" '
            f'stroke-linejoin="round" stroke-linecap="round" '
            f'marker-end="url(#arrow-{stroke.lstrip("#")})"{dash}/>'
        )
        label = str(e.get("label") or "").strip()
        lc = route.get("label_center")
        if label and lc:
            bw = approx_text_width(label, 10.0) + 14.0
            lx, lcy = float(lc[0]), float(lc[1])
            ly = lcy + 4.0
            edge_parts.append(
                f'<rect x="{lx - bw / 2:.1f}" y="{ly - 12:.1f}" width="{bw:.1f}" height="16" rx="6" '
                f'fill="#FFFFFF" fill-opacity="0.96" stroke="{stroke}" stroke-opacity="0.65" stroke-width="0.9"/>'
            )
            edge_parts.append(
                f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{stroke}">{_esc(label)}</text>'
            )
    return {
        "font": FONT, "width": width, "height": height, "clip": clip,
        "markers": "".join(marker_parts), "edge_colors": marker_colors,
        "base": base_parts, "edges": edge_parts,
    }


def _svg_open(font: str, width: float, height: float) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="{width:.0f}" height="{height:.0f}" font-family="{font}">'
    )


def _svg_defs(data: dict[str, Any], include_markers: bool = True) -> str:
    return "<defs>" + str(data.get("clip") or "") + (str(data.get("markers") or "") if include_markers else "") + "</defs>"


def build_flowchart_svg(payload: dict[str, Any] | None) -> tuple[str, float, float]:
    """生成泳道式流程图 SVG（横轴=次序，纵轴=智能体/工具），返回 (svg, width, height)。

    SVG 内元素顺序强制：背景/泳道/节点/资源池 → 最后绘制全部连线、箭头与分支标签（最上层，永不透明卡片遮挡）。
    """
    data = _flowchart_svg_data(payload)
    width, height = float(data["width"]), float(data["height"])
    parts = [
        _svg_open(data["font"], width, height),
        _svg_defs(data, include_markers=True),
        '<g clip-path="url(#wf-clip)">',
        *data["base"],
        *data["edges"],
        "</g>",
        "</svg>",
    ]
    return "".join(parts), width, height


def build_flowchart_layers(payload: dict[str, Any] | None) -> tuple[str, str, float, float]:
    """返回 (base_svg, edges_svg, width, height)。

    base_svg 仅包含背景/泳道/节点/资源池；edges_svg 为透明背景的独立连线/箭头/标签层，
    在 FlowchartDialog 中作为更高 Z 值的独立 QGraphicsPixmapItem 叠加，确保线/箭头始终位于最上层。
    """
    data = _flowchart_svg_data(payload)
    width, height = float(data["width"]), float(data["height"])
    base_svg = "".join([
        _svg_open(data["font"], width, height),
        _svg_defs(data, include_markers=False),
        '<g clip-path="url(#wf-clip)">',
        *data["base"],
        "</g>",
        "</svg>",
    ])
    edges = list(data["edges"])
    if not edges:
        return base_svg, "", width, height
    edge_svg = "".join([
        _svg_open(data["font"], width, height),
        _svg_defs(data, include_markers=True),
        '<g clip-path="url(#wf-clip)">',
        *edges,
        "</g>",
        "</svg>",
    ])
    return base_svg, edge_svg, width, height


def render_svg_pixmap(svg: str, width: float, height: float, scale: float = 2.0) -> QPixmap:
    """把 SVG 渲染为高分辨率 QPixmap（scale 为超采样倍数）。"""
    w = max(1, int(round(width)))
    h = max(1, int(round(height)))
    pixmap = QPixmap(int(w * scale), int(h * scale))
    pixmap.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    if renderer.isValid():
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        renderer.render(painter, QRectF(0, 0, w * scale, h * scale))
        painter.end()
    pixmap.setDevicePixelRatio(scale)
    return pixmap


TYPE_LABELS = {
    "start": "开始", "end": "结束", "process": "处理 / 计算", "decision": "判断分支",
    "io": "输入 / 输出", "loop": "循环 / 收敛",
}


class _FlowView(QGraphicsView):
    """QGraphicsView：区分「点击」与「拖拽平移」——短按发出 clicked(scene_pos)，拖动时不触发。"""

    clicked = Signal(QPointF)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._press_pos = None

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._press_pos = event.position().toPoint()
        else:
            self._press_pos = None
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        super().mouseReleaseEvent(event)
        if event.button() == Qt.MouseButton.LeftButton and self._press_pos is not None:
            rel = event.position().toPoint() - self._press_pos
            self._press_pos = None
            if abs(rel.x()) <= 6 and abs(rel.y()) <= 6:
                self.clicked.emit(self.mapToScene(event.position().toPoint()))


class FlowchartDialog(SheetDialog):
    """流程图查看窗口：滚轮缩放、拖拽平移、适应窗口 / 100%、全屏；点击任意步骤卡片弹出详细信息。"""

    def __init__(self, payload: dict[str, Any], parent=None, initial_step: str | None = None,
                 start_fullscreen: bool = False) -> None:
        super().__init__(parent, margins=14, radius=22)
        self.payload = dict(payload or {})
        wf = normalize_workflow(self.payload)
        title_text = wf["title"] or "流程图"
        self.setWindowTitle(f"流程图 · {title_text}")
        self.resize(1120, 780)
        self.setMinimumSize(780, 580)
        self._geom = flowchart_geometry(self.payload)
        self._analysis = self._geom["analysis"]
        self._pos: dict[str, dict[str, float]] = dict(self._geom["pos"])
        self._steps_by_id: dict[str, dict[str, Any]] = {s["id"]: s for s in self._geom["steps"]}
        self._edges: list[dict[str, Any]] = list(self._analysis.get("edges") or [])
        self._lane_map: dict[str, dict[str, Any]] = dict(self._analysis.get("lane_map") or {})
        self._selected_id: str | None = None
        self._initial_step = initial_step
        self._start_fullscreen = bool(start_fullscreen)
        self._normal_geometry = None
        # 分层渲染：基础层（背景/泳道/节点/资源池）与最上层连线层（独立高 Z 值图元，永不被节点遮挡）
        self._base_svg, self._edge_svg, self._w, self._h = build_flowchart_layers(self.payload)
        self._svg = self._base_svg
        root = self.root
        root.setSpacing(10)
        header = DragArea(self)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.setSpacing(8)
        badge = QLabel()
        badge.setPixmap(icons.pixmap("layers", COLORS["accent_hover"], 20))
        badge.setFixedSize(34, 34)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(f"background: {COLORS['accent_soft']}; border-radius: 11px;")
        hl.addWidget(badge)
        title = QLabel(f"流程图 · {title_text}")
        title.setObjectName("DialogTitle")
        title.setMinimumWidth(0)
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        title.setToolTip(title_text)
        hl.addWidget(title, 1)
        self._zoom_label = QLabel("100%")
        self._zoom_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px;")
        hl.addWidget(self._zoom_label)
        for text, tip, slot in (
            ("−", "缩小", lambda: self._zoom(1 / 1.25)),
            ("＋", "放大", lambda: self._zoom(1.25)),
            ("适应窗口", "适应窗口", self.fit_view),
            ("100%", "原始大小", self.actual_size),
        ):
            btn = QPushButton(text)
            btn.setProperty("variant", "chip")
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            hl.addWidget(btn)
        self._fs_btn = QPushButton("⛶ 全屏")
        self._fs_btn.setProperty("variant", "chip")
        self._fs_btn.setToolTip("全屏显示流程图（F11）")
        self._fs_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._fs_btn.clicked.connect(self.toggle_fullscreen)
        hl.addWidget(self._fs_btn)
        make_passthrough(badge, title)
        root.addWidget(header)
        self.view = _FlowView(self)
        self.view.setFrameShape(QFrame.Shape.NoFrame)
        self.view.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.view.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        self.view.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.view.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.view.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.view.setStyleSheet(
            f"QGraphicsView {{ background: {COLORS['surface_sunken']}; border: 1px solid {COLORS['border']}; border-radius: 14px; }}"
        )
        self.scene = QGraphicsScene(self)
        pixmap = render_svg_pixmap(self._base_svg, self._w, self._h, 2.0)
        item = QGraphicsPixmapItem(pixmap)
        item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        item.setPos(0, 0)
        item.setZValue(0)
        self.scene.addItem(item)
        self.scene.setSceneRect(QRectF(0, 0, self._w, self._h))
        # 选中高亮框（位于节点之上、连线之下）
        self._highlight_item = QGraphicsPathItem()
        pen = QPen(QColor("#0A84FF"))
        pen.setWidthF(2.6)
        pen.setCosmetic(True)
        self._highlight_item.setPen(pen)
        self._highlight_item.setBrush(Qt.BrushStyle.NoBrush)
        self._highlight_item.setZValue(20)
        self._highlight_item.setVisible(False)
        self.scene.addItem(self._highlight_item)
        # 最上层：连线 / 箭头 / 分支标签（独立透明图层，Z=100 强制高于所有节点与高亮框）
        self._edge_item: QGraphicsPixmapItem | None = None
        if self._edge_svg:
            edge_pixmap = render_svg_pixmap(self._edge_svg, self._w, self._h, 2.0)
            edge_item = QGraphicsPixmapItem(edge_pixmap)
            edge_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
            edge_item.setPos(0, 0)
            edge_item.setZValue(100)
            self._edge_item = edge_item
            self.scene.addItem(edge_item)
        self.view.setScene(self.scene)
        self.view.clicked.connect(self._on_view_clicked)
        root.addWidget(self.view, 1)
        hint = QLabel("横轴 = 操作次序 · 纵轴 = 智能体 / 工具 · 点击任意步骤卡片查看详情 · 滚轮缩放 · 拖拽平移 · F11 全屏")
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
        root.addWidget(hint)
        row = QHBoxLayout()
        row.addStretch(1)
        close_btn = QPushButton("关闭")
        close_btn.setProperty("variant", "primary")
        close_btn.setMinimumWidth(92)
        close_btn.clicked.connect(self.accept)
        row.addWidget(close_btn)
        root.addLayout(row)
        self._build_detail_panel()
        QTimer.singleShot(80, self._after_show)

    # ------------------------------------------------------------------ 弹窗
    def _build_detail_panel(self) -> None:
        panel = QFrame(self.view)
        panel.setObjectName("WfDetailPanel")
        panel.setStyleSheet(
            f"#WfDetailPanel {{ background: {COLORS['surface_alt']}; border: 1px solid {COLORS['accent']}; border-radius: 14px; }}"
        )
        pl = QVBoxLayout(panel)
        pl.setContentsMargins(13, 10, 10, 11)
        pl.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(6)
        self._d_dot = QLabel("●")
        self._d_dot.setFixedWidth(14)
        self._d_dot.setAlignment(Qt.AlignmentFlag.AlignTop)
        head.addWidget(self._d_dot)
        self._d_title = QLabel("")
        self._d_title.setWordWrap(True)
        self._d_title.setStyleSheet(f"color: {COLORS['text']}; font-size: 13px; font-weight: 700;")
        head.addWidget(self._d_title, 1)
        close_btn = QPushButton("✕")
        close_btn.setFixedSize(24, 24)
        close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        close_btn.setToolTip("关闭详情")
        close_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {COLORS['muted']}; border: none; font-size: 13px; border-radius: 6px; }}"
            f"QPushButton:hover {{ background: {COLORS['surface_sunken']}; color: {COLORS['text']}; }}"
        )
        close_btn.clicked.connect(self.hide_detail)
        head.addWidget(close_btn, 0, Qt.AlignmentFlag.AlignTop)
        pl.addLayout(head)
        self._d_meta = QLabel("")
        self._d_meta.setWordWrap(True)
        self._d_meta.setTextFormat(Qt.TextFormat.RichText)
        self._d_meta.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
        pl.addWidget(self._d_meta)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; } QScrollArea > QWidget > QWidget { background: transparent; }")
        self._d_content = QLabel("")
        self._d_content.setWordWrap(True)
        self._d_content.setTextFormat(Qt.TextFormat.RichText)
        self._d_content.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._d_content.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11.5px;")
        scroll.setWidget(self._d_content)
        scroll.setMaximumHeight(340)
        self._d_scroll = scroll
        pl.addWidget(scroll)
        panel.setFixedWidth(360)
        panel.hide()
        self._detail_panel = panel

    def _place_detail_panel(self) -> None:
        panel = getattr(self, "_detail_panel", None)
        if panel is None or not panel.isVisible():
            return
        width = min(400, max(250, int(self.view.width() * 0.46)))
        panel.setFixedWidth(width)
        self._d_content.setMaximumWidth(max(120, width - 42))
        self._d_content.adjustSize()
        content_h = min(max(30, self._d_content.sizeHint().height()), 340)
        self._d_scroll.setFixedHeight(content_h + 4)
        panel.layout().activate()
        panel.adjustSize()
        x = max(10, self.view.width() - panel.width() - 14)
        y = max(10, self.view.height() - panel.height() - 14)
        panel.move(x, y)
        panel.raise_()

    def _step_title(self, sid: str) -> str:
        step = self._steps_by_id.get(sid)
        return str(step.get("title") or sid) if step else sid

    def _show_step_detail(self, step_id: str) -> None:
        step = self._steps_by_id.get(step_id)
        if step is None:
            self.hide_detail()
            return
        self._selected_id = step_id
        p = self._pos.get(step_id)
        if p:
            path = QPainterPath()
            path.addRoundedRect(QRectF(p["x"] - 3.0, p["y"] - 3.0, p["w"] + 6.0, p["h"] + 6.0), 11.0, 11.0)
            self._highlight_item.setPath(path)
            self._highlight_item.setVisible(True)
        stroke, status_cn, _status_key = _status(step)
        lane_id = str(step.get("_lane") or MISC_LANE)
        lane = self._lane_map.get(lane_id) or {"title": lane_id, "role": ""}
        col = int(step.get("_col") or 0)
        type_cn = TYPE_LABELS.get(str(step.get("type") or "process"), str(step.get("type") or ""))
        self._d_dot.setStyleSheet(f"color: {stroke}; font-size: 13px;")
        self._d_title.setText(str(step.get("title") or step_id))
        meta_parts = [
            f"<span style='color:{stroke}; font-weight:700;'>● {_esc(status_cn)}</span>",
            f"类型：{_esc(type_cn)}",
            f"位置：第 {col + 1:02d} 步 · 泳道「{_esc(lane.get('title') or lane_id)}」",
            f"ID：{_esc(step_id)}",
        ]
        if lane.get("role"):
            meta_parts.append(f"角色：{_esc(lane.get('role'))}")
        self._d_meta.setText(" · ".join(meta_parts))

        def esc_multi(value: Any) -> str:
            return _esc(value).replace("\r\n", "\n").replace("\n", "<br>")

        blocks: list[str] = []

        def add_block(label: str, value_html: str) -> None:
            blocks.append(
                f"<div style='margin-top:7px;'><span style='color:{COLORS['accent_hover']}; font-size:10.5px; font-weight:700;'>"
                f"{_esc(label)}</span><br><span style='color:{COLORS['text']}; font-size:11.5px;'>{value_html}</span></div>"
            )

        detail = str(step.get("detail") or "").strip()
        if detail:
            add_block("说明", esc_multi(detail))
        result = str(step.get("result") or "").strip()
        if result:
            add_block("结果 / 产物", esc_multi(result))
        deps = step.get("depends_on") or []
        if isinstance(deps, (str, int)):
            deps = [deps]
        dep_titles = [f"{self._step_title(str(d))}（{d}）" for d in deps if str(d) in self._steps_by_id]
        if dep_titles:
            add_block("前置依赖", esc_multi("、".join(dep_titles)))
        branches: list[str] = []
        if step.get("true") and str(step["true"]) in self._steps_by_id:
            branches.append(f"是 → {self._step_title(str(step['true']))}（{step['true']}）")
        if step.get("false") and str(step["false"]) in self._steps_by_id:
            branches.append(f"否 → {self._step_title(str(step['false']))}（{step['false']}）")
        if step.get("loop_back") and str(step["loop_back"]) in self._steps_by_id:
            branches.append(f"循环回跳 → {self._step_title(str(step['loop_back']))}（{step['loop_back']}）")
        if branches:
            add_block("分支 / 循环", esc_multi("；".join(branches)))
        incoming = []
        for e in self._edges:
            if e.get("to") == step_id:
                label = f"（{e.get('label')}）" if e.get("label") else ""
                incoming.append(f"{self._step_title(e['from'])}{label}")
        if incoming:
            add_block("入边来源", esc_multi("、".join(dict.fromkeys(incoming))))
        outgoing = []
        for e in self._edges:
            if e.get("from") == step_id:
                label = f"（{e.get('label')}）" if e.get("label") else ""
                outgoing.append(f"{self._step_title(e['to'])}{label}")
        if outgoing:
            add_block("出边去向", esc_multi("、".join(dict.fromkeys(outgoing))))
        if not blocks:
            add_block("详情", "（该步骤未提供更多说明）")
        self._d_content.setText("<div style='line-height:150%;'>" + "".join(blocks) + "</div>")
        self._detail_panel.show()
        self._place_detail_panel()

    def hide_detail(self) -> None:
        self._selected_id = None
        if hasattr(self, "_detail_panel"):
            self._detail_panel.hide()
        if hasattr(self, "_highlight_item"):
            self._highlight_item.setVisible(False)

    def _on_view_clicked(self, scene_pos: QPointF) -> None:
        x, y = float(scene_pos.x()), float(scene_pos.y())
        for sid, p in self._pos.items():
            if p["x"] <= x <= p["x"] + p["w"] and p["y"] <= y <= p["y"] + p["h"]:
                self._show_step_detail(sid)
                return
        self.hide_detail()

    # ------------------------------------------------------------------ 显示 / 全屏 / 缩放
    def _after_show(self) -> None:
        self.fit_view()
        if self._start_fullscreen and not self.isFullScreen():
            self.toggle_fullscreen()
        if self._initial_step and self._initial_step in self._steps_by_id:
            self._show_step_detail(self._initial_step)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
            if self._normal_geometry is not None:
                self.setGeometry(self._normal_geometry)
        else:
            self._normal_geometry = self.geometry()
            self.showFullScreen()
        self._update_fs_button()
        QTimer.singleShot(120, self._after_fullscreen_change)

    def _update_fs_button(self) -> None:
        if not hasattr(self, "_fs_btn"):
            return
        if self.isFullScreen():
            self._fs_btn.setText("⤡ 退出全屏")
            self._fs_btn.setToolTip("退出全屏（F11 / Esc）")
        else:
            self._fs_btn.setText("⛶ 全屏")
            self._fs_btn.setToolTip("全屏显示流程图（F11）")

    def _after_fullscreen_change(self) -> None:
        self.fit_view()
        self._place_detail_panel()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_F11:
            self.toggle_fullscreen()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            if self.isFullScreen():
                self.toggle_fullscreen()
                event.accept()
                return
            if getattr(self, "_detail_panel", None) is not None and self._detail_panel.isVisible():
                self.hide_detail()
                event.accept()
                return
        super().keyPressEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "_detail_panel"):
            self._place_detail_panel()

    def _update_zoom_label(self) -> None:
        try:
            self._zoom_label.setText(f"{int(round(self.view.transform().m11() * 100))}%")
        except Exception:
            pass

    def fit_view(self) -> None:
        self.view.resetTransform()
        self.view.fitInView(self.scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._update_zoom_label()

    def actual_size(self) -> None:
        self.view.resetTransform()
        self.view.centerOn(self.scene.sceneRect().center())
        self._update_zoom_label()

    def _zoom(self, factor: float) -> None:
        current = self.view.transform().m11()
        target = max(0.1, min(8.0, current * factor))
        self.view.scale(target / current, target / current)
        self._update_zoom_label()

    def wheelEvent(self, event) -> None:  # noqa: N802
        pos = self.view.mapFromGlobal(event.globalPosition().toPoint())
        if self.view.viewport().rect().contains(pos):
            self._zoom(1.14 if event.angleDelta().y() >= 0 else 1 / 1.14)
            event.accept()
            return
        super().wheelEvent(event)


class FlowchartCard(QFrame):
    """对话流中的泳道流程图卡片：点击任意步骤格子弹出详情；支持放大查看与全屏。"""

    def __init__(self, payload: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.payload = dict(payload or {})
        self._geom = flowchart_geometry(self.payload)
        self._pos: dict[str, dict[str, float]] = dict(self._geom["pos"])
        self._steps_by_id: dict[str, dict[str, Any]] = {s["id"]: s for s in self._geom["steps"]}
        self._svg, self._w, self._h = build_flowchart_svg(self.payload)
        self._render_scale = 1.0
        self._render_target_w = 300.0
        self._render_target_h = 200.0
        summary = flowchart_summary(self.payload)
        self._title = summary["title"] or "流程图"
        self.setObjectName("FlowchartCard")
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)
        self.setStyleSheet(
            f"#FlowchartCard {{ background: {COLORS['surface_alt']}; border: 1px solid {COLORS['border_strong']}; border-radius: 14px; }}"
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 10)
        layout.setSpacing(5)
        header = QHBoxLayout()
        header.setSpacing(6)
        icon_label = QLabel()
        icon_label.setPixmap(icons.pixmap("layers", COLORS["accent_hover"], 15))
        icon_label.setFixedWidth(17)
        header.addWidget(icon_label)
        self._full_title = f"流程图 · {self._title}"
        self._title_label = QLabel(self._full_title)
        self._title_label.setToolTip(self._full_title)
        self._title_label.setMinimumWidth(0)
        self._title_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._title_label.setStyleSheet(f"color: {COLORS['text']}; font-size: 12px; font-weight: 700;")
        header.addWidget(self._title_label, 1)
        self._zoom_hint = QPushButton("放大")
        self._zoom_hint.setProperty("variant", "chip")
        self._zoom_hint.setCursor(Qt.CursorShape.PointingHandCursor)
        self._zoom_hint.setToolTip("打开可缩放 / 拖拽的泳道流程图查看器（点击格子可查看步骤详情）")
        self._zoom_hint.clicked.connect(lambda: self.open_dialog())
        header.addWidget(self._zoom_hint)
        self._full_btn = QPushButton("全屏")
        self._full_btn.setProperty("variant", "chip")
        self._full_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._full_btn.setToolTip("全屏查看流程图（F11 切换，Esc 退出）")
        self._full_btn.clicked.connect(lambda: self.open_dialog(fullscreen=True))
        header.addWidget(self._full_btn)
        layout.addLayout(header)
        self._sub_full = (
            f"横轴=操作次序 · 纵轴=智能体/工具 · {summary['lanes']} 泳道 · {summary['cols']} 步 · {summary['steps']} 节点 · 点击格子看详情"
        )
        self._sub_label = QLabel(self._sub_full)
        self._sub_label.setToolTip(self._sub_full)
        self._sub_label.setMinimumWidth(0)
        self._sub_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._sub_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10.5px; padding-left: 22px;")
        layout.addWidget(self._sub_label)
        self._canvas = QLabel()
        self._canvas.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._canvas.setStyleSheet("background: transparent;")
        self._canvas.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._canvas.setCursor(Qt.CursorShape.PointingHandCursor)
        self._canvas.setToolTip("点击任意步骤格子查看详情；点击空白处放大查看泳道流程图")
        self._canvas.mouseReleaseEvent = self._on_canvas_clicked  # type: ignore[assignment]
        layout.addWidget(self._canvas)
        self._last_width = 0
        self._render_for_width(320)

    def open_dialog(self, initial_step: str | None = None, fullscreen: bool = False) -> None:
        dlg = FlowchartDialog(self.payload, self.window(), initial_step=initial_step, start_fullscreen=fullscreen)
        dlg.exec()

    def _hit_test(self, x: float, y: float) -> str | None:
        if self._render_scale <= 0:
            return None
        off_x = max(0.0, (self._canvas.width() - self._render_target_w) / 2.0)
        off_y = max(0.0, (self._canvas.height() - self._render_target_h) / 2.0)
        nx = (x - off_x) / self._render_scale
        ny = (y - off_y) / self._render_scale
        for sid, p in self._pos.items():
            if p["x"] <= nx <= p["x"] + p["w"] and p["y"] <= ny <= p["y"] + p["h"]:
                return sid
        return None

    def _on_canvas_clicked(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        try:
            pos = event.position()
            x, y = float(pos.x()), float(pos.y())
        except Exception:
            p = event.pos()
            x, y = float(p.x()), float(p.y())
        sid = self._hit_test(x, y)
        self.open_dialog(initial_step=sid)

    def _render_for_width(self, available: int) -> None:
        avail = max(200, int(available))
        nat_w = max(1.0, float(self._w))
        nat_h = max(1.0, float(self._h))
        scale = min(1.5, avail / nat_w)
        target_w = max(120, nat_w * scale)
        target_h = max(64, nat_h * scale)
        pixmap = render_svg_pixmap(self._svg, target_w, target_h, 2.0)
        self._canvas.setPixmap(pixmap)
        self._canvas.setFixedHeight(int(round(target_h)) + 2)
        self._render_scale = scale
        self._render_target_w = float(target_w)
        self._render_target_h = float(target_h)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        # 标题 / 说明按当前宽度省略，避免长标题把卡片撑出聊天区
        try:
            fm = self._title_label.fontMetrics()
            self._title_label.setText(fm.elidedText(self._full_title, Qt.TextElideMode.ElideRight, max(60, self._title_label.width())))
            fm2 = self._sub_label.fontMetrics()
            self._sub_label.setText(fm2.elidedText(self._sub_full, Qt.TextElideMode.ElideRight, max(60, self._sub_label.width())))
        except Exception:
            pass
        width = max(200, self.width() - 24)
        if abs(width - self._last_width) > 6:
            self._last_width = width
            self._render_for_width(width)

class _ProgressRow(QFrame):
    """悬浮进度追踪中的单步行：点击打开流程图查看器并定位到该步骤。"""

    clicked = Signal(str)

    def __init__(self, step: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._sid = str(step.get("id") or "")
        self.setObjectName("FloatingProgressRow")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        status = str(step.get("status") or "pending").lower()
        color, bg = {
            "done": ("#34c759", "rgba(52,199,89,0.10)"),
            "running": ("#ff9500", "rgba(255,149,0,0.16)"),
            "failed": ("#ff3b30", "rgba(255,59,48,0.12)"),
            "skipped": ("#8e8e93", "transparent"),
            "pending": ("#8e8e93", "transparent"),
        }.get(status, ("#8e8e93", "transparent"))
        self.setStyleSheet(
            f"#FloatingProgressRow {{ background: {bg}; border: none; border-radius: 6px; }}"
            f"#FloatingProgressRow:hover {{ background: rgba(255,255,255,0.07); }}"
        )
        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(5)
        icon = QLabel({"done": "✓", "running": "▶", "failed": "✗", "skipped": "–"}.get(status, "○"))
        icon.setFixedWidth(13)
        icon.setStyleSheet(f"color: {color}; font-size: 10.5px; font-weight: 700; background: transparent;")
        layout.addWidget(icon)
        name = str(step.get("title") or self._sid)
        agent = str(step.get("agent") or step.get("lane") or "")
        title = QLabel(name)
        title.setMinimumWidth(0)
        title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        weight = "700" if status == "running" else "500"
        title.setStyleSheet(
            f"color: {COLORS['text'] if status in ('running', 'pending', 'failed') else COLORS['muted']};"
            f" font-size: 10.5px; font-weight: {weight}; background: transparent;"
        )
        layout.addWidget(title, 1)
        if agent:
            ag = QLabel(agent[:8])
            ag.setStyleSheet(f"color: {COLORS['faint']}; font-size: 9.5px; background: transparent;")
            layout.addWidget(ag)
        detail = str(step.get("detail") or step.get("result") or "")
        tip = f"{name}" + (f" · {agent}" if agent else "") + "\n状态：" + {
            "done": "已完成", "running": "进行中", "failed": "失败", "skipped": "已跳过", "pending": "待执行",
        }.get(status, status) + (f"\n{detail[:240]}" if detail else "") + "\n点击打开完整流程图"
        self.setToolTip(tip)
        self._title_label = title
        self._full_title = name

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        try:
            fm = self._title_label.fontMetrics()
            self._title_label.setText(fm.elidedText(self._full_title, Qt.TextElideMode.ElideRight, max(40, self._title_label.width())))
        except Exception:
            pass

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.rect().contains(event.position().toPoint()):
            self.clicked.emit(self._sid)
        super().mouseReleaseEvent(event)


def _progress_from_payload(payload: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """在没有 tracker 进度数据时，按 payload 步骤状态计算基础进度摘要。"""
    if not isinstance(payload, dict) or not payload.get("steps"):
        return {}, {}
    steps = [s for s in payload.get("steps") or [] if isinstance(s, dict)]
    counts = {"done": 0, "running": 0, "pending": 0, "failed": 0, "skipped": 0}
    current = None
    next_step = None
    for i, s in enumerate(steps):
        st = str(s.get("status") or "pending").lower()
        if st not in counts:
            st = "pending"
        counts[st] += 1
        info = {"index": i, "id": s.get("id"), "title": s.get("title"), "agent": s.get("agent") or s.get("lane") or "", "status": st}
        if st == "running" and current is None:
            current = info
        if st in ("pending", "failed") and next_step is None:
            next_step = info
    total = len(steps)
    active_total = total - counts["skipped"]
    done = counts["done"]
    percent = int(round(100.0 * done / active_total)) if active_total > 0 else (100 if total else 0)
    all_done = bool(active_total > 0 and done >= active_total and counts["failed"] == 0)
    progress = {"total": total, "active_total": active_total, **counts, "percent": max(0, min(100, percent)),
                "current": current, "next": next_step, "all_done": all_done, "has_running": current is not None}
    return payload, progress


class FloatingFlowchart(QFrame):
    """悬浮在会话框右上角的「当前进度追踪」卡片（真实反映执行进度）。

    - 顶部：方案名 + 完成计数（done/active_total）+ 「流程图」按钮 + 「收起/展开」；
    - 进度条 + 当前进行中步骤 / 下一步 / 全部完成状态；
    - 状态计数（✓ 已完成 · ▶ 进行中 · ○ 待执行 · ✗ 失败 · – 已跳过）；
    - 步骤列表（可滚动，自动定位到当前步骤；点击任意步骤打开完整流程图查看器并高亮该步骤）；
    - 进度更新时只刷新文本/列表（不重建 SVG），保持界面流畅。
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("FloatingFlowchart")
        self.setStyleSheet(
            f"#FloatingFlowchart {{ background: {COLORS['surface_alt']}; border: 1px solid {COLORS['accent']}; border-radius: 14px; }}"
        )
        self._payload: dict[str, Any] = {}
        self._progress: dict[str, Any] = {}
        self._collapsed = False
        self._card: FlowchartCard | None = None  # 兼容旧属性名（不再嵌入缩略图卡片）
        self._full_head = "当前进度追踪"
        self._rows: list[_ProgressRow] = []
        self._sig = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(7, 5, 7, 6)
        layout.setSpacing(4)
        self._layout = layout
        header = QWidget()
        header.setObjectName("FloatingFlowHeader")
        header.setStyleSheet("QWidget#FloatingFlowHeader { background: transparent; }")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(2, 0, 0, 0)
        hl.setSpacing(5)
        dot = QLabel("▣")
        dot.setStyleSheet(f"color: {COLORS['accent_hover']}; font-size: 12px; font-weight: 700; background: transparent;")
        hl.addWidget(dot)
        self._head_label = QLabel("当前进度追踪")
        self._head_label.setMinimumWidth(0)
        self._head_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._head_label.setStyleSheet(f"color: {COLORS['text']}; font-size: 11px; font-weight: 700; background: transparent;")
        hl.addWidget(self._head_label, 1)
        self._count_label = QLabel("")
        self._count_label.setStyleSheet(f"color: {COLORS['accent_hover']}; font-size: 10.5px; font-weight: 700; background: transparent;")
        hl.addWidget(self._count_label)
        self._open_btn = QPushButton("流程图")
        self._open_btn.setProperty("variant", "chip")
        self._open_btn.setFixedHeight(22)
        self._open_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_btn.setToolTip("打开完整流程图查看器（显示最新进度状态）")
        self._open_btn.clicked.connect(self.open_dialog)
        hl.addWidget(self._open_btn)
        self._toggle_btn = QPushButton("收起")
        self._toggle_btn.setProperty("variant", "chip")
        self._toggle_btn.setFixedHeight(22)
        self._toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_btn.setToolTip("收起 / 展开悬浮进度追踪卡片")
        self._toggle_btn.clicked.connect(self.toggle_collapsed)
        hl.addWidget(self._toggle_btn)
        layout.addWidget(header)

        # 细进度条（收起时也可见）
        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(5)
        self._bar.setStyleSheet(
            f"QProgressBar {{ background: {COLORS['surface_sunken']}; border: none; border-radius: 2px; }}"
            f"QProgressBar::chunk {{ background: {COLORS['accent']}; border-radius: 2px; }}"
        )
        layout.addWidget(self._bar)

        # 展开内容
        self._body = QWidget()
        self._body.setObjectName("FloatingFlowBody")
        self._body.setStyleSheet("QWidget#FloatingFlowBody { background: transparent; }")
        bl = QVBoxLayout(self._body)
        bl.setContentsMargins(0, 1, 0, 0)
        bl.setSpacing(3)
        self._current_label = QLabel("")
        self._current_label.setWordWrap(True)
        self._current_label.setStyleSheet(f"color: {COLORS['text']}; font-size: 10.5px; font-weight: 600; background: transparent;")
        bl.addWidget(self._current_label)
        self._next_label = QLabel("")
        self._next_label.setWordWrap(True)
        self._next_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10px; background: transparent;")
        bl.addWidget(self._next_label)
        self._stats_label = QLabel("")
        self._stats_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 10px; background: transparent;")
        bl.addWidget(self._stats_label)
        self._list_scroll = QScrollArea()
        self._list_scroll.setObjectName("FloatingProgressScroll")
        self._list_scroll.setWidgetResizable(True)
        self._list_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._list_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list_scroll.setStyleSheet(
            f"#FloatingProgressScroll {{ background: transparent; border: none; }}"
            f"QScrollBar:vertical {{ width: 5px; background: transparent; }}"
            f"QScrollBar::handle:vertical {{ background: {COLORS['border']}; border-radius: 2px; min-height: 18px; }}"
        )
        self._list_content = QWidget()
        self._list_content.setObjectName("FloatingProgressList")
        self._list_content.setStyleSheet("QWidget#FloatingProgressList { background: transparent; }")
        self._list_layout = QVBoxLayout(self._list_content)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.setSpacing(1)
        self._list_layout.addStretch(1)
        self._list_scroll.setWidget(self._list_content)
        self._list_scroll.setFixedHeight(128)
        bl.addWidget(self._list_scroll)
        layout.addWidget(self._body)
        self.hide()

    # ------------------------------------------------------------------ 数据接口
    def has_flowchart(self) -> bool:
        return bool(self._payload.get("steps"))

    def payload(self) -> dict[str, Any]:
        return dict(self._payload)

    def progress(self) -> dict[str, Any]:
        return dict(self._progress)

    def set_flowchart(self, payload: dict[str, Any] | None) -> None:
        """兼容入口：按 payload 内步骤 status 计算进度并显示。"""
        self.set_progress(payload, None)

    def set_progress(self, payload: dict[str, Any] | None, progress: dict[str, Any] | None = None) -> None:
        steps = payload.get("steps") if isinstance(payload, dict) else None
        if not steps:
            self.clear_flowchart()
            return
        norm = normalize_workflow(payload)
        if not norm.get("steps"):
            self.clear_flowchart()
            return
        fallback_payload, fallback_progress = _progress_from_payload(payload)
        self._payload = dict(payload)
        self._progress = dict(progress) if isinstance(progress, dict) and progress else fallback_progress
        summary = flowchart_summary(norm)
        title = str(summary.get("title") or "流程图").strip() or "流程图"
        self._full_head = f"当前进度追踪 · {title}"
        self._head_label.setToolTip(self._full_head)
        self._refresh(force=True)
        self._toggle_btn.setText("展开" if self._collapsed else "收起")
        self._body.setVisible(not self._collapsed)
        self.show()
        self.raise_()
        self.adjustSize()
        QTimer.singleShot(0, self.adjustSize)

    def clear_flowchart(self) -> None:
        self._payload = {}
        self._progress = {}
        self._full_head = "当前进度追踪"
        self._collapsed = False
        self._head_label.setText("当前进度追踪")
        self._count_label.setText("")
        self._bar.setValue(0)
        self._current_label.setText("")
        self._next_label.setText("")
        self._stats_label.setText("")
        self._body.setVisible(True)
        self._toggle_btn.setText("收起")
        for row in self._rows:
            try:
                self._list_layout.removeWidget(row)
                row.deleteLater()
            except Exception:
                pass
        self._rows = []
        self._sig = ""
        self.hide()

    def toggle_collapsed(self) -> None:
        self.set_collapsed(not self._collapsed)

    def set_collapsed(self, collapsed: bool) -> None:
        self._collapsed = bool(collapsed)
        self._body.setVisible(not self._collapsed)
        self._toggle_btn.setText("展开" if self._collapsed else "收起")
        self.adjustSize()
        QTimer.singleShot(0, self.adjustSize)

    # ------------------------------------------------------------------ 渲染
    def _refresh(self, force: bool = False) -> None:
        pr = self._progress or {}
        total = int(pr.get("active_total") or len(self._payload.get("steps") or []))
        done = int(pr.get("done") or 0)
        running = int(pr.get("running") or 0)
        pending = int(pr.get("pending") or 0)
        failed = int(pr.get("failed") or 0)
        skipped = int(pr.get("skipped") or 0)
        percent = int(pr.get("percent") or 0)
        all_done = bool(pr.get("all_done"))
        self._count_label.setText(f"{done}/{total}")
        self._count_label.setToolTip(f"已完成 {done} / 应执行 {total}（共 {len(self._payload.get('steps') or [])} 步，已跳过 {skipped}，失败 {failed}）")
        self._bar.setValue(percent)
        chunk = "#34c759" if all_done else ("#ff3b30" if failed else ("#ff9500" if running else COLORS["accent"]))
        self._bar.setStyleSheet(
            f"QProgressBar {{ background: {COLORS['surface_sunken']}; border: none; border-radius: 2px; }}"
            f"QProgressBar::chunk {{ background: {chunk}; border-radius: 2px; }}"
        )
        current = pr.get("current") or None
        nxt = pr.get("next") or None
        if all_done:
            self._current_label.setText(f"<span style='color:#34c759;'>✓ 全部步骤已完成</span>")
            self._next_label.setText(f"共 {total} 步 · 100%")
        elif current:
            self._current_label.setText(
                f"<span style='color:#ff9500;'>▶ 当前进行中</span>：{_esc(str(current.get('title') or ''))}"
                f"<span style='color:{COLORS['muted']};'>（{_esc(str(current.get('agent') or ''))}）</span>"
            )
            if nxt and str(nxt.get("id")) != str(current.get("id")):
                self._next_label.setText(f"下一步：{_esc(str(nxt.get('title') or ''))}")
            else:
                self._next_label.setText(f"进度 {percent}% · 已完成 {done}/{total}")
        elif failed:
            self._current_label.setText(f"<span style='color:#ff3b30;'>✗ 有 {failed} 个步骤失败</span>，等待重试或修正")
            self._next_label.setText(f"下一步：{_esc(str((nxt or {}).get('title') or '—'))}" if nxt else "")
        elif done == 0:
            self._current_label.setText("⏳ 待执行（确认计划并开始后自动更新进度）" if not running else "▶ 进行中…")
            self._next_label.setText(f"下一步：{_esc(str((nxt or {}).get('title') or '—'))}" if nxt else "")
        else:
            self._current_label.setText(f"⏸ 本轮已暂停 · 已完成 {done}/{total}（{percent}%）")
            self._next_label.setText(f"下一步：{_esc(str((nxt or {}).get('title') or '—'))}" if nxt else "等待后续指令继续推进")
        parts = [f"✓ 已完成 {done}"]
        if running:
            parts.append(f"▶ 进行中 {running}")
        parts.append(f"○ 待执行 {pending}")
        if failed:
            parts.append(f"✗ 失败 {failed}")
        if skipped:
            parts.append(f"– 跳过 {skipped}")
        self._stats_label.setText("  ·  ".join(parts))

        steps = [s for s in (self._payload.get("steps") or []) if isinstance(s, dict)]
        sig = "|".join(f"{s.get('id')}:{str(s.get('status') or 'pending')}" for s in steps)
        if force or sig != self._sig:
            self._sig = sig
            self._rebuild_rows(steps)
        self._scroll_to_active(current)

    def _rebuild_rows(self, steps: list[dict[str, Any]]) -> None:
        for row in self._rows:
            try:
                self._list_layout.removeWidget(row)
                row.deleteLater()
            except Exception:
                pass
        self._rows = []
        for s in steps:
            row = _ProgressRow(s, self._list_content)
            row.clicked.connect(self._open_step_dialog)
            self._list_layout.insertWidget(self._list_layout.count() - 1, row)
            self._rows.append(row)

    def _scroll_to_active(self, current: dict[str, Any] | None) -> None:
        try:
            target_id = (current or self._progress.get("next") or {}).get("id")
            if not target_id:
                return
            for row in self._rows:
                if row._sid == str(target_id):
                    self._list_scroll.ensureWidgetVisible(row, 0, 16)
                    break
        except Exception:
            pass

    def _open_step_dialog(self, sid: str = "") -> None:
        self.open_dialog(initial_step=sid or None)

    def open_dialog(self, initial_step: str | None = None) -> None:
        if not self._payload.get("steps"):
            return
        try:
            dlg = FlowchartDialog(self._payload, self.window(), initial_step=initial_step)
            dlg.exec()
        except Exception:
            pass

    def _update_elide(self) -> None:
        try:
            fm = self._head_label.fontMetrics()
            self._head_label.setText(fm.elidedText(self._full_head, Qt.TextElideMode.ElideRight, max(40, self._head_label.width() or 140)))
        except Exception:
            self._head_label.setText(self._full_head)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_elide()
        for row in self._rows:
            try:
                row._title_label.setText(row._full_title)
                fm = row._title_label.fontMetrics()
                row._title_label.setText(fm.elidedText(row._full_title, Qt.TextElideMode.ElideRight, max(40, row._title_label.width())))
            except Exception:
                pass

    def position_in(self, parent: QWidget, width: int | None = None) -> None:
        pw = max(160, parent.width())
        ph = max(160, parent.height())
        w = int(width) if width else max(230, min(330, pw - 24))
        w = max(200, min(w, pw - 16))
        self.setFixedWidth(w)
        self._list_scroll.setFixedHeight(max(70, min(150, int(ph * 0.26))))
        self.adjustSize()
        x = max(8, pw - self.width() - 12)
        y = 10
        self.move(x, y)
        self.raise_()
        self._update_elide()
        QTimer.singleShot(0, self._after_position)

    def _after_position(self) -> None:
        try:
            self.adjustSize()
            self._update_elide()
        except Exception:
            pass
