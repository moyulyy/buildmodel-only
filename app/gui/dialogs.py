"""各建模工具的图形对话框（基于 FormDialog 与 SelectorPanel）。"""
from __future__ import annotations

import re
import threading
from typing import Any, Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QDialog, QDoubleSpinBox, QFormLayout, QFrame,
    QGridLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox, QTableWidget,
    QTableWidgetItem, QVBoxLayout, QWidget,
)

from ..core import hetero, molecules, ops, structure, surface
from ..core import water_box as wb
from . import icons
from .frame import DragArea, SheetDialog, make_passthrough
from .theme import COLORS
from .widgets import Field, FormDialog, SelectorPanel, format_matrix, parse_matrix

NONE_LAYER = "（无）"


def _doc_options(controller, allow_none: bool = False, default: str | None = None) -> tuple[list[str], str]:
    titles = [doc.title for doc in getattr(controller, "docs", [])]
    options = ([NONE_LAYER] if allow_none else []) + titles
    if default is not None:
        return options, default
    if allow_none:
        return options, (titles[1] if len(titles) > 1 else NONE_LAYER)
    return options, (titles[0] if titles else "")


def _cap_faces(value: Any) -> tuple[str, ...]:
    text = str(value or "both").lower()
    if text == "top":
        return ("top",)
    if text == "bottom":
        return ("bottom",)
    if text in ("none", "neither"):
        return ()
    return ("top", "bottom")


def _parse_vec_text(text: str, length: int = 3, default: float = 0.0) -> list[float]:
    parts = [p for p in re.split(r"[\s,，]+", str(text or "").strip().strip("()[]")) if p]
    if not parts:
        return [default] * length
    nums = [float(p) for p in parts]
    if len(nums) < length:
        nums += [default] * (length - len(nums))
    return nums[:length]


# --------------------------------------------------------------------------- #
# 表面 / 晶格 / 超胞
# --------------------------------------------------------------------------- #
class SurfaceDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        fields = [
            Field("hkl", "Miller 指数 (h k l)", "text", "1 1 1", placeholder="如 1 1 1、1 0 0、1 1 0", tip="切面指数，空格分隔三个整数"),
            Field("thickness", "厚度 (Å)", "float", 10.0, 0.5, 80.0, 0.5, 2, " Å", tip="slab 厚度下限；实际厚度取整数个表面周期 H"),
            Field("vacuum", "真空层 (Å)", "float", 18.0, 0.0, 60.0, 1.0, 2, " Å", tip="slab 上下两端真空层厚度（默认 18 Å；吸附体系要求 c 方向真空 ≥ 15 Å）"),
            Field("top", "Top（晶面周期）", "float", 0.0, -5.0, 5.0, 0.05, 3, tip="顶部切面位置，单位为一个晶面周期 H；控制表面终端"),
            Field("supercell_u", "面内超胞 U", "int", 1, 1, 10, 1, tip="面内 U 方向扩胞倍数"),
            Field("supercell_v", "面内超胞 V", "int", 1, 1, 10, 1, tip="面内 V 方向扩胞倍数"),
            Field("cap_element", "加帽元素", "text", "", placeholder="留空 = 不加帽；如 H", tip="在欠配位表面原子上补加帽子原子（如 H）"),
            Field("cap_faces", "加帽面", "combo", "both", options=[("两面", "both"), ("仅顶面", "top"), ("仅底面", "bottom")]),
            Field("fix_layers", "固定底部层数", "int", 0, 0, 20, 1, tip="固定底部 N 个原子层并写入 Selective dynamics（0 = 不固定）"),
            Field("engine", "表面网格", "combo", "ms", options=[("Material Studio 规则 (ms)", "ms"), ("pymatgen (旧版)", "pymatgen")]),
            Field("termination", "Top 终端", "combo", None, options=[("按 Top 值自动切（不枚举）", None)], tip="点击下方「枚举终端」后可从不同终端中选择"),
        ]
        super().__init__(
            parent, "切晶面（Cleave Surface）",
            "从当前体相结构按 Miller 指数切出表面 slab（新文档）。体相若为惯用胞会自动约化为原胞并换算 Miller 指数。",
            fields, width=500, icon_name="layers",
        )
        self.add_extra_button("枚举终端", self._enumerate_terminations)
        self._mesh_label = QLabel("—")
        self._mesh_label.setWordWrap(True)
        self._mesh_label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11.5px;")
        self.add_widget_row("表面网格预览", self._mesh_label)
        self._enum_key: tuple[Any, ...] | None = None
        if not controller.docs:
            self.set_status("当前没有打开的结构；请先打开体相结构文件。", "warning")
            if self._apply_button:
                self._apply_button.setEnabled(False)
        self.set_on_change(self._on_change)
        self._on_change(self.values())

    def _source_atoms(self):
        return self.controller.resolve_atoms(None)

    @staticmethod
    def _termination_key(values: dict[str, Any]) -> tuple[Any, ...]:
        try:
            thickness = round(float(values.get("thickness") or 0.0), 6)
        except (TypeError, ValueError):
            thickness = 0.0
        try:
            vacuum = round(float(values.get("vacuum") or 0.0), 6)
        except (TypeError, ValueError):
            vacuum = 0.0
        return (
            str(values.get("hkl") or "").strip(), thickness, vacuum, str(values.get("engine") or "ms"),
            str(values.get("cap_element") or "").strip(), str(values.get("cap_faces") or "both"),
        )

    def _on_change(self, values: dict[str, Any]) -> None:
        try:
            atoms = self._source_atoms()
        except Exception:
            return
        # 影响终端枚举的参数发生变化后，旧的终端选项不再有效，重置为「按 Top 值自动切」
        key = self._termination_key(values)
        if self._enum_key is not None and key != self._enum_key:
            self._enum_key = None
            self.replace_field_options("termination", [("按 Top 值自动切（不枚举）", None)], select=0)
        try:
            hkl = surface.parse_hkl(values["hkl"])
            info = surface.mesh_info(atoms, hkl, engine=values["engine"])
            self._mesh_label.setText(
                f"d = {info['d']:.4f} Å，H = {info['H']:.4f} Å，一个周期。\n"
                f"Surface U = ({' '.join(info['u_text'])})，V = ({' '.join(info['v_text'])})，"
                f"|U|={info['length_u']:.3f} Å，|V|={info['length_v']:.3f} Å，γ={info['angle']:.2f}°"
                + (f"（原胞指数 {' '.join(str(v) for v in info.get('hkl_primitive', []))}）" if info.get("hkl_primitive") and list(info.get("hkl_primitive", [])) != list(hkl) else "")
            )
            period = info.get("H") or 0.0
            if period > 0:
                layers = max(1, int(__import__("math").ceil(values["thickness"] / period - 1e-9)))
                self.set_status(f"预计 {layers} 个原子层，实际厚度约 {layers * period:.3f} Å（厚度只决定层数，Top 决定终端）", "info")
        except Exception as exc:  # noqa: BLE001
            self._mesh_label.setText(f"无法计算表面网格：{exc}")

    def _enumerate_terminations(self) -> None:
        try:
            atoms = self._source_atoms()
            values = self.values()
            result = surface.surface_terminations(
                atoms, surface.parse_hkl(values["hkl"]), thickness=float(values["thickness"]),
                vacuum=float(values["vacuum"]), engine=values["engine"],
                cap_element=(values["cap_element"].strip() or None), cap_faces=_cap_faces(values["cap_faces"]),
            )
            items = result.get("terminations") or []
            options: list[tuple[str, Any]] = [("按 Top 值自动切（不枚举）", None)]
            for i, item in enumerate(items):
                stoich = f"×{item['stoichiometry']}" if item.get("stoichiometry") else "非整数倍"
                options.append((f"终端 {i + 1} · top={item['top']:.3f} · {item['termination']} · {item['n_atoms']} 原子 · {stoich}", i))
            self.replace_field_options("termination", options, select=1 if len(options) > 1 else 0)
            self._enum_key = self._termination_key(values)
            self.set_status(f"共找到 {len(items)} 个不同终端（晶面周期 H={result.get('period', 0):.4f} Å；选择后点「应用」）", "success")
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"枚举终端失败：{exc}", "error")

    def _apply(self, values: dict[str, Any]) -> str:
        atoms = self._source_atoms()
        term = values.get("termination")
        doc, result = self.controller.op_cleave(
            atoms, surface.parse_hkl(values["hkl"]),
            thickness=float(values["thickness"]), vacuum=float(values["vacuum"]), top=float(values["top"]),
            supercell=(int(values["supercell_u"]), int(values["supercell_v"])),
            cap_element=(values["cap_element"].strip() or None), cap_faces=_cap_faces(values["cap_faces"]),
            fix_layers=int(values["fix_layers"]), engine=values["engine"],
            all_terminations=term is not None, termination_index=int(term) if term is not None else 0,
        )
        slab = result["slabs"][result["chosen_index"]]
        msg = f"已生成 {doc.title}：{slab['n_atoms']} 原子，厚度 {slab['thickness']:.3f} Å，终端 {slab['termination']}，固定 {slab['fixed']} 个"
        if result.get("auto_top_adjust"):
            adj = result["auto_top_adjust"]
            msg += f"；Top 微调 {adj[0]:.3f}→{adj[1]:.3f} 以保持计量比"
        return msg

    def _on_apply(self) -> None:
        if self._apply_callback is None:
            self._apply_callback = self._apply
        super()._on_apply()


class SupercellDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        super().__init__(
            parent, "构建超胞（Supercell）", "按 a / b / c 方向的整数倍扩胞（作用于当前文档，可撤销）。",
            [Field("a", "a 方向倍数", "int", 2, 1, 30, 1), Field("b", "b 方向倍数", "int", 2, 1, 30, 1),
             Field("c", "c 方向倍数", "int", 1, 1, 30, 1, tip="slab 建模时 c 方向一般保持 1，避免重复真空层")],
            apply_callback=lambda v: controller.op_supercell((v["a"], v["b"], v["c"])), width=400, icon_name="grid",
        )


class LatticeParamsDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        atoms = controller.require_atoms()
        params = structure.lattice_parameters(atoms)
        fields = [
            Field("a", "a (Å)", "text", "", placeholder=f"当前 {params['a']:.4f}"),
            Field("b", "b (Å)", "text", "", placeholder=f"当前 {params['b']:.4f}"),
            Field("c", "c (Å)", "text", "", placeholder=f"当前 {params['c']:.4f}"),
            Field("alpha", "α (°)", "text", "", placeholder=f"当前 {params['alpha']:.3f}"),
            Field("beta", "β (°)", "text", "", placeholder=f"当前 {params['beta']:.3f}"),
            Field("gamma", "γ (°)", "text", "", placeholder=f"当前 {params['gamma']:.3f}"),
            Field("keep_fracs", "保持分数坐标不变", "check", True, tip="勾选：原子随晶格一起变形；不勾：原子笛卡尔位置不变，仅替换晶格"),
        ]
        super().__init__(
            parent, "修改晶格参数", "留空的项沿用当前值。作用于当前文档（可撤销）。", fields, width=420, icon_name="sliders",
        )
        self._log_label = QLabel("")
        self._log_label.setWordWrap(True)
        self._log_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11.5px;")
        self.add_widget_row("预览", self._log_label)
        self._atoms = atoms
        self._params = params
        self.set_on_change(self._preview)
        self._preview(self.values())

    def _preview(self, values: dict[str, Any]) -> None:
        try:
            updated = {}
            for key in ("a", "b", "c", "alpha", "beta", "gamma"):
                text = str(values.get(key) or "").strip()
                updated[key] = float(text) if text else self._params[key]
            vol_ratio = (structure.lattice_from_parameters(**updated) is not None)
            old_v = self._params["volume"]
            from ..core.structure import lattice_from_parameters as lfp
            import numpy as np
            new_v = abs(float(np.linalg.det(lfp(updated["a"], updated["b"], updated["c"], updated["alpha"], updated["beta"], updated["gamma"]))))
            self._log_label.setText(
                f"a={updated['a']:.4f}, b={updated['b']:.4f}, c={updated['c']:.4f} Å；"
                f"α={updated['alpha']:.3f}°, β={updated['beta']:.3f}°, γ={updated['gamma']:.3f}°；体积 ×{new_v / old_v:.4f}"
            )
        except Exception as exc:  # noqa: BLE001
            self._log_label.setText(f"参数无效：{exc}")

    def _apply(self, values: dict[str, Any]) -> str:
        kwargs: dict[str, Any] = {}
        for key in ("a", "b", "c", "alpha", "beta", "gamma"):
            text = str(values.get(key) or "").strip()
            if text:
                kwargs[key] = float(text)
        if not kwargs:
            raise ValueError("请至少填写一个要修改的晶格参数")
        return self.controller.op_modify_lattice(keep_fracs=bool(values["keep_fracs"]), **kwargs)

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class RedefineLatticeDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        fields = [
            Field("matrix", "新晶格矩阵 M", "text", "1 0 0; 0 1 0; 0 0 1", placeholder="每行一个晶格矢量：A; B; C，例如 1 1 0; -1 1 0; 0 0 1",
                  tip="new = M × old：每行是新矢量在旧 a/b/c 下的整数组合，|det M| 为体积/原子数倍数"),
            Field("reorient", "重定义后重新取向", "check", True, tip="旋转到 a 沿 X、b 在 XY 平面的标准取向"),
        ]
        super().__init__(
            parent, "重定义晶格矢量（Redefine Lattice）", "用 3×3 整数矩阵重新定义当前文档的晶格矢量（可撤销）。",
            fields, width=480, icon_name="hexagon",
        )
        self.add_extra_button("Suggest 约化胞", self._suggest)
        self._log_label = QLabel("")
        self._log_label.setWordWrap(True)
        self._log_label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11.5px;")
        self.add_widget_row("新晶格预览", self._log_label)
        self.set_on_change(self._preview)
        self._preview(self.values())

    def _suggest(self) -> None:
        try:
            msg = self.controller.op_suggest_matrix()
            matrix = self.controller.last_suggested_matrix
            self.set_value("matrix", format_matrix(matrix))
            self.set_status("已填入 Niggli 约化胞对应的变换矩阵。", "success")
            self._preview(self.values())
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"Suggest 失败：{exc}", "error")

    def _preview(self, values: dict[str, Any]) -> None:
        try:
            atoms = self.controller.require_atoms()
            matrix = parse_matrix(values["matrix"])
            preview = ops.apply_lattice_matrix(atoms, matrix, max_atoms=50000)
            params = structure.lattice_parameters(preview)
            det = int(round(__import__("numpy").linalg.det(__import__("numpy").array(matrix, dtype=float))))
            self._log_label.setText(
                f"体积倍数 ×{abs(det)}，原子数 {len(atoms)} → {len(preview)}\n"
                f"a={params['a']:.4f}, b={params['b']:.4f}, c={params['c']:.4f} Å；"
                f"α={params['alpha']:.2f}°, β={params['beta']:.2f}°, γ={params['gamma']:.2f}°"
            )
        except Exception as exc:  # noqa: BLE001
            self._log_label.setText(f"矩阵无效：{exc}")

    def _apply(self, values: dict[str, Any]) -> str:
        if not self.controller.docs:
            raise ValueError("当前没有打开的结构文档")
        matrix = parse_matrix(values["matrix"])
        return self.controller.op_redefine_lattice(matrix, reorient=bool(values["reorient"]))

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class FlipVacuumDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        super().__init__(
            parent, "翻转真空层", "分数坐标 x → 1 − x；把真空层/表面翻到另一侧（作用于当前文档，可撤销）。",
            [Field("flip_a", "翻转 a 方向", "check", False), Field("flip_b", "翻转 b 方向", "check", False),
             Field("flip_c", "翻转 c 方向（常用）", "check", True)],
            width=380, icon_name="flip",
        )

    def _apply(self, values: dict[str, Any]) -> str:
        axes = "".join(k[-1] for k in ("flip_a", "flip_b", "flip_c") if values.get(k))
        if not axes:
            raise ValueError("请至少选择一个翻转方向")
        return self.controller.op_flip_vacuum(axes)

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class CenterSlabDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        super().__init__(
            parent, "居中 / 设置真空层", "沿 c 轴把 slab 移到晶胞中央；填写真空层总厚度时同时调整 c 轴长度（保持 slab 厚度不变）。",
            [Field("vacuum", "真空层总厚度 (Å)", "text", "", placeholder="留空 = 仅居中，不改变晶胞长度；如 18")],
            width=420, icon_name="sliders",
        )

    def _apply(self, values: dict[str, Any]) -> str:
        text = str(values.get("vacuum") or "").strip()
        vacuum = float(text) if text else None
        if vacuum is not None and vacuum < 0:
            raise ValueError("真空层不能为负")
        return self.controller.op_center_slab(vacuum)

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


# --------------------------------------------------------------------------- #
# 吸附 / 分子 / 水盒子
# --------------------------------------------------------------------------- #
class AdsorbDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        lib = molecules.library_names()
        fields = [
            Field("species", "吸附物", "combo", "CO", options=lib, editable=True, placeholder="名称/化学式/元素，如 CO、H2O、OH、CH3、C6H6、Pt"),
            Field("atoms_text", "自定义坐标（可选）", "textarea", "", height=54, placeholder="留空按上方名称生成；也可粘贴每行「元素 x y z」，如\nC 0 0 0\nO 0 0 1.15"),
            Field("site", "吸附位点类型", "combo", "ontop", options=[
                ("顶位 ontop", "ontop"), ("桥位 bridge", "bridge"), ("空位 hollow（全部）", "hollow"),
                ("fcc 空位", "fcc"), ("hcp 空位", "hcp"), ("四重空位 hollow4", "hollow4"), ("全部位点 all", "all"),
            ]),
            Field("site_index", "位点序号（1-based）", "int", 1, 1, 999, 1, tip="该类型位点中的第几个（可用「智能体 → 列出 fcc 位点」查看）"),
            Field("height", "吸附高度 (Å)", "float", 2.0, 0.3, 10.0, 0.1, 2, " Å", tip="锚定原子到顶层原子平均平面的法向距离"),
            Field("offset_x", "面内偏移 dx (Å)", "float", 0.0, -10.0, 10.0, 0.1, 2),
            Field("offset_y", "面内偏移 dy (Å)", "float", 0.0, -10.0, 10.0, 0.1, 2),
            Field("rot_x", "旋转 rx (°)", "float", 0.0, -360.0, 360.0, 5.0, 1),
            Field("rot_y", "旋转 ry (°)", "float", 0.0, -360.0, 360.0, 5.0, 1),
            Field("rot_z", "旋转 rz (°)", "float", 0.0, -360.0, 360.0, 5.0, 1),
            Field("orient", "初始取向", "combo", "auto", options=[("自动（CO 竖直 C 朝下 / 水 O 朝下 / 苯平躺）", "auto"), ("保持分子原始取向", "native")]),
            Field("anchor", "锚定元素（可选）", "text", "", placeholder="留空自动；如 CO 用 C、水用 O"),
        ]
        super().__init__(
            parent, "添加吸附物（Adsorbate）",
            "在当前 slab 表面放置分子或原子（作用于当前文档，可撤销）。会先识别高对称位点并强制校验吸附体系约束：a/b ≥ 10 Å（特殊 8–10 Å，不得更小）、真空 ≥ 15 Å、吸附物与周期镜像距离 > 5 Å。",
            fields, width=540, icon_name="molecule",
        )
        self._site_label = QLabel("—")
        self._site_label.setWordWrap(True)
        self._site_label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11.5px;")
        self.add_widget_row("当前表面位点与约束", self._site_label, row=0)
        self.set_on_change(self._on_change)
        self._on_change(self.values())

    def _on_change(self, values: dict[str, Any]) -> None:
        try:
            atoms = self.controller.require_atoms()
            sites_all = self.controller.op_find_sites("all")
            kind = str(values.get("site") or "ontop")
            sites = self.controller.op_find_sites(kind)
            counts: dict[str, int] = {}
            for s in sites_all:
                counts[s["label"]] = counts.get(s["label"], 0) + 1
            summary = "，".join(f"{k}: {v}" for k, v in counts.items()) or "无"
            text = f"全部位点：{summary}。当前类型「{kind}」共 {len(sites)} 个。"
            if sites:
                idx = max(1, int(values.get("site_index") or 1)) - 1
                if 0 <= idx < len(sites):
                    s = sites[idx]
                    text += f" 将使用 #{idx + 1}（{s['label']}，frac=({s['frac'][0]:.3f}, {s['frac'][1]:.3f})）。"
                else:
                    text += f"  ⚠ 序号 {idx + 1} 超出范围。"
            from ..core import adsorb as _adsorb

            bare_fn = getattr(self.controller, "bare_substrate_atoms", None)
            substrate = bare_fn() if callable(bare_fn) else atoms
            checks = _adsorb.surface_adsorption_checks(substrate)
            m = checks["metrics"]
            constraint = (
                f"\n吸附体系约束：a={m['a']:.3f} Å，b={m['b']:.3f} Å，c 方向真空={m['vacuum']:.3f} Å；"
                f"要求 a/b ≥ 10 Å（特殊允许 8–10 Å，<8 Å 不允许）、真空 ≥ 15 Å、吸附物与周期镜像距离 > 5 Å。"
            )
            if not checks["ok"]:
                constraint += "\n❌ 当前表面不可直接吸附：" + "；".join(checks["errors"])
            elif checks["warnings"]:
                constraint += "\n⚠ " + "；".join(checks["warnings"])
            else:
                constraint += "\n✓ 表面 a/b 与真空层满足吸附体系要求（放置后还会检查镜像距离 > 5 Å）。"
            self._site_label.setText(text + constraint)
            self._site_label.setStyleSheet(f"color: {COLORS['danger'] if not checks['ok'] else (COLORS['warning'] if checks['warnings'] else COLORS['text_soft'])}; font-size: 11.5px;")
        except Exception as exc:  # noqa: BLE001
            self._site_label.setText(f"无法识别位点：{exc}")

    def _apply(self, values: dict[str, Any]) -> str:
        species = str(values.get("species") or "").strip() or None
        atoms_text = str(values.get("atoms_text") or "").strip() or None
        if not species and not atoms_text:
            raise ValueError("请填写吸附物名称或自定义坐标")
        info = self.controller.op_add_adsorbate(
            species=species, site=values["site"], site_index=int(values["site_index"]) - 1,
            height=float(values["height"]), offset=[float(values["offset_x"]), float(values["offset_y"])],
            rotation=[float(values["rot_x"]), float(values["rot_y"]), float(values["rot_z"])],
            orient=values["orient"], anchor=(str(values.get("anchor") or "").strip() or None), atoms_text=atoms_text,
        )
        added = ", ".join(str(i + 1) for i in info["added_indices"])
        msg = f"已放置 {info['name']}（{info['formula']}）于 {info['site']['label']} 位点，高度 {info['height']:.2f} Å，新增原子序号 {added}"
        if info.get("warning"):
            msg += f"；提示：{info['warning']}"
        return msg

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class WaterDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        fields = [
            Field("mode", "参数模式", "combo", 1, options=[
                ("模式 1：a / b / c + 密度 → 水分子数", 1),
                ("模式 2：a / b / c + 水分子数 → 密度", 2),
                ("模式 3：a / b + 密度 + 水分子数 → c", 3),
            ]),
            Field("a", "a (Å)", "float", 12.0, 2.0, 50.0, 0.5, 2),
            Field("b", "b (Å)", "float", 12.0, 2.0, 50.0, 0.5, 2),
            Field("c", "c (Å，模式 1/2)", "float", 12.0, 2.0, 50.0, 0.5, 2),
            Field("alpha", "α (°)", "float", 90.0, 1.0, 179.0, 1.0, 1),
            Field("beta", "β (°)", "float", 90.0, 1.0, 179.0, 1.0, 1),
            Field("gamma", "γ (°)", "float", 90.0, 1.0, 179.0, 1.0, 1),
            Field("density", "水密度 (g/cm³，模式 1/3)", "float", 1.0, 0.2, 1.4, 0.05, 3),
            Field("n_water", "水分子数（模式 2/3）", "int", 50, 1, 5000, 10),
            Field("model", "水模型", "combo", "TIP3P", options=[("TIP3P", "TIP3P"), ("SPC", "SPC")]),
            Field("seed", "随机种子", "int", 0, 0, 999999, 1, tip="0 = 每次随机；非 0 可复现"),
        ]
        super().__init__(
            parent, "显式水盒子（Water Box）", "在给定晶胞内均匀铺放水分子（新文档，纯结构生成）。任一模式都会先校验并换算未知量。",
            fields, width=500, icon_name="water",
        )
        self._log_label = QLabel("—")
        self._log_label.setWordWrap(True)
        self._log_label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11.5px;")
        self.add_widget_row("预估", self._log_label)
        self.set_on_change(self._on_change)
        self._on_change(self.values())

    def _on_change(self, values: dict[str, Any]) -> None:
        try:
            mode = int(values["mode"])
            c = None if mode == 3 else float(values["c"])
            comp = wb.compute_unknown(
                mode, float(values["a"]), float(values["b"]), c, float(values["alpha"]), float(values["beta"]),
                float(values["gamma"]), float(values["density"]), int(values["n_water"]),
            )
            self._log_label.setText(
                f"→ {comp['n_water']} 个水分子（{comp['n_water'] * 3} 个原子），密度 {comp['density']:.4f} g/cm³，"
                f"盒子 {comp['a']:.3f} × {comp['b']:.3f} × {comp['c']:.3f} Å，体积 {comp['volume']:.1f} Å³"
            )
        except Exception as exc:  # noqa: BLE001
            self._log_label.setText(f"参数无效：{exc}")

    def _apply(self, values: dict[str, Any]) -> str:
        params = {
            "mode": int(values["mode"]), "a": float(values["a"]), "b": float(values["b"]),
            "c": None if int(values["mode"]) == 3 else float(values["c"]),
            "alpha": float(values["alpha"]), "beta": float(values["beta"]), "gamma": float(values["gamma"]),
            "density": float(values["density"]), "n_water": int(values["n_water"]), "model": values["model"],
            "seed": int(values["seed"]) if int(values["seed"]) > 0 else None,
        }
        doc, summary = self.controller.op_water_box(params)
        msg = f"已生成 {doc.title}：{summary['n_water']} 个水分子（{summary['atom_count']} 原子），密度 {summary['density']:.4f} g/cm³，盒子 {summary['a']:.2f}×{summary['b']:.2f}×{summary['c']:.2f} Å"
        if summary.get("note"):
            msg += f"；{summary['note']}"
        return msg

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


# --------------------------------------------------------------------------- #
# 异质结：直接堆叠
# --------------------------------------------------------------------------- #
class HeteroStackDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        titles = [doc.title for doc in controller.docs]
        layer1 = titles[0] if titles else ""
        layer2 = titles[1] if len(titles) > 1 else ""
        layer3 = NONE_LAYER
        fields = [
            Field("layer1", "第 1 层（底层 / 基底）", "combo", layer1, options=titles, editable=True, placeholder="文档标题，或直接输入结构文件路径"),
            Field("layer2", "第 2 层（中间 / 覆盖层）", "combo", layer2, options=titles, editable=True, placeholder="文档标题，或直接输入结构文件路径"),
            Field("layer3", "第 3 层（可选，顶层）", "combo", layer3, options=[NONE_LAYER] + titles, editable=True, placeholder="留空或选择「（无）」表示只有两层"),
            Field("vacuum", "真空层总和 (Å)", "float", 18.0, 0.0, 60.0, 1.0, 2, " Å"),
            Field("gap", "层间距 (Å)", "float", 2.5, 0.0, 10.0, 0.1, 2, " Å", tip="相邻两层沿 c 轴的垂直间距（按原子最高/最低 z 计算）"),
            Field("strain", "匹配应变", "combo", "average", options=[
                ("各层平均（共同分担应变）", "average"), ("以第 1 层（基底）为准", "substrate"),
                ("以最后一层（覆盖层）为准", "overlayer"), ("不变形（要求面内晶格一致）", "none"),
            ]),
            Field("fix_bottom_layers", "固定底层 slab 的底部层数", "int", 0, 0, 20, 1),
        ]
        super().__init__(
            parent, "构建异质结（直接堆叠）", "选择 2–3 个 slab（自下而上），按面内失配核验结果沿 c 轴堆叠为异质结（新文档）。"
            "各层会先旋转到标准表面取向（c 沿 +Z、a 沿 +X）。", fields, width=560, icon_name="layers",
        )
        self.add_extra_button("核验面内失配", self._check_mismatch)
        self._result_label = QLabel("尚未核验")
        self._result_label.setWordWrap(True)
        self._result_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._result_label.setStyleSheet(f"color: {COLORS['text_soft']}; font-size: 11.5px;")
        self.add_widget_row("失配核验", self._result_label)

    def _resolve_layers(self, values: dict[str, Any]) -> tuple[list[Any], list[str]]:
        sources = [str(values.get(k) or "").strip() for k in ("layer1", "layer2", "layer3")]
        sources = [s for s in sources if s and s != NONE_LAYER]
        if len(sources) < 2:
            raise ValueError("至少需要 2 层（第 1 层与第 2 层）")
        layers = [self.controller.resolve_atoms(s) for s in sources]
        labels = [self.controller.resolve_source_label(s) for s in sources]
        return layers, labels

    def _check_mismatch(self) -> None:
        try:
            layers, labels = self._resolve_layers(self.values())
            reports, ref = hetero.analyze_stack(layers, strain=self.values()["strain"])
            lines = [f"参考晶格（{self.values()['strain']}）：a={ref['a']:.4f} Å，b={ref['b']:.4f} Å，γ={ref['gamma']:.2f}°"]
            for r in reports:
                lines.append(
                    f"  第 {r['index']} 层 {labels[r['index'] - 1]}：a={r['a']:.4f}, b={r['b']:.4f}, γ={r['gamma']:.2f}°, "
                    f"εa={r['strain_a']:+.2%}, εb={r['strain_b']:+.2%}, Δγ={r['dgamma']:+.2f}°, {r['atoms']} 原子"
                )
            warn = [r for r in reports if r["eps_max"] > 0.05 or abs(r["dgamma"]) > 5.0]
            if warn:
                lines.append("⚠ 部分层面内失配 > 5% 或 Δγ > 5°，建议改用「晶格匹配（UP/DN）」搜索低失配旋转超胞。")
            self._result_label.setText("\n".join(lines))
            self._result_label.setStyleSheet(f"color: {COLORS['success'] if not warn else COLORS['warning']}; font-size: 11.5px;")
        except Exception as exc:  # noqa: BLE001
            self._result_label.setText(f"❌ {exc}")
            self._result_label.setStyleSheet(f"color: {COLORS['danger']}; font-size: 11.5px;")

    def _apply(self, values: dict[str, Any]) -> str:
        layers, labels = self._resolve_layers(values)
        doc, info = self.controller.op_hetero_stack(
            layers, labels, vacuum=float(values["vacuum"]), gap=float(values["gap"]), strain=str(values["strain"]),
            fix_bottom_layers=int(values["fix_bottom_layers"]),
        )
        msg = f"已构建 {doc.title}：{info['n_atoms']} 原子，c={info['c_length']:.3f} Å，参考晶格 a={info['reference']['a']:.3f}, b={info['reference']['b']:.3f}, γ={info['reference']['gamma']:.1f}°"
        if info.get("warnings"):
            msg += "；" + info["warnings"][0]
        return msg

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


# --------------------------------------------------------------------------- #
# 异质结：晶格匹配（UP/DN 晶格矢量遍历 + 选旋转 + 构建）
# --------------------------------------------------------------------------- #
class LatticeMatchDialog(SheetDialog):
    def __init__(self, controller, parent=None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.setWindowTitle("晶格匹配与异质结构建（UP / DN 晶格矢量遍历）")
        self.setMinimumWidth(980)
        self.resize(1040, 780)
        self._matches: list[dict[str, Any]] = []
        self._up_atoms = None
        self._dn_atoms = None
        self._up_label = ""
        self._dn_label = ""
        titles = [doc.title for doc in controller.docs]

        root = self.root
        root.setSpacing(10)

        header_widget = DragArea(self)
        header = QHBoxLayout(header_widget)
        header.setContentsMargins(0, 0, 0, 0)
        header.setSpacing(10)
        badge = QLabel()
        badge.setPixmap(icons.pixmap("layers", COLORS["accent_hover"], 22))
        badge.setFixedSize(38, 38)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setStyleSheet(f"background: {COLORS['accent_soft']}; border-radius: 12px;")
        header.addWidget(badge)
        titles_box = QVBoxLayout()
        t1 = QLabel("晶格匹配与异质结构建")
        t1.setObjectName("DialogTitle")
        t2 = QLabel("遍历 UP（下层）/ DN（上层）各自的面内晶格矢量组合（k 范围内所有整数线性组合），按长度/夹角过滤后两两配对，"
                    "返回长度失配率与角度差达标的候选（按总原子数升序）。选中一条后自动求旋转角、施加共格应变并堆叠。")
        t2.setObjectName("DialogDesc")
        t2.setWordWrap(True)
        titles_box.addWidget(t1)
        titles_box.addWidget(t2)
        header.addLayout(titles_box, 1)
        make_passthrough(badge, t1, t2)
        root.addWidget(header_widget)

        # 来源与参数
        body = QFrame()
        body.setObjectName("DialogBody")
        body_layout = QVBoxLayout(body)
        body_layout.setContentsMargins(14, 12, 14, 12)
        body_layout.setSpacing(8)

        row_src = QHBoxLayout()
        row_src.addWidget(QLabel("UP（下层）"))
        self.up_combo = QComboBox()
        self.up_combo.setEditable(True)
        self.up_combo.addItems(titles)
        if titles:
            self.up_combo.setCurrentText(titles[0])
        self.up_combo.setMinimumWidth(200)
        row_src.addWidget(self.up_combo, 1)
        row_src.addSpacing(10)
        row_src.addWidget(QLabel("DN（上层）"))
        self.dn_combo = QComboBox()
        self.dn_combo.setEditable(True)
        self.dn_combo.addItems(titles)
        if len(titles) > 1:
            self.dn_combo.setCurrentText(titles[1])
        self.dn_combo.setMinimumWidth(200)
        row_src.addWidget(self.dn_combo, 1)
        body_layout.addLayout(row_src)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(6)
        self.k_spin = QSpinBox(); self.k_spin.setRange(1, 9); self.k_spin.setValue(4)
        self.max_len = QDoubleSpinBox(); self.max_len.setRange(3, 40); self.max_len.setDecimals(2); self.max_len.setValue(12.0); self.max_len.setSuffix(" Å"); self.max_len.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.length_tol = QDoubleSpinBox(); self.length_tol.setRange(0.001, 0.30); self.length_tol.setDecimals(3); self.length_tol.setSingleStep(0.01); self.length_tol.setValue(0.05); self.length_tol.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.angle_tol = QDoubleSpinBox(); self.angle_tol.setRange(0.1, 30); self.angle_tol.setDecimals(2); self.angle_tol.setValue(5.0); self.angle_tol.setSuffix(" °"); self.angle_tol.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.angle_min = QDoubleSpinBox(); self.angle_min.setRange(1, 90); self.angle_min.setDecimals(1); self.angle_min.setValue(25.0); self.angle_min.setSuffix(" °"); self.angle_min.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.angle_max = QDoubleSpinBox(); self.angle_max.setRange(91, 179); self.angle_max.setDecimals(1); self.angle_max.setValue(155.0); self.angle_max.setSuffix(" °"); self.angle_max.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.max_results = QSpinBox(); self.max_results.setRange(5, 4000); self.max_results.setValue(50)
        specs = [
            ("遍历深度 k（系数范围 −k…k−1）", self.k_spin, "k 越大候选越多、越慢（k=4 通常足够，k=7 最全）"),
            ("最大晶格长度", self.max_len, "候选面内矢量长度需小于该值"),
            ("长度失配率上限", self.length_tol, "|a1−a2|/(a1+a2) 与 b 方向均需小于该值（0.05 = 5%）"),
            ("角度失配上限", self.angle_tol, "|γ_up − γ_dn| 需小于该值"),
            ("夹角下限", self.angle_min, "晶格矢量夹角范围（°）"),
            ("夹角上限", self.angle_max, None),
            ("最多返回条数", self.max_results, None),
        ]
        for idx, (label, widget, tip) in enumerate(specs):
            row, col = divmod(idx, 2)
            lbl = QLabel(label)
            if tip:
                lbl.setToolTip(tip); widget.setToolTip(tip)
            grid.addWidget(lbl, row * 2, col * 2)
            grid.addWidget(widget, row * 2, col * 2 + 1)
            grid.setColumnStretch(col * 2 + 1, 1)
        body_layout.addLayout(grid)

        run_row = QHBoxLayout()
        self.run_btn = QPushButton("开始遍历匹配")
        self.run_btn.setProperty("variant", "primary")
        self.run_btn.setIcon(icons.icon("search", "#FFFFFF", 15))
        self.run_btn.clicked.connect(self._run_match)
        run_row.addWidget(self.run_btn)
        self.status_label = QLabel("就绪：选择 UP / DN 后点击「开始遍历匹配」。")
        self.status_label.setObjectName("Hint")
        self.status_label.setWordWrap(True)
        run_row.addWidget(self.status_label, 1)
        body_layout.addLayout(run_row)

        self.table = QTableWidget(0, 13)
        self.table.setHorizontalHeaderLabels(["#", "总原子", "UP 矩阵", "DN 矩阵", "a (Å)", "b (Å)", "γ (°)", "εa", "εb", "Δγ (°)", "twist (°)", "UP 原子", "DN 原子"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        self.table.setMinimumHeight(240)
        body_layout.addWidget(self.table, 1)

        build_row = QGridLayout()
        build_row.setHorizontalSpacing(8)
        build_row.setVerticalSpacing(6)
        self.strain_combo = QComboBox()
        self.strain_combo.addItem("各层平均（共同应变到平均晶格）", "average")
        self.strain_combo.addItem("以 UP 旋转后超胞为准（substrate）", "substrate")
        self.strain_combo.addItem("以 DN 旋转后超胞为准（overlayer）", "overlayer")
        self.gap_spin = QDoubleSpinBox(); self.gap_spin.setRange(0, 10); self.gap_spin.setValue(2.5); self.gap_spin.setDecimals(2); self.gap_spin.setSuffix(" Å"); self.gap_spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.vac_spin = QDoubleSpinBox(); self.vac_spin.setRange(0, 60); self.vac_spin.setValue(18.0); self.vac_spin.setDecimals(1); self.vac_spin.setSuffix(" Å"); self.vac_spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.shift_x = QDoubleSpinBox(); self.shift_x.setRange(-1, 1); self.shift_x.setSingleStep(0.1); self.shift_x.setDecimals(3); self.shift_x.setValue(0.0); self.shift_x.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.shift_y = QDoubleSpinBox(); self.shift_y.setRange(-1, 1); self.shift_y.setSingleStep(0.1); self.shift_y.setDecimals(3); self.shift_y.setValue(0.0); self.shift_y.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        self.fix_spin = QSpinBox(); self.fix_spin.setRange(0, 20); self.fix_spin.setValue(0)
        items = [("共格应变", self.strain_combo), ("层间距", self.gap_spin), ("真空层总和", self.vac_spin),
                 ("DN 分数平移 sx", self.shift_x), ("DN 分数平移 sy", self.shift_y), ("固定底层原子层数", self.fix_spin)]
        for idx, (label, widget) in enumerate(items):
            row, col = divmod(idx, 3)
            build_row.addWidget(QLabel(label), row * 2, col)
            build_row.addWidget(widget, row * 2 + 1, col)
            build_row.setColumnStretch(col, 1)
        body_layout.addLayout(build_row)

        bottom = QHBoxLayout()
        self.preview_label = QLabel("选中一行查看旋转角 / 应变信息")
        self.preview_label.setObjectName("Hint")
        self.preview_label.setWordWrap(True)
        bottom.addWidget(self.preview_label, 1)
        self.build_btn = QPushButton("用选中匹配构建异质结")
        self.build_btn.setProperty("variant", "primary")
        self.build_btn.setEnabled(False)
        self.build_btn.clicked.connect(self._build)
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(self.close)
        bottom.addWidget(self.build_btn)
        bottom.addWidget(close_btn)
        body_layout.addLayout(bottom)
        root.addWidget(body, 1)

        if len(titles) < 2:
            self.status_label.setText("提示：请在主窗口打开 2 个 slab 文档（或在下拉框 / 文本框直接输入结构文件路径）。")

    def _set_status(self, text: str, kind: str = "info") -> None:
        color = {"success": COLORS["success"], "error": COLORS["danger"], "warning": COLORS["warning"]}.get(kind, COLORS["muted"])
        self.status_label.setStyleSheet(f"color: {color};")
        self.status_label.setText(text)

    def _run_match(self) -> None:
        try:
            up_src = self.up_combo.currentText().strip()
            dn_src = self.dn_combo.currentText().strip()
            if not up_src or not dn_src:
                raise ValueError("请填写 UP 与 DN 的来源（文档标题或结构文件路径）")
            up_atoms = self.controller.resolve_atoms(up_src)
            dn_atoms = self.controller.resolve_atoms(dn_src)
            self._up_atoms, self._dn_atoms = up_atoms, dn_atoms
            self._up_label, self._dn_label = self.controller.resolve_source_label(up_src), self.controller.resolve_source_label(dn_src)
            params = {
                "k": int(self.k_spin.value()), "max_length": float(self.max_len.value()),
                "length_tol": float(self.length_tol.value()), "angle_tol": float(self.angle_tol.value()),
                "angle_min": float(self.angle_min.value()), "angle_max": float(self.angle_max.value()),
                "max_results": int(self.max_results.value()),
            }
            self.run_btn.setEnabled(False)
            self._set_status("正在遍历 UP / DN 晶格矢量并配对，请稍候…", "info")
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            QApplication.processEvents()
            try:
                result = self.controller.op_lattice_match(up_atoms, dn_atoms, params, up_source=self._up_label, dn_source=self._dn_label)
            finally:
                QApplication.restoreOverrideCursor()
                self.run_btn.setEnabled(True)
            self._matches = result["matches"]
            self._fill_table()
            total = result["total"]
            if not self._matches:
                self._set_status("没有满足条件的匹配：可放宽长度失配 / 角度失配 / 最大长度，或增大 k。", "warning")
            else:
                extra = "（结果过多，仅保留前若干条）" if result.get("truncated") else ""
                self._set_status(
                    f"完成：共 {total} 条匹配，显示前 {len(self._matches)} 条；UP a={result['up']['a']:.4f}, b={result['up']['b']:.4f}, γ={result['up']['gamma']:.2f}°；"
                    f"DN a={result['dn']['a']:.4f}, b={result['dn']['b']:.4f}, γ={result['dn']['gamma']:.2f}°；耗时 {result['elapsed']:.2f} s。{extra}", "success",
                )
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"❌ {exc}", "error")

    def _fill_table(self) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(self._matches))
        for row, m in enumerate(self._matches):
            um = f"[[{m['up_matrix'][0][0]}, {m['up_matrix'][0][1]}], [{m['up_matrix'][1][0]}, {m['up_matrix'][1][1]}]]"
            dm = f"[[{m['dn_matrix'][0][0]}, {m['dn_matrix'][0][1]}], [{m['dn_matrix'][1][0]}, {m['dn_matrix'][1][1]}]]"
            values = [
                str(m["index"]), str(m["n_atoms"]), um, dm,
                f"{m['mean_a']:.4f}", f"{m['mean_b']:.4f}", f"{m['mean_gamma']:.3f}",
                f"{m['rate_a']:.2%}", f"{m['rate_b']:.2%}", f"{m['delta_gamma']:.3f}",
                f"{m['twist_deg']:.2f}", f"{m['up_cells']}×{self._unit('up')}", f"{m['dn_cells']}×{self._unit('dn')}",
            ]
            for col, text in enumerate(values):
                item = QTableWidgetItem(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 0:
                    item.setData(Qt.ItemDataRole.UserRole, m["index"])
                self.table.setItem(row, col, item)
        self.table.blockSignals(False)
        if self._matches:
            self.table.selectRow(0)
            self._on_row_selected()
        else:
            self.build_btn.setEnabled(False)
            self.preview_label.setText("没有匹配结果")

    def _unit(self, key: str) -> str:
        atoms = self._up_atoms if key == "up" else self._dn_atoms
        return str(len(atoms)) if atoms is not None else "?"

    def _selected_index(self) -> int | None:
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        row = rows[0].row()
        item = self.table.item(row, 0)
        if item is None:
            return None
        return int(item.data(Qt.ItemDataRole.UserRole)) - 1

    def _on_row_selected(self) -> None:
        idx = self._selected_index()
        if idx is None or not (0 <= idx < len(self._matches)):
            self.build_btn.setEnabled(False)
            return
        m = self._matches[idx]
        self.build_btn.setEnabled(True)
        self.preview_label.setText(
            f"选中 #{m['index']}：UP 矩阵 {m['up_matrix']}（{m['up_cells']} 倍胞），DN 矩阵 {m['dn_matrix']}（{m['dn_cells']} 倍胞）；"
            f"匹配晶格 a={m['mean_a']:.4f}, b={m['mean_b']:.4f}, γ={m['mean_gamma']:.2f}°；"
            f"εa={m['rate_a']:.2%}, εb={m['rate_b']:.2%}, Δγ={m['delta_gamma']:.2f}°；预计 DN 相对 UP 旋转 twist≈{m['twist_deg']:.2f}°；总原子 {m['n_atoms']}。"
        )

    def _build(self) -> None:
        idx = self._selected_index()
        if idx is None or not (0 <= idx < len(self._matches)):
            self._set_status("请先在表格中选中一条匹配结果", "warning")
            return
        if self._up_atoms is None or self._dn_atoms is None:
            self._set_status("请先点击「开始遍历匹配」", "warning")
            return
        match = self._matches[idx]
        try:
            self.build_btn.setEnabled(False)
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            QApplication.processEvents()
            try:
                doc, info = self.controller.op_hetero_from_match(
                    self._up_atoms, self._dn_atoms, match=match, gap=float(self.gap_spin.value()),
                    vacuum=float(self.vac_spin.value()), strain=self.strain_combo.currentData(),
                    shift=(float(self.shift_x.value()), float(self.shift_y.value())),
                    fix_bottom_layers=int(self.fix_spin.value()), up_label=self._up_label, dn_label=self._dn_label,
                )
            finally:
                QApplication.restoreOverrideCursor()
            self._set_status(
                f"✅ 已构建 {doc.title}：{info['n_atoms']} 原子（UP {info['up_atoms']} + DN {info['dn_atoms']}），"
                f"共格晶格 a={info['target']['a']:.4f}, b={info['target']['b']:.4f}, γ={info['target']['gamma']:.2f}°, c={info['c_length']:.2f} Å；"
                f"UP 旋转 {info['up_rotation_deg']:.2f}°，DN 旋转 {info['dn_rotation_deg']:.2f}°（相对 twist {info['twist_deg']:.2f}°）；"
                f"共格应变 UP {info['up_strain_eps']:.2%}, DN {info['dn_strain_eps']:.2%}。"
                + ("  ⚠ " + info["warnings"][0] if info.get("warnings") else ""), "success",
            )
        except Exception as exc:  # noqa: BLE001
            self._set_status(f"❌ 构建失败：{exc}", "error")
        finally:
            self.build_btn.setEnabled(True)


# --------------------------------------------------------------------------- #
# NEB 插点
# --------------------------------------------------------------------------- #
class NebDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        titles = [doc.title for doc in controller.docs]
        initial = titles[-2] if len(titles) >= 2 else (titles[0] if titles else "")
        final = titles[-1] if titles else ""
        fields = [
            Field("initial", "初态（IS）", "combo", initial, options=titles, editable=True, placeholder="文档标题或结构文件路径"),
            Field("final", "末态（FS）", "combo", final, options=titles, editable=True, placeholder="文档标题或结构文件路径"),
            Field("nimages", "中间插点数", "int", 4, 1, 64, 1, tip="总帧数 = 插点数 + 2（含初末态）"),
            Field("method", "插值方法", "combo", "idpp", options=[("IDPP（pymatgen IDPPSolver，推荐）", "idpp"), ("线性插值（最小镜像）", "linear")]),
            Field("write_dir", "同时写出图像目录（可选）", "text", "", placeholder="留空不写出；auto / NEB_images / 其它目录名"),
        ]
        super().__init__(
            parent, "NEB 插点（过渡态初始路径）", "在初态与末态之间插值生成 NEB images（新文档，可在 3D 视图逐帧播放）。要求原子数相同、组成一致且原子可按元素对应。",
            fields, width=540, icon_name="transition", apply_text="生成插点",
        )

    def _apply(self, values: dict[str, Any]) -> str:
        initial_src = str(values.get("initial") or "").strip() or None
        final_src = str(values.get("final") or "").strip() or None
        if not final_src:
            raise ValueError("请填写末态来源")
        final_atoms = self.controller.resolve_atoms(final_src)
        if initial_src is None:
            if len(self.controller.docs) < 2:
                raise ValueError("请填写初态来源")
            initial_atoms = self.controller.docs[-2].atoms
            initial_label = self.controller.docs[-2].title
        else:
            initial_atoms = self.controller.resolve_atoms(initial_src)
            initial_label = self.controller.resolve_source_label(initial_src)
        write_dir = str(values.get("write_dir") or "").strip() or None
        doc, result = self.controller.op_neb(
            initial_atoms, final_atoms, nimages=int(values["nimages"]), method=str(values["method"]),
            write_dir=write_dir, initial_label=initial_label, final_label=self.controller.resolve_source_label(final_src),
        )
        msg = f"已生成 {doc.title}：{len(result['frames'])} 帧（{result['nimages']} 个中间态），方法 {result['method']}"
        if result.get("note"):
            msg += f"；{result['note']}"
        if result.get("written"):
            msg += f"；已写出 {len(result['written'])} 个 POSCAR"
        return msg

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


# --------------------------------------------------------------------------- #
# 原子编辑 / 固定 / 切分 / 选择 / 变换
# --------------------------------------------------------------------------- #
class AddAtomDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        fields = [
            Field("symbol", "元素符号", "text", "H", placeholder="如 H、O、Pt"),
            Field("coord", "坐标类型", "combo", "cart", options=[("笛卡尔坐标 (Å)", "cart"), ("分数坐标", "frac")]),
            Field("x", "x", "float", 0.0, -1e4, 1e4, 0.1, 4),
            Field("y", "y", "float", 0.0, -1e4, 1e4, 0.1, 4),
            Field("z", "z", "float", 15.0, -1e4, 1e4, 0.1, 4),
        ]
        super().__init__(parent, "添加原子", "在当前文档中添加一个原子（新原子默认自由 T T T）。", fields, width=400, icon_name="plus")

    def _apply(self, values: dict[str, Any]) -> str:
        index, msg = self.controller.op_add_atom(str(values["symbol"]).strip(), [float(values["x"]), float(values["y"]), float(values["z"])], frac=values["coord"] == "frac")
        return msg

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class ModifyAtomsDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        fields = [
            Field("new_element", "替换元素（可选）", "text", "", placeholder="留空不改元素；如 N、Pt"),
            Field("position", "设置坐标（可选）", "text", "", placeholder="仅单个原子：x y z"),
            Field("dx", "相对平移 dx (Å)", "float", 0.0, -100.0, 100.0, 0.1, 3),
            Field("dy", "相对平移 dy (Å)", "float", 0.0, -100.0, 100.0, 0.1, 3),
            Field("dz", "相对平移 dz (Å)", "float", 0.0, -100.0, 100.0, 0.1, 3),
            Field("frac", "坐标为分数坐标", "check", False),
        ]
        super().__init__(parent, "修改原子 / 元素", "按条件选中原子后替换元素、设置坐标或平移（可撤销）。", fields, width=500, icon_name="pencil")
        self.selector = SelectorPanel(self)
        self.add_widget_row("选择条件", self.selector)

    def _apply(self, values: dict[str, Any]) -> str:
        atoms = self.controller.require_atoms()
        spec = self.selector.spec()
        if not spec or all(k == "invert" for k in spec):
            raise ValueError("请设置选择条件（序号 / 元素 / 高度 / 原子层 / 固定状态）")
        idx = structure.select_indices(atoms, spec)
        if not idx:
            raise ValueError("没有满足条件的原子")
        new_element = str(values.get("new_element") or "").strip() or None
        pos_text = str(values.get("position") or "").strip()
        delta = None
        if any(abs(float(values[k])) > 1e-12 for k in ("dx", "dy", "dz")):
            delta = [float(values["dx"]), float(values["dy"]), float(values["dz"])]
        position = _parse_vec_text(pos_text) if pos_text else None
        if new_element is None and position is None and delta is None:
            raise ValueError("请填写要修改的内容（替换元素 / 设置坐标 / dx,dy,dz）")
        if position is not None and len(idx) != 1:
            raise ValueError(f"「设置坐标」只能用于单个原子，当前条件选中了 {len(idx)} 个原子")
        return self.controller.op_modify_atoms(idx, element=new_element, position=position, delta=delta, frac=bool(values["frac"]))

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class DeleteAtomsDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        super().__init__(parent, "删除原子", "删除满足条件的原子（可撤销）。例如序号 3-5，或元素 H，或 z 高于某值。", [], width=500, icon_name="trash", apply_text="删除")
        self.selector = SelectorPanel(self)
        self.add_widget_row("删除条件", self.selector)
        self._count_label = QLabel("尚未指定条件")
        self._count_label.setObjectName("Hint")
        self.add_widget_row("匹配原子", self._count_label)
        self.selector.changed.connect(self._update_count)

    def _update_count(self) -> None:
        try:
            atoms = self.controller.require_atoms()
            spec = self.selector.spec()
            if not spec or all(k == "invert" for k in spec):
                self._count_label.setText("尚未指定条件")
                return
            idx = structure.select_indices(atoms, spec)
            self._count_label.setText(f"将删除 {len(idx)} / {len(atoms)} 个原子")
        except Exception as exc:  # noqa: BLE001
            self._count_label.setText(str(exc))

    def _apply(self, values: dict[str, Any]) -> str:
        atoms = self.controller.require_atoms()
        spec = self.selector.spec()
        if not spec or all(k == "invert" for k in spec):
            raise ValueError("请指定删除条件")
        idx = structure.select_indices(atoms, spec)
        if not idx:
            raise ValueError("没有满足条件的原子")
        if len(idx) >= len(atoms):
            raise ValueError("该条件会删除全部原子，已取消")
        return self.controller.op_delete_atoms(idx)

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class SelectDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        super().__init__(parent, "选择原子", "按条件高亮选中原子（3D 视图与原子表同步）。无条件时选中全部原子。", [], width=500, icon_name="eye", apply_text="选中")
        self.selector = SelectorPanel(self)
        self.add_widget_row("选择条件", self.selector)

    def _apply(self, values: dict[str, Any]) -> str:
        atoms = self.controller.require_atoms()
        idx = structure.select_indices(atoms, self.selector.spec())
        self.controller.op_select(idx)
        return f"已选中 {len(idx)} 个原子"

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class FixDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        fields = [
            Field("mode", "固定方式", "combo", "bottom", options=[
                ("按原子层：固定底部 N 层", "bottom"), ("按原子层：固定顶部 N 层", "top"), ("按下方选择条件", "criteria"),
            ]),
            Field("layers", "层数 N", "int", 2, 1, 30, 1),
        ]
        super().__init__(parent, "固定 / 取消固定原子", "固定原子在 POSCAR 中写入 Selective dynamics 的 F F F，并在 3D 视图中以蓝色线框高亮。", fields, width=520, icon_name="pin", apply_text="固定原子")
        self.selector = SelectorPanel(self)
        self.add_widget_row("选择条件（方式=按条件时）", self.selector)
        self.add_extra_button("取消固定（按条件）", self._unfix_criteria)
        self.add_extra_button("取消全部固定", self._unfix_all, variant="danger")

    def _apply(self, values: dict[str, Any]) -> str:
        mode = values["mode"]
        if mode in ("bottom", "top"):
            count = self.controller.op_fix({"layers": int(values["layers"]), "side": mode}, fixed=True)
        else:
            spec = self.selector.spec()
            if not spec or all(k == "invert" for k in spec):
                raise ValueError("请设置选择条件，或改用按原子层固定")
            count = self.controller.op_fix(spec, fixed=True)
        return f"已固定 {count} 个原子（F F F）"

    def _unfix_criteria(self) -> None:
        try:
            spec = self.selector.spec()
            if not spec or all(k == "invert" for k in spec):
                raise ValueError("请先设置选择条件")
            count = self.controller.op_fix(spec, fixed=False)
            self.set_status(f"已取消固定 {count} 个原子（恢复 T T T）", "success")
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"❌ {exc}", "error")

    def _unfix_all(self) -> None:
        try:
            count = self.controller.op_unfix(None)
            self.set_status(f"已取消全部固定：{count} 个原子恢复自由（T T T）", "success")
        except Exception as exc:  # noqa: BLE001
            self.set_status(f"❌ {exc}", "error")

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class SplitDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        fields = [
            Field("mode", "切分模式", "combo", "fixed", options=[
                ("按固定 / 自由（T/F）→ A_fixed / B_free / AB_all", "fixed"),
                ("按原子层切分", "layers"), ("按成键片段（连通分量）", "fragments"),
                ("按元素切分", "species"), ("选中原子 / 其余原子", "indices"),
            ]),
            Field("parts", "按层切分份数", "int", 2, 2, 30, 1),
            Field("cuts", "按 z 高度分割点（可选）", "text", "", placeholder="如 8, 12（留空则按份数均分）"),
            Field("mult", "成键判断倍数（片段）", "float", 1.15, 0.6, 2.0, 0.05, 2),
            Field("save", "同时写出到 workspace/split/ 目录", "check", False),
        ]
        super().__init__(parent, "切分原子（Split）", "把当前文档切成多个新文档。差分电荷常用「按固定/自由」切成 A（固定）、B（自由）、AB（全部）。",
                         fields, width=540, icon_name="scissors", apply_text="切分")
        self.selector = SelectorPanel(self)
        self.add_widget_row("选中原子（仅 indices 模式）", self.selector)

    def _apply(self, values: dict[str, Any]) -> str:
        atoms = self.controller.require_atoms()
        mode = values["mode"]
        params: dict[str, Any] = {"mult": float(values["mult"])}
        if mode == "layers":
            params["parts"] = int(values["parts"])
            cuts_text = str(values.get("cuts") or "").strip()
            if cuts_text:
                params["cuts"] = [float(v) for v in re.split(r"[,，\s]+", cuts_text) if v]
        elif mode == "indices":
            spec = self.selector.spec()
            if not spec or all(k == "invert" for k in spec):
                raise ValueError("indices 模式需要设置选择条件")
            params["indices"] = structure.select_indices(atoms, spec)
        parts = self.controller.op_split(mode, params, save=bool(values["save"]))
        lines = [f"已切分为 {len(parts)} 个新文档："]
        for part in parts:
            lines.append(f"• {part['title']} — {part['note']}")
        return "\n".join(lines)

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class TranslateDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        fields = [
            Field("mode", "平移方式", "combo", "vector", options=[("向量 dx dy dz", "vector"), ("沿轴 方向 + 距离", "axis")]),
            Field("axis", "方向（沿轴模式）", "combo", "z", options=["x", "y", "z", "a", "b", "c"]),
            Field("distance", "距离 (Å)", "float", 0.0, -100.0, 100.0, 0.5, 3),
            Field("vx", "dx", "float", 0.0, -100.0, 100.0, 0.5, 3),
            Field("vy", "dy", "float", 0.0, -100.0, 100.0, 0.5, 3),
            Field("vz", "dz", "float", 0.0, -100.0, 100.0, 0.5, 3),
            Field("frac", "向量/距离为分数坐标", "check", False, tip="沿轴模式下勾选后距离单位为分数坐标"),
            Field("wrap", "平移后折回晶胞", "check", False),
        ]
        super().__init__(parent, "平移结构 / 原子", "平移整个结构或满足选择条件的原子（作用于当前文档，可撤销）。", fields, width=520, icon_name="move")
        self.selector = SelectorPanel(self)
        self.add_widget_row("仅平移选中原子（可选）", self.selector)

    def _apply(self, values: dict[str, Any]) -> str:
        atoms = self.controller.require_atoms()
        idx = structure.select_indices(atoms, self.selector.spec()) if self.selector.has_any() else None
        frac = bool(values["frac"])
        if values["mode"] == "axis":
            return self.controller.op_translate(axis=values["axis"], distance=float(values["distance"]), frac=frac, indices=idx, wrap=bool(values["wrap"]))
        return self.controller.op_translate(vector=[float(values["vx"]), float(values["vy"]), float(values["vz"])], frac=frac, indices=idx, wrap=bool(values["wrap"]))

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()


class RotateDialog(FormDialog):
    def __init__(self, controller, parent=None) -> None:
        self.controller = controller
        fields = [
            Field("angle", "旋转角度 (°)", "float", 30.0, -360.0, 360.0, 5.0, 2, " °"),
            Field("axis", "旋转轴", "text", "z", placeholder="x / y / z / a / b / c 或向量 'u v w'"),
            Field("center", "旋转中心", "text", "", placeholder="留空默认；或 cell（晶胞中心）/ centroid / origin / x y z"),
            Field("rotate_cell", "晶胞处理", "combo", "auto", options=[("自动（整体旋转时同时转晶胞；只转选中原子时不转晶胞）", "auto"), ("同时旋转晶胞", "yes"), ("只转原子不转晶胞", "no")]),
        ]
        super().__init__(parent, "旋转结构 / 原子", "绕指定轴旋转。不设置选择条件时旋转整个结构（默认绕原点并同步旋转晶胞）；设置条件后只旋转选中原子（默认绕其质心）。",
                         fields, width=560, icon_name="rotate", apply_text="旋转")
        self.selector = SelectorPanel(self)
        self.add_widget_row("仅旋转选中原子（可选）", self.selector)

    def _apply(self, values: dict[str, Any]) -> str:
        atoms = self.controller.require_atoms()
        idx = structure.select_indices(atoms, self.selector.spec()) if self.selector.has_any() else None
        axis_text = str(values.get("axis") or "z").strip().lower()
        if axis_text in ("x", "y", "z", "a", "b", "c"):
            axis: Any = axis_text
        else:
            axis = _parse_vec_text(axis_text)
        center_text = str(values.get("center") or "").strip()
        center: Any = None
        if center_text:
            if center_text.lower() in ("cell", "center", "cell_center", "centroid", "origin"):
                center = center_text.lower()
            else:
                center = _parse_vec_text(center_text)
        mode = values["rotate_cell"]
        rotate_cell = None if mode == "auto" else (mode == "yes")
        return self.controller.op_rotate(float(values["angle"]), axis=axis, center=center, indices=idx, rotate_cell=rotate_cell)

    def _on_apply(self) -> None:
        self._apply_callback = self._apply
        super()._on_apply()

# --------------------------------------------------------------------------- #
# 生成分子：已改为 MK-MOLE 风格流式界面（app/gui/molecule_dialog.py），此处覆盖旧类名以保持引用兼容
# --------------------------------------------------------------------------- #
from .molecule_dialog import MoleculeGenDialog as MoleculeDialog  # noqa: E402,F401
