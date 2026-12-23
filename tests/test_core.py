"""核心建模算法单元测试：python -m unittest discover -s tests -v"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ase import Atoms  # noqa: E402
from ase.build import bulk  # noqa: E402

from app.core import adsorb, audit, hetero, io, molecules, neb, ops, structure, surface, water  # noqa: E402
from app.core.io import atoms_to_poscar, fixed_mask, parse_poscar_text  # noqa: E402
from app.agent import path_agent  # noqa: E402


def cu_bulk(cubic: bool = True):
    return bulk("Cu", "fcc", a=3.615, cubic=cubic)


class TestIO(unittest.TestCase):
    def test_poscar_roundtrip_with_fixed(self):
        cu = cu_bulk()
        atoms, idx = ops.add_atom(cu, "H", [1.0, 2.0, 3.0])
        atoms = ops.set_fixed(atoms, [0, 2], True)
        text = atoms_to_poscar(atoms, "test comment")
        parsed, comment = parse_poscar_text(text)
        self.assertEqual(comment, "test comment")
        self.assertEqual(len(parsed), len(atoms))
        self.assertTrue(np.allclose(parsed.cell.array, atoms.cell.array, atol=1e-8))
        self.assertTrue(np.allclose(parsed.positions, atoms.positions, atol=1e-8))
        self.assertEqual(fixed_mask(parsed).sum(), 2)
        self.assertIn("Selective dynamics", text)
        # 元素分组且顺序稳定
        symbols = parsed.get_chemical_symbols()
        self.assertEqual(symbols, ["Cu", "Cu", "Cu", "Cu", "H"])

    def test_cif_roundtrip(self):
        import tempfile

        cu = cu_bulk()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "Cu.cif"
            io.write_structure(cu, path)
            atoms, meta = io.read_structure(path)
            self.assertEqual(len(atoms), 4)
            self.assertEqual(meta["format"], "CIF")
            self.assertTrue(np.allclose(sorted(atoms.cell.lengths()), [3.615] * 3, atol=1e-3))


class TestSurface(unittest.TestCase):
    def test_cu111_cleave_matches_and_fixed(self):
        cu = cu_bulk()
        res = surface.cleave(cu, (1, 1, 1), thickness=8.0, vacuum=12.0, supercell=(2, 2), fix_layers=1)
        slab = res["slabs"][0]["atoms"]
        self.assertEqual(len(slab), 16)
        self.assertEqual([len(g) for g in structure.layer_groups(slab)], [4, 4, 4, 4])
        self.assertEqual(res["slabs"][0]["fixed"], 4)
        self.assertEqual(int(fixed_mask(slab).sum()), 4)
        # 固定的是底部层
        bottom = structure.layer_groups(slab)[0]
        self.assertTrue(all(fixed_mask(slab)[i] for i in bottom))

    def test_conventional_cell_miller_mapping(self):
        cu = cu_bulk(cubic=True)
        info = surface.mesh_info(cu, (1, 0, 0))
        self.assertEqual(info["hkl_primitive"], [0, 1, 1])
        self.assertAlmostEqual(info["H"], 3.615 / 2, places=3)
        res = surface.cleave(cu, (1, 0, 0), thickness=8.0, vacuum=12.0, supercell=(2, 2))
        slab = res["slabs"][0]["atoms"]
        self.assertEqual([len(g) for g in structure.layer_groups(slab)], [4] * 5)
        lat = structure.lattice_parameters(slab)
        self.assertAlmostEqual(lat["gamma"], 90.0, places=3)
        self.assertAlmostEqual(lat["a"], 2 * 3.615 / np.sqrt(2), places=2)

    def test_terminations(self):
        res = surface.surface_terminations(cu_bulk(), (1, 1, 1), thickness=8.0, vacuum=12.0)
        self.assertGreaterEqual(len(res["terminations"]), 1)
        self.assertAlmostEqual(res["period"], 3.615 / np.sqrt(3), places=3)
        for item in res["terminations"]:
            self.assertIn("thickness", item)

    def test_terminations_match_cleave_order_and_cap_fixed(self):
        # 枚举终端的顺序/数量必须与 cleave(all_terminations=True) 完全一致
        a, c, u = 4.594, 2.959, 0.305
        tio2 = Atoms(
            "Ti2O4",
            scaled_positions=[(0, 0, 0), (0.5, 0.5, 0.5), (u, u, 0), (1 - u, 1 - u, 0),
                              (0.5 + u, 0.5 - u, 0.5), (0.5 - u, 0.5 + u, 0.5)],
            cell=[a, a, c], pbc=True,
        )
        enum = surface.surface_terminations(tio2, (1, 1, 0), thickness=8.0, vacuum=15.0)
        all_res = surface.cleave(tio2, (1, 1, 0), thickness=8.0, vacuum=15.0, all_terminations=True)
        self.assertGreaterEqual(len(enum["terminations"]), 2)
        self.assertEqual(len(enum["terminations"]), len(all_res["slabs"]))
        for i, (term, slab) in enumerate(zip(enum["terminations"], all_res["slabs"])):
            self.assertAlmostEqual(term["top"], slab["top"], places=6)
            self.assertEqual(term["n_atoms"], slab["n_atoms"])
            self.assertEqual(term["termination"], slab["termination"])
            chosen = surface.cleave(
                tio2, (1, 1, 0), thickness=8.0, vacuum=15.0, all_terminations=True, termination_index=i, fix_layers=1,
            )
            self.assertEqual(chosen["chosen_index"], i)
            self.assertEqual(chosen["slabs"][i]["n_atoms"], slab["n_atoms"])
            self.assertEqual(chosen["slabs"][i]["termination"], slab["termination"])

        # 加帽：跨周期边界键方向正确；固定底层按基底判定，帽原子随所键连的固定基底原子固定
        capped = surface.cleave(
            cu_bulk(), (1, 1, 1), thickness=8.0, vacuum=15.0, supercell=(2, 2),
            cap_element="H", cap_faces=("bottom",), fix_layers=1,
        )["slabs"][0]
        atoms = capped["atoms"]
        from app.core.cleave_surface.service import _normal_coords

        s = _normal_coords(atoms)
        symbols = atoms.get_chemical_symbols()
        cu_s = sorted(set(round(float(s[i]), 3) for i, sym in enumerate(symbols) if sym == "Cu"))
        h_s = [float(s[i]) for i, sym in enumerate(symbols) if sym == "H"]
        self.assertTrue(h_s)
        self.assertLess(max(h_s), cu_s[0] + 0.05)  # 底帽 H 全部位于底层 Cu 外侧
        self.assertLess(max(h_s) - min(h_s), 1e-3)  # 同一底层平面的帽子应在同一法向高度
        mask = fixed_mask(atoms)
        fixed_h = [i for i, sym in enumerate(symbols) if sym == "H" and mask[i]]
        fixed_cu_bottom = [i for i, sym in enumerate(symbols) if sym == "Cu" and mask[i]]
        self.assertEqual(len(fixed_h), len(h_s))
        self.assertEqual(len(fixed_cu_bottom), 4)
        self.assertEqual(capped["fixed"], 16)


class TestOps(unittest.TestCase):
    def test_supercell_and_general_matrix(self):
        cu = cu_bulk()
        sc = ops.make_supercell(cu, (2, 2, 1))
        self.assertEqual(len(sc), 16)
        self.assertTrue(np.allclose(sc.cell.lengths(), [7.23, 7.23, 3.615], atol=1e-6))
        mat = [[1, 1, 0], [-1, 1, 0], [0, 0, 1]]
        gen = ops.apply_lattice_matrix(cu, mat)
        self.assertEqual(len(gen), 8)
        self.assertTrue(np.allclose(gen.cell.array, np.array(mat) @ cu.cell.array, atol=1e-8))
        # 固定标记在扩胞后保留
        fixed = ops.set_fixed(cu, [0], True)
        sc2 = ops.make_supercell(fixed, (2, 1, 1))
        self.assertEqual(int(fixed_mask(sc2).sum()), 2)

    def test_lattice_flip_center_orient_preserve_fixed(self):
        cu = cu_bulk()
        slab = surface.cleave(cu, (1, 1, 1), thickness=8.0, vacuum=12.0, supercell=(2, 2), fix_layers=1)["slabs"][0]["atoms"]
        d0 = slab.get_all_distances(mic=True)
        for func in (
            lambda a: ops.modify_lattice(a, a=5.2, keep_fracs=True),
            lambda a: ops.flip_vacuum(a, ["c"]),
            lambda a: ops.center_slab(a, vacuum=15.0),
            lambda a: ops.align_normal_to_z(a),
        ):
            out = func(slab)
            self.assertEqual(int(fixed_mask(out).sum()), 4)
            self.assertEqual(len(out), len(slab))
        aligned = ops.align_normal_to_z(slab)
        self.assertTrue(np.allclose(aligned.get_all_distances(mic=True), d0, atol=1e-6))
        self.assertGreater(aligned.cell[2, 2], 0)
        self.assertAlmostEqual(aligned.cell[0, 2], 0.0, places=6)
        # 固定原子的坐标确实随旋转移动了（不能被 FixAtoms 卡住）
        self.assertFalse(np.allclose(aligned.positions[:4], slab.positions[:4]))
        # 切面后的 slab 放在晶胞底部：最低原子距晶胞底 2 Å，不改变晶胞与约束
        placed = ops.place_slab_bottom(aligned, bottom_gap=2.0)
        self.assertAlmostEqual(float(placed.positions[:, 2].min()), 2.0, places=5)
        self.assertTrue(np.allclose(placed.cell.array, aligned.cell.array))
        self.assertEqual(int(fixed_mask(placed).sum()), 4)
        self.assertTrue(np.allclose(placed.get_all_distances(mic=True), aligned.get_all_distances(mic=True), atol=1e-6))

    def test_modify_lattice_preserves_orientation(self):
        # 六方表面超胞：仅修改 c（增加真空层）且 keep_fracs=False 时，不得旋转面内基矢或折回坐标
        cu = cu_bulk()
        res = surface.cleave(cu, (1, 1, 1), thickness=8.0, vacuum=15.0, supercell=(4, 4))
        slab = ops.align_normal_to_z(res["slabs"][0]["atoms"])
        old_cell = slab.cell.array.copy()
        old_pos = slab.positions.copy()
        out = ops.modify_lattice(slab, c=25.0, keep_fracs=False)
        self.assertTrue(np.allclose(out.cell.array[:2], old_cell[:2], atol=1e-6))
        self.assertAlmostEqual(float(np.linalg.norm(out.cell.array[2])), 25.0, places=5)
        self.assertTrue(np.allclose(out.cell.array[2, :2], 0.0, atol=1e-6))
        self.assertTrue(np.allclose(out.positions, old_pos, atol=1e-8))
        # 相邻原子距离保持不变（不会被折回晶胞后挤压重叠）
        d_old = slab.get_all_distances(mic=False)
        d_new = out.get_all_distances(mic=False)
        self.assertTrue(np.allclose(d_old, d_new, atol=1e-8))
        # keep_fracs=True：分数坐标不变，随晶胞取向延伸
        scaled = ops.modify_lattice(slab, c=25.0, keep_fracs=True)
        self.assertTrue(np.allclose(scaled.cell.array[:2], old_cell[:2], atol=1e-6))
        f_old = slab.get_scaled_positions(wrap=False)
        f_new = scaled.get_scaled_positions(wrap=False)
        self.assertTrue(np.allclose(f_old, f_new, atol=1e-8))

    def test_translate_rotate(self):
        cu = cu_bulk()
        shifted = ops.translate_atoms(cu, vector=[0.0, 0.0, 1.0])
        self.assertTrue(np.allclose(shifted.positions - cu.positions, [0, 0, 1.0]))
        rotated = ops.rotate_atoms(cu, 30.0, axis="z")
        self.assertTrue(np.allclose(rotated.cell.lengths(), cu.cell.lengths(), atol=1e-8))
        self.assertAlmostEqual(np.linalg.det(rotated.cell.array), np.linalg.det(cu.cell.array), places=6)
        # 局部旋转只影响选中原子
        fixed = ops.set_fixed(cu, [3], True)
        local = ops.rotate_atoms(fixed, 90.0, axis="z", indices=[0, 1], center="centroid")
        self.assertTrue(np.allclose(local.positions[2:], fixed.positions[2:]))
        self.assertTrue(np.allclose(local.cell.array, fixed.cell.array))

    def test_atom_crud(self):
        cu = cu_bulk()
        atoms, idx = ops.add_atom(cu, "O", [0.0, 0.0, 5.0])
        self.assertEqual(len(atoms), 5)
        self.assertEqual(atoms[idx].symbol, "O")
        atoms = ops.modify_atoms(atoms, [idx], element="N")
        self.assertEqual(atoms.get_chemical_symbols().count("N"), 1)
        self.assertEqual(atoms.get_chemical_symbols()[-1], "N")
        moved = ops.modify_atoms(atoms, [0], delta=[0.1, 0.0, 0.0])
        self.assertTrue(np.allclose(moved.positions[0] - atoms.positions[0], [0.1, 0.0, 0.0]))
        deleted = ops.delete_atoms(moved, [len(moved) - 1])
        self.assertEqual(len(deleted), 4)
        with self.assertRaises(ValueError):
            ops.delete_atoms(cu, [0, 1, 2, 3])

    def test_selection_and_fixing(self):
        cu = cu_bulk()
        slab = surface.cleave(cu, (1, 1, 1), thickness=8.0, vacuum=12.0, supercell=(2, 2), fix_layers=1)["slabs"][0]["atoms"]
        self.assertEqual(len(structure.select_indices(slab, {"layers_from_bottom": 1})), 4)
        self.assertEqual(len(structure.select_indices(slab, {"layers_from_bottom": 1, "fixed": False})), 0)
        fixed_idx = np.flatnonzero(fixed_mask(slab)).tolist()
        unfixed = ops.set_fixed(slab, fixed_idx[:2], False)
        self.assertEqual(int(fixed_mask(unfixed).sum()), 2)
        idx = ops.fixed_indices_from_spec(slab, {"layers": 2, "side": "bottom"})
        self.assertEqual(len(idx), 8)
        idx_top = ops.fixed_indices_from_spec(slab, {"z_min": 10.0})
        self.assertGreater(len(idx_top), 0)

    def test_split_modes(self):
        cu = cu_bulk()
        slab = surface.cleave(cu, (1, 1, 1), thickness=8.0, vacuum=12.0, supercell=(2, 2), fix_layers=1)["slabs"][0]["atoms"]
        parts = {p["name"]: p["atoms"] for p in ops.split_atoms(slab, "fixed")}
        self.assertEqual(len(parts["A_fixed"]), 4)
        self.assertEqual(len(parts["B_free"]), 12)
        self.assertEqual(len(parts["AB_all"]), 16)
        self.assertTrue(all(fixed_mask(parts["A_fixed"])))
        self.assertFalse(any(fixed_mask(parts["B_free"])))
        layers = ops.split_atoms(slab, "layers", parts=2)
        self.assertEqual(len(layers), 2)
        self.assertEqual(len(layers[0]["atoms"]) + len(layers[1]["atoms"]), 16)
        species = ops.split_atoms(slab, "species")
        self.assertEqual(len(species), 1)
        # fragments: 放置两个分离的分子，应切成 2 个片段
        mol, _ = molecules.build_molecule("H2O", vacuum=8.0)
        two = io.copy_atoms(mol)
        two.set_cell([[20, 0, 0], [0, 20, 0], [0, 0, 20]])
        shift = ops.translate_atoms(two, vector=[8.0, 0.0, 0.0])
        merged = two + shift
        merged.set_cell([[20, 0, 0], [0, 20, 0], [0, 0, 20]])
        merged.set_pbc(True)
        frags = ops.split_atoms(merged, "fragments")
        self.assertEqual(len(frags), 2)


class TestAdsorbMolecules(unittest.TestCase):
    def _slab(self, hkl, size=4):
        cu = cu_bulk()
        res = surface.cleave(cu, hkl, thickness=8.0, vacuum=15.0, supercell=(size, size))
        return ops.center_slab(ops.align_normal_to_z(res["slabs"][0]["atoms"]))

    def test_site_counts_cu111_cu100(self):
        from collections import Counter

        sites111 = adsorb.find_adsorption_sites(self._slab((1, 1, 1)))
        c111 = Counter(s["label"] for s in sites111)
        self.assertEqual(c111["ontop"], 16)
        self.assertEqual(c111["fcc"], 16)
        self.assertEqual(c111["hcp"], 16)
        self.assertEqual(c111["bridge"], 48)
        sites100 = adsorb.find_adsorption_sites(self._slab((1, 0, 0)))
        c100 = Counter(s["label"] for s in sites100)
        self.assertEqual(c100["ontop"], 16)
        self.assertEqual(c100["bridge"], 32)
        self.assertEqual(c100["hollow4"], 16)
        self.assertEqual(c100.get("fcc", 0), 0)

    def test_add_co_and_water_orientation(self):
        slab = self._slab((1, 1, 1), 4)
        out, info = adsorb.add_adsorbate(slab, "CO", site="fcc", site_index=0, height=1.8)
        added = info["added_indices"]
        self.assertEqual(len(added), 2)
        self.assertEqual(info["anchor_element"], "C")
        c_idx = [i for i in added if out[i].symbol == 'C'][0]
        o_idx = [i for i in added if out[i].symbol == 'O'][0]
        c_pos = out.positions[c_idx]
        o_pos = out.positions[o_idx]
        top_z = float(slab.positions[:, 2].max())
        site = info["site"]
        self.assertAlmostEqual(c_pos[2], top_z + 1.8, places=5)
        self.assertGreater(o_pos[2], c_pos[2])
        self.assertAlmostEqual(float(np.linalg.norm(o_pos - c_pos)), 1.14, delta=0.06)
        # 水：O 在下，H 在上
        out_w, info_w = adsorb.add_adsorbate(slab, "H2O", site="ontop", site_index=0, height=2.2)
        wa = info_w["added_indices"]
        w_pos = out_w.positions[wa]
        o_local = [k for k, i in enumerate(wa) if out_w[i].symbol == 'O'][0]
        h_local = [k for k, i in enumerate(wa) if out_w[i].symbol == 'H']
        self.assertAlmostEqual(w_pos[o_local][2], top_z + 2.2, places=5)
        for k in h_local:
            self.assertGreater(w_pos[k][2], w_pos[o_local][2] + 0.3)
        # 选取第 2 个 ontop 位点与第 1 个不同
        out2, info2 = adsorb.add_adsorbate(slab, "H", site="ontop", site_index=1, height=1.5)
        self.assertNotAlmostEqual(info2["site"]["frac"][0] + 3 * info2["site"]["frac"][1], info["site"]["frac"][0] + 3 * info["site"]["frac"][1], places=3)

    def test_adsorption_system_constraints(self):
        # 4×4 Cu(111) + vacuum=15 Å 满足全部约束
        slab = self._slab((1, 1, 1), 4)
        checks = adsorb.surface_adsorption_checks(slab)
        self.assertTrue(checks["ok"], checks)
        self.assertFalse(checks["warnings"])
        out, info = adsorb.add_adsorbate(slab, "CO", site="fcc", site_index=0, height=1.8)
        ac = info["adsorption_check"]
        self.assertTrue(ac["ok"])
        self.assertGreater(ac["image_distance"], 5.0)
        self.assertGreaterEqual(ac["metrics"]["min_ab"], 10.0)
        self.assertGreaterEqual(ac["metrics"]["vacuum"], 15.0 - 1e-6)

        # 面内 < 8 Å 且真空 < 15 Å：必须拒绝
        small = surface.cleave(cu_bulk(), (1, 1, 1), thickness=8.0, vacuum=12.0, supercell=(2, 2))["slabs"][0]["atoms"]
        small = ops.center_slab(ops.align_normal_to_z(small))
        with self.assertRaises(ValueError) as ctx:
            adsorb.add_adsorbate(small, "H", site="ontop", site_index=0, height=1.5)
        msg = str(ctx.exception)
        self.assertIn("8", msg)
        self.assertIn("15", msg)
        # validate=False 可跳过（底层测试用）
        out_small, info_small = adsorb.add_adsorbate(small, "H", site="ontop", site_index=0, height=1.5, validate=False)
        self.assertFalse(info_small["adsorption_check"]["ok"])
        self.assertEqual(len(out_small), len(small) + 1)
        # 真空不足单独拒绝
        low_vac = ops.center_slab(surface.cleave(cu_bulk(), (1, 1, 1), thickness=8.0, vacuum=12.0, supercell=(4, 4))["slabs"][0]["atoms"])
        with self.assertRaises(ValueError) as ctx2:
            adsorb.add_adsorbate(low_vac, "H", site="ontop", site_index=0, height=1.5)
        self.assertIn("真空", str(ctx2.exception))

        # 8–10 Å 的特殊情况：允许但给出警告
        from ase import Atoms

        special = Atoms("Pt", positions=[[4.5, 4.5, 12.5]], cell=[9.0, 9.0, 25.0], pbc=True)
        checks_special = adsorb.surface_adsorption_checks(special)
        self.assertTrue(checks_special["ok"], checks_special)
        self.assertTrue(checks_special["warnings"])
        self.assertEqual(len(special), 1)

        # 吸附物与其周期镜像距离 ≤ 5 Å：拒绝
        cell = np.diag([10.5, 10.5, 25.0])
        substrate = Atoms("Pt", positions=[[5.25, 5.25, 12.5]], cell=cell, pbc=True)
        result = substrate + Atoms("H2", positions=[[1.05, 5.25, 15.5], [9.45, 5.25, 15.5]])
        bad = adsorb.validate_adsorption_result(substrate, result, [1, 2])
        self.assertFalse(bad["ok"])
        self.assertAlmostEqual(bad["image_distance"], 2.1, places=3)
        self.assertTrue(any("镜像" in e for e in bad["errors"]))

    def test_audit_structure(self):
        slab = self._slab((1, 1, 1), 4)
        slab = ops.place_slab_bottom(slab, bottom_gap=2.0)
        out, info = adsorb.add_adsorbate(slab, "CO", site="fcc", site_index=0, height=1.8)
        meta = {
            "kind": "slab",
            "adsorbate": {
                "name": "CO", "formula": "CO", "added_indices": info["added_indices"],
                "site_label": info["site"]["label"], "site_frac": info["site"]["frac"],
                "height": 1.8, "anchor_element": "C",
            },
        }
        report = audit.audit_structure(out, meta=meta)
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(report["verdict"], "ok")
        md = report["markdown"]
        self.assertIn("模型审查报告", md)
        self.assertIn("吸附物与位点", md)
        self.assertIn("底部距晶胞底 2.000 Å", md)
        self.assertIn("fcc", md)
        rep_ads = report["info"]["adsorbates"][0]
        self.assertTrue(rep_ads["constraints"]["ok"])
        self.assertEqual(rep_ads["internal_bonds"], 1)
        self.assertEqual(rep_ads["site_label"], "fcc")
        self.assertTrue(rep_ads.get("site_consistent"))
        self.assertGreater(rep_ads["surface_bonds"], 0)
        # 不满足吸附体系约束的小 slab：审查报告应给出 ❌ 问题
        small = surface.cleave(cu_bulk(), (1, 1, 1), thickness=8.0, vacuum=12.0, supercell=(2, 2))["slabs"][0]["atoms"]
        small = ops.center_slab(ops.align_normal_to_z(small))
        out_s, info_s = adsorb.add_adsorbate(small, "CO", site="fcc", site_index=0, height=1.8, validate=False)
        bad_meta = {"kind": "slab", "adsorbate": {"name": "CO", "added_indices": info_s["added_indices"], "site_label": "fcc"}}
        bad = audit.audit_structure(out_s, meta=bad_meta)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["verdict"], "fail")
        joined = " ".join(bad["errors"])
        self.assertIn("8", joined)
        self.assertIn("15", joined)
        # 原子重叠应被识别为严重间距问题
        from ase import Atoms

        overlap = Atoms("H2", positions=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.45]], cell=[10, 10, 10], pbc=False)
        rep_overlap = audit.audit_structure(overlap)
        self.assertFalse(rep_overlap["ok"])
        self.assertTrue(any("重叠" in e for e in rep_overlap["errors"]))

    def test_sequential_adsorption_exclude_existing(self):
        slab = self._slab((1, 1, 1), 4)
        slab = ops.place_slab_bottom(slab, bottom_gap=2.0)
        out1, info1 = adsorb.add_adsorbate(slab, "CH3OH", site="ontop", site_index=6, height=2.2, anchor="O")
        existing = info1["added_indices"]
        self.assertEqual(len(info1["added_indices"]), 6)
        # 已有吸附物存在时，位点识别与表面约束检查应只基于裸基底
        excluded = set(existing)
        bare = out1[[i for i in range(len(out1)) if i not in excluded]]
        self.assertEqual(len(adsorb.filter_sites(adsorb.find_adsorption_sites(bare), "ontop")), 16)
        self.assertAlmostEqual(adsorb.surface_metrics(bare)["vacuum"], 15.0, places=5)
        out2, info2 = adsorb.add_adsorbate(
            out1, "H2", site="ontop", site_index=9, height=2.4, exclude_indices=existing,
        )
        # 已有 CH3OH 的原子序号 / 元素位置保持不变
        self.assertEqual([out2[i].symbol for i in existing], [out1[i].symbol for i in existing])
        self.assertTrue(np.allclose(out2.positions[existing], out1.positions[existing], atol=1e-8))
        self.assertEqual(len(info2["added_indices"]), 2)
        self.assertAlmostEqual(info2["adsorption_check"]["metrics"]["vacuum"], 15.0, places=5)
        self.assertTrue(info2["adsorption_check"]["ok"])
        entries = [
            {"name": info1["name"], "formula": info1["formula"], "added_indices": info1["added_indices"],
             "site_label": info1["site"]["label"], "site_frac": info1["site"]["frac"], "height": 2.2, "anchor_element": "O"},
            {"name": info2["name"], "formula": info2["formula"], "added_indices": info2["added_indices"],
             "site_label": info2["site"]["label"], "site_frac": info2["site"]["frac"], "height": 2.4, "anchor_element": "H"},
        ]
        report = audit.audit_structure(out2, meta={"kind": "slab", "adsorbates": entries})
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual(len(report["info"]["adsorbates"]), 2)
        names = [a["name"] for a in report["info"]["adsorbates"]]
        self.assertEqual(names, ["CH3OH", "H2"])
        # H2 的 H–H 键长 0.74 Å 应被识别为成键而不是断裂/重叠
        h2_ads = report["info"]["adsorbates"][1]
        self.assertEqual(h2_ads.get("internal_bonds"), 1)
        self.assertNotIn("未成键", " ".join(report["errors"]))

    def test_molecule_templates_geometry(self):
        # 所有本地模板：连通、无异常键长/键角（捕获甲基 H 朝向反转、CH4 缺 H 等问题）
        from app.core.molecule_templates import TEMPLATES_XYZ

        expected_counts = {
            "CH4": 5, "CH3OH": 6, "C2H5OH": 9, "CH3O": 5, "CH3S": 5, "C2H6": 8, "C3H8": 11,
            "CH3COOH": 8, "CH3CHO": 7, "CH3COCH3": 10, "CH3CO": 6, "CH3CN": 6, "CH3NH2": 7,
            "N2H4": 6, "HCOOH": 5, "H2O2": 4, "C2H4": 6, "C2H2": 4, "C6H6": 12, "C5H5N": 11,
            "COOH": 4, "OCCHO": 5,
        }
        # 催化中间体常用名 / 吸附态星号记号
        self.assertEqual(molecules.resolve_name("CHO"), "HCO")
        self.assertEqual(molecules.resolve_name("甲酰基"), "HCO")
        self.assertEqual(molecules.resolve_name("*CHO"), "HCO")
        self.assertEqual(molecules.resolve_name("*COOH"), "COOH")
        self.assertEqual(molecules.resolve_name("羧基"), "COOH")
        self.assertEqual(molecules.resolve_name("*OCCHO"), "OCCHO")
        self.assertEqual(molecules.resolve_name("*CO"), "CO")
        self.assertIn("CHO", molecules.library_names())
        self.assertIn("COOH", molecules.library_names())
        self.assertIn("OCCHO", molecules.library_names())
        for name, xyz in TEMPLATES_XYZ.items():
            raw, _ = molecules.raw_molecule(name)
            n = len(raw)
            if name in expected_counts:
                self.assertEqual(n, expected_counts[name], name)
            symbols = raw.get_chemical_symbols()
            adj: list[list[int]] = [[] for _ in range(n)]
            dmat = raw.get_all_distances()
            for i in range(n):
                for j in range(i + 1, n):
                    d = float(dmat[i, j])
                    self.assertGreater(d, 0.55, f"{name} 原子 {i + 1}-{j + 1} 重叠")
                    if 0.3 < d <= audit._bond_threshold(symbols, i, j):
                        adj[i].append(j)
                        adj[j].append(i)
            for i, sym in enumerate(symbols):
                self.assertLessEqual(len(adj[i]), {"C": 4, "N": 4, "O": 2, "S": 2, "H": 1}.get(sym, 6), f"{name} #{i + 1} {sym} 配位数异常")
                if sym == "H":
                    self.assertEqual(len(adj[i]), 1, f"{name} H#{i + 1} 未成键或成键过多")
            seen = {0}
            stack = [0]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            self.assertEqual(len(seen), n, f"{name} 模板不连通")
            rows = audit._internal_angles(raw, list(range(n)), symbols, {i: adj[i] for i in range(n)})
            _, anomalies = audit._format_angle_groups(rows)
            self.assertEqual(anomalies, [], f"{name} 模板键角异常：{anomalies}")

    def test_orient_adsorbate_defaults(self):
        slab = ops.place_slab_bottom(self._slab((1, 1, 1), 4), bottom_gap=2.0)
        top_z = float(slab.positions[:, 2].max())
        # 同核双原子（H2/O2/N2）：默认侧躺平行于表面，两原子等高
        for species, bond in (("H2", 0.74), ("O2", 1.21), ("N2", 1.10)):
            out, info = adsorb.add_adsorbate(slab, species, site="ontop", site_index=0, height=2.0)
            idx = info["added_indices"]
            zs = out.positions[idx][:, 2]
            self.assertAlmostEqual(float(zs[0]), top_z + 2.0, places=5)
            self.assertAlmostEqual(float(zs[1]), top_z + 2.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(out.positions[idx[0]] - out.positions[idx[1]])), bond, delta=0.02)
        # CO：C 在下、O 在上，竖直取向不变
        out_co, info_co = adsorb.add_adsorbate(slab, "CO", site="ontop", site_index=0, height=2.0)
        pos = {out_co[i].symbol: out_co.positions[i] for i in info_co["added_indices"]}
        self.assertAlmostEqual(float(pos["C"][2]), top_z + 2.0, places=5)
        self.assertGreater(float(pos["O"][2] - pos["C"][2]), 1.0)
        # 线性的 HCN / CO2（锚定原子位于链中间）：平躺，所有原子等高且不顶到表面
        for species in ("HCN", "CO2"):
            out, info = adsorb.add_adsorbate(slab, species, site="ontop", site_index=0, height=2.0)
            zs = out.positions[info["added_indices"]][:, 2]
            self.assertTrue(np.allclose(zs, top_z + 2.0, atol=1e-5), species)
        # CH3OH：O 锚定在高度 2.0，C 在其正上方，三个甲基 H 均高于 C（朝向背离表面），∠O–C–H ≈ 109.5°
        out, info = adsorb.add_adsorbate(slab, "CH3OH", site="ontop", site_index=0, height=2.0)
        idx = info["added_indices"]
        p = out.positions
        o_i = [i for i in idx if out[i].symbol == "O"][0]
        c_i = [i for i in idx if out[i].symbol == "C"][0]
        h_idx = [i for i in idx if out[i].symbol == "H"]
        self.assertAlmostEqual(float(p[o_i][2]), top_z + 2.0, places=5)
        self.assertGreater(float(p[c_i][2] - p[o_i][2]), 1.4)
        methyl_h = [i for i in h_idx if np.linalg.norm(p[i] - p[c_i]) < 1.2]
        self.assertEqual(len(methyl_h), 3)
        v_oc = p[o_i] - p[c_i]
        for hi in methyl_h:
            self.assertGreater(float(p[hi][2]), float(p[c_i][2]))
            v_ch = p[hi] - p[c_i]
            ang = float(np.degrees(np.arccos(np.clip(v_oc @ v_ch / np.linalg.norm(v_oc) / np.linalg.norm(v_ch), -1, 1))))
            self.assertAlmostEqual(ang, 109.47, delta=1.5)
        # 羰基 C 连接多个重原子的分子（丙酮 / 乙醛）：侧躺，不出现严重重叠
        for species in ("CH3COCH3", "CH3CHO"):
            out, info = adsorb.add_adsorbate(slab, species, site="ontop", site_index=0, height=2.0)
            meta = {"kind": "slab", "adsorbates": [{
                "name": species, "added_indices": info["added_indices"], "site_label": info["site"]["label"],
                "site_frac": info["site"]["frac"], "anchor_element": info["anchor_element"], "height": 2.0,
            }]}
            report = audit.audit_structure(out, meta=meta)
            self.assertTrue(report["ok"], report["errors"])
            lowest = float(out.positions[info["added_indices"]][:, 2].min() - top_z)
            self.assertGreater(lowest, 1.0, species)
        # 常见 CO2RR 中间体（CHO / COOH / OCCHO）可直接用模板名放置，且审查通过
        for species in ("CHO", "*COOH", "OCCHO"):
            out, info = adsorb.add_adsorbate(slab, species, site="ontop", site_index=0, height=2.0)
            meta = {"kind": "slab", "adsorbates": [{
                "name": species, "added_indices": info["added_indices"], "site_label": info["site"]["label"],
                "site_frac": info["site"]["frac"], "anchor_element": info["anchor_element"], "height": info["height"],
            }]}
            report = audit.audit_structure(out, meta=meta)
            self.assertTrue(report["ok"], report["errors"])
            self.assertFalse(report["warnings"], report["warnings"])
        # 平面型 COOH / OCCHO 平躺：所有吸附物原子等高
        for species in ("COOH", "OCCHO"):
            out, info = adsorb.add_adsorbate(slab, species, site="ontop", site_index=0, height=2.0)
            zs = out.positions[info["added_indices"]][:, 2]
            self.assertTrue(np.allclose(zs, top_z + 2.0, atol=1e-5), species)

    def test_ch3oh_audit_and_bad_geometry_detection(self):
        slab = ops.place_slab_bottom(self._slab((1, 1, 1), 4), bottom_gap=2.0)
        out, info = adsorb.add_adsorbate(slab, "CH3OH", site="ontop", site_index=0, height=2.0)
        meta = {"kind": "slab", "adsorbates": [{
            "name": "CH3OH", "formula": info["formula"], "added_indices": info["added_indices"],
            "site_label": info["site"]["label"], "site_frac": info["site"]["frac"],
            "anchor_element": "O", "height": 2.0,
        }]}
        report = audit.audit_structure(out, meta=meta)
        self.assertTrue(report["ok"], report["errors"])
        self.assertFalse(report["warnings"], report["warnings"])
        rep = report["info"]["adsorbates"][0]
        self.assertEqual(rep["anchor_element"], "O")
        self.assertAlmostEqual(float(rep["anchor_height_above_top"]), 2.0, places=5)
        self.assertTrue(rep.get("site_consistent"))
        self.assertIn("109.5", rep.get("internal_angle_text", ""))
        self.assertIn("吸附物内键角", report["markdown"])
        # 旧的错误 CH3OH 模板（甲基 H 与 O 同侧，∠O–C–H = 70.5°）：审查必须报错，而不是“通过”
        bad_xyz = (
            "O 0 0 0\nC 0.9192 0 1.0954\nH -0.8932 0 0.3518\n"
            "H -0.1016 0 1.4777\nH 1.0793 -0.89 0.4868\nH 1.0793 0.89 0.4868"
        )
        out_bad, info_bad = adsorb.add_adsorbate(
            slab, None, atoms_text=bad_xyz, anchor="O", site="ontop", site_index=0, height=2.0,
        )
        bad_meta = {"kind": "slab", "adsorbates": [{
            "name": "CH3OH", "added_indices": info_bad["added_indices"],
            "site_label": info_bad["site"]["label"], "site_frac": info_bad["site"]["frac"],
            "anchor_element": "O", "height": 2.0,
        }]}
        bad_report = audit.audit_structure(out_bad, meta=bad_meta)
        self.assertFalse(bad_report["ok"])
        self.assertTrue(any("键角异常" in e for e in bad_report["errors"]), bad_report["errors"])
        self.assertGreaterEqual(len(bad_report["info"]["adsorbates"][0].get("angle_anomalies") or []), 1)

    def test_sequential_adsorbate_index_remap(self):
        slab = ops.place_slab_bottom(self._slab((1, 1, 1), 4), bottom_gap=2.0)
        out1, info1 = adsorb.add_adsorbate(slab, "CH3OH", site="ontop", site_index=6, height=2.2)
        ref = [(out1[i].symbol, out1.positions[i].copy()) for i in info1["added_indices"]]
        entry1 = {"name": "CH3OH", "formula": info1["formula"], "added_indices": list(info1["added_indices"]),
                  "site_label": info1["site"]["label"], "site_frac": info1["site"]["frac"],
                  "height": 2.2, "anchor_element": "O"}
        # 第二次吸附 CO（引入新的 C/O 原子，归一化分组后已有吸附物的原子下标会移动）
        out2, info2 = adsorb.add_adsorbate(
            out1, "CO", site="fcc", site_index=0, height=1.8, exclude_indices=info1["added_indices"],
        )
        self.assertEqual(len(info2["index_map"]), len(out2))
        adsorb.remap_adsorbate_indices([entry1], info2["index_map"])
        self.assertNotEqual(entry1["added_indices"], info1["added_indices"])
        self.assertEqual(len(entry1["added_indices"]), 6)
        for new_i, (symbol, pos) in zip(entry1["added_indices"], ref):
            self.assertEqual(out2[new_i].symbol, symbol)
            self.assertTrue(np.allclose(out2.positions[new_i], pos, atol=1e-8))
        entry2 = {"name": "CO", "formula": info2["formula"], "added_indices": list(info2["added_indices"]),
                  "site_label": info2["site"]["label"], "site_frac": info2["site"]["frac"],
                  "height": 1.8, "anchor_element": "C"}
        self.assertEqual(sorted(out2[i].symbol for i in entry2["added_indices"]), ["C", "O"])
        report = audit.audit_structure(out2, meta={"kind": "slab", "adsorbates": [entry1, entry2]})
        self.assertTrue(report["ok"], report["errors"])
        self.assertEqual([a["name"] for a in report["info"]["adsorbates"]], ["CH3OH", "CO"])
        self.assertTrue(all(a.get("site_consistent") for a in report["info"]["adsorbates"]))
        self.assertFalse(report["warnings"], report["warnings"])

    def test_central_site_order_and_position_semantics(self):
        slab = ops.place_slab_bottom(self._slab((1, 1, 1), 4), bottom_gap=2.0)
        top_z = float(slab.positions[:, 2].max())
        cell = np.asarray(slab.cell.array, dtype=float)
        # 默认第 1 个 ontop 位点应靠近晶胞中心（避免吸附物落在边界/角上）
        ontop = adsorb.filter_sites(adsorb.find_adsorption_sites(slab), "ontop")
        df = np.array(ontop[0]["frac"], dtype=float) - np.array([0.5, 0.5])
        df -= np.round(df)
        center_dist = float(np.linalg.norm(df[0] * cell[0] + df[1] * cell[1]))
        self.assertLess(center_dist, 0.2 * min(float(cell[0] @ cell[0]) ** 0.5, float(cell[1] @ cell[1]) ** 0.5))
        # 对整个位点列表：同类型内到中心的距离单调不减
        dists = []
        for site in ontop:
            d = np.array(site["frac"], dtype=float) - np.array([0.5, 0.5])
            d -= np.round(d)
            dists.append(float(np.linalg.norm(d[0] * cell[0] + d[1] * cell[1])))
        self.assertTrue(all(dists[i] <= dists[i + 1] + 1e-6 for i in range(len(dists) - 1)))
        # position 为锚定原子绝对坐标：不再叠加 height；返回的 info["height"] 为实际高度
        site_pos = ontop[0]["position"]
        target = [float(site_pos[0]), float(site_pos[1]), top_z + 1.75]
        out, info = adsorb.add_adsorbate(slab, "CO", position=target, height=9.0)
        idx = info["added_indices"]
        c_pos = out.positions[idx[0] if out[idx[0]].symbol == "C" else idx[1]]
        self.assertAlmostEqual(float(c_pos[2]), top_z + 1.75, places=5)
        self.assertAlmostEqual(float(info["height"]), 1.75, places=5)
        # frac_position 模式仍叠加 height（第三分量为额外高度偏移）
        out_f, info_f = adsorb.add_adsorbate(slab, "H", frac_position=[0.5, 0.5, 0.0], height=2.0)
        h_pos = out_f.positions[info_f["added_indices"][0]]
        self.assertAlmostEqual(float(h_pos[2]), top_z + 2.0, places=5)
        self.assertAlmostEqual(float(info_f["height"]), 2.0, places=5)

    def test_molecule_library(self):
        # 本地模板（不依赖 ASE 内置分子库）：离线构建带真空盒的分子
        for query, n in (("水", 3), ("苯", 12), ("CO2", 3), ("乙醇", 9), ("Pt", 1)):
            atoms, meta = molecules.build_molecule_local(query, vacuum=8.0)
            self.assertEqual(len(atoms), n, query)
            self.assertTrue(structure.has_valid_cell(atoms))
            self.assertEqual(meta["source"], "template")
        atoms, _ = molecules.build_molecule_local(None, atoms_text="C 0 0 0\nO 0 0 1.2", vacuum=6.0)
        self.assertEqual(len(atoms), 2)
        with self.assertRaises((ValueError, RuntimeError)):
            molecules.build_molecule("不存在的分子XYZ")
        # 所有库模板均可解析且无原子重叠
        for name in molecules.library_names():
            raw, label = molecules.raw_molecule(name)
            self.assertGreaterEqual(len(raw), 1, name)
            if len(raw) > 1:
                d = raw.get_all_distances()
                d = d[d > 1e-6]
                self.assertGreater(float(d.min()), 0.55, name)
        # 苯环平面性；CO 为 C-O 顺序（锚定 C 在首位）
        benzene, _ = molecules.raw_molecule("苯")
        self.assertEqual(len(benzene), 12)
        self.assertLess(float(abs(benzene.positions[:, 2]).max()), 1e-6)
        co, _ = molecules.raw_molecule("CO")
        self.assertEqual(co.get_chemical_symbols(), ["C", "O"])

    def test_molecule_poscar_extraction_and_validation(self):
        from app.core import molecule_poscar as mp

        fake_reply = '''分析：苯分子 C6H6，共 12 个原子。
```poscar
benzene C6H6
1.0
30.0 0.0 0.0
0.0 30.0 0.0
0.0 0.0 30.0
C H
6 6
Direct
0.47 0.50 0.50
0.53 0.50 0.50
0.56 0.55 0.50
0.53 0.60 0.50
0.47 0.60 0.50
0.44 0.55 0.50
0.43 0.50 0.50
0.57 0.50 0.50
0.59 0.57 0.50
0.53 0.63 0.50
0.41 0.50 0.50
0.43 0.43 0.50
```
'''
        poscar = mp.extract_poscar(fake_reply)
        self.assertIn("Direct", poscar)
        centered = mp.center_poscar_in_cell(poscar)
        parsed = mp.parse_poscar(centered)
        self.assertEqual(parsed.formula(), "C6H6")
        self.assertEqual(parsed.atom_count, 12)
        # 居中后几何中心应接近晶胞中心
        for k in range(3):
            lo = min(p[k] for p in parsed.fractional)
            hi = max(p[k] for p in parsed.fractional)
            self.assertAlmostEqual((lo + hi) / 2.0, 0.5, places=4)
        sd = mp.StructureData.from_poscar(centered, expected_formula="C6H6")
        self.assertEqual(sd.atom_count, 12)
        self.assertFalse(sd.warnings)
        self.assertGreater(len(sd.bonds), 5)
        sd2 = mp.StructureData.from_poscar(centered, expected_formula="C7H8")
        self.assertTrue(sd2.warnings)
        with self.assertRaises(mp.PoscarError):
            mp.parse_poscar("not a poscar")
        # 查询解析
        p = molecules.query_to_payload("苯")
        self.assertEqual(p["formula"], "C6H6")
        p = molecules.query_to_payload("C1=CC=CC=C1")
        self.assertEqual(p["smiles"], "C1=CC=CC=C1")
        p = molecules.query_to_payload("smiles:CCO")
        self.assertEqual(p["smiles"], "CCO")


class TestWaterHeteroNeb(unittest.TestCase):
    def test_water_box_modes(self):
        atoms, summary = water.build_water(mode=1, a=10, b=10, c=10, density=1.0, seed=42)
        self.assertEqual(summary["n_water"], round(1000 * 1.0 * 0.602214 / 18.01528 * 1.0, 0) if False else 33)
        self.assertEqual(len(atoms), 3 * summary["n_water"])
        self.assertAlmostEqual(summary["density"], 1.0, places=3)
        atoms3, summary3 = water.build_water(mode=3, a=10, b=10, density=1.0, n_water=50, seed=1)
        self.assertEqual(summary3["n_water"], 50)
        self.assertAlmostEqual(summary3["density"], 1.0, places=3)
        self.assertGreater(summary3["c"], 10.0)
        with self.assertRaises(ValueError):
            water.build_water(mode=1, a=1, b=1, c=1, density=1.0)

    def _graphene(self, formula="C2", a=2.46):
        return Atoms(
            formula, scaled_positions=[[0, 0, 0.5], [0.5, 1 / 6, 0.5]],
            cell=[[a, 0, 0], [a / 2, a * np.sqrt(3) / 2, 0], [0, 0, 20]], pbc=True,
        )

    def test_lattice_match_and_build(self):
        gr = self._graphene("C2", 2.46)
        hbn = self._graphene("BN", 2.504)
        res = hetero.find_lattice_matches(gr, hbn, k=3, max_length=8.0, length_tol=0.03, angle_tol=3.0, max_results=20)
        self.assertGreater(len(res["matches"]), 0)
        # 按总原子数升序
        natoms = [m["n_atoms"] for m in res["matches"]]
        self.assertEqual(natoms, sorted(natoms))
        # 无失配匹配存在（同一矩阵作用于相同角度晶格）
        m0 = res["matches"][0]
        self.assertLessEqual(m0["rate_a"], 0.03)
        het, info = hetero.build_from_match(gr, hbn, match=m0, gap=3.3, vacuum=15.0, strain="average")
        self.assertEqual(len(het), m0["n_atoms"])
        self.assertAlmostEqual(info["target"]["a"], m0["mean_a"], places=5)
        self.assertAlmostEqual(info["c_length"], 18.3, places=3)
        self.assertEqual(len(structure.layer_groups(het)), 2)
        symbols = het.get_chemical_symbols()
        self.assertEqual(symbols.count("C") + symbols.count("B") + symbols.count("N"), len(het))
        self.assertGreater(symbols.count("C"), 0)
        self.assertGreater(symbols.count("B"), 0)
        # 共格应变后两层晶格参数与目标一致（按层拆分核验）
        up_n = info["up_atoms"]
        up_part = het[:up_n]
        dn_part = het[up_n:]
        for part in (up_part, dn_part):
            lat = structure.lattice_parameters(part)
            self.assertAlmostEqual(lat["a"], info["target"]["a"], places=4)
            self.assertAlmostEqual(lat["b"], info["target"]["b"], places=4)
            self.assertAlmostEqual(lat["gamma"], info["target"]["gamma"], places=3)

    def test_stack_layers_mismatch(self):
        gr = self._graphene("C2", 2.46)
        hbn = self._graphene("BN", 2.504)
        reports, ref = hetero.analyze_stack([gr, hbn], strain="average")
        self.assertAlmostEqual(ref["a"], 0.5 * (2.46 + 2.504), places=4)
        self.assertLess(reports[0]["strain_a"], 0)  # 第一层石墨烯被压缩
        self.assertGreater(reports[1]["strain_a"], 0)  # 第二层 hBN 被拉伸
        out, info = hetero.stack_layers([gr, hbn], vacuum=15.0, gap=3.0, strain="average", fix_bottom_layers=1)
        self.assertEqual(len(out), 4)
        self.assertAlmostEqual(info["c_length"], 15.0 + 3.0, places=3)
        self.assertEqual(int(fixed_mask(out).sum()), 2)
        with self.assertRaises(ValueError):
            hetero.stack_layers([gr, hbn], strain="none")

    def test_neb_linear_and_idpp_continuity(self):
        cu = cu_bulk()
        slab = surface.cleave(cu, (1, 1, 1), thickness=8.0, vacuum=15.0, supercell=(4, 4))["slabs"][0]["atoms"]
        slab = ops.center_slab(ops.align_normal_to_z(slab), vacuum=15.0)
        ini, _ = adsorb.add_adsorbate(slab, "H", site="ontop", site_index=0, height=1.6)
        fin, _ = adsorb.add_adsorbate(slab, "H", site="fcc", site_index=0, height=1.0)
        # 末态原子顺序打乱（同元素随机重排）后 IDPP 仍应匹配
        for method in ("linear", "idpp"):
            res = neb.interpolate_neb(ini, fin, nimages=4, method=method)
            frames = res["frames"]
            self.assertEqual(len(frames), 6)
            # 轨迹连续（逐原子相邻帧位移应较小）
            max_step = max(float(np.max(np.linalg.norm((b.positions - f0.positions) @ np.linalg.inv(f0.cell.array), axis=1))) for f0, b in zip(frames[:-1], frames[1:]))
            self.assertLess(max_step, 0.6 * max(ini.cell.lengths()) / 2)
            # H 原子轨迹连续
            h_shift = np.linalg.norm((frames[-1].positions[-1] - frames[-2].positions[-1]) @ np.linalg.inv(frames[-1].cell.array))
            self.assertLess(h_shift, 0.5)
            # 首尾帧与输入仅差晶格平移
            cell = ini.cell.array
            d = (frames[0].positions - ini.positions) @ np.linalg.inv(cell)
            self.assertTrue(np.allclose(d - np.round(d), 0, atol=1e-6))
            d = (frames[-1].positions - fin.positions) @ np.linalg.inv(cell)
            self.assertTrue(np.allclose(d - np.round(d), 0, atol=1e-6))

    def test_neb_composition_mismatch(self):
        a = cu_bulk()
        b, _ = ops.add_atom(cu_bulk(), "H", [0, 0, 0])
        with self.assertRaises(ValueError):
            neb.interpolate_neb(a, b, nimages=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)


class TestPathAgent(unittest.TestCase):
    def test_readme_and_directory_tools_safety(self):
        with tempfile.TemporaryDirectory(prefix="cb_path_") as td:
            base = Path(td)
            root = base / "project"
            root.mkdir()
            (root / "readme").write_text("构建 Cu(111) 表面吸附 CO 模型并计算 DOS", encoding="utf-8")
            path, text = path_agent.read_readme(root)
            self.assertIsNotNone(path)
            self.assertIn("Cu(111)", text)
            self.assertEqual(path_agent.read_readme(base)[0], None)
            handlers = path_agent.make_tool_handlers(root)
            self.assertEqual(set(handlers), set(path_agent.PATH_TOOL_NAMES))
            # 新的计算路径根目录为 task-files/，不再创建 0.model/
            r = handlers["create_directory"]({"path": "task-files"})
            self.assertTrue(r["success"] and r["created"])
            self.assertEqual(r["relative_path"], "task-files")
            r2 = handlers["create_directory"]({"path": "task-files"})
            self.assertTrue(r2["success"])
            self.assertFalse(r2["created"])
            nested = handlers["create_directory"]({"path": "task-files/Cu/ads_CO/relax"})
            self.assertTrue(nested["success"] and (root / "task-files/Cu/ads_CO/relax").is_dir())
            # 0.model 已废弃：拒绝创建且不会落盘
            bad_model = handlers["create_directory"]({"path": "0.model"})
            self.assertFalse(bad_model["success"])
            self.assertIn("0.model", bad_model["error"])
            self.assertFalse((root / "0.model").exists())
            # 旧路径名 1.job/... 自动改写为 task-files/...（不再生成 1.job 目录）
            legacy = handlers["create_directory"]({"path": "1.job/Cu/freq"})
            self.assertTrue(legacy["success"], legacy)
            self.assertTrue(legacy.get("legacy_rewritten"))
            self.assertEqual(legacy["relative_path"], "task-files/Cu/freq")
            self.assertTrue((root / "task-files/Cu/freq").is_dir())
            self.assertFalse((root / "1.job").exists())
            # 越界路径必须被拒绝
            self.assertFalse(handlers["create_directory"]({"path": "../escape"})["success"])
            self.assertFalse(handlers["create_directory"]({"path": str(base / "outside")})["success"])
            self.assertFalse(handlers["check_path_exists"]({"path": "../outside"})["success"])
            # 同名的文件不能被当作目录覆盖/创建
            (root / "afile").write_text("x", encoding="utf-8")
            self.assertFalse(handlers["create_directory"]({"path": "afile"})["success"])
            chk = handlers["check_path_exists"]({"path": "task-files/Cu/ads_CO/relax"})
            self.assertTrue(chk["exists"] and chk["is_dir"] and chk["success"])
            tree = handlers["get_directory_tree"]({"path": "."})
            self.assertTrue(tree["success"])
            self.assertIn("task-files/", tree["tree"])
            self.assertNotIn("0.model/", tree["tree"])
            self.assertNotIn("1.job/", tree["tree"])
            self.assertEqual(len(path_agent.path_tools_schema()), 5)
            # 批量创建多个目录
            many = handlers["create_directories"]({"paths": ["task-files/Batch/relax", "task-files/Batch/freq"]})
            self.assertTrue(many["success"], many)
            self.assertTrue((root / "task-files/Batch/relax").is_dir())
            self.assertTrue((root / "task-files/Batch/freq").is_dir())
            # 结构化构建标准计算路径（自动规范化名称、补齐 relax、展开 optical/band、自动核验）
            built = handlers["build_calculation_paths"]({"systems": [
                {"structure": "Cu(111)", "adsorbates": ["*CO", "COOH"], "calculations": ["relax", "freq", "optical"]}
            ]})
            self.assertTrue(built["success"], built)
            for rel in ("task-files/Cu111/ads_CO/relax", "task-files/Cu111/ads_CO/freq",
                        "task-files/Cu111/ads_CO/optical/scf", "task-files/Cu111/ads_CO/optical/opt",
                        "task-files/Cu111/ads_COOH/relax"):
                self.assertTrue((root / rel).is_dir(), rel)
                self.assertIn(rel, built["verified"])
            dry = handlers["build_calculation_paths"]({"systems": [{"structure": "ZnO", "adsorbates": ["H"], "calculations": ["relax"]}], "dry_run": True})
            self.assertEqual(dry["paths"], ["task-files/ZnO/ads_H/relax"])
            self.assertFalse((root / "task-files/ZnO").exists())
            clean = handlers["build_calculation_paths"]({"systems": [{"structure": "Cu111", "adsorbates": ["CO"], "clean": True, "calculations": ["relax"]}]})
            self.assertEqual(clean["paths"], ["task-files/Cu111/relax", "task-files/Cu111/ads_CO/relax"])
            # examples/ 子目录下构建标准路径
            (root / "examples").mkdir(exist_ok=True)
            sub = handlers["build_calculation_paths"]({"systems": [{"structure": "Pt111", "adsorbates": ["O"], "calculations": ["relax"]}], "root": "examples"})
            self.assertTrue(sub["success"], sub)
            self.assertTrue((root / "examples/task-files/Pt111/ads_O/relax").is_dir())
            prompt = path_agent.build_system_prompt(root)
            self.assertIn("根目录", prompt)
            self.assertIn("task-files", prompt)
            self.assertNotIn("0.model", prompt)
            self.assertNotIn("1.job", prompt)

    def test_run_path_agent_tool_loop_with_fake_llm(self):
        with tempfile.TemporaryDirectory(prefix="cb_path_run_") as td:
            root = Path(td) / "proj"
            root.mkdir()
            calls = {"n": 0}

            def fake_stream(llm, messages, tools, **kwargs):
                n = len([m for m in messages if m.get("role") == "assistant" and m.get("tool_calls")])
                calls["n"] += 1
                if n == 0:
                    if kwargs.get("on_thinking"):
                        kwargs["on_thinking"]("规划路径")
                    if kwargs.get("on_content"):
                        kwargs["on_content"]("准备创建目录")
                    return {
                        "content": "准备创建目录", "reasoning": "规划路径",
                        "tool_calls": [
                            {"id": "c1", "name": "get_directory_tree", "arguments": json.dumps({"path": "."})},
                            {"id": "c2", "name": "create_directory", "arguments": json.dumps({"path": "0.model"})},
                            {"id": "c3", "name": "create_directory", "arguments": json.dumps({"path": "task-files/Cu/relax"})},
                            {"id": "c4", "name": "create_directory", "arguments": json.dumps({"path": "1.job/Cu/ads_CO/relax"})},
                        ],
                        "finish_reason": "tool_calls",
                    }
                if n == 1:
                    if kwargs.get("on_content"):
                        kwargs["on_content"]("逐一检查")
                    return {
                        "content": "逐一检查", "reasoning": "",
                        "tool_calls": [
                            {"id": "c5", "name": "check_path_exists", "arguments": json.dumps({"path": "task-files/Cu/relax"})},
                            {"id": "c6", "name": "check_path_exists", "arguments": json.dumps({"path": "task-files/Cu/ads_CO/relax"})},
                        ],
                        "finish_reason": "tool_calls",
                    }
                if kwargs.get("on_content"):
                    kwargs["on_content"]("全部完成")
                return {"content": "全部完成", "reasoning": "", "tool_calls": [], "finish_reason": "stop"}

            original = path_agent.llm_client.stream_chat_completion
            path_agent.llm_client.stream_chat_completion = fake_stream
            events = []
            try:
                result = path_agent.run_path_agent(
                    {"base_url": "http://fake", "model": "fake", "max_tool_rounds": 10}, root, "计算 Cu 吸附 CO",
                    on_event=lambda kind, data: events.append(kind),
                )
            finally:
                path_agent.llm_client.stream_chat_completion = original
            self.assertEqual(calls["n"], 3)
            self.assertEqual(result["rounds"], 3)
            self.assertFalse(result["hit_limit"])
            self.assertEqual(result["content"], "全部完成")
            self.assertIn("task-files", result["created"])
            self.assertIn("task-files/Cu/relax", result["created"])
            self.assertIn("task-files/Cu/ads_CO/relax", result["created"])
            self.assertIn("task-files/Cu/relax", result["verified"])
            self.assertIn("task-files/Cu/ads_CO/relax", result["verified"])
            self.assertTrue((root / "task-files/Cu/relax").is_dir())
            self.assertTrue((root / "task-files/Cu/ads_CO/relax").is_dir())
            self.assertFalse((root / "0.model").exists())
            self.assertFalse((root / "1.job").exists())
            self.assertIn("task-files/", result["tree"])
            self.assertNotIn("0.model", result["tree"])
            self.assertNotIn("1.job", result["tree"])
            for kind in ("start", "round_start", "thinking_delta", "content_delta", "tool_start", "tool_result", "done"):
                self.assertIn(kind, events)

    def test_readme_encodings_and_path_validation(self):
        with tempfile.TemporaryDirectory(prefix="cb_path_enc_") as td:
            root = Path(td) / "proj"
            root.mkdir()
            gbk_text = "模型1：Cu(111) 表面吸附 *CO2 / *COOH / *CO，计算优化、DOS 与 ZPE-TS 自由能。"
            (root / "readme").write_bytes(gbk_text.encode("gbk"))
            path, text = path_agent.read_readme(root)
            self.assertEqual(path, root / "readme")
            self.assertEqual(text, gbk_text)
            utf8_text = "构建 Pt(111) 4×4 slab，底部固定 2 层，计算 CO 吸附能与频率。"
            (root / "readme").write_bytes(b"\xef\xbb\xbf" + utf8_text.encode("utf-8"))
            _, text2 = path_agent.read_readme(root)
            self.assertEqual(text2, utf8_text)
            self.assertFalse(text2.startswith("\ufeff"))
            # 空 readme 应返回路径而非 None（弹窗据此区分“为空”与“不存在”）
            (root / "readme").write_bytes(b"")
            path3, text3 = path_agent.read_readme(root)
            self.assertIsNotNone(path3)
            self.assertEqual(text3, "")

            handlers = path_agent.make_tool_handlers(root)
            bad_star = handlers["create_directory"]({"path": "task-files/Pt111/ads_*CO2/relax"})
            self.assertFalse(bad_star["success"])
            self.assertIn("不符合规范", bad_star["error"])
            bad_cn = handlers["create_directory"]({"path": "task-files/Pt111/吸附CO/relax"})
            self.assertFalse(bad_cn["success"])
            self.assertFalse((root / "task-files" / "Pt111" / "ads_*CO2").exists())
            # 0.model 拒绝；合法 task-files/... 规范路径正常创建，并报告全部新建目录
            r0 = handlers["create_directory"]({"path": "0.model"})
            self.assertFalse(r0["success"])
            r1 = handlers["create_directory"]({"path": "task-files/Pt111/ads_CO2/freq"})
            self.assertTrue(r1["success"] and r1["created"])
            self.assertEqual(r1["created_paths"], ["task-files", "task-files/Pt111", "task-files/Pt111/ads_CO2", "task-files/Pt111/ads_CO2/freq"])
            chk = handlers["check_path_exists"]({"path": "task-files/Pt111/ads_CO2/freq"})
            self.assertTrue(chk["exists"] and chk["is_dir"])
            self.assertIn("存在（目录）", chk["message"])
            tree = handlers["get_directory_tree"]({"path": "."})
            self.assertIn("ads_CO2/", tree["tree"])
            self.assertIn("freq/", tree["tree"])
            # 旧写法 1.job 自动映射为 task-files（check_path_exists 同样兼容）
            chk_legacy = handlers["check_path_exists"]({"path": "1.job/Pt111/ads_CO2/freq"})
            self.assertTrue(chk_legacy["exists"] and chk_legacy["relative_path"] == "task-files/Pt111/ads_CO2/freq")

    def test_run_path_agent_autofixes_missing_required_dirs(self):
        with tempfile.TemporaryDirectory(prefix="cb_path_auto_") as td:
            root = Path(td) / "proj"
            root.mkdir()

            def fake_stream(llm, messages, tools, **kwargs):
                return {"content": "已分析完成", "reasoning": "", "tool_calls": [], "finish_reason": "stop"}

            original = path_agent.llm_client.stream_chat_completion
            path_agent.llm_client.stream_chat_completion = fake_stream
            try:
                result = path_agent.run_path_agent(
                    {"base_url": "http://fake", "model": "fake", "max_tool_rounds": 5}, root, "计算 Cu 表面 CO 吸附",
                )
            finally:
                path_agent.llm_client.stream_chat_completion = original
            self.assertEqual(result["missing"], [])
            self.assertTrue((root / "task-files").is_dir())
            self.assertFalse((root / "0.model").exists())
            self.assertFalse((root / "1.job").exists())
            self.assertIn("task-files", result["created"])
            self.assertEqual(set(result["auto_created"]), {"task-files"})
            self.assertIn("task-files", result["verified"])
            self.assertTrue(result["tree"].startswith("proj/"))

    def test_task_files_allowed_under_user_subdir(self):
        """工作区为 workspace 根时用户指定 examples/ 子目录：task-files 出现在第二层也允许；旧根名 1.job 自动改写、0.model 拒绝。"""
        with tempfile.TemporaryDirectory(prefix="cb_path_sub_") as td:
            root = Path(td)
            (root / "examples").mkdir()
            handlers = path_agent.make_tool_handlers(root)
            r0 = handlers["create_directory"]({"path": "examples/0.model/Mat111"})
            self.assertFalse(r0["success"])
            self.assertFalse((root / "examples" / "0.model").exists())
            r1 = handlers["create_directory"]({"path": "examples/task-files/Mat111/ads_ABC/relax"})
            self.assertTrue(r1["success"], r1)
            self.assertTrue((root / "examples" / "task-files" / "Mat111" / "ads_ABC" / "relax").is_dir())
            r2 = handlers["create_directory"]({"path": "examples/task-files/Mat111/ads_ABC/freq"})
            self.assertTrue(r2["success"], r2)
            r_legacy = handlers["create_directory"]({"path": "examples/1.job/Mat111/ads_ABC/dos"})
            self.assertTrue(r_legacy["success"], r_legacy)
            self.assertTrue(r_legacy.get("legacy_rewritten"))
            self.assertTrue((root / "examples" / "task-files" / "Mat111" / "ads_ABC" / "dos").is_dir())
            self.assertFalse((root / "examples" / "1.job").exists())
            # 非规范目录仍拒绝汉字 / 空格 / *
            self.assertFalse(handlers["create_directory"]({"path": "examples/task-files/Mat111/ads_*ABC/relax"})["success"])
            self.assertFalse(handlers["create_directory"]({"path": "examples/task-files/Mat111/ads ABC/relax"})["success"])
            self.assertFalse(handlers["create_directory"]({"path": "examples/task-files/Mat111/吸附/relax"})["success"])
            # 提示词只使用新规范 task-files，不含旧目录 0.model / 1.job 与旧示例体系
            self.assertIn("task-files", path_agent.PATH_SYSTEM_PROMPT)
            self.assertNotIn("0.model", path_agent.PATH_SYSTEM_PROMPT)
            self.assertNotIn("1.job", path_agent.PATH_SYSTEM_PROMPT)
            self.assertIn("task-files", path_agent.build_system_prompt(root))
            self.assertNotIn("0.model", path_agent.build_system_prompt(root))
            self.assertNotIn("1.job", path_agent.build_system_prompt(root))
            self.assertNotIn("Pt111", path_agent.PATH_SYSTEM_PROMPT)
            self.assertNotIn("CoMn2O4", path_agent.build_system_prompt(root))
            self.assertNotIn("PMS", path_agent.build_system_prompt(root))


class TestMultimodalMessages(unittest.TestCase):
    def test_expand_and_strip_history_images(self):
        from app.agent import llm as llm_client

        with tempfile.TemporaryDirectory(prefix="cb_img_") as td:
            png = Path(td) / "shot.png"
            raw = b"\x89PNG\r\n\x1a\n" + b"0" * 32
            png.write_bytes(raw)
            history = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "查看截图"},
                    {"type": "image_path", "path": str(png), "alt": "shot.png"},
                    {"type": "image_path", "path": str(Path(td) / "missing.png")},
                ],
            }]
            expanded = llm_client.expand_history_images(history)
            parts = expanded[0]["content"]
            self.assertEqual(parts[1]["type"], "image_url")
            self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))
            self.assertEqual(parts[2]["type"], "text")  # 缺失文件降级为文字
            self.assertTrue(llm_client.messages_have_images(expanded))
            stripped = llm_client.strip_images_from_messages(expanded)
            self.assertIsInstance(stripped[0]["content"], str)
            self.assertIn("查看截图", stripped[0]["content"])
            self.assertIn("已移除截图图像", stripped[0]["content"])
            self.assertFalse(llm_client.messages_have_images(stripped))
            # 原历史保持紧凑（仍为 image_path，而不是 base64）
            self.assertEqual(history[0]["content"][1]["type"], "image_path")





class TestSpecialistAgents(unittest.TestCase):
    class _DummyController:
        def __init__(self, workspace):
            self.workspace_dir = Path(workspace)
            self.last_workflow = None
            self.docs = []
            self.selection = []
            self.settings = {}

        def active_doc(self):
            return self.docs[0] if self.docs else None

        def require_atoms(self):
            doc = self.active_doc()
            if doc is None:
                raise ValueError("当前没有打开的结构文档")
            return doc.atoms

        def new_document(self, atoms, title, **kwargs):
            from types import SimpleNamespace

            doc = SimpleNamespace(title=title, atoms=atoms, path=kwargs.get("path"), dirty=kwargs.get("dirty", True),
                                  meta=dict(kwargs.get("meta") or {}), kind=kwargs.get("kind", "structure"))
            self.docs.append(doc)
            return doc

        def replace_active_atoms(self, atoms, label="", keep_adsorbate_meta=False, clear_selection=True):
            doc = self.active_doc()
            doc.atoms = atoms
            if not keep_adsorbate_meta:
                doc.meta.pop("adsorbate", None)
                doc.meta.pop("adsorbates", None)

        def refresh_all(self, **kwargs):
            pass

        def audit_current_model(self):
            from app.core import audit as _audit

            doc = self.active_doc()
            meta = dict(getattr(doc, "meta", None) or {})
            meta.setdefault("kind", getattr(doc, "kind", "structure"))
            return _audit.audit_structure(doc.atoms, meta=meta)

    def test_plan_mode_guard_and_workflow(self):
        from app.agent import prompts, specialist_tools, tools

        self.assertEqual(len(tools.TOOLS), 73)
        # 计算 / 后处理 / 报告 / 知识库 / 语音相关工具已移除，仅保留建模与审查工具
        for removed in ("chgnet_check", "chgnet_freq", "chgnet_neb", "chgnet_wait_job",
                        "plot_energy_profile", "export_structure_image", "generate_research_report",
                        "collect_report_materials", "kb_search", "kb_research", "kb_add_file", "kb_reindex"):
            self.assertNotIn(removed, tools.TOOLS, removed)
        for name in ("cleave_surface", "add_adsorbate", "audit_model", "inspect_slab", "analyze_bonds",
                     "analyze_symmetry", "measure_geometry", "compare_structures", "wrap_atoms", "strip_adsorbates",
                     "build_calculation_paths", "create_directories", "mp_search", "mp_import_cif", "present_workflow",
                     "cod_search", "cod_import_cif", "local_structure_library_info", "local_structure_search",
                     "local_structure_import", "convert_structure", "chgnet_relax", "chgnet_bulk",
                     "chgnet_single_point", "plan_amorphous_protocol", "build_amorphous_structure", "calculate_rdf",
                     "find_inequivalent_adsorption_sites", "analyze_structure_topology",
                     "enumerate_adsorption_configurations", "deduplicate_adsorption_configurations",
                     "list_adsorption_candidates", "ask_user"):
            self.assertIn(name, tools.TOOLS, name)
        # 统一主控智能体：执行模式可用全部工具；计划模式仅只读 + 流程图
        self.assertIsNone(specialist_tools.allowed_tools_for("orchestrator", "execute"))
        for name in ("cleave_surface", "add_adsorbate", "mp_search", "mp_import_cif", "present_workflow"):
            ok_exec, _ = specialist_tools.tool_allowed(name, "orchestrator", "execute")
            self.assertTrue(ok_exec, name)
        plan_allowed = specialist_tools.allowed_tools_for("orchestrator", "plan")
        self.assertIn("present_workflow", plan_allowed)
        self.assertIn("mp_search", plan_allowed)
        for ro in ("audit_model", "inspect_slab", "analyze_bonds", "analyze_symmetry", "measure_geometry", "compare_structures",
                   "cod_search", "local_structure_library_info", "local_structure_search", "plan_amorphous_protocol",
                   "calculate_rdf", "find_inequivalent_adsorption_sites", "analyze_structure_topology",
                   "deduplicate_adsorption_configurations", "list_adsorption_candidates", "ask_user"):
            self.assertIn(ro, plan_allowed, ro)
        for rw in ("cleave_surface", "add_adsorbate", "save_structure", "wrap_atoms", "strip_adsorbates",
                   "create_directory", "create_directories", "build_calculation_paths", "mp_import_cif",
                   "cod_import_cif", "local_structure_import", "convert_structure",
                   "chgnet_relax", "chgnet_bulk", "chgnet_single_point", "build_amorphous_structure",
                   "enumerate_adsorption_configurations"):
            self.assertNotIn(rw, plan_allowed, rw)
        self.assertIn("get_directory_tree", plan_allowed)
        self.assertIn("check_path_exists", plan_allowed)
        ok, reason = specialist_tools.tool_allowed("cleave_surface", "orchestrator", "plan")
        self.assertFalse(ok)
        self.assertIn("计划模式", reason)
        ok2, _ = specialist_tools.tool_allowed("present_workflow", "orchestrator", "plan")
        self.assertTrue(ok2)
        # 统一主控提示词专注于建模、审查与路径构建
        sys_prompt = prompts.SYSTEM_PROMPT
        for token in ("建模助手", "mp_import_cif", "cleave_surface", "audit_model", "inspect_slab",
                      "analyze_bonds", "analyze_symmetry", "measure_geometry", "compare_structures",
                      "build_calculation_paths", "present_workflow", "路径智能体", "吸附体系硬性约束",
                      "cod_search", "cod_import_cif", "local_structure_search", "convert_structure",
                      "chgnet_relax", "chgnet_bulk", "chgnet_single_point", "plan_amorphous_protocol",
                      "build_amorphous_structure", "calculate_rdf", "五段首尾连接", "Preparation", "Melting", "Quenching", "Equilibration",
                      "find_inequivalent_adsorption_sites", "enumerate_adsorption_configurations",
                      "analyze_structure_topology", "deduplicate_adsorption_configurations",
                      "list_adsorption_candidates", "严格授权规则", "仅生成模型",
                      "ask_user", "交互式提问", "交互式提问组件",
                      "吸附构型构建", "不等效", "空间拓扑", "WL 拓扑哈希"):
            self.assertIn(token, sys_prompt, token)
        for removed in ("plot_energy_profile", "generate_research_report", "export_structure_image",
                        "kb_search", "能量台阶图", "写报告子智能体"):
            self.assertNotIn(removed, sys_prompt, removed)
        for removed in ("plot_energy_profile", "generate_research_report", "export_structure_image",
                        "kb_search", "能量台阶图", "写报告子智能体"):
            self.assertNotIn(removed, prompts.PLAN_MODE_INSTRUCTION, removed)
            self.assertNotIn(removed, prompts.CONFIRMED_PLAN_INSTRUCTION, removed)
        self.assertIn("cod_search", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("plan_amorphous_protocol", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("calculate_rdf", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("find_inequivalent_adsorption_sites", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("analyze_structure_topology", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("deduplicate_adsorption_configurations", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("enumerate_adsorption_configurations", prompts.PLAN_MODE_INSTRUCTION)  # 在写入工具拒绝列表说明中
        self.assertIn("PLAN MODE", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("present_workflow", prompts.PLAN_MODE_INSTRUCTION)
        # 设置中的智能体列表：仅保留建模相关的 5 个
        from app import settings as settings_mod

        self.assertEqual(
            list(settings_mod.AGENT_SPECS),
            ["orchestrator", "molecule", "surface", "adsorbate", "hetero", "path", "cod", "amorphous"],
        )
        with tempfile.TemporaryDirectory(prefix="cb_wf_") as td:
            ctrl = self._DummyController(td)
            result = tools.execute_tool(ctrl, "present_workflow", {
                "title": "测试流程",
                "steps": [
                    {"id": "s0", "title": "开始", "type": "start", "status": "pending", "agent": "主控智能体"},
                    {"id": "s1", "title": "构建模型", "type": "process", "agent": "建模工具", "depends_on": ["s0"]},
                    {"id": "s2", "title": "模型审查", "type": "decision", "agent": "模型审查", "depends_on": ["s1"], "true": "s3", "false": "s1"},
                    {"id": "s3", "title": "结束", "type": "end", "agent": "主控智能体", "depends_on": ["s2"]},
                ],
            })
            self.assertTrue(result["ok"], result)
            wf = result["data"]["workflow"]
            self.assertEqual(len(wf["steps"]), 4)
            self.assertEqual(ctrl.last_workflow["title"], "测试流程")
            # 泳道流程图：横轴=操作次序，纵轴=智能体/工具；比例不应过于扁长
            from app.gui import flowchart

            info = flowchart.flowchart_summary(wf)
            self.assertEqual(info["steps"], 4)
            self.assertEqual(info["lanes"], 3)
            self.assertEqual(info["cols"], 4)
            svg, fw, fh = flowchart.build_flowchart_svg(wf)
            self.assertIn("<svg", svg)
            self.assertGreater(fh, 200)
            self.assertLess(fw / fh, 4.5)
            # 节点略带透明度；连线/箭头在所有节点与资源池之后绘制（真正最后的最上层图层）
            self.assertIn('fill-opacity="0.85"', svg)
            self.assertLess(svg.index("data-node="), svg.index("marker-end="))
            self.assertLess(svg.index("智能体 / 工具资源池"), svg.index("marker-end="))
            self.assertGreater(svg.rindex("</g>"), svg.rindex("marker-end="))
            # 连线使用圆润的三次贝塞尔圆角 + 白色衬底；箭头改为开放式 V 形（非实心三角）
            self.assertIn(" C ", svg)
            self.assertIn('stroke="#FFFFFF" stroke-width="4.4"', svg)
            self.assertIn("M 2.3 1.9 L 10.6 6 L 2.3 10.1", svg)
            self.assertNotIn("L 10 5 L 0 10 z", svg)
            # 分层渲染：base 层不含连线，edge 透明层只含连线/箭头/标签，用于对话框 Z=100 独立叠层
            base_svg, edge_svg, lw, lh = flowchart.build_flowchart_layers(wf)
            self.assertEqual((lw, lh), (fw, fh))
            self.assertIn("data-node=", base_svg)
            self.assertNotIn("marker-end=", base_svg)
            self.assertNotIn("data-node=", edge_svg)
            self.assertIn("marker-end=", edge_svg)
            self.assertIn("M 2.3 1.9 L 10.6 6 L 2.3 10.1", edge_svg)
            self.assertTrue(flowchart.QGraphicsPixmapItem is not None)
            bad = tools.execute_tool(ctrl, "present_workflow", {"steps": []})
            self.assertFalse(bad["ok"])
            # 主智能体可直接创建/核验计算路径目录（限制在工作区内；新规范 task-files/，不创建 0.model/）
            mk_bad = tools.execute_tool(ctrl, "create_directory", {"path": "0.model"})
            self.assertFalse(mk_bad["ok"], mk_bad)
            self.assertFalse((Path(td) / "0.model").exists())
            mk = tools.execute_tool(ctrl, "create_directory", {"path": "task-files/Cu111/relax"})
            self.assertTrue(mk["ok"] and mk["data"]["created"], mk)
            self.assertTrue((Path(td) / "task-files" / "Cu111" / "relax").is_dir())
            chk = tools.execute_tool(ctrl, "check_path_exists", {"path": "task-files/Cu111/relax"})
            self.assertTrue(chk["ok"] and chk["data"]["exists"] and chk["data"]["is_dir"], chk)
            # 旧写法 1.job/... 兼容改写为 task-files/...
            mk_legacy = tools.execute_tool(ctrl, "create_directory", {"path": "1.job/Cu111/ads_CO/freq"})
            self.assertTrue(mk_legacy["ok"], mk_legacy)
            self.assertEqual(mk_legacy["data"]["relative_path"], "task-files/Cu111/ads_CO/freq")
            self.assertTrue((Path(td) / "task-files" / "Cu111" / "ads_CO" / "freq").is_dir())
            self.assertFalse((Path(td) / "1.job").exists())
            # 主控工具：结构化构建计算路径 + 批量创建目录
            built = tools.execute_tool(ctrl, "build_calculation_paths", {
                "systems": [{"structure": "Cu(111)", "adsorbates": ["*CO", "CHO"], "calculations": ["relax", "freq", "band"]}],
            })
            self.assertTrue(built["ok"], built)
            for rel in ("task-files/Cu111/ads_CO/relax", "task-files/Cu111/ads_CO/freq",
                        "task-files/Cu111/ads_CHO/relax", "task-files/Cu111/ads_CHO/band/scf",
                        "task-files/Cu111/ads_CHO/band/opt"):
                self.assertTrue((Path(td) / rel).is_dir(), rel)
            many = tools.execute_tool(ctrl, "create_directories", {"paths": ["task-files/Pt111/relax", "task-files/Pt111/ads_O/relax"]})
            self.assertTrue(many["ok"], many)
            self.assertTrue((Path(td) / "task-files" / "Pt111" / "ads_O" / "relax").is_dir())
            tree = tools.execute_tool(ctrl, "get_directory_tree", {"path": "."})
            self.assertTrue(tree["ok"] and "task-files" in tree["message"], tree)
            escape = tools.execute_tool(ctrl, "create_directory", {"path": "../outside_escape"})
            self.assertFalse(escape["ok"])

    def test_plan_confirmation_and_direct_execution_prompt(self):
        from app.agent import prompts
        from app.gui.chat_panel import looks_like_plan_confirmation

        # 计划确认 / 修改后直接执行识别
        for text in (
            "确认", "确认执行", "好的，开始吧", "没问题，按这个方案执行", "按修改后的方案执行",
            "确认修改后的方案", "把底部固定层数改成 1 层，然后按这个方案直接执行", "修改后直接执行",
            "开始执行", "执行吧", "确认，开始", "OK", "go ahead", "execute the plan",
        ):
            self.assertTrue(looks_like_plan_confirmation(text, True), text)
        for text in (
            "把频率改成只算吸附物", "确认，但是把底部层数改成 1 层", "可以，不过把吸附位点改成 bridge",
            "为什么这样安排？", "按这个方案执行吗？", "是否按这个方案执行", "构建 Cu(111) 表面 CO 吸附模型",
            "确认一下 Pt 的晶格常数是多少",
        ):
            self.assertFalse(looks_like_plan_confirmation(text, True), text)
        self.assertFalse(looks_like_plan_confirmation("确认执行", False))
        # 提示词：计划确认后直接按最终方案执行；路径结构与 Sci-Circle 规范一致（freq/dos 与 relax 同级）
        self.assertIn("计划已确认", prompts.CONFIRMED_PLAN_INSTRUCTION)
        self.assertIn("不要再次询问", prompts.CONFIRMED_PLAN_INSTRUCTION)
        self.assertIn("确认执行", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("**同级**", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("freq/dos", prompts.PLAN_MODE_INSTRUCTION)
        self.assertIn("与 `relax/` 同级", prompts.SYSTEM_PROMPT)
        self.assertIn("ads_<species>/freq", prompts.SYSTEM_PROMPT)
        self.assertIn("不要额外加 `clean/` 层", prompts.SYSTEM_PROMPT)
        self.assertIn("ads_<species>", path_agent.PATH_SYSTEM_PROMPT)
        self.assertIn("与 `relax/` **同级**", path_agent.PATH_SYSTEM_PROMPT)
        self.assertIn("build_calculation_paths", prompts.SYSTEM_PROMPT)
        self.assertIn("build_calculation_paths", path_agent.PATH_SYSTEM_PROMPT)
        self.assertIn("task-files", prompts.SYSTEM_PROMPT)
        self.assertIn("task-files", prompts.PLAN_MODE_INSTRUCTION)
        self.assertNotIn("0.model` 与 `1.job/`", prompts.PLAN_MODE_INSTRUCTION)
        self.assertNotIn("0.model", path_agent.PATH_SYSTEM_PROMPT)
        self.assertNotIn("1.job", path_agent.PATH_SYSTEM_PROMPT)
        # 提示词不得包含具体无关体系示例（防止模型把示例当成用户任务）
        for legacy in ("CoCu", "PMS", "CoMn2O4", "Ce@"):
            self.assertNotIn(legacy, prompts.SYSTEM_PROMPT, legacy)
            self.assertNotIn(legacy, prompts.PLAN_MODE_INSTRUCTION, legacy)
            self.assertNotIn(legacy, path_agent.PATH_SYSTEM_PROMPT, legacy)
        self.assertIn("会话任务锚点", prompts.build_task_anchor(self._DummyController("."), []))
        self.assertIn("不要停下询问", prompts.AUTO_CONTINUE_INSTRUCTION)
        wf = {"title": "测试方案", "steps": [
            {"id": "s0", "title": "创建路径", "agent": "路径工具", "detail": "task-files 计算路径", "type": "process"},
            {"id": "s1", "title": "模型审查", "agent": "模型审查", "depends_on": ["s0"], "type": "process"},
        ]}
        brief = prompts.workflow_brief(wf)
        self.assertIn("测试方案", brief)
        self.assertIn("创建路径", brief)
        self.assertIn("模型审查", brief)
        with tempfile.TemporaryDirectory(prefix="cb_wf_ctx_") as td:
            ctrl = self._DummyController(td)
            self.assertEqual(prompts.latest_workflow(ctrl, [{"type": "workflow", "payload": wf}]), wf)
            ctrl.last_workflow = wf
            ctrl.settings = {}
            ctrl.list_workspace_structures = lambda limit=12: []
            ctx = prompts.build_context_block(ctrl)
            self.assertIn("最近展示的流程图方案", ctx)
            self.assertIn("创建路径", ctx)

    def test_mp_cif_search_and_import(self):
        from app.agent import tools
        from app.core import mp_cif

        if not mp_cif.db_available():
            self.skipTest("本地 MP 晶体库 mp.db 不存在")
        info = mp_cif.library_info()
        self.assertTrue(info.get("ok"), info)
        self.assertGreaterEqual(int((info.get("stats") or {}).get("structures") or 0), 200000)
        with tempfile.TemporaryDirectory(prefix="cb_mp_") as td:
            ctrl = self._DummyController(td)
            result = tools.execute_tool(ctrl, "mp_search", {"query": "Cu", "size": 5, "sort": "hull"})
            self.assertTrue(result["ok"], result)
            self.assertIn("mp-30", result["message"])
            self.assertGreater(result["data"]["total_count"], 0)
            imported = tools.execute_tool(ctrl, "mp_import_cif", {"material_id": "mp-30", "cell": "conventional", "open_doc": True})
            self.assertTrue(imported["ok"], imported)
            data = imported["data"]
            self.assertEqual(data["formula"], "Cu")
            self.assertEqual(data["atoms"], 4)
            cif_path = Path(data["cif_path"])
            self.assertTrue(cif_path.is_file())
            self.assertIn("Cu", cif_path.read_text(encoding="utf-8", errors="ignore"))
            self.assertEqual(len(ctrl.docs), 1)
            self.assertEqual(len(ctrl.docs[0].atoms), 4)
            prim = tools.execute_tool(ctrl, "mp_import_cif", {"material_id": "mp-30", "cell": "primitive", "open_doc": False})
            self.assertTrue(prim["ok"], prim)
            self.assertEqual(prim["data"]["atoms"], 1)
            missing = tools.execute_tool(ctrl, "mp_search", {"query": "mp-999999999"})
            self.assertEqual((missing.get("data") or {}).get("total_count"), 0)
            bad_import = tools.execute_tool(ctrl, "mp_import_cif", {"material_id": "mp-999999999", "open_doc": False})
            self.assertFalse(bad_import["ok"])

    def test_session_mode_persistence(self):
        from app import sessions

        with tempfile.TemporaryDirectory(prefix="cb_sess_") as td:
            old_dir = sessions.DATA_DIR
            sessions.DATA_DIR = Path(td)
            try:
                data = sessions.create_session("测试会话")
                self.assertEqual(data.get("mode"), "plan")
                self.assertEqual(data.get("agent"), "orchestrator")
                data["mode"] = "execute"
                saved = sessions.save_session(data)
                self.assertEqual(saved.get("mode"), "execute")
                loaded = sessions.load_session(data["id"])
                self.assertEqual(loaded.get("mode"), "execute")
                path = sessions._session_path(data["id"])
                raw = json.loads(path.read_text(encoding="utf-8"))
                raw.pop("mode", None)
                raw.pop("agent", None)
                path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
                loaded2 = sessions.load_session(data["id"])
                self.assertEqual(loaded2.get("mode"), "plan")
                self.assertEqual(loaded2.get("agent"), "orchestrator")
            finally:
                sessions.DATA_DIR = old_dir

    def test_session_export_markdown_and_json(self):
        from app import sessions

        data = {
            "id": "s_export", "title": "导出测试会话", "mode": "plan",
            "created_at": 1700000000, "updated_at": 1700000100,
            "events": [
                {"type": "user", "text": "构建某个表面的吸附模型", "time": "10:00"},
                {"type": "thinking", "text": "先规划再建模", "seconds": 1.25},
                {"type": "workflow", "payload": {"title": "测试流程", "caption": "说明", "steps": [
                    {"id": "s0", "title": "建模", "agent": "建模工具", "type": "process", "status": "done",
                     "detail": "切面并吸附", "depends_on": []},
                    {"id": "s1", "title": "通过？", "agent": "模型审查", "type": "decision", "true": "s0", "false": "s1"},
                ]}},
                {"type": "tool", "name": "create_directory", "args": {"path": "task-files/Cu111/relax"},
                 "result": {"ok": True, "message": "目录创建成功：task-files/Cu111/relax/", "data": {"relative_path": "task-files/Cu111/relax"}}, "seconds": 0.12},
                {"type": "tool", "name": "capture_viewer_screenshot", "args": {},
                 "result": {"ok": True, "message": "已截取当前 3D 视图", "data": {"image_attached": True, "image_path": "screenshots/a.png"}}, "seconds": 1.0},
                {"type": "notice", "text": "已确认计划", "kind": "success"},
                {"type": "error", "title": "工具失败", "message": "路径不存在", "hint": "检查路径"},
                {"type": "assistant", "text": "## 结论\n\n已完成建模与审查。"},
                {"type": "footer", "text": "完成 · 用时 3.0 s"},
            ],
            "llm_history": [{"role": "user", "content": "构建某个表面的吸附模型"}],
        }
        md = sessions.export_session_markdown(data)
        for token in ("# 导出测试会话", "## 用户", "构建某个表面的吸附模型", "先规划再建模", "<details>",
                      "### 流程图：测试流程", "| 1 | 建模工具 | 建模 |", "### 工具调用 · `create_directory`",
                      "目录创建成功：task-files/Cu111/relax/", "capture_viewer_screenshot", "图像已附加", "> ℹ️ **通知**", "> ❌ **工具失败**",
                      "## 智能体", "已完成建模与审查。", "完成 · 用时 3.0 s"):
            self.assertIn(token, md, token)
        self.assertNotIn("base64", md)
        js = sessions.export_session_json(data)
        parsed = json.loads(js)
        self.assertEqual(parsed["id"], "s_export")
        self.assertEqual(len(parsed["events"]), len(data["events"]))

    def test_history_compaction_anchor_and_midway_pause(self):
        from app.agent import prompts
        from app.gui.chat_panel import compact_history, looks_like_midway_pause

        hist = [{"role": "user", "content": "原始任务：只构建 A 体系吸附 B 的模型并审查"}]
        for i in range(40):
            hist.append({"role": "assistant", "content": "", "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "x", "arguments": "{}"}}
            ]})
            hist.append({"role": "tool", "tool_call_id": f"c{i}", "content": "工具结果" * 300})
        hist.append({"role": "user", "content": [{"type": "text", "text": "以下是图像"}, {"type": "image_path", "path": "a.png"}]})
        hist.append({"role": "assistant", "content": "最新最终回复"})
        out = compact_history(hist, max_items=12, max_chars=6000)
        self.assertLess(len(out), len(hist))
        self.assertEqual(out[0].get("role"), "user")
        self.assertIn("原始任务", out[0].get("content") or "")
        self.assertEqual(out[-1].get("content"), "最新最终回复")
        pending_ids: set[str] = set()
        for msg in out:
            if msg.get("role") == "assistant" and msg.get("tool_calls"):
                pending_ids = {tc.get("id") for tc in msg["tool_calls"]}
            elif msg.get("role") == "tool":
                self.assertIn(msg.get("tool_call_id"), pending_ids)
        wf = {"title": "严格方案", "steps": [
            {"id": "s0", "title": "仅建模用户要求的体系", "agent": "建模工具", "detail": "不添加额外体系", "type": "process"},
            {"id": "s1", "title": "模型审查", "agent": "模型审查", "type": "process", "depends_on": ["s0"]},
        ]}
        events = [
            {"type": "user", "text": "只构建 A 体系吸附 B"},
            {"type": "workflow", "payload": wf},
            {"type": "user", "text": "继续，直到审查通过"},
        ]
        with tempfile.TemporaryDirectory(prefix="cb_anchor_") as td:
            ctrl = self._DummyController(td)
            anchor = prompts.build_task_anchor(ctrl, events)
            self.assertIn("会话任务锚点", anchor)
            self.assertIn("只构建 A 体系吸附 B", anchor)
            self.assertIn("继续，直到审查通过", anchor)
            self.assertIn("严格方案", anchor)
            self.assertIn("提示词、工具参数说明", anchor)
            self.assertIn("禁止中途停下询问", anchor)
        for text in ("需要我直接执行吗？", "建议的下一步（可直接说“按方案继续”，我连续做完）",
                     "需要我继续完成剩余体系吗？", "是否继续执行剩余步骤？", "你确认后我就开始。"):
            self.assertTrue(looks_like_midway_pause(text), text)
        for text in ("已完成全部建模与审查。", "已完成：目录结构创建并核验。", "如需进一步分析请告诉我。",
                     "全部模型已保存并审查通过。"):
            self.assertFalse(looks_like_midway_pause(text), text)

    def test_modeling_and_audit_tools(self):
        from app.agent import specialist_tools, tools
        from app.core import adsorb, surface

        cu = cu_bulk()
        slab = surface.cleave(cu, (1, 1, 1), thickness=8.0, vacuum=18.0, supercell=(4, 4))["slabs"][0]["atoms"]
        atoms, info = adsorb.add_adsorbate(slab, species="CO", site="ontop", site_index=0, height=2.0)
        meta = {"adsorbates": [{
            "name": "CO", "formula": "CO", "added_indices": info["added_indices"],
            "site_label": info["site"]["label"], "site_frac": info["site"].get("frac"),
            "anchor_element": info.get("anchor_element"),
        }]}
        with tempfile.TemporaryDirectory(prefix="cb_model_tools_") as td:
            ctrl = self._DummyController(td)
            ctrl.new_document(atoms, "Cu111+CO", dirty=False, kind="slab", meta=meta)
            # 只读工具在计划模式放行，写操作被拦截
            for name in ("inspect_slab", "analyze_bonds", "analyze_symmetry", "measure_geometry", "compare_structures"):
                self.assertIn(name, specialist_tools.allowed_tools_for("orchestrator", "plan"), name)
                ok_exec, _ = specialist_tools.tool_allowed(name, "orchestrator", "execute")
                self.assertTrue(ok_exec, name)
            for name in ("wrap_atoms", "strip_adsorbates"):
                ok_plan, _ = specialist_tools.tool_allowed(name, "orchestrator", "plan")
                self.assertFalse(ok_plan, name)
            # inspect_slab：吸附体系指标与约束
            r = tools.execute_tool(ctrl, "inspect_slab", {})
            self.assertTrue(r["ok"], r)
            self.assertTrue(r["data"]["checks"]["ab_recommended"])
            self.assertTrue(r["data"]["checks"]["vacuum_ok"])
            self.assertGreater(r["data"]["checks"]["image_distance"], 5.0)
            self.assertIn("吸附体系约束", r["message"])
            # analyze_bonds
            r = tools.execute_tool(ctrl, "analyze_bonds", {})
            self.assertTrue(r["ok"], r)
            self.assertGreaterEqual(r["data"]["bonds"], 40)
            self.assertEqual(r["data"]["overlaps"], [])
            self.assertIn("键长统计", r["message"])
            # measure_geometry：距离 / 键角 / 二面角（1-based）
            m1 = tools.execute_tool(ctrl, "measure_geometry", {"indices": [1, 2]})
            self.assertTrue(m1["ok"], m1)
            self.assertEqual(m1["data"]["results"][0]["kind"], "distance")
            self.assertGreater(m1["data"]["results"][0]["value"], 1.0)
            m2 = tools.execute_tool(ctrl, "measure_geometry", {"indices": [1, 2, 3]})
            self.assertTrue(m2["ok"], m2)
            self.assertEqual(m2["data"]["results"][0]["kind"], "angle")
            self.assertTrue(0.0 <= m2["data"]["results"][0]["value"] <= 180.0)
            m3 = tools.execute_tool(ctrl, "measure_geometry", {"queries": [{"indices": [1, 2, 3, 4]}, {"indices": [1, 2]}]})
            self.assertTrue(m3["ok"], m3)
            self.assertEqual([x["kind"] for x in m3["data"]["results"]], ["dihedral", "distance"])
            bad = tools.execute_tool(ctrl, "measure_geometry", {"indices": [1]})
            self.assertFalse(bad["ok"])
            # analyze_symmetry（体相 Cu 空间群 Fm-3m / 225）
            cu_doc = ctrl.new_document(cu, "Cu bulk", dirty=False, kind="structure")
            sym_cu = tools.execute_tool(ctrl, "analyze_symmetry", {"doc": "Cu bulk"})
            self.assertTrue(sym_cu["ok"], sym_cu)
            self.assertIn(sym_cu["data"]["number"], (225,))
            sym_slab = tools.execute_tool(ctrl, "analyze_symmetry", {})
            self.assertTrue(sym_slab["ok"], sym_slab)
            self.assertGreaterEqual(sym_slab["data"]["operations"], 1)
            # compare_structures：同文档 RMSD=0，不同结构报告原子数/组成差异
            cmp_same = tools.execute_tool(ctrl, "compare_structures", {"other": "Cu bulk", "reference": "Cu bulk"})
            self.assertTrue(cmp_same["ok"], cmp_same)
            self.assertAlmostEqual(cmp_same["data"]["rmsd"], 0.0, places=6)
            cmp_diff = tools.execute_tool(ctrl, "compare_structures", {"reference": "Cu111+CO", "other": "Cu bulk"})
            self.assertTrue(cmp_diff["ok"], cmp_diff)
            self.assertFalse(cmp_diff["data"]["same_natoms"])
            # audit_model 支持 doc 指定文档
            aud = tools.execute_tool(ctrl, "audit_model", {"doc": "Cu bulk"})
            self.assertIn("Cu bulk", aud["message"])
            # wrap_atoms：把一个原子平移出晶胞后折回
            from app.core import ops as _ops

            outside = atoms.copy()
            outside.positions[0] += outside.cell[0] * 1.5
            outside.positions[1] += outside.cell[1] * 1.5
            wrap = tools.execute_tool(ctrl, "wrap_atoms", {})
            self.assertFalse(wrap["data"]["moved"] > 0)  # 原始原子已在晶胞内
            ctrl.active_doc().atoms = outside
            wrap2 = tools.execute_tool(ctrl, "wrap_atoms", {})
            self.assertTrue(wrap2["ok"] and wrap2["data"]["moved"] >= 1, wrap2)
            self.assertLess(float(ctrl.active_doc().atoms.get_scaled_positions()[:, 0].max()), 1.0 + 1e-6)
            # strip_adsorbates：移除吸附物后恢复基底（保留 64 个 Cu）
            strip = tools.execute_tool(ctrl, "strip_adsorbates", {})
            self.assertTrue(strip["ok"], strip)
            self.assertEqual(strip["data"]["remaining"], len(slab))
            self.assertEqual(ctrl.active_doc().atoms.get_chemical_symbols().count("C"), 0)
            strip2 = tools.execute_tool(ctrl, "strip_adsorbates", {})
            self.assertFalse(strip2["ok"])

    def test_workflow_progress_tracker_modeling_lifecycle(self):
        from app.agent.workflow_progress import WorkflowProgressTracker, tracker_from_events

        wf = {"title": "建模方案", "steps": [
            {"id": "s0", "title": "启动与目录检查", "agent": "主控智能体", "type": "start", "detail": "get_directory_tree"},
            {"id": "s1", "title": "建 task-files 目录树", "agent": "路径工具", "type": "process", "detail": "build_calculation_paths"},
            {"id": "s2", "title": "切 Cu(111) slab", "agent": "建模工具", "type": "process", "detail": "cleave_surface 4×4, 固定底部 2 层"},
            {"id": "s2f", "title": "修复 slab", "agent": "建模工具", "type": "loop", "detail": "重新 cleave_surface / center_slab"},
            {"id": "s3", "title": "slab 模型审查", "agent": "模型审查", "type": "decision", "detail": "audit_model"},
            {"id": "s4", "title": "保存模型", "agent": "路径工具", "type": "io", "detail": "save_structure → task-files/Cu111/relax/POSCAR"},
            {"id": "s5", "title": "结束", "agent": "主控智能体", "type": "end", "detail": "汇总"},
        ]}
        tr = WorkflowProgressTracker(wf)
        snap = tr.snapshot()
        self.assertEqual(snap["progress"]["total"], 7)
        self.assertEqual((snap["progress"]["next"] or {}).get("id"), "s0")
        st = tr.on_tool_start("get_directory_tree", {"path": "."})
        self.assertEqual(st["id"], "s0")
        tr.on_tool_end("get_directory_tree", {"ok": True, "message": "目录树"})
        self.assertEqual(tr.steps[0]["status"], "done")
        tr.record_tool("create_directory", {"path": "task-files/Cu111/relax"}, {"ok": True, "message": "ok"})
        self.assertEqual(tr.steps[1]["status"], "done")
        self.assertEqual(tr.steps[5]["status"], "pending")
        tr.record_tool("cleave_surface", {"hkl": "111"}, {"ok": True, "message": "ok"})
        self.assertEqual(tr.steps[2]["status"], "done")
        self.assertEqual(tr.steps[4]["status"], "pending")
        tr.record_tool("audit_model", {}, {"ok": True, "message": "通过"})
        self.assertEqual(tr.steps[4]["status"], "done")
        tr.record_tool("save_structure", {"path": "task-files/Cu111/relax/POSCAR"}, {"ok": True, "message": "已保存"})
        self.assertEqual(tr.steps[5]["status"], "done")
        self.assertEqual(tr.steps[3]["status"], "skipped")  # 未触发的 loop 修正步骤
        tr.finish_turn()
        snap = tr.snapshot()
        self.assertEqual(snap["progress"]["done"], 6)
        self.assertEqual(snap["progress"]["skipped"], 1)
        self.assertTrue(snap["progress"]["all_done"])
        # 失败步骤可重试
        tr2 = WorkflowProgressTracker({"steps": [
            {"id": "a", "title": "切 Cu(111) slab", "agent": "建模工具", "type": "process"},
            {"id": "b", "title": "模型审查", "agent": "模型审查", "type": "decision"},
        ]})
        tr2.record_tool("cleave_surface", {}, {"ok": False, "message": "参数错误"})
        self.assertEqual(tr2.steps[0]["status"], "failed")
        tr2.record_tool("cleave_surface", {}, {"ok": True, "message": "成功"})
        self.assertEqual(tr2.steps[0]["status"], "done")
        events = [
            {"type": "workflow", "payload": wf},
            {"type": "tool", "name": "get_directory_tree", "args": {"path": "."}, "result": {"ok": True, "message": "ok"}},
            {"type": "tool", "name": "create_directory", "args": {"path": "task-files"}, "result": {"ok": True, "message": "ok"}},
        ]
        replayed = tracker_from_events(events)
        self.assertIsNotNone(replayed)
        self.assertEqual(replayed.snapshot()["progress"]["done"], 2)


class TestModelingPromptAndBranding(unittest.TestCase):
    def test_branding_and_focus(self):
        from app import __app_name__, __version__
        from app.agent import prompts

        self.assertEqual(__app_name__, "建模助手")
        self.assertTrue(__version__.startswith("2."))
        for legacy in ("表面催化demo", "plot_energy_profile", "generate_research_report", "export_structure_image"):
            self.assertNotIn(legacy, prompts.SYSTEM_PROMPT)
        self.assertIn("建模助手", prompts.SYSTEM_PROMPT)
        self.assertIn("CHGNet", prompts.SYSTEM_PROMPT)
        self.assertIn("COD", prompts.SYSTEM_PROMPT)

    def test_attachments_references_and_llm_content(self):
        from app.core import attachments as att_mod
        from app.agent import tools

        with tempfile.TemporaryDirectory(prefix="cb_att_") as td:
            ws = Path(td)
            (ws / "notes.txt").write_text("实验记录：Cu(111) 表面 CO 吸附构型 bridge。", encoding="utf-8")
            (ws / "with space.md").write_text("# 标题\n内容 XYZ", encoding="utf-8")
            img = ws / "shot.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
            refs = att_mod.parse_at_references("请结合 @notes.txt 与 @\"with space.md\" 分析，@notexist.txt 忽略", ws)
            names = [r["name"] for r in refs]
            self.assertEqual(names, ["notes.txt", "with space.md"])
            self.assertEqual(refs[1]["rel"], "with space.md")
            prepared = att_mod.prepare_attachment(img, ws)
            self.assertEqual(prepared["kind"], "image")
            prepared_txt = att_mod.prepare_attachment("notes.txt", ws)
            self.assertEqual(prepared_txt["kind"], "file")
            content = att_mod.build_llm_user_content("分析这些材料", [prepared_txt, prepared], ws, context="[状态上下文]")
            self.assertIsInstance(content, list)
            text = content[0]["text"]
            self.assertIn("【用户引用的附件】", text)
            self.assertIn("【引用文件内容（只读参考，按用户要求使用）】", text)
            self.assertIn("Cu(111) 表面 CO 吸附构型", text)
            self.assertIn("[状态上下文]", text)
            self.assertTrue(any(p.get("type") == "image_path" and p.get("path") == str(img.resolve()) for p in content))
            plain = att_mod.build_llm_user_content("看看文件", [prepared_txt], ws)
            self.assertIsInstance(plain, str)
            self.assertIn("实验记录", plain)
            # Office/PDF 不做正文提取（仅路径引用）
            pdf = ws / "paper.pdf"
            pdf.write_bytes(b"%PDF-1.4 binary")
            self.assertEqual(att_mod.read_reference_text(pdf), "")
            self.assertIn("analyze_bonds", tools.TOOLS)

    def test_vacuum_default_is_18(self):
        import inspect
        from app.core import hetero, surface
        from app.core.cleave_surface import service
        from app.agent import tools

        self.assertEqual(inspect.signature(surface.cleave).parameters["vacuum"].default, 18.0)
        self.assertEqual(inspect.signature(surface.surface_terminations).parameters["vacuum"].default, 18.0)
        self.assertEqual(inspect.signature(service.build_slabs).parameters["vacuum"].default, 18.0)
        self.assertEqual(inspect.signature(hetero.stack_layers).parameters["vacuum"].default, 18.0)
        schema = tools.TOOLS["cleave_surface"].parameters["properties"]["vacuum"]["description"]
        self.assertIn("18", schema)
        # 实际用默认参数切 slab：c 方向真空 ≥ 15 Å（满足吸附体系约束）
        from app.core import adsorb

        slab = surface.cleave(cu_bulk(), (1, 1, 1), thickness=9.0, supercell=(4, 4))["slabs"][0]["atoms"]
        self.assertGreaterEqual(adsorb.surface_metrics(slab)["vacuum"], 15.0)
        self.assertEqual(float(slab.info.get("cleave", {}).get("vacuum", 0.0)), 18.0)

    def test_flowchart_edge_routes_do_not_overlap(self):
        from app.gui import flowchart

        payload = {
            "title": "路由测试",
            "steps": [
                {"id": "a", "title": "开始", "agent": "L1", "type": "start"},
                {"id": "b", "title": "建模", "agent": "L1", "depends_on": ["a"]},
                {"id": "c", "title": "吸附", "agent": "L2", "depends_on": ["a"]},
                {"id": "d", "title": "并行", "agent": "L1", "depends_on": ["a"]},
                {"id": "e", "title": "通过?", "agent": "L2", "type": "decision", "depends_on": ["b", "c", "d"],
                 "true": "f", "false": "c", "loop_back": "b"},
                {"id": "f", "title": "结束", "agent": "L3", "type": "end", "depends_on": ["e"]},
                {"id": "g", "title": "自环", "agent": "L3", "depends_on": ["e"], "loop_back": "g"},
            ],
        }
        geom = flowchart.flowchart_geometry(payload)
        self.assertGreater(geom["corridor_h"], 0.0)
        routes = [r for r in geom["edge_routes"] if not r.get("skip")]
        self.assertGreaterEqual(len(routes), 9)

        def segments(points):
            segs = []
            for (x1, y1), (x2, y2) in zip(points, points[1:]):
                if abs(x1 - x2) < 0.05:
                    segs.append(("v", x1, min(y1, y2), max(y1, y2)))
                elif abs(y1 - y2) < 0.05:
                    segs.append(("h", y1, min(x1, x2), max(x1, x2)))
            return segs

        seg_lists = [segments(r["points"]) for r in routes]
        for i in range(len(seg_lists)):
            for j in range(i + 1, len(seg_lists)):
                for sa in seg_lists[i]:
                    for sb in seg_lists[j]:
                        if sa[0] != sb[0] or abs(sa[1] - sb[1]) > 0.3:
                            continue
                        overlap = min(sa[3], sb[3]) - max(sa[2], sb[2])
                        self.assertLessEqual(
                            overlap, 0.5,
                            f"流程图连线重叠: {routes[i]['edge']} 与 {routes[j]['edge']} 在 {sa} / {sb}",
                        )
        for r in routes:
            self.assertGreaterEqual(len(r["points"]), 2)
        base_svg, edge_svg, w, h = flowchart.build_flowchart_layers(payload)
        self.assertNotIn("marker-end=", base_svg)
        self.assertIn("marker-end=", edge_svg)
        self.assertGreater(h, 200)
        self.assertLess(w / h, 4.5)


class TestV21Features(unittest.TestCase):
    """v2.1 新功能：COD 检索 / 本地补充结构库 / 格式互转 / CHGNet 三工具 / 五段非晶协议 / run.bat 修复。"""

    class _Dummy:
        def __init__(self, workspace):
            self.workspace_dir = Path(workspace)
            self.docs = []
            self._active = -1
            self.settings = {}
            self.selection = []
            self.last_workflow = None

        def active_doc(self):
            return self.docs[self._active] if 0 <= self._active < len(self.docs) else None

        def require_atoms(self):
            return self.active_doc().atoms

        def new_document(self, atoms, title, **kwargs):
            from types import SimpleNamespace

            doc = SimpleNamespace(title=title, atoms=atoms, **kwargs)
            self.docs.append(doc)
            self._active = len(self.docs) - 1
            return doc

    def test_cod_search_params_and_mocked_tools(self):
        from unittest.mock import patch
        from app.agent import tools
        from app.core import cod

        self.assertEqual(cod.build_search_params("1010942", "auto"), {"id": "1010942"})
        self.assertEqual(cod.build_search_params("Ti O", "auto"), {"el1": "Ti", "el2": "O"})
        self.assertEqual(cod.build_search_params("225", "spacegroup"), {"space_group_number": "225"})
        self.assertEqual(cod.build_search_params("sg:225", "auto"), {"space_group_number": "225"})
        self.assertEqual(cod.build_search_params("doi:10.1021/ja9052569", "auto"), {"doi": "10.1021/ja9052569"})
        self.assertIn("TiO2", cod._formula_candidates("TiO2"))
        self.assertIn("O2 Ti", cod._formula_candidates("TiO2"))
        rec = cod.normalize_record({
            "file": "1010942", "formula": "- O2 Ti -", "chemname": "Titanium oxide", "sg": "I 41/a m d :1",
            "sgNumber": "141", "a": "3.73", "b": "3.73", "c": "9.37", "alpha": "90", "beta": "90", "gamma": "90",
            "year": "1924", "journal": "Z. Kristallogr.", "doi": "10.1/x", "title": "TiO2",
        })
        self.assertEqual(rec["cod_id"], "1010942")
        self.assertEqual(rec["formula"], "O2 Ti")
        self.assertEqual(rec["spacegroup_number"], 141)
        self.assertAlmostEqual(rec["cell"]["a"], 3.73)

        class FakeResp:
            def __init__(self, payload=None, text="", status_code=200):
                self._payload = payload
                self.text = text
                self.status_code = status_code

            def json(self):
                if self._payload is None:
                    raise ValueError("no json")
                return self._payload

        sample = [{"file": "900001", "formula": "O2 Ti", "sg": "I 41/a m d", "sgNumber": "141",
                   "a": "3.78", "b": "3.78", "c": "9.51", "alpha": "90", "beta": "90", "gamma": "90",
                   "year": "2020", "journal": "J. Test", "doi": "10.0/test", "title": "TiO2 test"}]
        cif_text = "data_900001\n_cell_length_a 3.78\n_cell_length_b 3.78\n_cell_length_c 9.51\nloop_\n_atom_site_label\n_atom_site_type_symbol\n_atom_site_fract_x\n_atom_site_fract_y\n_atom_site_fract_z\nTi1 Ti 0 0 0\nO1 O 0.3 0.3 0.2\n"
        calls = []

        def fake_get(url, params=None, headers=None, timeout=None, follow_redirects=True):
            calls.append((url, params))
            if url.endswith("/result"):
                if params.get("formula") == "TiO2":
                    return FakeResp([], "[]")
                if params.get("formula") == "O2 Ti":
                    return FakeResp(sample, "[]")
                return FakeResp(sample, "[]")
            if url.endswith("/900001.cif"):
                return FakeResp(None, cif_text)
            return FakeResp(None, "not found", status_code=404)

        with tempfile.TemporaryDirectory(prefix="cb_cod_") as td:
            ctrl = self._Dummy(td)
            with patch.object(cod.httpx, "get", fake_get):
                res = tools.execute_tool(ctrl, "cod_search", {"query": "TiO2", "size": 5})
                self.assertTrue(res["ok"], res)
                self.assertIn("900001", res["message"])
                self.assertIn("Hill", res["message"])
                self.assertEqual(res["data"]["total_count"], 1)
                self.assertEqual(res["data"]["results"][0]["cod_id"], "900001")
                # 请求包含化学式回退：先 TiO2 再 O2 Ti
                formula_calls = [p.get("formula") for u, p in calls if u.endswith("/result")]
                self.assertEqual(formula_calls[:2], ["TiO2", "O2 Ti"])
                imp = tools.execute_tool(ctrl, "cod_import_cif", {"cod_id": "900001"})
                self.assertTrue(imp["ok"], imp)
                self.assertTrue((Path(td) / "cod_cif" / "900001.cif").is_file())
                self.assertEqual(len(ctrl.docs), 1)
                self.assertEqual(ctrl.docs[0].meta["cod_id"], "900001")
                self.assertEqual(ctrl.docs[0].meta["source"], "COD")

    def test_format_conversion_roundtrip_all_formats(self):
        from app.agent import tools
        from app.core import adsorb, format_convert, surface

        slab = surface.cleave(cu_bulk(), (1, 1, 1), thickness=8.0, vacuum=18.0, supercell=(4, 4), fix_layers=1)["slabs"][0]["atoms"]
        atoms, _info = adsorb.add_adsorbate(slab, species="CO", site="ontop", site_index=0, height=2.0)
        n = len(atoms)
        symbols = atoms.get_chemical_symbols()
        with tempfile.TemporaryDirectory(prefix="cb_conv_") as td:
            ws = Path(td)
            ctrl = self._Dummy(ws)
            src = ws / "in.vasp"
            from app.core.io import write_structure

            write_structure(atoms, src, comment="fixed test")
            poscar_res = None
            for fmt in ("cif", "xsd", "car", "xyz", "pdb", "poscar"):
                out = f"conv/out.{fmt}"
                r = tools.execute_tool(ctrl, "convert_structure", {"input": "in.vasp", "output": out, "open_doc": False})
                self.assertTrue(r["ok"], f"{fmt}: {r}")
                self.assertTrue((ws / out).is_file())
                back, meta = format_convert.read_structure_any(ws / out, fmt)
                self.assertEqual(len(back), n, fmt)
                self.assertEqual(back.get_chemical_symbols(), symbols, fmt)
                if fmt not in ("xyz",):
                    self.assertTrue(np.allclose(sorted(back.cell.lengths()), sorted(atoms.cell.lengths()), atol=1e-2), fmt)
                else:
                    self.assertTrue(any("XYZ" in x for x in r["data"].get("notes") or []))
                if fmt == "cif":
                    self.assertTrue(any("Selective dynamics" in x for x in r["data"].get("notes") or []))
                if fmt == "poscar":
                    poscar_res = r
            # POSCAR 保留固定原子标记；非 POSCAR 转换给出提示
            self.assertEqual(int(format_convert.core_io.fixed_mask(format_convert.read_structure_any(ws / "conv/out.poscar")[0]).sum()), int(format_convert.core_io.fixed_mask(atoms).sum()))
            self.assertIsNotNone(poscar_res)
            self.assertEqual(poscar_res["data"].get("notes") or [], [])
            # 从当前活动文档转换（无 input）
            ctrl.new_document(atoms, "Cu111+CO", meta={}, dirty=False)
            r2 = tools.execute_tool(ctrl, "convert_structure", {"output": "doc_out.xsd", "open_doc": True})
            self.assertTrue(r2["ok"], r2)
            self.assertTrue((ws / "doc_out.xsd").is_file())
            self.assertEqual(len(ctrl.docs), 2)
            # 省略 output 时自动生成到 converted/
            r3 = tools.execute_tool(ctrl, "convert_structure", {"input": "conv/out.cif", "output_format": "car", "open_doc": False})
            self.assertTrue(r3["ok"], r3)
            self.assertTrue(str(r3["data"]["relative_path"]).startswith("converted/") and r3["data"]["relative_path"].endswith(".car"))

    def test_local_db_library_search_and_import(self):
        from app.agent import tools
        from app.core import local_db

        info = local_db.library_info()
        if not info.get("total"):
            self.skipTest("本地补充结构数据目录不存在")
        self.assertEqual(info["sources"]["CoRE-COFs_1242-v7.0"]["count"], 1242)
        self.assertGreaterEqual(info["sources"]["Crystal_structures-master"]["count"], 80)
        self.assertIn("MOFs", info["sources"]["Crystal_structures-master"]["categories"])
        self.assertIn("BiVO4", info["sources"]["Crystal_structures-master"]["categories"])
        with tempfile.TemporaryDirectory(prefix="cb_local_") as td:
            ctrl = self._Dummy(td)
            r = tools.execute_tool(ctrl, "local_structure_library_info", {})
            self.assertTrue(r["ok"], r)
            self.assertIn("CoRE-COFs_1242-v7.0", r["message"])
            # CoRE 元数据（Excel）与化学式解析
            cof = tools.execute_tool(ctrl, "local_structure_search", {"query": "COF-1", "source": "CoRE-COFs", "limit": 5})
            self.assertTrue(cof["ok"], cof)
            self.assertGreater(cof["data"]["total_count"], 0)
            self.assertTrue(any(x["formula"] for x in cof["data"]["results"]))
            self.assertTrue(any("COF" in (x["name"] or "") for x in cof["data"]["results"]))
            # 元素与类别过滤
            r2 = tools.execute_tool(ctrl, "local_structure_search", {"elements": "Ti O", "limit": 10})
            self.assertTrue(r2["ok"], r2)
            self.assertGreater(r2["data"]["total_count"], 0)
            for item in r2["data"]["results"]:
                els = set(item.get("elements") or [])
                self.assertTrue({"Ti", "O"}.issubset(els), item)
            r3 = tools.execute_tool(ctrl, "local_structure_search", {"query": "UiO-66", "limit": 5})
            self.assertTrue(r3["ok"] and r3["data"]["total_count"] >= 1, r3)
            entry = next(x for x in r3["data"]["results"] if x["format"] == "cif")
            imp = tools.execute_tool(ctrl, "local_structure_import", {"id": entry["id"], "target_format": "xsd", "open_doc": True})
            self.assertTrue(imp["ok"], imp)
            self.assertTrue(str(imp["data"]["relative_path"]).endswith(".xsd"))
            self.assertEqual(imp["data"]["output_format"], "xsd")
            self.assertTrue((Path(td) / imp["data"]["relative_path"]).is_file())
            self.assertEqual(len(ctrl.docs), 1)
            self.assertEqual(ctrl.docs[0].meta["source"], "Crystal_structures-master")
            self.assertEqual(len(ctrl.docs[0].atoms), 114)

    def test_amorphous_protocol_validation_and_continuity(self):
        from app.agent import tools
        from app.core import amorphous

        # image 预设与示意图时间轴 0–20–75–125–185–260 ps 完全一致
        img = amorphous.build_protocol(preset="image")
        self.assertEqual(img["total_duration_ps"], 260.0)
        self.assertEqual([st["duration_ps"] for st in img["stages"]], [20.0, 55.0, 50.0, 60.0, 75.0])
        self.assertEqual([st["start_time_ps"] for st in img["stages"]], [0.0, 20.0, 75.0, 125.0, 185.0])
        self.assertEqual([st["end_temperature"] for st in img["stages"]], [300.0, 1500.0, 1500.0, 300.0, 300.0])
        self.assertEqual(img["total_steps"], 260000)
        # 默认 standard：26 ps，与 image 同比例缩放 1/10
        std = amorphous.build_protocol(preset="standard")
        self.assertEqual(std["total_duration_ps"], 26.0)
        self.assertEqual(std["total_steps"], 26000)
        self.assertEqual([st["duration_ps"] for st in std["stages"]], [2.0, 5.5, 5.0, 6.0, 7.5])
        # 首尾连接：相邻阶段温度连续、时间/步数连续、斜坡子段首尾温度连续且步数守恒
        for proto in (img, std, amorphous.build_protocol(preset="quick")):
            val = amorphous.validate_protocol(proto)
            self.assertTrue(val["valid"])
            stages = proto["stages"]
            self.assertEqual(len(stages), 5)
            for a, b in zip(stages, stages[1:]):
                self.assertAlmostEqual(a["end_temperature"], b["start_temperature"], places=6)
                self.assertAlmostEqual(a["end_time_ps"], b["start_time_ps"], places=6)
                self.assertEqual(a["end_step"] + 1, b["start_step"])
            for a, b in zip(proto["segments"], proto["segments"][1:]):
                self.assertAlmostEqual(a["end_temperature"], b["start_temperature"], places=6)
                self.assertAlmostEqual(a["end_time_ps"], b["start_time_ps"], places=6)
                self.assertEqual(a["end_step"] + 1, b["start_step"])
            self.assertEqual(sum(s["steps"] for s in proto["segments"]), proto["total_steps"])
            self.assertAlmostEqual(proto["segments"][-1]["end_temperature"], stages[-1]["end_temperature"])
        # 参数错误：时长数量不对 / 熔化温度过低 / timestep 越界 / 不可整除 / 外部协议被篡改
        for kw in (dict(preset="custom", durations_ps=[1, 2, 3, 4]),
                   dict(preset="standard", timestep_fs=5.0),
                   dict(preset="standard", low_temperature=1500, melting_temperature=300),
                   dict(preset="standard", ramp_chunks=0),
                   dict(preset="custom", durations_ps=[0, 1, 1, 1, 1])):
            with self.assertRaises(Exception, msg=str(kw)):
                amorphous.build_protocol(**kw)
        # 熔化温度偏低（600 K）不再硬性拒绝，而是给出语义警告（温度参数可自由修改）
        low_melt = amorphous.build_protocol(preset="standard", melting_temperature=600)
        low_melt_val = amorphous.validate_protocol(low_melt)
        self.assertTrue(any("800" in w for w in low_melt_val["warnings"]), low_melt_val["warnings"])
        bad_gap = json.loads(json.dumps(std))
        bad_gap["stages"][1]["end_temperature"] = 1400.0  # Melting 结束 1400 与 plateau 起始 1500 不连续
        with self.assertRaisesRegex(ValueError, "首尾连接"):
            amorphous.validate_protocol(bad_gap)
        bad_time = json.loads(json.dumps(std))
        bad_time["stages"][3]["start_time_ps"] += 0.5
        with self.assertRaises(ValueError):
            amorphous.validate_protocol(bad_time)
        bad_steps = json.loads(json.dumps(std))
        bad_steps["stages"][0]["steps"] += 1
        with self.assertRaises(ValueError):
            amorphous.validate_protocol(bad_steps)
        # 工具：规划 + dry_run（不提交计算）
        with tempfile.TemporaryDirectory(prefix="cb_am_plan_") as td:
            ctrl = self._Dummy(td)
            plan = tools.execute_tool(ctrl, "plan_amorphous_protocol", {"preset": "quick"})
            self.assertTrue(plan["ok"], plan)
            self.assertIn("Preparation", plan["message"])
            self.assertIn("Melting (plateau)", plan["message"])
            self.assertEqual(plan["data"]["protocol"]["total_steps"], 2600)
            bad = tools.execute_tool(ctrl, "plan_amorphous_protocol", {"preset": "standard", "melting_temperature": 200})
            self.assertFalse(bad["ok"])
            warn_low = tools.execute_tool(ctrl, "plan_amorphous_protocol", {"preset": "standard", "melting_temperature": 600})
            self.assertTrue(warn_low["ok"], warn_low)
            self.assertTrue(any("800" in w for w in warn_low["data"]["validation"]["warnings"]))
            ctrl.new_document(cu_bulk(), "Cu bulk", meta={}, dirty=False)
            dry = tools.execute_tool(ctrl, "build_amorphous_structure", {
                "preset": "custom", "durations_ps": [0.002, 0.004, 0.002, 0.004, 0.002],
                "timestep_fs": 1.0, "ramp_chunks": 2, "dry_run": True,
            })
            self.assertTrue(dry["ok"], dry)
            self.assertTrue(dry["data"]["dry_run"])
            self.assertEqual(dry["data"]["protocol"]["total_steps"], 14)
            self.assertTrue((Path(td) / "amorphous_run").is_dir())
            poscar = next((Path(td) / "amorphous_run").rglob("POSCAR"))
            self.assertTrue(poscar.is_file())

    def test_chgnet_tools_registration_defaults_and_queue(self):
        import time as _time
        from unittest.mock import patch
        from app.agent import chgnet_tools, tools
        from app.core import chgnet_jobs

        schema = tools.TOOLS["chgnet_relax"].parameters["properties"]
        self.assertIn("fmax", schema)
        self.assertIn("0.05", schema["fmax"]["description"])
        for name in ("chgnet_relax", "chgnet_bulk", "chgnet_single_point"):
            self.assertIn(name, tools.TOOLS)
            ok_plan, _ = __import__("app.agent.specialist_tools", fromlist=["tool_allowed"]).tool_allowed(name, "orchestrator", "plan")
            self.assertFalse(ok_plan)
        # 内置运行器存在且不引用外部 ChgNetCalculater 路径
        core_dir = Path(__file__).resolve().parent.parent / "app" / "core"
        for fn in ("chgnet_opt_runner.py", "chgnet_aimd_runner.py"):
            src = (core_dir / fn).read_text(encoding="utf-8")
            self.assertNotIn("ChgNetCalculater", src)
            self.assertNotIn("D:\\software", src)
            self.assertTrue((core_dir / fn).is_file())
        opt_src = (core_dir / "chgnet_opt_runner.py").read_text(encoding="utf-8")
        self.assertIn('default=0.05', opt_src)
        # 工具默认参数：fmax=0.05 传入 start_opt
        with tempfile.TemporaryDirectory(prefix="cb_chg_") as td:
            ws = Path(td)
            from app.core.io import write_structure

            write_structure(cu_bulk(), ws / "POSCAR")
            ctrl = self._Dummy(ws)
            captured = {}
            fake_job = type("J", (), {"id": "fake_job_1"})()

            def fake_start_opt(workspace, input_path, **kwargs):
                captured.update({"workspace": workspace, "input": str(input_path), **kwargs})
                return fake_job

            fake_status = {"ok": True, "job_id": "fake_job_1", "status": "queued", "kind": "relax",
                           "title": "CHGNet 结构优化", "elapsed": 0.0, "work_dir": str(ws)}
            # 未得到用户明确 CHGNet 请求时，工具层必须阻止启动计算
            with patch.object(chgnet_jobs, "start_opt", side_effect=AssertionError("不应启动 CHGNet")):
                blocked = tools.execute_tool(ctrl, "chgnet_relax", {"input": "POSCAR"})
                self.assertFalse(blocked["ok"])
                self.assertIn("已阻止启动 CHGNet", blocked["message"])
            ctrl.chgnet_explicit_request = True
            with patch.object(chgnet_jobs, "start_opt", fake_start_opt), patch.object(chgnet_jobs.JOB_MANAGER, "status", lambda jid: dict(fake_status)):
                r = tools.execute_tool(ctrl, "chgnet_relax", {"input": "POSCAR"})
                self.assertTrue(r["ok"], r)
                self.assertEqual(r["data"]["job_id"], "fake_job_1")
                self.assertEqual(r["data"]["status"], "queued")
                self.assertEqual(captured["mode"], "relax")
                self.assertAlmostEqual(captured["fmax"], 0.05)
                self.assertEqual(captured["max_steps"], 300)
            # 输入非法
            self.assertFalse(tools.execute_tool(ctrl, "chgnet_relax", {"input": "missing.vasp"})["ok"])
            self.assertFalse(tools.execute_tool(ctrl, "chgnet_bulk", {"input": "POSCAR", "max_steps": 0})["ok"])
            self.assertFalse(tools.execute_tool(ctrl, "chgnet_single_point", {"input": "../outside"})["ok"])
        # 严格串行 FIFO 队列（用临时脚本模拟运行器）
        with tempfile.TemporaryDirectory(prefix="cb_queue_") as td:
            td_path = Path(td)
            script = td_path / "fake_runner.py"
            script.write_text(
                "import sys, time, pathlib\n"
                "tag, sleep_s, work = sys.argv[1], float(sys.argv[2]), sys.argv[3]\n"
                "p = pathlib.Path(work); p.mkdir(parents=True, exist_ok=True)\n"
                "(p / (tag + '_start.txt')).write_text(str(time.time()))\n"
                "print('start', tag, flush=True)\n"
                "time.sleep(sleep_s)\n"
                "(p / (tag + '_end.txt')).write_text(str(time.time()))\n"
                "print('end', tag, flush=True)\n",
                encoding="utf-8",
            )
            work = td_path / "work"
            manager = chgnet_jobs.ChgnetJobManager()
            job1 = chgnet_jobs.ChgnetJob(id="job1", kind="relax", title="t1", work_dir=str(work), argv=["a", "0.25", str(work)],
                                         script=str(script), log_path=str(td_path / "j1.log"))
            job2 = chgnet_jobs.ChgnetJob(id="job2", kind="bulk", title="t2", work_dir=str(work), argv=["b", "0.10", str(work)],
                                         script=str(script), log_path=str(td_path / "j2.log"))
            manager.submit(job1)
            manager.submit(job2)
            self.assertEqual(manager.wait("job1", 10.0).get("status"), "done")
            self.assertEqual(manager.wait("job2", 10.0).get("status"), "done")
            start1 = float((work / "a_start.txt").read_text())
            end1 = float((work / "a_end.txt").read_text())
            start2 = float((work / "b_start.txt").read_text())
            self.assertGreaterEqual(start2 + 0.005, end1)  # 第二任务在第一个结束后才启动

    def test_amorphous_protocol_custom_parameters(self):
        from app.agent import tools
        from app.core import amorphous

        # 1) 自定义 5 段阶段（温度/步数/步长均不同于示意图，且相邻段温度首尾连接）
        stages = [
            {"name": "preparation", "start_temperature": 400, "end_temperature": 400, "steps": 20},
            {"name": "melting", "start_temperature": 400, "end_temperature": 1200, "steps": 60, "ramp_chunks": 3},
            {"name": "melting_plateau", "start_temperature": 1200, "end_temperature": 1200, "steps": 40},
            {"name": "quenching", "start_temperature": 1200, "end_temperature": 500, "steps": 60, "ramp_chunks": 3},
            {"name": "equilibration", "start_temperature": 500, "end_temperature": 500, "steps": 50},
        ]
        proto = amorphous.build_protocol(stages=stages, timestep_fs=0.5)
        self.assertEqual(proto["total_steps"], 230)
        self.assertAlmostEqual(proto["total_duration_ps"], 0.115, places=6)
        self.assertEqual(proto["timestep_fs"], 0.5)
        self.assertEqual([st["start_temperature"] for st in proto["stages"]], [400, 400, 1200, 1200, 500])
        self.assertEqual([st["end_temperature"] for st in proto["stages"]], [400, 1200, 1200, 500, 500])
        self.assertEqual([st["duration_ps"] for st in proto["stages"]], [0.01, 0.03, 0.02, 0.03, 0.025])
        self.assertTrue(amorphous.validate_protocol(proto)["valid"])
        # 斜坡子段温度/时间/步数首尾连接且步数守恒
        for a, b in zip(proto["segments"], proto["segments"][1:]):
            self.assertAlmostEqual(a["end_temperature"], b["start_temperature"], places=6)
            self.assertAlmostEqual(a["end_time_ps"], b["start_time_ps"], places=6)
            self.assertEqual(a["end_step"] + 1, b["start_step"])
        self.assertEqual(sum(seg["steps"] for seg in proto["segments"]), 230)
        # 2) 用温度节点 + 统一步长 + 每段步数列表自定义
        proto2 = amorphous.build_protocol(
            preparation_temperature=350, melting_temperature=1100, equilibration_temperature=250,
            timestep_fs=0.5, steps=[10, 20, 10, 20, 10], ramp_chunks=4,
        )
        self.assertEqual(proto2["total_steps"], 70)
        self.assertAlmostEqual(proto2["total_duration_ps"], 0.035, places=6)
        self.assertEqual(proto2["timestep_fs"], 0.5)
        self.assertEqual([st["start_temperature"] for st in proto2["stages"]], [350, 350, 1100, 1100, 250])
        self.assertEqual([st["end_temperature"] for st in proto2["stages"]], [350, 1100, 1100, 250, 250])
        self.assertEqual([st["steps"] for st in proto2["stages"]], [10, 20, 10, 20, 10])
        # 3) durations_ps 与自定义 timestep 组合
        proto3 = amorphous.build_protocol(
            preset="custom", durations_ps=[0.002, 0.003, 0.002, 0.003, 0.002], timestep_fs=0.5,
            low_temperature=200, melting_temperature=900, ramp_chunks=2,
        )
        self.assertEqual(proto3["total_steps"], 24)
        self.assertAlmostEqual(proto3["total_duration_ps"], 0.012, places=6)
        # 4) 自定义 stages 未首尾连接 → 报错
        bad = [dict(x) for x in stages]
        bad[2]["start_temperature"], bad[2]["end_temperature"] = 1100, 1100  # 与 Melting 结束 1200 不连续
        with self.assertRaisesRegex(ValueError, "首尾连接"):
            amorphous.build_protocol(stages=bad, timestep_fs=0.5)
        # 5) 统一 timestep 校验：逐段不同步长拒绝；steps 与 durations_ps 不一致拒绝
        diff_dt = [dict(x) for x in stages]
        diff_dt[1]["timestep_fs"] = 1.0
        with self.assertRaises(ValueError):
            amorphous.build_protocol(stages=diff_dt, timestep_fs=0.5)
        with self.assertRaises(ValueError):
            amorphous.build_protocol(preset="custom", durations_ps=[1, 2, 3, 4, 5], steps=[10, 20, 30, 40, 50], timestep_fs=1.0)
        # 6) 工具层：stages / steps / 自定义温度与步长均通过 plan 与 dry_run 生效
        with tempfile.TemporaryDirectory(prefix="cb_am_custom_") as td:
            ctrl = self._Dummy(td)
            plan = tools.execute_tool(ctrl, "plan_amorphous_protocol", {
                "steps": [10, 20, 10, 20, 10], "preparation_temperature": 350, "melting_temperature": 1100,
                "equilibration_temperature": 250, "timestep_fs": 0.5,
            })
            self.assertTrue(plan["ok"], plan)
            self.assertEqual(plan["data"]["protocol"]["total_steps"], 70)
            self.assertEqual(plan["data"]["protocol"]["timestep_fs"], 0.5)
            self.assertEqual(plan["data"]["validation"]["temperature_path"][0], 350.0)
            plan_stages = tools.execute_tool(ctrl, "plan_amorphous_protocol", {"stages": stages, "timestep_fs": 0.5})
            self.assertTrue(plan_stages["ok"], plan_stages)
            self.assertEqual(plan_stages["data"]["protocol"]["total_steps"], 230)
            ctrl.new_document(cu_bulk(), "Cu bulk", meta={}, dirty=False)
            dry = tools.execute_tool(ctrl, "build_amorphous_structure", {"stages": stages, "timestep_fs": 0.5, "dry_run": True})
            self.assertTrue(dry["ok"], dry)
            self.assertEqual(dry["data"]["protocol"]["total_steps"], 230)
            bad_tool = tools.execute_tool(ctrl, "plan_amorphous_protocol", {"stages": bad, "timestep_fs": 0.5})
            self.assertFalse(bad_tool["ok"])

    def test_rdf_cubic_and_non_cubic_periodic(self):
        from app.agent import tools
        from app.core import rdf

        cu = bulk("Cu", "fcc", a=3.615).repeat((2, 2, 2))
        res = rdf.compute_rdf(cu, r_max=6.0, dr=0.05)
        self.assertTrue(res["ok"])
        self.assertEqual(res["n_atoms"], len(cu))
        self.assertAlmostEqual(res["metrics"]["first_peak_r"], 3.615 / math.sqrt(2), delta=0.06)
        self.assertAlmostEqual(res["metrics"]["coordination_number_first_shell"], 12.0, delta=0.05)
        # 非立方/三斜晶胞：对同一周期结构施加整数幺模矩阵变换（保持物理结构不变但晶胞为非正交三斜）
        M = np.array([[1, 1, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
        cell = np.asarray(cu.cell.array, dtype=float)
        frac = cu.get_scaled_positions(wrap=True)
        new_cell = M @ cell
        new_frac = frac @ np.linalg.inv(M)
        new_frac -= np.floor(new_frac)
        sheared = cu.copy()
        sheared.set_cell(new_cell)
        sheared.set_scaled_positions(new_frac)
        sheared.set_pbc(True)
        lat = structure.lattice_parameters(sheared)
        self.assertLess(lat["gamma"], 89.0)  # 非正交（非立方）晶胞
        res_tri = rdf.compute_rdf(sheared, r_max=6.0, dr=0.05)
        self.assertTrue(np.allclose(res["g_r"], res_tri["g_r"], atol=1e-4))
        self.assertTrue(np.allclose(res["coordination"], res_tri["coordination"], atol=1e-4))
        self.assertAlmostEqual(res_tri["metrics"]["coordination_number_first_shell"], 12.0, delta=0.05)
        # 六方非立方晶胞（hcp Ti）也可正常计算
        ti = bulk("Ti", "hcp", a=2.95, c=4.68).repeat((2, 2, 2))
        res_hex = rdf.compute_rdf(ti, r_max=5.0, dr=0.05)
        self.assertTrue(res_hex["ok"])
        self.assertGreater(res_hex["metrics"]["max_g"], 2.0)
        # 偏 RDF：Cu-Cu 与 Cu-O
        res_p = rdf.compute_rdf(cu, r_max=5.0, dr=0.05, pairs="Cu-Cu")
        self.assertIn("Cu-Cu", res_p["partials"])
        self.assertAlmostEqual(res_p["partials"]["Cu-Cu"]["metrics"]["coordination_number_first_shell"], 12.0, delta=0.05)
        # 非周期/无晶胞报错
        from ase import Atoms as _Atoms

        with self.assertRaises(ValueError):
            rdf.compute_rdf(_Atoms("Cu2", positions=[[0, 0, 0], [2.5, 0, 0]]))
        with self.assertRaises(ValueError):
            rdf.compute_rdf(cu, r_max=0.1)
        with self.assertRaises(ValueError):
            rdf.compute_rdf(cu, r_max=5.0, pairs="Cu-Fe")
        # 工具层 + CSV/PNG 输出 + 计划模式只读放行
        with tempfile.TemporaryDirectory(prefix="cb_rdf_") as td:
            ws = Path(td)
            ctrl = self._Dummy(ws)
            ctrl.new_document(cu, "Cu fcc", meta={}, dirty=False)
            r = tools.execute_tool(ctrl, "calculate_rdf", {"rmax": 5.0, "dr": 0.05, "pairs": "Cu-Cu"})
            self.assertTrue(r["ok"], r)
            self.assertIn("第一峰", r["message"])
            self.assertIn("周期性边界条件", r["message"])
            self.assertIn("Cu-Cu", r["message"])
            csv_path = Path(r["data"]["csv_path"])
            self.assertTrue(csv_path.is_file())
            self.assertTrue(str(r["data"]["relative_csv_path"]).startswith("rdf/"))
            self.assertTrue(r["data"]["r"])
            self.assertEqual(len(r["data"]["r"]), len(r["data"]["g_r"]))
            self.assertIn("Cu-Cu", r["data"]["partials"])
            if r["data"].get("image_path"):
                self.assertTrue(Path(r["data"]["image_path"]).is_file())
                self.assertTrue(str(r["data"].get("image_data_url") or "").startswith("data:image/png;base64,"))
                # 工具结果给 LLM 的文本不包含 base64
                self.assertNotIn("base64", tools.tool_result_for_llm(r).split("[data]")[0])
            # 输入文件路径模式 + 自定义输出路径
            from app.core.io import write_structure

            write_structure(cu, ws / "POSCAR", comment="Cu")
            r2 = tools.execute_tool(ctrl, "calculate_rdf", {"input": "POSCAR", "rmax": 4.0, "output": "analysis/cu_rdf", "plot": False})
            self.assertTrue(r2["ok"], r2)
            self.assertTrue((ws / "analysis" / "cu_rdf.csv").is_file())
            self.assertEqual(r2["data"].get("image_path"), "")
            self.assertFalse(tools.execute_tool(ctrl, "calculate_rdf", {"input": "missing.poscar"})["ok"])

    def test_run_bat_uses_crlf_and_launchers_ok(self):
        root = Path(__file__).resolve().parent.parent
        for name in ("run.bat", "run_debug.bat"):
            raw = (root / name).read_bytes()
            self.assertIn(b"\r\n", raw)
            self.assertNotIn(b"\n", raw.replace(b"\r\n", b""), f"{name} 含 LF-only 行尾（cmd.exe 会解析错乱）")
        bat = (root / "run.bat").read_text(encoding="utf-8")
        self.assertIn("main.py", bat)
        self.assertIn("start", bat)
        self.assertNotIn("/D \"%ROOT%\"", bat)


class TestV23AdsorbateTopology(unittest.TestCase):
    """v2.3 新功能：不等效吸附位点识别、单/多位点构型遍历构建、空间拓扑计算校验与近似重复归并。"""

    @staticmethod
    def _slab(hkl=(1, 1, 1), size=4):
        res = surface.cleave(cu_bulk(), hkl, thickness=8.0, vacuum=18.0, supercell=(size, size))
        return ops.center_slab(ops.align_normal_to_z(res["slabs"][0]["atoms"]))

    def test_inequivalent_sites_spglib_and_environment(self):
        from app.core import adsorption_builder

        slab111 = self._slab((1, 1, 1))
        info = adsorption_builder.find_inequivalent_sites(slab111)
        self.assertEqual(info["total_sites"], 96)
        self.assertEqual(info["counts_by_type"]["ontop"], 16)
        self.assertEqual(info["counts_by_type"]["bridge"], 48)
        self.assertEqual(info["counts_by_type"]["hollow"], 32)
        self.assertEqual(info["method"], "spglib")
        self.assertGreaterEqual(info["symmetry_operations"], 1)
        classes = {(c["type"], c["label"]): c for c in info["inequivalent"]}
        self.assertEqual(set(classes), {("ontop", "ontop"), ("bridge", "bridge"), ("hollow", "fcc"), ("hollow", "hcp")})
        expected_mult = {("ontop", "ontop"): 16, ("bridge", "bridge"): 48, ("hollow", "fcc"): 16, ("hollow", "hcp"): 16}
        for key, rep in classes.items():
            self.assertEqual(rep["multiplicity"], expected_mult[key], key)
            self.assertEqual(len(rep["equivalent_site_indices"]), expected_mult[key], key)
            self.assertTrue(rep["top_atoms_1based"], key)
            self.assertEqual(rep["environment"]["coordinated_top_elements"], ["Cu"] * (1 if key[0] == "ontop" else (2 if key[0] == "bridge" else 3)), key)
            self.assertIn("顶层配位", rep["environment"]["summary"])
            self.assertTrue(rep["environment"]["top_nearest_distances"])
            self.assertIsNotNone(rep["environment"]["second_layer_nearest"] or None)
        # 对称性等价位点全部覆盖
        covered = [i for rep in info["inequivalent"] for i in rep["equivalent_site_indices"]]
        self.assertEqual(sorted(covered), list(range(1, 97)))
        # Cu(100)：四重空位 hollow4（4 配位）应被识别并归类
        slab100 = self._slab((1, 0, 0))
        info100 = adsorption_builder.find_inequivalent_sites(slab100)
        self.assertEqual(info100["counts_by_type"].get("ontop"), 16)
        self.assertEqual(info100["counts_by_type"].get("bridge"), 32)
        self.assertEqual(info100["counts_by_type"].get("hollow"), 16)
        classes100 = {(c["type"], c["label"]): c for c in info100["inequivalent"]}
        self.assertIn(("hollow", "hollow4"), classes100)
        self.assertEqual(classes100[("hollow", "hollow4")]["coordination"], 4)
        self.assertEqual(classes100[("hollow", "hollow4")]["multiplicity"], 16)

    def test_single_multi_site_enumeration_and_height_adaptation(self):
        from app.core import adsorption_builder, molecules, topology

        slab = self._slab((1, 1, 1))
        # COOH：3 个非等价重原子锚定环境（C、羰基 O、羟基 O），3 个锚定原子对（C-O ×2、O-O）
        mol, mol_name = molecules.raw_molecule("COOH")
        canonical = molecules.anchor_index(mol, mol_name, None)
        single_anchors = adsorption_builder._select_single_anchors(mol, None, canonical)
        self.assertEqual(single_anchors[0], canonical)
        self.assertEqual(len(single_anchors), 3)
        self.assertEqual([mol.get_chemical_symbols()[i] for i in single_anchors].count("O"), 2)
        pairs = adsorption_builder._select_multi_anchor_pairs(mol, None)
        self.assertEqual(len(pairs), 3)
        self.assertTrue(any(sorted(p["elements"]) == ["O", "O"] for p in pairs))
        self.assertAlmostEqual(pairs[0]["distance"], 1.2, delta=0.05)
        # CO：单位点覆盖 C/O 两种锚定 × ontop/bridge/fcc/hcp 4 类不等效位点；多位点要求两锚定原子都与表面成键
        res = adsorption_builder.enumerate_adsorption_configurations(slab, "CO", max_models=24)
        cands = res["candidates"]
        self.assertGreaterEqual(len(cands), 8)
        self.assertLessEqual(len(cands), 24)
        self.assertGreaterEqual(res["total_generated"], res["total_valid_before_dedupe"])
        self.assertGreaterEqual(res["total_valid_before_dedupe"], res["total_deduped"])
        self.assertEqual(res["total_deduped"] - len(cands), res["truncated_by_max_models"])
        single = [c for c in cands if c["mode"] == "single"]
        multi = [c for c in cands if c["mode"] == "multi"]
        combos = {(c["anchor_elements"][0], c["site_labels"][0]) for c in single}
        expected = {(el, label) for el in ("C", "O") for label in ("ontop", "bridge", "fcc", "hcp")}
        self.assertTrue(expected.issubset(combos), combos)
        self.assertGreaterEqual(len(multi), 1)
        self.assertTrue(all(c["n_surface_bonds"] >= 2 and len(c.get("anchor_structure_indices") or []) == 2 for c in multi))
        # 四重/空位配位较远时自动降低锚定高度以保证成键（O 在 fcc/hcp 上从 2.0 降到 1.75 Å）
        o_hollow = [c for c in single if c["anchor_elements"] == ["O"] and c["site_labels"] in (["fcc"], ["hcp"])]
        self.assertEqual(len(o_hollow), 2)
        self.assertTrue(all(float(c["height"]) < 2.0 - 1e-6 for c in o_hollow))
        self.assertTrue(all(float(c["height"]) >= 0.9 for c in cands))
        for c, st in zip(cands, res["structures"]):
            v = topology.validate_adsorbate_topology(st, c["adsorbate_indices"], species="CO")
            self.assertTrue(v["ok"], (c["id"], v["errors"]))
            contact_ads = {x["ads_index"] for x in (v["metrics"].get("surface_contacts") or [])}
            for idx in c.get("anchor_structure_indices") or []:
                self.assertIn(idx, contact_ads, c["id"])
        # 去重后任意两个候选不构成近似重复
        descs = [topology.adsorption_descriptor(st, c["adsorbate_indices"]) for c, st in zip(cands, res["structures"])]
        for i in range(len(descs)):
            for j in range(i + 1, len(descs)):
                self.assertFalse(topology.configs_are_duplicates(descs[i], descs[j], tol=res["dedupe_tolerance"]))
        # 多锚定环境吸附物 COOH 单位点模式：C + 两个非等价 O 环境 × 4 类不等效位点
        res2 = adsorption_builder.enumerate_adsorption_configurations(slab, "COOH", modes="single", max_models=12)
        self.assertTrue(res2["candidates"])
        self.assertTrue(all(c["mode"] == "single" for c in res2["candidates"]))
        envs = {(c["anchor_atoms"][0], c["site_labels"][0]) for c in res2["candidates"]}
        self.assertEqual(len({a for a, _ in envs}), 3)
        self.assertEqual({label for _, label in envs}, {"ontop", "bridge", "fcc", "hcp"})
        for c, st in zip(res2["candidates"], res2["structures"]):
            v = topology.validate_adsorbate_topology(st, c["adsorbate_indices"], species="COOH")
            self.assertTrue(v["ok"], (c["id"], v["errors"]))

    def test_topology_validation_catches_bad_geometry(self):
        from app.core import topology

        slab = self._slab((1, 1, 1))
        good, info = adsorb.add_adsorbate(slab, "CO", site="ontop", site_index=0, height=2.0)
        ads_idx = info["added_indices"]
        res = topology.validate_adsorbate_topology(good, ads_idx, species="CO")
        self.assertTrue(res["ok"], res["errors"])
        self.assertEqual(res["metrics"]["surface_contact_count"], 1)
        self.assertAlmostEqual(res["metrics"]["lowest_adsorbate_height_above_top"], 2.0, places=4)
        self.assertAlmostEqual(res["metrics"]["min_adsorbate_surface_distance"], 2.0, places=4)
        self.assertEqual(res["metrics"]["template"]["pair_counts"], {"C–O": 1})
        # 通用空间拓扑：Cu slab 无重叠/过短接触；图哈希对原子编号置换不变
        spatial = topology.validate_spatial_topology(slab)
        self.assertTrue(spatial["ok"], spatial["errors"])
        topo_a = topology.compute_topology(good)
        perm = list(reversed(range(len(good))))
        topo_b = topology.compute_topology(good[perm])
        self.assertEqual(topo_a["graph_hash"], topo_b["graph_hash"])
        self.assertGreater(topo_a["bond_count"], 40)
        self.assertTrue(topo_a["bond_groups"])
        # 1) 吸附物压入表面：捕获重叠/过短键接触/穿入
        sub_idx = [i for i in range(len(good)) if i not in set(ads_idx)]
        _a, _b, n_hat = adsorb._inplane_basis(good[sub_idx])
        bad = good.copy()
        bad.positions[ads_idx] -= 1.2 * n_hat[None, :]
        res_bad = topology.validate_adsorbate_topology(bad, ads_idx, species="CO")
        self.assertFalse(res_bad["ok"])
        self.assertTrue(any(("重叠" in e or "偏短" in e or "穿入" in e) for e in res_bad["errors"]), res_bad["errors"])
        # 2) 拉断吸附物内部 C-O 键：模板内部成键拓扑不一致
        broken = good.copy()
        bond = broken.positions[ads_idx[1]] - broken.positions[ads_idx[0]]
        broken.positions[ads_idx[1]] += 3.0 * bond / max(float(np.linalg.norm(bond)), 1e-9)
        res_broken = topology.validate_adsorbate_topology(broken, ads_idx, species="CO")
        self.assertFalse(res_broken["ok"])
        self.assertTrue(any(("不一致" in e or "断裂" in e or "成键拓扑" in e) for e in res_broken["errors"]), res_broken["errors"])
        # 3) 内部键角异常（旧 CH3OH 错误模板 ∠O–C–H ≈ 70.5°）
        bad_xyz = (
            "O 0 0 0\nC 0.9192 0 1.0954\nH -0.8932 0 0.3518\n"
            "H -0.1016 0 1.4777\nH 1.0793 -0.89 0.4868\nH 1.0793 0.89 0.4868"
        )
        out_bad, info_bad = adsorb.add_adsorbate(
            slab, None, atoms_text=bad_xyz, anchor="O", site="ontop", site_index=0, height=2.0,
        )
        res_angle = topology.validate_adsorbate_topology(out_bad, info_bad["added_indices"], species="CH3OH")
        self.assertFalse(res_angle["ok"])
        self.assertTrue(any("键角异常" in e for e in res_angle["errors"]), res_angle["errors"])

    def test_adsorbate_tools_files_dedup_and_workflow(self):
        from app.agent import specialist_tools, tools
        from app.agent.workflow_progress import WorkflowProgressTracker
        from app.core import format_convert

        slab = self._slab((1, 1, 1))
        with tempfile.TemporaryDirectory(prefix="cb_ads_tools_") as td:
            ws = Path(td)
            ctrl = TestV21Features._Dummy(ws)
            ctrl.new_document(slab, "Cu111", dirty=False, kind="slab", meta={"kind": "slab"})
            # 计划模式放行只读工具，遍历构建（写文件）被拦截
            plan_allowed = specialist_tools.allowed_tools_for("orchestrator", "plan")
            for name in ("find_inequivalent_adsorption_sites", "analyze_structure_topology", "deduplicate_adsorption_configurations"):
                self.assertIn(name, plan_allowed, name)
                self.assertTrue(specialist_tools.tool_allowed(name, "orchestrator", "execute")[0], name)
            self.assertNotIn("enumerate_adsorption_configurations", plan_allowed)
            self.assertFalse(specialist_tools.tool_allowed("enumerate_adsorption_configurations", "orchestrator", "plan")[0])
            # 不等效位点工具
            r_sites = tools.execute_tool(ctrl, "find_inequivalent_adsorption_sites", {"site_type": "hollow"})
            self.assertTrue(r_sites["ok"], r_sites)
            self.assertEqual(r_sites["data"]["total_sites"], 96)
            self.assertEqual(len(r_sites["data"]["classes"]), 2)
            self.assertIn("fcc", r_sites["message"])
            self.assertIn("hcp", r_sites["message"])
            # 遍历构建工具：保存文件 + 侧车 + summary + 打开首个候选文档
            r_enum = tools.execute_tool(ctrl, "enumerate_adsorption_configurations", {
                "species": "CO", "max_models": 8, "output_dir": "ads_CO", "open_count": 1,
            })
            self.assertTrue(r_enum["ok"], r_enum)
            data = r_enum["data"]
            cands = data["candidates"]
            self.assertGreaterEqual(len(cands), 8)
            self.assertEqual(data["output_dir"], "ads_CO")
            out_dir = ws / "ads_CO"
            self.assertTrue((out_dir / "summary.json").is_file())
            self.assertTrue((out_dir / "summary.md").is_file())
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(len(summary["candidates"]), len(cands))
            self.assertEqual(data["opened_docs"], [ctrl.active_doc().title])
            self.assertEqual(len(ctrl.docs), 2)
            self.assertIn("M001", ctrl.active_doc().title)
            self.assertEqual(ctrl.active_doc().kind, "adsorption")
            for c in cands:
                self.assertTrue((ws / c["relative_file"]).is_file())
                self.assertTrue((out_dir / (Path(c["relative_file"]).name + ".meta.json")).is_file())
                self.assertTrue(all(int(i) >= 1 for i in c["adsorbate_indices"]))
            c0 = cands[0]
            side = json.loads((out_dir / (Path(c0["relative_file"]).name + ".meta.json")).read_text(encoding="utf-8"))
            self.assertEqual(side["species_template"], "CO")
            self.assertEqual(side["added_indices"], [i - 1 for i in c0["adsorbate_indices"]])
            self.assertTrue(side.get("anchor_structure_indices"))
            opened_entry = ctrl.active_doc().meta["adsorbates"][0]
            self.assertEqual(opened_entry["added_indices"], side["added_indices"])
            # 打开后的候选文档可被 audit_model / analyze_structure_topology 正常校验
            aud = tools.execute_tool(ctrl, "audit_model", {})
            self.assertTrue(aud["ok"], aud)
            r_top_doc = tools.execute_tool(ctrl, "analyze_structure_topology", {})
            self.assertTrue(r_top_doc["ok"], r_top_doc)
            self.assertEqual(len(r_top_doc["data"]["adsorbate_indices"]), 2)
            self.assertIn("WL 拓扑哈希", r_top_doc["message"])
            self.assertIn("吸附物空间拓扑校验", r_top_doc["message"])
            # 候选文件模式（读取侧车元数据与吸附物模板）
            r_top_file = tools.execute_tool(ctrl, "analyze_structure_topology", {"input": c0["relative_file"]})
            self.assertTrue(r_top_file["ok"], r_top_file)
            self.assertGreaterEqual(r_top_file["data"]["adsorption"]["metrics"]["surface_contact_count"], 1)
            self.assertIn("孤立分子模板", r_top_file["message"])
            # 破坏构型：压入表面后拓扑工具必须判为未通过并报告错误
            ads_idx0 = [i - 1 for i in c0["adsorbate_indices"]]
            bad = ctrl.active_doc().atoms.copy()
            sub_idx = [i for i in range(len(bad)) if i not in set(ads_idx0)]
            _a, _b, n_hat = adsorb._inplane_basis(bad[sub_idx])
            bad.positions[ads_idx0] -= 1.2 * n_hat[None, :]
            ctrl.new_document(
                bad, "bad_ads", dirty=False, kind="adsorption",
                meta={"kind": "adsorption", "adsorbates": [{
                    "name": "CO", "formula": "CO", "added_indices": ads_idx0, "site_label": "ontop",
                    "anchor_element": "C", "height": 2.0,
                }]},
            )
            r_bad = tools.execute_tool(ctrl, "analyze_structure_topology", {"species": "CO"})
            self.assertFalse(r_bad["ok"])
            self.assertTrue(r_bad["data"]["errors"])
            self.assertIn("❌", r_bad["message"])
            # 近似重复归并：复制首个候选并沿表面法向微扰 0.02 Å，仍应归并到同一唯一构型
            src = ws / c0["relative_file"]
            dup_path = out_dir / "COPY_of_M001.vasp"
            copied = src.read_bytes()
            dup_path.write_bytes(copied)
            at_copy, _meta = format_convert.read_structure_any(dup_path)
            at_copy.positions[ads_idx0] += 0.02 * n_hat[None, :]
            format_convert.write_structure_any(at_copy, dup_path, "poscar")
            side_copy = dict(side)
            side_copy["candidate_id"] = "COPY"
            side_copy["file"] = dup_path.name
            (out_dir / (dup_path.name + ".meta.json")).write_text(json.dumps(side_copy, ensure_ascii=False), encoding="utf-8")
            r_dedup = tools.execute_tool(ctrl, "deduplicate_adsorption_configurations", {"input_dir": "ads_CO"})
            self.assertTrue(r_dedup["ok"], r_dedup)
            self.assertEqual(r_dedup["data"]["input_count"], len(cands) + 1)
            self.assertEqual(r_dedup["data"]["unique_count"], len(cands))
            self.assertEqual(r_dedup["data"]["duplicate_count"], 1)
            multi_members = [cl for cl in r_dedup["data"]["clusters"] if len(cl["members"]) > 1]
            self.assertEqual(len(multi_members), 1)
            self.assertTrue(any("COPY_of_M001.vasp" in m for m in multi_members[0]["members"]))
            # 显式 files + adsorbate_indices 也支持
            r_dedup2 = tools.execute_tool(ctrl, "deduplicate_adsorption_configurations", {
                "files": [c0["relative_file"], Path(c0["relative_file"]).parent.joinpath("COPY_of_M001.vasp").as_posix()],
                "adsorbate_indices": "65-66",
            })
            self.assertTrue(r_dedup2["ok"], r_dedup2)
            self.assertEqual(r_dedup2["data"]["unique_count"], 1)
            self.assertEqual(r_dedup2["data"]["duplicate_count"], 1)
            # 工作流进度：吸附构型构建 / 空间拓扑步骤可被对应工具推进
            tracker = WorkflowProgressTracker({"steps": [
                {"id": "s0", "title": "识别不等效吸附位点", "agent": "吸附构型构建", "type": "process"},
                {"id": "s1", "title": "遍历构建吸附构型", "agent": "吸附构型构建", "type": "process"},
                {"id": "s2", "title": "空间拓扑校验与去重", "agent": "模型审查", "type": "decision"},
            ]})
            tracker.record_tool("find_inequivalent_adsorption_sites", {}, {"ok": True, "message": "ok"})
            tracker.record_tool("enumerate_adsorption_configurations", {}, {"ok": True, "message": "ok"})
            tracker.record_tool("analyze_structure_topology", {}, {"ok": True, "message": "ok"})
            self.assertEqual([s["status"] for s in tracker.steps], ["done", "done", "done"])


class TestV24Optimizations(unittest.TestCase):
    """v2.4 优化：化学优先级/单点方位角采样、图同构模板校验、对称性精确去重、多吸附物校验、更多表面回归。"""

    @staticmethod
    def _slab(cu, hkl=(1, 1, 1), size=4):
        res = surface.cleave(cu, hkl, thickness=8.0, vacuum=18.0, supercell=(size, size))
        return ops.center_slab(ops.align_normal_to_z(res["slabs"][0]["atoms"]))

    def test_graph_isomorphism_and_template_connectivity(self):
        from app.core import topology

        path = [[1], [0, 2], [1, 3], [2]]
        star = [[1, 2, 3], [0], [0], [0]]
        ok_is, mapping = topology.graph_isomorphic(["C"] * 4, path, ["C"] * 4, path)
        self.assertTrue(ok_is)
        self.assertEqual(sorted(mapping), [0, 1, 2, 3])
        self.assertEqual(sorted(mapping.values()), [0, 1, 2, 3])
        # 同为 C4、同为 3 条键但连接关系不同（路径 vs 星形）：图同构必须识别为不一致
        self.assertFalse(topology.graph_isomorphic(["C"] * 4, path, ["C"] * 4, star)[0])
        # 元素标签不同也不可同构
        self.assertFalse(topology.graph_isomorphic(["C"] * 4, path, ["C", "C", "N", "C"], path)[0])
        # 三元环路径/边数差异与元素标签匹配检查
        path2 = [[1], [0, 2], [1]]
        triangle = [[1, 2], [0, 2], [0, 1]]
        self.assertFalse(topology.graph_isomorphic(["C", "O", "C"], path2, ["C", "C", "O"], triangle)[0])
        self.assertTrue(topology.graph_isomorphic(["O", "C", "C"], path2, ["C", "C", "O"], [[1], [0, 2], [1]])[0])
        # 正常 COOH 吸附：模板图同构通过并记录最大键长偏差
        slab = self._slab(cu_bulk())
        good, info = adsorb.add_adsorbate(slab, "COOH", site="ontop", site_index=0, height=2.0)
        res = topology.validate_adsorbate_topology(good, info["added_indices"], species="COOH")
        self.assertTrue(res["ok"], res["errors"])
        tpl = res["metrics"]["template"]
        self.assertTrue(tpl["graph_isomorphic"])
        self.assertIsNotNone(tpl["max_bond_length_deviation"])
        self.assertLess(tpl["max_bond_length_deviation"], 0.3)
        # 拉断一根内部键：模板图同构失败
        ads_idx = info["added_indices"]
        broken = good.copy()
        # 找到任意一根 O-H 或 C-O 键拉长
        dmat = broken.get_all_distances(mic=False)
        pair = None
        for ii in range(len(ads_idx)):
            for jj in range(ii + 1, len(ads_idx)):
                i, j = ads_idx[ii], ads_idx[jj]
                if 0.5 < dmat[i, j] < 1.8:
                    pair = (i, j)
                    break
            if pair:
                break
        self.assertIsNotNone(pair)
        i, j = pair
        vec = broken.positions[j] - broken.positions[i]
        broken.positions[j] += 1.2 * vec / max(float(np.linalg.norm(vec)), 1e-9)
        res_b = topology.validate_adsorbate_topology(broken, ads_idx, species="COOH")
        self.assertFalse(res_b["ok"])
        self.assertTrue(any(("成键拓扑" in e or "连接关系" in e) for e in res_b["errors"]), res_b["errors"])

    def test_symmetry_aware_dedupe_and_orientation_sampling(self):
        from app.core import adsorption_builder, topology

        slab = self._slab(cu_bulk())
        site_info = adsorption_builder.find_inequivalent_sites(slab)
        sym_ops = site_info["_symmetry_ops"]
        ontop = [s for s in site_info["sites"] if s["type"] == "ontop"]
        # 两个对称等价的 ontop 位点（仅差晶格平移）→ 描述符相同，空间对称匹配后确认为同一种构型
        a1, i1 = adsorb.add_adsorbate(slab, "CO", frac_position=ontop[0]["frac"], height=2.0, orient="auto", anchor=0)
        a2, i2 = adsorb.add_adsorbate(slab, "CO", frac_position=ontop[1]["frac"], height=2.0, orient="auto", anchor=0)
        d1 = topology.adsorption_descriptor(a1, i1["added_indices"])
        d2 = topology.adsorption_descriptor(a2, i2["added_indices"])
        self.assertTrue(topology.configs_are_duplicates(d1, d2, tol=0.25))
        rmsd = topology.adsorbate_spatial_rmsd(a1, i1["added_indices"], a2, i2["added_indices"], sym_ops=sym_ops)
        self.assertLess(rmsd, 0.05)
        self.assertTrue(topology.structures_are_duplicates(
            a1, i1["added_indices"], a2, i2["added_indices"], desc_a=d1, desc_b=d2, tol=0.25, sym_ops=sym_ops,
        ))
        # COOH 单位点方位角采样 0/90°：同一位点/锚定原子应出现不同方位角构型，且精确判定不把它们误合并
        res = adsorption_builder.enumerate_adsorption_configurations(
            slab, "COOH", modes="single", azimuth_angles="0,90", max_models=24,
        )
        cands = res["candidates"]
        self.assertGreaterEqual(len(cands), 12)
        az_values = {float(c.get("azimuth_deg") or 0.0) for c in cands}
        self.assertEqual(az_values, {0.0, 90.0})
        self.assertIn("recommended", {c.get("priority") for c in cands})
        self.assertIn("extended", {c.get("priority") for c in cands})
        grouped: dict[tuple, list[int]] = {}
        for idx, c in enumerate(cands):
            key = (tuple(c.get("anchor_atoms") or []), tuple(c.get("site_labels") or []))
            grouped.setdefault(key, []).append(idx)
        pair_ok = False
        for key, idxs in grouped.items():
            az_map: dict[float, int] = {}
            for idx in idxs:
                az_map[float(cands[idx].get("azimuth_deg") or 0.0)] = idx
            if 0.0 in az_map and 90.0 in az_map:
                ia, ib = az_map[0.0], az_map[90.0]
                ca, cb = cands[ia], cands[ib]
                da = topology.adsorption_descriptor(res["structures"][ia], ca["adsorbate_indices"])
                db = topology.adsorption_descriptor(res["structures"][ib], cb["adsorbate_indices"])
                self.assertFalse(topology.structures_are_duplicates(
                    res["structures"][ia], ca["adsorbate_indices"], res["structures"][ib], cb["adsorbate_indices"],
                    desc_a=da, desc_b=db, tol=0.25, sym_ops=sym_ops,
                ))
                r = topology.adsorbate_spatial_rmsd(
                    res["structures"][ia], ca["adsorbate_indices"], res["structures"][ib], cb["adsorbate_indices"],
                    sym_ops=sym_ops,
                )
                self.assertGreater(r, 0.25)
                pair_ok = True
                break
        self.assertTrue(pair_ok, "应至少有一组同锚定原子/同位点在 0° 与 90° 方位角下均生成构型")
        # 所有候选都带化学优先级评分，且推荐构型优先排在前面
        for c in cands:
            self.assertIn(c.get("priority"), ("recommended", "extended"))
            self.assertIsNotNone(c.get("chemistry_score"))
        # 最小化学评分：包含默认锚定原子且无拓扑警告/合理高度 → 应为 recommended
        canon = [c for c in cands if c.get("anchor_atoms") == [1] and c.get("site_labels") == ["ontop"]]
        self.assertTrue(canon)
        self.assertEqual(canon[0]["priority"], "recommended")

    def test_multi_adsorbate_topology_validation(self):
        from app.agent import tools

        slab = self._slab(cu_bulk())
        out1, info1 = adsorb.add_adsorbate(slab, "CO", site="ontop", site_index=0, height=2.0)
        entry1 = {
            "name": "CO", "formula": "CO", "added_indices": list(info1["added_indices"]), "n_added": len(info1["added_indices"]),
            "site_label": info1["site"]["label"], "site_frac": info1["site"]["frac"], "height": 2.0, "anchor_element": "C",
        }
        fcc = adsorb.filter_sites(adsorb.find_adsorption_sites(slab), "fcc")
        out2, info2 = adsorb.add_adsorbate(
            out1, "CO", site="fcc", site_index=len(fcc) // 2, height=2.0, exclude_indices=info1["added_indices"],
        )
        adsorb.remap_adsorbate_indices([entry1], info2["index_map"])
        entry2 = {
            "name": "CO", "formula": "CO", "added_indices": list(info2["added_indices"]), "n_added": len(info2["added_indices"]),
            "site_label": info2["site"]["label"], "site_frac": info2["site"]["frac"], "height": 2.0, "anchor_element": "C",
        }
        with tempfile.TemporaryDirectory(prefix="cb_multi_ads_") as td:
            ctrl = TestV21Features._Dummy(Path(td))
            meta = {"kind": "adsorption", "adsorbates": [entry1, entry2], "adsorbate": entry2}
            ctrl.new_document(out2, "Cu111+2CO", dirty=False, kind="adsorption", meta=meta)
            r = tools.execute_tool(ctrl, "analyze_structure_topology", {"species": "CO"})
            self.assertTrue(r["ok"], r)
            self.assertEqual(len(r["data"].get("adsorbate_groups") or []), 2)
            self.assertEqual(len(r["data"].get("adsorption_groups") or []), 2)
            self.assertIn("多吸附物联合", r["message"])
            self.assertTrue(all(g.get("ok") for g in r["data"]["adsorption_groups"]))
            inter = r["data"].get("inter_group_distances") or []
            self.assertEqual(len(inter), 1)
            self.assertFalse(inter[0]["too_close"])
            # 把第二个吸附物移近到与第一个原子 ~0.6 Å：多吸附物联合校验必须报碰撞错误
            clash = out2.copy()
            g1 = list(entry1["added_indices"])
            g2 = list(entry2["added_indices"])
            cell = np.asarray(clash.cell.array, dtype=float)
            frac = clash.get_scaled_positions(wrap=True)
            best = None
            for i in g1:
                for j in g2:
                    df = frac[j] - frac[i]
                    df -= np.round(df)
                    vec = df @ cell
                    d = float(np.linalg.norm(vec))
                    if best is None or d < best[0]:
                        best = (d, i, j, vec)
            dmin, ia, ib, vec = best
            shift = (0.6 - dmin) * (vec / max(float(np.linalg.norm(vec)), 1e-9))
            clash.positions[g2] += shift
            ctrl.new_document(
                clash, "Cu111+2CO clash", dirty=False, kind="adsorption",
                meta={"kind": "adsorption", "adsorbates": [entry1, entry2], "adsorbate": entry2},
            )
            r_bad = tools.execute_tool(ctrl, "analyze_structure_topology", {"species": "CO"})
            self.assertFalse(r_bad["ok"])
            self.assertTrue(any("不同吸附物" in e for e in (r_bad["data"].get("errors") or [])), r_bad["data"].get("errors"))
            self.assertIn("❌", r_bad["message"])

    def test_complex_surfaces_cu110_pt111_alloy(self):
        from app.core import adsorption_builder

        # Cu(110)：ontop / bridge / hollow4（四重空位）
        cu = cu_bulk()
        cu110 = self._slab(cu, (1, 1, 0))
        info110 = adsorption_builder.find_inequivalent_sites(cu110)
        classes110 = {(c["type"], c["label"]): c for c in info110["inequivalent"]}
        self.assertEqual(set(classes110), {("ontop", "ontop"), ("bridge", "bridge"), ("hollow", "hollow4")})
        self.assertEqual(classes110[("bridge", "bridge")]["multiplicity"], 16)
        self.assertEqual(classes110[("hollow", "hollow4")]["multiplicity"], 16)
        res110 = adsorption_builder.enumerate_adsorption_configurations(cu110, "CO", max_models=8)
        self.assertTrue(res110["candidates"])
        labels110 = {lbl for c in res110["candidates"] for lbl in c["site_labels"]}
        self.assertTrue({"ontop", "bridge", "hollow4"}.issubset(labels110), labels110)
        for c, st in zip(res110["candidates"], res110["structures"]):
            v = adsorption_builder.topology.validate_adsorbate_topology(st, c["adsorbate_indices"], species="CO")
            self.assertTrue(v["ok"], (c["id"], v["errors"]))
        # Pt(111)：不同金属晶格常数下的 spglib 位点与单/多位点遍历
        pt = bulk("Pt", "fcc", a=3.924, cubic=True)
        pt111 = self._slab(pt)
        info_pt = adsorption_builder.find_inequivalent_sites(pt111)
        labels_pt = {(c["type"], c["label"]) for c in info_pt["inequivalent"]}
        self.assertEqual(labels_pt, {("ontop", "ontop"), ("bridge", "bridge"), ("hollow", "fcc"), ("hollow", "hcp")})
        res_pt = adsorption_builder.enumerate_adsorption_configurations(pt111, "CO", max_models=12)
        self.assertTrue(res_pt["candidates"])
        self.assertTrue({"single", "multi"}.issubset({c["mode"] for c in res_pt["candidates"]}))
        # 多元素/对称性破缺表面（Au 掺杂 Cu(111) 顶层）：不等效位点类增加，环境识别包含 Au 配位
        doped = self._slab(cu).copy()
        top_idx = max(range(len(doped)), key=lambda i: float(doped.positions[i, 2]))
        doped[top_idx].symbol = "Au"
        info_au = adsorption_builder.find_inequivalent_sites(doped)
        self.assertGreater(len(info_au["inequivalent"]), 4)
        self.assertLess(info_au["symmetry_operations"], 192)
        environments = [tuple(c["environment"].get("coordinated_top_elements") or []) for c in info_au["inequivalent"]]
        self.assertTrue(any("Au" in env for env in environments), environments)


class TestV25ModelOnlyOptimizations(unittest.TestCase):
    """v2.5 优化：CHGNet 显式授权守卫、候选库浏览/侧车元数据恢复、阈值可配置。"""

    @staticmethod
    def _slab():
        res = surface.cleave(cu_bulk(), (1, 1, 1), thickness=8.0, vacuum=18.0, supercell=(4, 4))
        return ops.center_slab(ops.align_normal_to_z(res["slabs"][0]["atoms"]))

    def test_chgnet_requires_explicit_user_request(self):
        from unittest.mock import patch
        from app.agent import chgnet_tools, tools
        from app.core import chgnet_jobs

        # 意图识别：仅建模/生成模型/去重等不触发 CHGNet；明确要求计算方法触发
        for text in (
            "枚举 Cu(111) 上 COOH 的单位点和多位点吸附构型并去重",
            "生成 Cu(100) 吸附 CO 的候选模型库，只生成模型",
            "审查当前吸附模型并输出拓扑报告",
            "对候选结构做空间拓扑验证，不要计算",
        ):
            self.assertFalse(chgnet_tools.text_requests_chgnet(text), text)
        for text in (
            "使用 CHGNet 对模型进行结构弛豫",
            "用 chgnet 算单点能",
            "做单点能计算并返回最大力",
            "对当前结构 relax，fmax 0.05",
            "构建非晶结构，运行五段熔融-淬火 AIMD",
        ):
            self.assertTrue(chgnet_tools.text_requests_chgnet(text), text)

        with tempfile.TemporaryDirectory(prefix="cb_chg_guard_") as td:
            ws = Path(td)
            from app.core.io import write_structure

            write_structure(cu_bulk(), ws / "POSCAR")
            ctrl = TestV21Features._Dummy(ws)
            with patch.object(chgnet_jobs, "start_opt", side_effect=AssertionError("不应启动")), \
                 patch.object(chgnet_jobs, "start_single_point", side_effect=AssertionError("不应启动")), \
                 patch.object(chgnet_jobs, "start_amorphous", side_effect=AssertionError("不应启动")):
                for name, args in (
                    ("chgnet_relax", {"input": "POSCAR"}),
                    ("chgnet_bulk", {"input": "POSCAR"}),
                    ("chgnet_single_point", {"input": "POSCAR"}),
                    ("build_amorphous_structure", {"preset": "quick", "input": "POSCAR"}),
                ):
                    res = tools.execute_tool(ctrl, name, args)
                    self.assertFalse(res["ok"], name)
                    self.assertIn("已阻止启动 CHGNet", res["message"], name)
                    self.assertIn("仅生成", res["message"], name)
                # 工具层即使被请求，也必须在 controller 明确授权后才允许启动；此处仅验证 dry_run 不被守卫拦截
                ctrl.new_document(cu_bulk(), "Cu bulk", dirty=False, meta={})
                dry = tools.execute_tool(ctrl, "build_amorphous_structure", {
                    "preset": "custom", "durations_ps": [0.002, 0.004, 0.002, 0.004, 0.002],
                    "timestep_fs": 1.0, "ramp_chunks": 2, "dry_run": True,
                })
                self.assertTrue(dry["ok"], dry)
                self.assertTrue(dry["data"]["dry_run"])
            # 提示词/注册表都必须明确禁止未授权自动 CHGNet
            from app.agent import prompts, specialist_tools

            self.assertIn("严格授权规则", prompts.SYSTEM_PROMPT)
            self.assertIn("仅生成模型", prompts.SYSTEM_PROMPT)
            self.assertNotIn("chgnet_relax", specialist_tools.allowed_tools_for("orchestrator", "plan"))

    def test_candidate_library_listing_and_sidecar_metadata(self):
        from app.agent import tools
        from app.core import candidate_meta, format_convert

        slab = self._slab()
        with tempfile.TemporaryDirectory(prefix="cb_cand_lib_") as td:
            ws = Path(td)
            ctrl = TestV21Features._Dummy(ws)
            ctrl.new_document(slab, "Cu111", dirty=False, kind="slab", meta={"kind": "slab"})
            r_enum = tools.execute_tool(ctrl, "enumerate_adsorption_configurations", {
                "species": "CO", "max_models": 8, "output_dir": "adsorbates/run_test", "open_count": 0,
            })
            self.assertTrue(r_enum["ok"], r_enum)
            cands = r_enum["data"]["candidates"]
            # 自动找到最近生成的 adsorbates/*/summary.json
            r_list = tools.execute_tool(ctrl, "list_adsorption_candidates", {})
            self.assertTrue(r_list["ok"], r_list)
            self.assertEqual(r_list["data"]["total_candidates"], len(cands))
            self.assertEqual(r_list["data"]["input_dir"], "adsorbates/run_test")
            self.assertIn("候选库", r_list["message"])
            self.assertIn("不会自动启动 CHGNet", r_list["message"])
            # 过滤：模式 / 优先级 / 位点 / 仅有效
            r_single = tools.execute_tool(ctrl, "list_adsorption_candidates", {"mode": "single"})
            self.assertTrue(r_single["ok"])
            self.assertTrue(all(c.get("mode") == "single" for c in r_single["data"]["candidates"]))
            r_rec = tools.execute_tool(ctrl, "list_adsorption_candidates", {"priority": "recommended", "only_valid": True})
            self.assertTrue(r_rec["ok"])
            self.assertTrue(all(c.get("priority") == "recommended" for c in r_rec["data"]["candidates"]))
            r_ontop = tools.execute_tool(ctrl, "list_adsorption_candidates", {"site_label": "ontop"})
            self.assertTrue(r_ontop["ok"])
            self.assertTrue(all("ontop" in (c.get("site_labels") or []) for c in r_ontop["data"]["candidates"]))
            self.assertFalse(tools.execute_tool(ctrl, "list_adsorption_candidates", {"input_dir": "missing_dir"})["ok"])
            # 侧车元数据读取与文档元数据恢复
            c0 = cands[0]
            cand_path = ws / c0["relative_file"]
            side = candidate_meta.load_candidate_meta(cand_path)
            self.assertEqual(side.get("species_template"), "CO")
            doc_meta = candidate_meta.candidate_doc_meta(side, fmt="poscar", natoms=len(slab) + 2)
            self.assertEqual(doc_meta.get("kind"), "adsorption")
            entry = doc_meta["adsorbates"][0]
            self.assertEqual(entry["added_indices"], c0["added_indices_0based"])
            self.assertEqual(entry["name"], "CO")
            self.assertEqual(entry["site_label"], c0["site_labels"][0])
            self.assertEqual(entry["priority"], c0.get("priority"))
            # 打开候选文件后可直接被 audit_model / analyze_structure_topology 识别
            ctrl2 = TestV21Features._Dummy(ws)
            doc_open = ctrl2.new_document(
                format_convert.read_structure_any(cand_path)[0], "reopened", path=str(cand_path),
                dirty=False, kind=doc_meta.get("kind", "structure"), meta=doc_meta,
            )
            self.assertEqual(len(ctrl2.docs), 1)
            r_topo = tools.execute_tool(ctrl2, "analyze_structure_topology", {})
            self.assertTrue(r_topo["ok"], r_topo)
            self.assertEqual(len(r_topo["data"]["adsorbate_indices"]), 2)

    def test_configurable_topology_thresholds(self):
        from app.agent import tools
        from app.core import topology

        slab = self._slab()
        good, info = adsorb.add_adsorbate(slab, "CO", site="ontop", site_index=0, height=2.0)
        ads_idx = info["added_indices"]
        base = topology.validate_adsorbate_topology(good, ads_idx, species="CO")
        self.assertTrue(base["ok"], base["errors"])
        self.assertEqual(base["metrics"]["thresholds"]["surface_min_factor"], 0.85)
        self.assertEqual(base["metrics"]["thresholds"]["internal_min_factor"], 0.75)
        # 提高表面接触下限系数：Cu–C 2.0 Å 低于 1.1×2.08 Å → 报过短错误
        strict_s = topology.validate_adsorbate_topology(good, ads_idx, species="CO", surface_min_factor=1.1)
        self.assertFalse(strict_s["ok"])
        self.assertTrue(any("1.1×半径和" in e for e in strict_s["errors"]), strict_s["errors"])
        # 提高内部键下限系数：C–O 1.14 Å 低于 0.9×1.42 Å → 报内部键过短
        strict_i = topology.validate_adsorbate_topology(good, ads_idx, species="CO", internal_min_factor=0.9)
        self.assertFalse(strict_i["ok"])
        self.assertTrue(any("0.9×半径和" in e for e in strict_i["errors"]), strict_i["errors"])
        # 穿入允差可调：人为下移 2.15 Å 使最低原子约为 -0.15 Å，默认告警；更小允差 0.1 Å 报错
        sub_idx = [i for i in range(len(good)) if i not in set(ads_idx)]
        _a, _b, n_hat = adsorb._inplane_basis(good[sub_idx])
        low = good.copy()
        low.positions[ads_idx] -= 2.15 * n_hat[None, :]
        loose = topology.validate_adsorbate_topology(low, ads_idx, species="CO", penetration_tolerance=0.40)
        tight = topology.validate_adsorbate_topology(low, ads_idx, species="CO", penetration_tolerance=0.02)
        self.assertTrue(any("0.40" in w or "略低于" in w for w in loose["warnings"]) or any("略低于" in w for w in loose["warnings"]))
        self.assertTrue(any("穿入" in e or "超过穿入允差" in e for e in tight["errors"]), tight["errors"])
        # 工具层参数传递与返回阈值
        with tempfile.TemporaryDirectory(prefix="cb_thr_") as td:
            ctrl = TestV21Features._Dummy(Path(td))
            ctrl.new_document(good, "Cu111+CO", dirty=False, meta={
                "kind": "adsorption",
                "adsorbates": [{"name": "CO", "formula": "CO", "added_indices": list(ads_idx), "anchor_element": "C", "site_label": "ontop"}],
            })
            r_ok = tools.execute_tool(ctrl, "analyze_structure_topology", {})
            self.assertTrue(r_ok["ok"], r_ok)
            r_strict = tools.execute_tool(ctrl, "analyze_structure_topology", {"surface_min_factor": 1.1})
            self.assertFalse(r_strict["ok"])
            self.assertEqual(r_strict["data"]["thresholds"]["surface_min_factor"], 1.1)
            self.assertIn("1.1", r_strict["message"])


class TestV26InteractiveQuestions(unittest.TestCase):
    """v2.6 交互式提问组件：ask_user 工具、会话内问题卡片、确认后继续执行、取消与会话导出。"""

    def test_ask_user_tool_normalization_and_guard(self):
        from app.agent import specialist_tools, tools

        ctrl = TestV21Features._Dummy(Path(tempfile.gettempdir()))
        res = tools.execute_tool(ctrl, "ask_user", {
            "title": "参数确认",
            "reason": "需要确认晶面与位点",
            "questions": [
                {"id": "facet", "question": "选择晶面", "options": ["Cu(111)", {"label": "Cu(100)", "description": "四方表面"}], "default": "Cu(111)"},
                {"question": "选择位点", "options": "ontop;bridge;fcc", "multiple": True, "default": ["ontop", "bridge"]},
                {"question": "附加说明", "allow_custom": True, "required": False},
            ],
        })
        self.assertTrue(res["ok"], res)
        self.assertTrue(res.get("pending_interaction", False) or (res.get("data") or {}).get("pending_interaction"))
        data = res["data"]
        self.assertTrue(data["pending_interaction"])
        self.assertEqual(data["title"], "参数确认")
        self.assertEqual(len(data["questions"]), 3)
        q0, q1, q2 = data["questions"]
        self.assertEqual([o["label"] for o in q0["options"]], ["Cu(111)", "Cu(100)"])
        self.assertEqual(q0["options"][1]["description"], "四方表面")
        self.assertEqual(q0["default"], ["Cu(111)"])
        self.assertEqual(q1["id"], "q2")
        self.assertTrue(q1["multiple"])
        self.assertEqual([o["label"] for o in q1["options"]], ["ontop", "bridge", "fcc"])
        self.assertEqual(q1["default"], ["ontop", "bridge"])
        self.assertTrue(q2["allow_custom"])
        self.assertFalse(q2["required"])
        # 非法问题
        self.assertFalse(tools.execute_tool(ctrl, "ask_user", {"questions": []})["ok"])
        self.assertFalse(tools.execute_tool(ctrl, "ask_user", {"questions": [{"question": "x", "options": [], "allow_custom": False}]})["ok"])
        # 计划模式允许使用交互组件
        self.assertIn("ask_user", specialist_tools.allowed_tools_for("orchestrator", "plan"))

    def test_interactive_question_panel_answer_cancel_and_export(self):
        import os
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")
        from PySide6.QtWidgets import QApplication, QCheckBox, QLineEdit, QRadioButton
        from app.gui.chat_panel import ChatPanel
        from app.gui.chat_widgets import QuestionBlock
        from app import sessions

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)
        with tempfile.TemporaryDirectory(prefix="cb_qpanel_") as td:
            ctrl = TestV21Features._Dummy(Path(td))
            ctrl._on_chat_changed = lambda: None
            panel = ChatPanel(ctrl)
            starts: list[int] = []
            panel._start_round = lambda *a, **k: starts.append(1)  # 不真正调用 LLM
            panel._set_busy(True)
            args = {
                "title": "吸附构型参数确认",
                "reason": "关键参数存在多种合理选择",
                "questions": [
                    {"id": "facet", "question": "选择晶面", "options": [{"label": "Cu(111)", "description": "密排面"}, {"label": "Cu(100)"}], "default": "Cu(111)"},
                    {"id": "sites", "header": "位点", "question": "选择考察位点", "options": ["ontop", "bridge", "fcc", "hcp"], "multiple": True, "default": ["ontop", "bridge"]},
                    {"id": "note", "question": "其他说明", "allow_custom": True, "required": False},
                ],
            }
            panel._history.append({
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "call_ask", "type": "function", "function": {"name": "ask_user", "arguments": "{}"}}],
            })
            panel._tool_calls_batch = [{"id": "call_ask", "name": "ask_user", "arguments": json.dumps(args, ensure_ascii=False)}]
            panel._run_tool_at(0)
            self.assertIsNotNone(panel._pending_question)
            self.assertEqual(starts, [])  # 等待用户回答，不继续下一轮
            self.assertTrue(panel._busy)
            blocks = [panel._vbox.itemAt(i).widget() for i in range(panel._vbox.count())]
            qblocks = [w for w in blocks if isinstance(w, QuestionBlock)]
            self.assertEqual(len(qblocks), 1)
            qb = qblocks[0]
            radio = {b.text(): b for b in qb.findChildren(QRadioButton)}
            checks = {b.text(): b for b in qb.findChildren(QCheckBox)}
            self.assertTrue(radio["Cu(111)"].isChecked())
            self.assertTrue(checks["ontop"].isChecked() and checks["bridge"].isChecked())
            # 修改选择 + 填写自定义说明；必答项已有默认选择但改为 Cu(100)
            radio["Cu(100)"].setChecked(True)
            checks["fcc"].setChecked(True)
            edits = qb.findChildren(QLineEdit)
            edits[0].setText("仅生成模型，不启动计算")
            qb._on_submit()
            self.assertIsNone(panel._pending_question)
            self.assertEqual(len(starts), 1)  # 回答后继续后续步骤（触发下一轮 LLM/执行）
            tool_msgs = [m for m in panel._history if m.get("role") == "tool"]
            self.assertTrue(tool_msgs)
            content = str(tool_msgs[-1].get("content") or "")
            self.assertIn("Cu(100)", content)
            self.assertIn("fcc", content)
            self.assertIn("仅生成模型，不启动计算", content)
            q_events = [ev for ev in panel._events if ev.get("type") == "question"]
            self.assertEqual(len(q_events), 1)
            self.assertEqual(q_events[0]["status"], "answered")
            self.assertIn("Cu(100)", q_events[0]["answer_summary"])
            # 会话历史回放：已回答卡片只读且显示答案；导出 Markdown 包含问题与回答
            replay = panel._widget_from_event(q_events[0])
            self.assertIsInstance(replay, QuestionBlock)
            self.assertFalse(replay._interactive)
            self.assertEqual(replay._status, "answered")
            exported = sessions.export_session_markdown({
                "id": "s_test", "title": "测试", "mode": "execute", "events": panel._events,
                "llm_history": panel._history,
            })
            self.assertIn("交互提问", exported)
            self.assertIn("Cu(100)", exported)
            self.assertIn("仅生成模型，不启动计算", exported)
            self.assertIn("选择晶面", sessions._event_text(q_events[0]))
            # 取消流程：待回答问题卡片 / 停止按钮 → 取消并结束当前回合
            panel2 = ChatPanel(ctrl)
            starts2: list[int] = []
            panel2._start_round = lambda *a, **k: starts2.append(1)
            panel2._set_busy(True)
            panel2._history.append({
                "role": "assistant", "content": None,
                "tool_calls": [{"id": "call_ask2", "type": "function", "function": {"name": "ask_user", "arguments": "{}"}}],
            })
            panel2._tool_calls_batch = [{"id": "call_ask2", "name": "ask_user", "arguments": json.dumps({
                "questions": [{"question": "选择处理方式", "options": ["继续生成模型", "停止"]}],
            }, ensure_ascii=False)}]
            panel2._run_tool_at(0)
            self.assertIsNotNone(panel2._pending_question)
            panel2._stop_generation()
            self.assertIsNone(panel2._pending_question)
            self.assertFalse(panel2._busy)
            self.assertEqual(starts2, [])
            ev_cancel = [ev for ev in panel2._events if ev.get("type") == "question"][-1]
            self.assertEqual(ev_cancel["status"], "cancelled")
            replay_cancel = panel2._widget_from_event(ev_cancel)
            self.assertIsInstance(replay_cancel, QuestionBlock)
            self.assertEqual(replay_cancel._status, "cancelled")
            # 历史会话中未回答的问题不会变成可交互（避免无上下文时继续流程）
            ev_pending = dict(ev_cancel, status="pending", answers=None)
            replay_pending = panel2._widget_from_event(ev_pending)
            self.assertIsInstance(replay_pending, QuestionBlock)
            self.assertFalse(replay_pending._interactive)
            self.assertEqual(replay_pending._status, "expired")


if __name__ == "__main__":
    unittest.main()
