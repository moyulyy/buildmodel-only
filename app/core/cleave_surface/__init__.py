"""Cleave Surface 切面算法（vendored）。

来源：``/home/ubuntu/cleave-surface`` 项目（Cleave Surface Studio 2.0）的
``src/cleave_surface/domain``，只保留纯 Python 的几何 / 网格 / 晶格运算，
去掉 Qt 界面与 3D 视图部分，供 Sci-Circle 的【构建 → 构建表面】直接调用。

- ``domain/core.py``    切面主体：``cleave()``、``orthogonal_slab_cell()``、
  ``rebase_surface()``、``cap_surface()``、读写结构
- ``domain/engine.py``  pymatgen ``SlabGenerator`` 封装
- ``domain/mesh.py``    Material Studio 规则的表面网格 U/V
- ``domain/lattice.py`` 晶格操作（超胞、旋转、重定义）

依赖：numpy、ase、pymatgen（Sci-Circle 运行环境已包含）。
上游改动时请同步 ``domain/`` 下的文件，并保持其中的自检逻辑（正交化重构误差、
重复原子检测）不被删减。
"""

from __future__ import annotations

__all__ = ['domain']
