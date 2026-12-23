#!/usr/bin/env python3
"""建模助手（Catalyst Builder Agent）启动入口（本地 PySide6 桌面窗口，无 HTTP 服务）。

用法:
    python main.py                     # 启动 GUI
    python main.py path/to/POSCAR ...  # 启动并打开指定结构文件
    python main.py --check             # 仅检查依赖与自检核心模块
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 软件渲染兜底（部分虚拟机 / 远程桌面无法使用 GPU WebGL 时保证 3D 视图可见）
os.environ.setdefault(
    "QTWEBENGINE_CHROMIUM_FLAGS",
    "--enable-unsafe-swiftshader --ignore-gpu-blocklist",
)


def check_dependencies() -> list[str]:
    missing = []
    for module, package in (
        ("numpy", "numpy"), ("scipy", "scipy"), ("ase", "ase"), ("pymatgen", "pymatgen"),
        ("spglib", "spglib"), ("PySide6.QtWidgets", "PySide6"), ("PySide6.QtWebEngineWidgets", "PySide6 (WebEngine)"),
        ("httpx", "httpx"),
    ):
        try:
            __import__(module)
        except Exception:
            missing.append(package)
    return missing


def main() -> int:
    missing = check_dependencies()
    if missing:
        message = (
            "缺少运行依赖：" + ", ".join(missing) + "\n\n"
            "请使用已安装科学计算依赖的 Python 环境，例如：\n"
            "  D:\\miniconda3\\envs\\chem_env\\python.exe main.py\n"
            "或执行：pip install -r requirements.txt"
        )
        print(message, file=sys.stderr)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            app = QApplication(sys.argv)
            QMessageBox.critical(None, "建模助手 - 缺少依赖", message)
        except Exception:
            pass
        return 1

    if "--check" in sys.argv:
        from app.core import (  # noqa: F401
            adsorb, adsorption_builder, amorphous, candidate_meta, chgnet_jobs, cod, format_convert, hetero, io,
            local_db, molecules, neb, ops, structure, surface, topology, water,
        )

        print("依赖检查通过；核心模块导入成功。")
        return 0

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from app.gui.main_window import MainWindow
    from app.gui.theme import apply_theme

    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    app = QApplication(sys.argv)
    app.setApplicationName("建模助手")
    app.setOrganizationName("CatalystBuilder")
    apply_theme(app)
    window = MainWindow()
    window.show()
    for arg in sys.argv[1:]:
        if Path(arg).is_file():
            window._open_path_safe(arg)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
