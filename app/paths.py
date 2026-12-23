"""项目路径常量。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
ASSETS_DIR = APP_DIR / "assets"
DATA_DIR = ROOT / "data"
TMP_DIR = DATA_DIR / "tmp"
DEFAULT_WORKSPACE = ROOT / "workspace"
EXAMPLES_DIR = ROOT / "examples"
# 设置仅保存在应用根目录的 config.ini（旧版 data/settings.json 只用于首次迁移）
CONFIG_FILE = ROOT / "config.ini"
LEGACY_SETTINGS_FILE = DATA_DIR / "settings.json"


def ensure_dirs() -> None:
    for directory in (DATA_DIR, TMP_DIR, DEFAULT_WORKSPACE):
        directory.mkdir(parents=True, exist_ok=True)
