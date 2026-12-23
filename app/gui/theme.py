"""iOS 风格深色配色与全局 QSS（参考 Vasper 的 iOS 深色审美：圆角卡片、胶囊按钮、系统色、分组成组）。"""
from __future__ import annotations

from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
from PySide6.QtWidgets import QApplication

# iOS Dark Mode 系统色
COLORS: dict[str, str] = {
    "bg": "#0B0C10",
    "bg2": "#13151C",
    "surface": "#17191F",
    "surface_alt": "#20232B",
    "surface_sunken": "#12141A",
    "surface_hover": "#282C37",
    "text": "#F5F5F7",
    "text_soft": "#D8D8DE",
    "muted": "#8E8E93",
    "faint": "#636366",
    "border": "#262932",
    "border_strong": "#343845",
    "accent": "#0A84FF",
    "accent_hover": "#3D9BFF",
    "accent_pressed": "#0069D9",
    "accent_soft": "#122A42",
    "accent_text": "#FFFFFF",
    "success": "#30D158",
    "success_soft": "#12301E",
    "danger": "#FF453A",
    "danger_soft": "#361A19",
    "warning": "#FFD60A",
    "warning_soft": "#352D10",
    "purple": "#5E5CE6",
    "pink": "#FF375F",
    "teal": "#64D2FF",
    "orange": "#FF9F0A",
    "code_bg": "#0E1016",
    "selection": "#1D3B5A",
}

_FONT_FAMILY = ""
_MONO_FAMILY = ""


def font_family() -> str:
    global _FONT_FAMILY
    if _FONT_FAMILY:
        return _FONT_FAMILY
    families = set(QFontDatabase.families())
    for candidate in (
        "SF Pro Display", "SF Pro Text", "PingFang SC", "Microsoft YaHei UI", "Microsoft YaHei",
        "Noto Sans CJK SC", "Segoe UI", "DejaVu Sans",
    ):
        if candidate in families:
            _FONT_FAMILY = candidate
            break
    else:
        _FONT_FAMILY = QFont().defaultFamily()
    return _FONT_FAMILY


def mono_family() -> str:
    global _MONO_FAMILY
    if _MONO_FAMILY:
        return _MONO_FAMILY
    families = set(QFontDatabase.families())
    for candidate in ("SF Mono", "Cascadia Code", "JetBrains Mono", "Consolas", "DejaVu Sans Mono", "Courier New"):
        if candidate in families:
            _MONO_FAMILY = candidate
            break
    else:
        _MONO_FAMILY = "monospace"
    return _MONO_FAMILY


def qss() -> str:
    c = COLORS
    return f"""
* {{ outline: none; }}
QWidget {{
    color: {c['text']};
    font-family: "{font_family()}";
    font-size: 13px;
}}
QMainWindow {{ background: transparent; }}
QDialog {{ background: {c['surface']}; }}
QDialog#SheetDialog {{ background: transparent; }}
QToolTip {{
    background-color: #232733; color: #F5F5F7;
    border: 1px solid #3B4252; border-radius: 7px; padding: 5px 9px; font-size: 11px;
}}

/* ---------- 卡片 / 面板（iOS 大圆角分组） ---------- */
#Card, QFrame#Card {{
    background: {c['surface']};
    border: 1px solid {c['border']};
    border-radius: 18px;
}}
#TopBar {{
    background: transparent;
    border: none;
}}
#ViewerCard {{
    background: {c['surface']};
    border: 1px solid {c['border']};
    border-radius: 18px;
}}
#SubCard {{
    background: {c['surface_alt']};
    border: 1px solid {c['border']};
    border-radius: 14px;
}}
#AppTitle {{ font-size: 15px; font-weight: 700; color: {c['text']}; letter-spacing: 0.2px; }}
#AppSubtitle {{ font-size: 11px; color: {c['muted']}; }}
#Title {{ font-size: 14.5px; font-weight: 700; color: {c['text']}; }}
#Subtitle {{ font-size: 11px; color: {c['muted']}; }}
#SectionTitle {{ font-size: 11.5px; font-weight: 700; color: {c['muted']}; letter-spacing: 0.6px; }}
#Muted {{ color: {c['muted']}; }}
#Hint {{ color: {c['muted']}; font-size: 11px; }}
#Badge {{
    background: {c['accent_soft']}; color: {c['accent_hover']};
    border-radius: 9px; padding: 2px 8px; font-size: 10.5px; font-weight: 600;
}}
#BadgeGreen {{ background: {c['success_soft']}; color: {c['success']}; border-radius: 9px; padding: 2px 8px; font-size: 10.5px; font-weight: 600; }}
#BadgeWarn {{ background: {c['warning_soft']}; color: {c['warning']}; border-radius: 9px; padding: 2px 8px; font-size: 10.5px; font-weight: 600; }}
#BadgeRed {{ background: {c['danger_soft']}; color: {c['danger']}; border-radius: 9px; padding: 2px 8px; font-size: 10.5px; font-weight: 600; }}

/* ---------- 按钮（iOS 填充 / 灰色圆角 / 胶囊） ---------- */
QPushButton {{
    background: {c['surface_alt']};
    color: {c['text']};
    border: 1px solid transparent;
    border-radius: 11px;
    padding: 6px 12px;
    font-size: 12.5px;
}}
QPushButton:hover {{ background: {c['surface_hover']}; }}
QPushButton:pressed {{ background: {c['border']}; }}
QPushButton:disabled {{ color: {c['faint']}; background: {c['surface_sunken']}; }}
QPushButton[variant="primary"] {{
    background: {c['accent']}; color: {c['accent_text']}; border: none; font-weight: 600;
}}
QPushButton[variant="primary"]:hover {{ background: {c['accent_hover']}; }}
QPushButton[variant="primary"]:pressed {{ background: {c['accent_pressed']}; }}
QPushButton[variant="primary"]:disabled {{ background: #1E3A56; color: #8FA9C4; }}
QPushButton[variant="ghost"] {{ background: transparent; border: none; color: {c['text_soft']}; }}
QPushButton[variant="ghost"]:hover {{ background: {c['surface_alt']}; }}
QPushButton[variant="ghost"]:pressed {{ background: {c['border']}; }}
QPushButton[variant="danger"] {{ background: {c['danger_soft']}; color: {c['danger']}; border: none; }}
QPushButton[variant="danger"]:hover {{ background: #4A201E; }}
QPushButton[variant="chip"] {{
    background: {c['surface_alt']}; border: 1px solid {c['border']}; border-radius: 15px;
    padding: 4px 12px; font-size: 11.5px; color: {c['text_soft']};
}}
QPushButton[variant="chip"]:hover {{ background: {c['accent_soft']}; border-color: {c['accent']}; color: {c['accent_hover']}; }}
QPushButton[variant="chip"]:checked {{ background: {c['accent_soft']}; border-color: {c['accent']}; color: {c['accent_hover']}; }}
QPushButton[variant="tool"] {{
    background: transparent; border: none; border-radius: 17px; padding: 5px;
}}
QPushButton[variant="tool"]:hover {{ background: {c['surface_alt']}; }}
QPushButton[variant="tool"]:checked {{ background: {c['accent_soft']}; }}
QPushButton[variant="viewbtn"] {{
    background: transparent; border: 1px solid transparent; border-radius: 8px; padding: 3px 8px;
    font-size: 11.5px; font-weight: 600; color: {c['text_soft']};
}}
QPushButton[variant="viewbtn"]:hover {{ background: {c['surface_alt']}; color: {c['text']}; }}
QPushButton[variant="viewbtn"]:pressed {{ background: {c['accent_soft']}; color: {c['accent_hover']}; }}
#ProjectionSeg {{ background: {c['surface_alt']}; border: 1px solid {c['border']}; border-radius: 10px; }}
#ProjectionSeg QPushButton[variant="seg"] {{ padding: 2px 10px; font-size: 11.5px; border-radius: 8px; }}
#ProjectionSeg QPushButton[variant="seg"]:checked {{ background: {c['accent_soft']}; color: {c['accent_hover']}; border: 1px solid #1F4E7A; }}
QPushButton[variant="menubar"] {{
    background: transparent; border: 1px solid transparent; border-radius: 9px; padding: 5px 11px;
    color: {c['text_soft']}; font-size: 12.5px; font-weight: 600;
}}
QPushButton[variant="menubar"]:hover {{ background: {c['surface_alt']}; color: {c['text']}; }}
QPushButton[variant="menubar"]:pressed, QPushButton[variant="menubar"][open="true"] {{
    background: {c['accent_soft']}; color: {c['accent_hover']}; border: 1px solid #1F4E7A;
}}
QStackedWidget {{ background: transparent; }}
QPushButton[variant="card"] {{
    background: {c['surface_alt']}; border: 1px solid transparent; border-radius: 13px;
    text-align: left; padding: 9px 12px; font-weight: 600;
}}
QPushButton[variant="card"]:hover {{ background: {c['surface_hover']}; border-color: {c['border_strong']}; }}
QPushButton[variant="card"]:disabled {{ color: {c['faint']}; }}

#FilePanelInner, #SessionPanelInner {{ background: transparent; border: none; }}
#Segmented {{ background: {c['surface_alt']}; border-radius: 12px; border: 1px solid {c['border']}; }}
QPushButton[variant="seg"] {{
    background: transparent; border: 1px solid transparent; border-radius: 9px; padding: 5px 10px;
    color: {c['muted']}; font-size: 12px; font-weight: 600;
}}
QPushButton[variant="seg"]:hover {{ color: {c['text']}; }}
QPushButton[variant="seg"]:checked {{ background: {c['surface']}; color: {c['text']}; border: 1px solid {c['border_strong']}; }}
QListWidget#SettingsNav, QListWidget#AgentNav {{
    background: {c['surface_sunken']}; border: 1px solid {c['border']}; border-radius: 14px;
    padding: 6px; outline: none;
}}
QListWidget#SettingsNav::item, QListWidget#AgentNav::item {{
    height: 36px; padding: 0 10px; border-radius: 10px; color: {c['muted']}; font-size: 12.5px; font-weight: 600;
    margin: 1px 0;
}}
QListWidget#SettingsNav::item:hover, QListWidget#AgentNav::item:hover {{ background: {c['surface_alt']}; color: {c['text']}; }}
QListWidget#SettingsNav::item:selected, QListWidget#AgentNav::item:selected {{
    background: {c['accent_soft']}; color: {c['accent_hover']}; border: none;
}}

QFrame#DialogBody QLineEdit, QFrame#DialogBody QSpinBox, QFrame#DialogBody QDoubleSpinBox,
QFrame#DialogBody QComboBox, QFrame#DialogBody QPlainTextEdit {{
    background: {c['surface_sunken']};
}}

/* ---------- 输入控件（iOS 无边框填充 + 聚焦蓝环） ---------- */
QLineEdit, QPlainTextEdit, QTextEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {c['surface_alt']};
    color: {c['text']};
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 6px 9px;
    selection-background-color: {c['selection']};
    selection-color: {c['text']};
    min-height: 20px;
}}
QLineEdit:hover, QPlainTextEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover, QComboBox:hover {{ border-color: {c['border_strong']}; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    background: {c['surface']}; border: 1px solid {c['accent']};
}}
QLineEdit:disabled, QPlainTextEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{
    color: {c['faint']}; background: {c['surface_sunken']};
}}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox::down-arrow {{ image: none; width: 0; height: 0; }}
QComboBox QAbstractItemView {{
    background: {c['surface_alt']}; color: {c['text']}; border: 1px solid {c['border_strong']};
    selection-background-color: {c['selection']}; outline: none; padding: 4px; border-radius: 10px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width: 0px; height: 0px; border: none; background: transparent; image: none;
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow, QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    width: 0px; height: 0px; image: none; border: none;
}}
QCheckBox {{ spacing: 7px; color: {c['text_soft']}; }}
QCheckBox::indicator {{
    width: 17px; height: 17px; border-radius: 5px; border: 1px solid {c['border_strong']}; background: {c['surface_alt']};
}}
QCheckBox::indicator:checked {{ background: {c['accent']}; border-color: {c['accent']}; }}
QRadioButton {{ spacing: 6px; color: {c['text_soft']}; }}

/* ---------- 标签页（iOS 分段感） ---------- */
QTabWidget::pane {{ border: none; background: transparent; }}
QTabBar::tab {{
    background: transparent; color: {c['muted']}; padding: 7px 15px; margin-right: 3px;
    border: none; border-radius: 10px; font-size: 12.5px; font-weight: 600;
}}
QTabBar::tab:hover {{ color: {c['text']}; background: {c['surface_alt']}; }}
QTabBar::tab:selected {{ color: {c['text']}; background: {c['surface_alt']}; }}
#DocTabs::tab {{ padding: 5px 9px; margin-right: 2px; border-radius: 11px; color: {c['muted']}; font-size: 12px; }}
#DocTabRow QPushButton[variant="chip"] {{ padding: 4px 9px; font-size: 11px; border-radius: 12px; }}
#DocTabs::tab:hover {{ background: {c['surface_alt']}; color: {c['text_soft']}; }}
#DocTabs::tab:selected {{ background: {c['surface_alt']}; color: {c['text']}; border: 1px solid {c['border_strong']}; }}
#RightTabs::tab {{ padding: 7px 18px; }}
#RightTabs::tab:selected {{ background: {c['accent_soft']}; color: {c['accent_hover']}; }}
#RightTabs QTabBar::tab {{ background: transparent; border-radius: 10px; }}
#RightTabs QTabBar::tab:selected {{ background: {c['accent_soft']}; color: {c['accent_hover']}; }}

/* ---------- 树 / 列表 / 表格 ---------- */
QTreeWidget, QListWidget, QTableWidget, QTableWidget QTableCornerButton::section {{
    background: {c['surface_sunken']}; alternate-background-color: #151820;
    color: {c['text']}; border: 1px solid {c['border']}; border-radius: 13px;
    gridline-color: {c['border']}; selection-background-color: {c['selection']}; selection-color: {c['text']};
}}
QTreeWidget {{ background: transparent; border: none; }}
QTreeWidget::item, QListWidget::item {{ padding: 4px 3px; border-radius: 8px; }}
QTreeWidget::item:hover, QListWidget::item:hover {{ background: {c['surface_alt']}; }}
QTreeWidget::item:selected, QListWidget::item:selected, QTableWidget::item:selected {{ background: {c['accent_soft']}; color: {c['text']}; }}
QHeaderView::section {{
    background: {c['surface_alt']}; color: {c['muted']}; border: none; border-bottom: 1px solid {c['border']};
    padding: 6px 8px; font-size: 11px; font-weight: 600;
}}
QTableWidget {{ border-radius: 13px; }}
QTableWidget::item {{ padding: 3px 6px; }}

/* ---------- 滚动条（iOS 细条） ---------- */
QScrollBar:vertical {{ background: transparent; width: 8px; margin: 2px 1px; }}
QScrollBar::handle:vertical {{ background: {c['border_strong']}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {c['faint']}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 1px 2px; }}
QScrollBar::handle:horizontal {{ background: {c['border_strong']}; border-radius: 4px; min-width: 28px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; }}
QScrollArea {{ background: transparent; border: none; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

/* ---------- 菜单（iOS 悬浮圆角菜单） ---------- */
QMenu {{
    background: {c['surface_alt']}; color: {c['text']}; border: 1px solid {c['border_strong']};
    border-radius: 13px; padding: 6px;
}}
QMenu::item {{ padding: 6px 28px 6px 12px; border-radius: 8px; }}
QMenu::item:selected {{ background: {c['accent']}; color: #FFFFFF; }}
QMenu::item:disabled {{ color: {c['faint']}; }}
QMenu::separator {{ height: 1px; background: {c['border']}; margin: 5px 8px; }}
QMenu::icon {{ padding-left: 8px; }}

/* ---------- 对话框（Sheet） ---------- */
QDialog QLabel#DialogTitle {{ font-size: 17px; font-weight: 700; color: {c['text']}; }}
QDialog QLabel#DialogDesc {{ color: {c['muted']}; font-size: 12px; }}
QFrame#DialogBody {{ background: {c['surface_alt']}; border: 1px solid {c['border']}; border-radius: 15px; }}
QFrame#DialogFooter {{ background: transparent; }}
QTextBrowser {{ background: transparent; border: none; color: {c['text']}; }}
QSplitter::handle {{ background: transparent; }}
QSplitter::handle:horizontal {{ width: 10px; }}
QSplitter::handle:vertical {{ height: 8px; }}
QStatusBar {{ background: transparent; color: {c['muted']}; border: none; }}
QStatusBar::item {{ border: none; }}
QProgressBar {{ background: {c['surface_alt']}; border: none; border-radius: 5px; text-align: center; height: 8px; }}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 4px; }}
QSlider::groove:horizontal {{ height: 5px; background: {c['border_strong']}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: {c['accent']}; width: 16px; margin: -6px 0; border-radius: 8px; }}
QSlider::sub-page:horizontal {{ background: {c['accent']}; border-radius: 3px; }}
"""


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.ColorRole.Window, QColor(COLORS["bg"]))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.Base, QColor(COLORS["surface_sunken"]))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(COLORS["surface"]))
    palette.setColor(QPalette.ColorRole.Text, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.Button, QColor(COLORS["surface_alt"]))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(COLORS["text"]))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(COLORS["accent"]))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#FFFFFF"))
    palette.setColor(QPalette.ColorRole.ToolTipBase, QColor("#232733"))
    palette.setColor(QPalette.ColorRole.ToolTipText, QColor("#F5F5F7"))
    app.setPalette(palette)
    font = QFont(font_family(), 10)
    font.setStyleStrategy(QFont.StyleStrategy.PreferAntialias)
    app.setFont(font)
    app.setStyleSheet(qss())
