"""Shared, explicit light-theme tokens for the prediction desktop interface."""

from pathlib import Path

from matplotlib import get_data_path
from PyQt6.QtGui import QColor, QFont, QFontDatabase, QPalette

CHANNEL_COLORS = ("#5765db", "#078b8d", "#cb8512", "#c04b83")
STYLE = """
QWidget {color:#23314b; font-size:13px; selection-background-color:#5964df; selection-color:white;}
QMainWindow, QScrollArea, QStatusBar {background:#edf1f8; border:0;}
QLabel {background:transparent;}
QFrame[role="card"] {background:white; border:1px solid #dde4ef; border-radius:16px;}
QFrame#resultCard {background:#eef2ff; border:1px solid #d4dcfc; border-radius:16px;}
QFrame#resultCard[state="uncertain"], QFrame#resultCard[state="failed"] {background:#fff6e9; border-color:#edd2a8;}
QLabel#brand {font-size:28px; font-weight:700; color:#263454;}
QLabel#eyebrow {color:#62718b; font-size:11px; font-weight:600;}
QLabel#heading {font-size:17px; font-weight:700; color:#263454;}
QLabel#prediction {font-size:27px; font-weight:700; color:#38429f;}
QLabel#score {font-size:35px; font-weight:700; color:#087977;}
QFrame#resultCard[state="uncertain"] QLabel#prediction, QFrame#resultCard[state="uncertain"] QLabel#score,
QFrame#resultCard[state="failed"] QLabel#prediction, QFrame#resultCard[state="failed"] QLabel#score {color:#976112;}
QLabel#stat {font-size:20px; font-weight:700; color:#263454;}
QLabel#muted {color:#65728a; font-size:12px;}
QLabel#badge {background:#dfe6fc; color:#38429f; padding:6px 10px; border-radius:7px; font-size:11px; font-weight:600;}
QLabel#notice {background:#f3f6fc; color:#53647e; padding:10px; border-radius:8px; font-size:12px;}
QLineEdit, QComboBox, QSpinBox {background:#f8faff; color:#23314b; border:1px solid #d6deec; border-radius:8px; padding:8px; min-height:18px;}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {border:1px solid #5964df; background:white;}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {background:#eef1f6; color:#69768c;}
QComboBox QAbstractItemView {background:white; color:#23314b; border:1px solid #d6deec; selection-background-color:#5964df; selection-color:white;}
QComboBox::drop-down {border:0; width:26px;}
QComboBox::down-arrow, QSpinBox::down-arrow {image:url("__DOWN__"); width:10px; height:10px;}
QSpinBox::up-arrow {image:url("__UP__"); width:10px; height:10px;}
QSpinBox::up-button, QSpinBox::down-button {width:22px; border:0; background:#e9eef9;}
QPushButton {background:#5863da; color:white; border:1px solid #5863da; border-radius:9px; padding:9px 14px; font-weight:600;}
QPushButton:hover {background:#4651c6; border-color:#4651c6;}
QPushButton:pressed {background:#3540b1;}
QPushButton[variant="secondary"] {background:white; color:#4352a1; border:1px solid #d3dcf3;}
QPushButton[variant="secondary"]:hover {background:#edf1ff;}
QPushButton[variant="teal"] {background:#087e7b; border-color:#087e7b; color:white;}
QPushButton[variant="teal"]:hover {background:#076a68;}
QPushButton:focus {border:2px solid #d08d20;}
QPushButton:disabled {background:#edf0f5; border-color:#d9e0ea; color:#727e92;}
QProgressBar {background:#e2e8f3; border:0; border-radius:5px; color:#23314b; text-align:center; min-height:12px;}
QProgressBar::chunk {background:#a1d8d0; border-radius:5px;}
QTabWidget::pane {border:0; background:white;}
QTabBar::tab {background:#f0f3fa; color:#52617c; border-radius:7px; padding:10px 14px; margin:0 5px 10px 0;}
QTabBar::tab:selected {background:#e1e7fc; color:#38429f; font-weight:600;}
QTabBar::tab:hover {background:#e8edf9;}
QTableWidget {background:white; alternate-background-color:#f4f7fc; color:#23314b; border:0; gridline-color:#e6ebf3; selection-background-color:#e1e7fc; selection-color:#38429f;}
QHeaderView::section {background:#edf1f9; color:#52617c; padding:9px; border:0; font-weight:600;}
QTableCornerButton::section {background:#edf1f9; border:0;}
QToolTip {background:#263454; color:white; border:0; padding:8px;}
QMessageBox {background:#f8faff; color:#23314b;}
"""
for icon in ("down", "up"):
    STYLE = STYLE.replace(
        f"__{icon.upper()}__",
        (Path(__file__).parent / "assets" / f"{icon}.svg").as_posix(),
    )


def configure_application_theme(app):
    app.setStyle("Fusion")
    palette = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, "#edf1f8"),
        (QPalette.ColorRole.WindowText, "#23314b"),
        (QPalette.ColorRole.Base, "#ffffff"),
        (QPalette.ColorRole.AlternateBase, "#f4f7fc"),
        (QPalette.ColorRole.Text, "#23314b"),
        (QPalette.ColorRole.Button, "#edf1ff"),
        (QPalette.ColorRole.ButtonText, "#23314b"),
        (QPalette.ColorRole.Highlight, "#5964df"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.PlaceholderText, "#68758c"),
        (QPalette.ColorRole.ToolTipBase, "#263454"),
        (QPalette.ColorRole.ToolTipText, "#ffffff"),
    ):
        palette.setColor(role, QColor(color))
    for role in (
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
        QPalette.ColorRole.WindowText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor("#727e92"))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)


def configure_application_font(app):
    # Bundle regular and bold faces so offscreen submission screenshots and OS
    # themes have the same readable glyphs, without depending on font discovery.
    directory = Path(get_data_path()) / "fonts/ttf"
    for filename in ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf"):
        QFontDatabase.addApplicationFont(str(directory / filename))
    font = QFont("DejaVu Sans")
    font.setPointSizeF(10)
    app.setFont(font)
