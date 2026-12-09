"""Look and feel: dark Fusion palette, colours shared by widgets and plots, painted icons."""

from __future__ import annotations

import functools
import os
import struct
import tempfile
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import (QBrush, QColor, QFont, QIcon, QImage, QLinearGradient, QPainter, QPainterPath,
                           QPalette, QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import QApplication

BG = "#1b1d22"
PANEL = "#23262d"
FIELD = "#16181c"
BORDER = "#363a44"
TEXT = "#e7e8ea"
MUTED = "#9aa1ab"
ACCENT = "#4fa3ff"
GOOD = "#3ecf8e"
WARN = "#f5b942"
BAD = "#ff5c5c"

# chrome around the picture
TOOLBAR_BG = "#1f2228"
HOVER = "#2c3038"
CHECKED = "#38414f"
BUTTON = "#2c3038"
BUTTON_BORDER = "#3c414c"
BUTTON_HOVER = "#353a44"
PRESSED = "#262a31"
DISABLED = "#6b717a"
PRIMARY = "#2f6fd6"                     # white text on it (4.81:1); hover and press go a step darker
PRIMARY_BORDER = "#3d7fe6"
PRIMARY_HOVER = "#2a64c2"
PRIMARY_PRESSED = "#2458ad"
WHITE = "#ffffff"
DANGER = "#a33a3a"
DANGER_BORDER = "#bb4a4a"
DANGER_HOVER = "#933434"
DANGER_PRESSED = "#842f2f"
BANNER_BG = "#3a2a12"
BANNER_BORDER = "#6b4d1a"
SELECT_BG = "#2c3646"
SELECT_BORDER = "#3c5a86"
INDICATOR_BORDER = "#6b717a"            # unticked checkbox edge: 3.08:1 on PANEL
FIELD_BORDER = "#6b717a"                # text field, spin box and combo edges: 3.08:1 on PANEL, 3.43:1 on BG
SHADE = "#121418"
PLATE_BG = "rgba(17, 19, 23, 0.90)"     # the readout plate over the picture (PLOT_BG, translucent)

PAGE_MARGIN = 16                        # inspector pages: side margins (px)
ROW_GAP = 10                            # …and the gap between rows

PLOT_BG = "#111317"
AXIS = "#9aa1ab"
# Absolute, Tones and Unusual colours: Friture's modified CMRmap (black → purple → red → yellow → white, brightening
# steadily). The control points come from Friture's cmrmap_generate.py (BSD-style licence; after Rappaport
# 2002 and Hummersone 2012); like Friture, `cmrmap()` joins them with a not-a-knot cubic spline.
CMRMAP_POINTS = ((0.0, 0.0, 0.0), (0.1, 0.1, 0.35), (0.3, 0.15, 0.65), (0.6, 0.2, 0.5), (1.0, 0.25, 0.15),
                 (0.9, 0.55, 0.0), (0.9, 0.75, 0.1), (0.9, 0.9, 0.5), (1.0, 1.0, 1.0))
CHANGES_STOPS = ((0.0, (125, 195, 255)), (0.25, (45, 105, 210)), (0.5, (24, 26, 32)),   # quieter = blue,
                 (0.75, (210, 62, 52)), (1.0, (255, 190, 135)))                       # louder = red
GRIDLINE = (255, 255, 255, 26)
CURVE = "#7cc4ff"
CURVE_FILL = (124, 196, 255, 45)
HOLD = WARN
BASELINE_CURVE = (154, 161, 171, 140)  # the spectrum's frozen baseline: faint grey
PEAK = BAD
CROSSHAIR = (255, 255, 255, 90)
MARK = (220, 223, 228, 170)
ZEBRA_BAND = (62, 207, 142)
TONE_BAND = (79, 163, 255)
LOAD_SPAN = (245, 185, 66, 38)
# lanes of recognised sounds, likeliest first (RGBA fills): Spectrum Ice, fainter ice, then neutral grey. No state
# colours: green, amber and red mean something elsewhere.
SOUND_LANES = ((124, 196, 255, 150), (124, 196, 255, 90), (154, 161, 171, 110))


def cmrmap(n: int = 256) -> np.ndarray:
    """(n, 3) colours 0…1 along Friture's CMRmap: a not-a-knot cubic spline through CMRMAP_POINTS
    (equally spaced), stretched so the whole table spans 0…1."""
    y = np.asarray(CMRMAP_POINTS, float)
    k = len(y) - 1
    h = 1.0 / k
    # the spline's second derivatives: smooth through every inner point, and no jump in the third
    # derivative at the second and second-last points ("not-a-knot")
    a = np.zeros((k + 1, k + 1))
    rhs = np.zeros_like(y)
    a[0, :3] = a[k, -3:] = (1.0, -2.0, 1.0)
    for i in range(1, k):
        a[i, i - 1:i + 2] = (1.0, 4.0, 1.0)
        rhs[i] = 6.0 * (y[i + 1] - 2.0 * y[i] + y[i - 1]) / h ** 2
    m = np.linalg.solve(a, rhs)
    x = np.linspace(0.0, 1.0, n)
    i = np.minimum((x / h).astype(int), k - 1)
    s, t = (x - i * h)[:, None], ((i + 1) * h - x)[:, None]    # from the interval's start, to its end
    c = ((m[i] * t ** 3 + m[i + 1] * s ** 3) / (6 * h)
         + (y[i] / h - m[i] * h / 6) * t + (y[i + 1] / h - m[i + 1] * h / 6) * s)
    c -= c.min()
    return c / c.max()

STYLE = f"""
QWidget {{ color: {TEXT}; }}
QMainWindow, QDialog {{ background: {BG}; }}
QToolBar {{ background: {TOOLBAR_BG}; border: none; border-bottom: 1px solid {BORDER}; spacing: 2px;
            padding: 4px 6px; }}
QToolBar QToolButton {{ padding: 5px 8px; border: 1px solid transparent; border-radius: 6px; }}
QToolBar QToolButton:hover {{ background: {HOVER}; }}
QToolBar QToolButton:checked {{ background: {CHECKED}; }}
QToolBar QToolButton:focus {{ border-color: {ACCENT}; }}
QToolButton#more::menu-indicator {{ image: none; width: 0; }}
QStatusBar {{ background: {TOOLBAR_BG}; color: {MUTED}; border-top: 1px solid {BORDER}; }}
QStatusBar QLabel {{ color: {MUTED}; padding: 0 6px; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: transparent; color: {MUTED}; padding: 7px 12px; border: 1px solid transparent;
                border-bottom: 2px solid transparent; border-radius: 4px; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom-color: {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::tab:focus {{ color: {TEXT}; border-color: {ACCENT}; }}
QTreeView, QListView, QTableView {{ border: 1px solid {BORDER}; }}
QTreeView:focus, QListView:focus, QTableView:focus {{ border-color: {ACCENT}; }}
QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
QScrollArea#focusScroll {{ border: 1px solid transparent; border-radius: 6px; }}
QScrollArea#focusScroll:focus {{ border-color: {ACCENT}; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 8px; }}
QFrame#banner {{ background: {BANNER_BG}; border: 1px solid {BANNER_BORDER}; border-radius: 6px; }}
QFrame#plate {{ background: {PLATE_BG}; border: 1px solid {BORDER}; border-radius: 8px; }}
QFrame#plate QLabel {{ background: transparent; }}
QFrame#plate QLabel#big {{ font-size: 28pt; font-weight: 600; }}
QFrame#divider {{ background: {BORDER}; border: none; }}
QHeaderView::section {{ background: {PANEL}; color: {MUTED}; border: none; border-bottom: 1px solid {BORDER};
                        border-right: 1px solid {BORDER}; padding: 4px 6px; font-weight: 600; }}
QLabel#title {{ font-size: 12pt; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; }}
QLabel#section {{ color: {MUTED}; font-size: 9pt; font-weight: 600; }}
QLabel#infotip {{ border: 1px solid transparent; border-radius: 4px; }}
QLabel#infotip:focus {{ border-color: {ACCENT}; }}
QLabel#segBadge {{ background: {PRIMARY}; color: {WHITE}; border-radius: 8px; font-size: 9pt; font-weight: 600;
                   padding: 0 5px; }}

QPushButton {{ background: {BUTTON}; border: 1px solid {BUTTON_BORDER}; border-radius: 6px; padding: 5px 12px; }}
QPushButton:hover {{ background: {BUTTON_HOVER}; }}
QPushButton:pressed {{ background: {PRESSED}; }}
QPushButton:disabled {{ color: {DISABLED}; }}
QPushButton:focus {{ border-color: {ACCENT}; }}
QPushButton#primary {{ background: {PRIMARY}; border-color: {PRIMARY_BORDER}; color: {WHITE}; font-weight: 600; }}
QPushButton#primary:hover {{ background: {PRIMARY_HOVER}; }}
QPushButton#primary:pressed {{ background: {PRIMARY_PRESSED}; }}
QPushButton#primary:disabled {{ background: {BUTTON}; border-color: {BUTTON_BORDER}; color: {DISABLED}; }}
QPushButton#danger {{ background: {DANGER}; border-color: {DANGER_BORDER}; }}
QPushButton#danger:hover {{ background: {DANGER_HOVER}; }}
QPushButton#danger:pressed {{ background: {DANGER_PRESSED}; }}
QPushButton#segment {{ border-radius: 0; padding: 5px 10px; }}
QPushButton#segment:checked {{ background: {PRIMARY}; border-color: {PRIMARY_BORDER}; color: {WHITE}; }}
QPushButton#segment:checked:hover {{ background: {PRIMARY_HOVER}; }}
QPushButton#segment:checked:pressed {{ background: {PRIMARY_PRESSED}; }}
QPushButton#segment:checked:disabled {{ background: {SELECT_BG}; border-color: {SELECT_BORDER}; color: {MUTED}; }}
QPushButton#segment:focus {{ border-color: {ACCENT}; }}
QPushButton#primary:focus, QPushButton#danger:focus, QPushButton#segment:checked:focus {{ border-color: {WHITE}; }}

QToolButton#collapse {{ border: 1px solid transparent; border-radius: 6px; font-weight: 600; padding: 7px 2px;
                        text-align: left; }}
QToolButton#collapse:hover {{ color: {WHITE}; }}
QToolButton#collapse:focus {{ border-color: {ACCENT}; }}
QToolButton#collapse[flash="true"] {{ background: {SELECT_BG}; border-color: {SELECT_BORDER}; }}

QFrame#inspector {{ background: {PANEL}; border: none; border-left: 1px solid {BORDER}; }}
QFrame#segbar {{ background: {FIELD}; border: 1px solid {BORDER}; border-radius: 8px; }}
QPushButton#pill {{ background: transparent; border: 1px solid transparent; border-radius: 6px; color: {MUTED};
                    padding: 4px 8px; }}
QPushButton#pill:hover {{ color: {TEXT}; }}
QPushButton#pill:checked {{ background: {SELECT_BG}; border-color: {SELECT_BORDER}; color: {ACCENT}; }}
QPushButton#pill:focus {{ border-color: {ACCENT}; }}
QPushButton#pill:checked:focus {{ border-color: {WHITE}; }}
QWidget#crumb QLabel#crumbTitle {{ font-weight: 600; }}
QToolButton#back {{ background: transparent; border: 1px solid {BORDER}; border-radius: 6px; }}
QToolButton#back:hover {{ background: {HOVER}; }}
QToolButton#back:pressed {{ background: {PRESSED}; }}
QToolButton#back:focus {{ border-color: {ACCENT}; }}
QPushButton#crumbLink {{ background: transparent; border: 1px solid transparent; color: {MUTED}; padding: 2px 4px; }}
QPushButton#crumbLink:hover {{ color: {TEXT}; }}
QPushButton#crumbLink:focus {{ border-color: {ACCENT}; }}
QPushButton#navrow {{ background: transparent; border: 1px solid transparent; border-radius: 6px; color: {TEXT};
                      padding: 0 8px; text-align: left; }}
QPushButton#navrow:hover {{ background: {HOVER}; }}
QPushButton#navrow:pressed {{ background: {PRESSED}; }}
QPushButton#navrow:focus {{ border-color: {ACCENT}; }}
QPushButton#navrow:disabled {{ color: {DISABLED}; }}

QLineEdit, QAbstractSpinBox, QComboBox {{ background: {FIELD}; border: 1px solid {FIELD_BORDER}; border-radius: 6px;
                                         padding: 3px 6px; min-height: 20px;
                                         selection-background-color: {PRIMARY}; }}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus {{ border-color: {ACCENT}; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{ color: {DISABLED}; }}
QAbstractSpinBox {{ padding-right: 20px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 20px; border: none;
                                                             background: transparent; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; border-top-right-radius: 6px; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; border-bottom-right-radius: 6px; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {HOVER}; }}
QComboBox {{ padding-right: 22px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 22px; border: none; }}
QComboBox QAbstractItemView {{ background: {PANEL}; border: 1px solid {BORDER}; outline: 0;
                              selection-background-color: {SELECT_BG}; selection-color: {TEXT}; }}
QComboBox QAbstractItemView:focus {{ border-color: {BORDER}; }}
QSlider::groove:horizontal {{ height: 4px; background: {FIELD_BORDER}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {ACCENT}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 10px; height: 10px; margin: -5px 0; border-radius: 7px; background: {TEXT};
                             border: 2px solid {ACCENT}; }}
QSlider::handle:horizontal:focus {{ background: {ACCENT}; }}
QSlider::sub-page:horizontal:disabled, QSlider::handle:horizontal:disabled {{ background: {DISABLED};
                                                                            border-color: {DISABLED}; }}

QMenu {{ background: {PANEL}; border: 1px solid {BORDER}; padding: 4px; }}
QMenu::item {{ padding: 6px 28px 6px 10px; border-radius: 4px; background: transparent; }}
QMenu::item:selected {{ background: {SELECT_BG}; }}
QMenu::item:disabled {{ color: {DISABLED}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 6px; }}
QToolTip {{ background: {PANEL}; color: {TEXT}; border: 1px solid {BORDER}; padding: 4px 6px; }}

QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 8px; margin: 0; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 24px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {BUTTON_BORDER}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; border: none; background: none; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
"""


_MARKS = """
QAbstractSpinBox::up-arrow {{ image: url({up}); width: 10px; height: 10px; }}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{ image: url({up_off}); }}
QAbstractSpinBox::down-arrow, QComboBox::down-arrow {{ image: url({down}); width: 10px; height: 10px; }}
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off,
QComboBox::down-arrow:disabled {{ image: url({down_off}); }}
QCheckBox::indicator {{ width: 14px; height: 14px; background: {FIELD}; border: 1px solid {INDICATOR_BORDER};
                       border-radius: 4px; }}
QCheckBox::indicator:checked {{ background: {ACCENT}; border-color: {ACCENT}; image: url({tick}); }}
QCheckBox::indicator:indeterminate {{ background: {ACCENT}; border-color: {ACCENT}; image: url({dash}); }}
QCheckBox::indicator:disabled {{ border-color: {BORDER}; }}
QCheckBox::indicator:checked:disabled, QCheckBox::indicator:indeterminate:disabled {{ background: {DISABLED};
                                                                                    border-color: {DISABLED}; }}
QCheckBox::indicator:focus {{ border-color: {ACCENT}; }}
QCheckBox::indicator:checked:focus, QCheckBox::indicator:indeterminate:focus {{ border-color: {WHITE}; }}
QCheckBox {{ border: 1px solid transparent; border-radius: 4px; padding-right: 4px; }}
QCheckBox:focus {{ border-color: {ACCENT}; }}
"""


def _marks_style() -> str:
    """Spin and combo box arrows and check-box ticks. Style sheets draw these only from image files, so they are
    painted once into the temp folder (1x and @2x)."""
    folder = Path(tempfile.gettempdir()) / "audiolab-theme"
    folder.mkdir(exist_ok=True)
    names = {}
    for key, kind, colour in (("up", "up", MUTED), ("up_off", "up", DISABLED), ("down", "down", MUTED),
                              ("down_off", "down", DISABLED), ("tick", "tick", FIELD), ("dash", "dash", FIELD)):
        stem = f"{kind}-{colour[1:]}"
        for scale, suffix in ((1, ""), (2, "@2x")):
            path = folder / f"{stem}{suffix}.png"
            if not path.exists():
                part = path.with_name(f"{path.stem}.{os.getpid()}.part")
                _paint_mark(kind, colour, scale).save(str(part), "PNG")
                try:
                    os.replace(part, path)
                except PermissionError:         # another Audio Lab wrote it first and has it open
                    part.unlink()
        names[key] = (folder / f"{stem}.png").as_posix()
    return _MARKS.format(FIELD=FIELD, INDICATOR_BORDER=INDICATOR_BORDER, ACCENT=ACCENT, BORDER=BORDER,
                         DISABLED=DISABLED, WHITE=WHITE, **names)


def _paint_mark(kind: str, colour: str, scale: int) -> QImage:
    """A chevron (10 px, "up" or "down") or a check-box mark (14 px, "tick" or "dash")."""
    size = 10 if kind in ("up", "down") else 14
    img = QImage(size * scale, size * scale, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.scale(scale, scale)
    p.setPen(QPen(QColor(colour), 1.5 if size == 10 else 1.8, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap,
                  Qt.PenJoinStyle.RoundJoin))
    points = {"up": ((2, 6.5), (5, 3.5), (8, 6.5)), "down": ((2, 3.5), (5, 6.5), (8, 3.5)),
              "tick": ((3, 7.5), (6, 10.5), (11, 4)), "dash": ((3.5, 7), (10.5, 7))}[kind]
    p.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))
    p.end()
    return img


def apply(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, BG), (QPalette.ColorRole.WindowText, TEXT),
        (QPalette.ColorRole.Base, FIELD), (QPalette.ColorRole.AlternateBase, PANEL),
        (QPalette.ColorRole.ToolTipBase, PANEL), (QPalette.ColorRole.ToolTipText, TEXT),
        (QPalette.ColorRole.Text, TEXT), (QPalette.ColorRole.Button, BUTTON),
        (QPalette.ColorRole.ButtonText, TEXT), (QPalette.ColorRole.BrightText, BAD),
        (QPalette.ColorRole.Highlight, PRIMARY), (QPalette.ColorRole.HighlightedText, WHITE),
        (QPalette.ColorRole.Link, ACCENT), (QPalette.ColorRole.PlaceholderText, MUTED),
        (QPalette.ColorRole.Mid, BORDER), (QPalette.ColorRole.Dark, SHADE),
    ):
        pal.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(DISABLED))
    app.setPalette(pal)
    font = QFont("Segoe UI", 10)
    app.setFont(font)
    app.setStyleSheet(STYLE + _marks_style())
    pg.setConfigOptions(antialias=True, background=PLOT_BG, foreground=AXIS, imageAxisOrder="row-major")


# ---- icons ---------------------------------------------------------------------------------------

def paint_app_icon(size: int) -> QImage:
    """The Audio Lab icon: a rising sweep and two steady tones on a dark spectrogram background."""
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 256
    bg = QLinearGradient(0, 0, 0, size)
    bg.setColorAt(0, QColor("#2d1747"))
    bg.setColorAt(1, QColor("#0d0915"))
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QBrush(bg))
    p.drawRoundedRect(QRectF(8 * s, 8 * s, 240 * s, 240 * s), 52 * s, 52 * s)
    for y, x0, x1, color, width in ((178, 44, 212, "#bc3754", 14), (128, 92, 212, "#f98e09", 14)):
        p.setPen(QPen(QColor(color), width * s, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(x0 * s, y * s), QPointF(x1 * s, y * s))
    path = QPainterPath(QPointF(40 * s, 214 * s))
    path.cubicTo(QPointF(150 * s, 210 * s), QPointF(190 * s, 150 * s), QPointF(214 * s, 44 * s))
    p.setPen(QPen(QColor("#fcffa4"), 18 * s, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.end()
    return img


def app_icon() -> QIcon:
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(QPixmap.fromImage(paint_app_icon(size)))
    return icon


def write_ico(path: Path, sizes=(16, 24, 32, 48, 64, 256)) -> None:
    """Save the app icon as a Windows .ico (PNG-compressed entries) for shortcuts."""
    blobs = []
    for size in sizes:
        data = QByteArray()
        buf = QBuffer(data)
        buf.open(QIODevice.OpenModeFlag.WriteOnly)
        paint_app_icon(size).save(buf, "PNG")
        blobs.append((size, bytes(data)))
    header = struct.pack("<HHH", 0, 1, len(blobs))
    offset = 6 + 16 * len(blobs)
    entries, payload = b"", b""
    for size, png in blobs:
        dim = 0 if size >= 256 else size
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset + len(payload))
        payload += png
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(header + entries + payload)


@functools.cache
def glyph(kind: str, color: str = TEXT) -> QIcon:
    """Small icons painted to match the theme, on a 20 px grid (made once per kind and colour)."""
    px = QPixmap(40, 40)
    px.setDevicePixelRatio(2)
    px.fill(Qt.GlobalColor.transparent)
    p = QPainter(px)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    c = QColor(color)
    pen = QPen(c, 1.6, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    if kind == "pause":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(5, 4, 3.5, 12), 1, 1)
        p.drawRoundedRect(QRectF(11.5, 4, 3.5, 12), 1, 1)
    elif kind == "play":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawPolygon(QPolygonF([QPointF(6, 4), QPointF(16, 10), QPointF(6, 16)]))
    elif kind == "record":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(BAD))
        p.drawEllipse(QRectF(4.5, 4.5, 11, 11))
    elif kind == "stop":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(5, 5, 10, 10), 1.5, 1.5)
    elif kind == "marker":
        p.drawLine(QPointF(6, 3.5), QPointF(6, 17))
        p.setBrush(c)
        p.drawPolygon(QPolygonF([QPointF(6, 4), QPointF(15, 7), QPointF(6, 10.5)]))
    elif kind == "save":
        p.drawLine(QPointF(10, 3.5), QPointF(10, 12))
        p.drawPolyline(QPolygonF([QPointF(6.5, 8.5), QPointF(10, 12), QPointF(13.5, 8.5)]))
        p.drawPolyline(QPolygonF([QPointF(4, 12.5), QPointF(4, 16), QPointF(16, 16), QPointF(16, 12.5)]))
    elif kind == "open":
        p.drawPolygon(QPolygonF([QPointF(3.5, 5), QPointF(8, 5), QPointF(9.5, 7), QPointF(16.5, 7),
                                 QPointF(16.5, 15.5), QPointF(3.5, 15.5)]))
    elif kind == "picture":
        p.drawRoundedRect(QRectF(3.5, 4.5, 13, 11), 1.5, 1.5)
        p.drawPolyline(QPolygonF([QPointF(4.5, 14), QPointF(8.5, 9.5), QPointF(11, 12), QPointF(13, 10.5),
                                  QPointF(16, 13.5)]))
        p.drawEllipse(QPointF(12.5, 7.5), 1.2, 1.2)
    elif kind == "help":                # a question mark in a circle, drawn as a path (no font)
        p.drawEllipse(QPointF(10, 10), 7, 7)
        mark = QPainterPath(QPointF(7.7, 8.1))
        mark.cubicTo(QPointF(7.7, 6.6), QPointF(8.8, 5.6), QPointF(10.1, 5.6))
        mark.cubicTo(QPointF(11.5, 5.6), QPointF(12.5, 6.5), QPointF(12.5, 7.8))
        mark.cubicTo(QPointF(12.5, 9.0), QPointF(11.6, 9.5), QPointF(10.9, 10.0))
        mark.cubicTo(QPointF(10.3, 10.4), QPointF(10.0, 10.8), QPointF(10.0, 11.6))
        p.drawPath(mark)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawEllipse(QPointF(10, 14.2), 1.05, 1.05)
    elif kind == "baseline":            # a bracketed span with a flat line: the stretch frozen as the reference
        p.drawPolyline(QPolygonF([QPointF(6.5, 4.5), QPointF(4, 4.5), QPointF(4, 15.5), QPointF(6.5, 15.5)]))
        p.drawPolyline(QPolygonF([QPointF(13.5, 4.5), QPointF(16, 4.5), QPointF(16, 15.5), QPointF(13.5, 15.5)]))
        p.drawLine(QPointF(7.5, 10), QPointF(12.5, 10))
    elif kind == "monitor":             # an ear: the always-on Room monitor listening
        ear = QPainterPath(QPointF(5.5, 8.5))
        ear.cubicTo(QPointF(5.5, 5), QPointF(7.8, 3), QPointF(10.5, 3))
        ear.cubicTo(QPointF(13.4, 3), QPointF(15.5, 5.2), QPointF(15.5, 8))
        ear.cubicTo(QPointF(15.5, 10.6), QPointF(13.6, 11.6), QPointF(12.9, 13.1))
        ear.cubicTo(QPointF(12.3, 14.6), QPointF(11.6, 17), QPointF(9.2, 17))
        ear.cubicTo(QPointF(8.0, 17), QPointF(7.1, 16.3), QPointF(6.8, 15.4))
        p.drawPath(ear)
        inner = QPainterPath(QPointF(8.6, 8.6))
        inner.cubicTo(QPointF(8.6, 7.0), QPointF(9.5, 6.1), QPointF(10.6, 6.1))
        inner.cubicTo(QPointF(11.8, 6.1), QPointF(12.6, 7.0), QPointF(12.6, 8.1))
        inner.cubicTo(QPointF(12.6, 9.4), QPointF(11.2, 9.8), QPointF(10.8, 11.2))
        p.drawPath(inner)
    elif kind == "window":              # a box with an arrow out of its corner: opens a separate window
        p.drawPolyline(QPolygonF([QPointF(9, 5.5), QPointF(3.5, 5.5), QPointF(3.5, 16.5), QPointF(14.5, 16.5),
                                  QPointF(14.5, 11)]))
        p.drawLine(QPointF(9.5, 10.5), QPointF(16.5, 3.5))
        p.drawPolyline(QPolygonF([QPointF(12, 3.5), QPointF(16.5, 3.5), QPointF(16.5, 8)]))
    elif kind == "sounds":              # a speech bubble holding a sound wave: naming what it hears
        p.drawRoundedRect(QRectF(3.5, 3.5, 13, 10), 3, 3)
        p.drawPolyline(QPolygonF([QPointF(6.5, 13.5), QPointF(5.5, 17), QPointF(10, 13.5)]))
        for x, h in ((7.0, 1.5), (10.0, 3.0), (13.0, 1.5)):
            p.drawLine(QPointF(x, 8.5 - h), QPointF(x, 8.5 + h))
    elif kind == "more":                # three dots
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        for x in (4.5, 10.0, 15.5):
            p.drawEllipse(QPointF(x, 10), 1.7, 1.7)
    elif kind == "chevron":             # points right: opens a page
        p.drawPolyline(QPolygonF([QPointF(8, 5), QPointF(13, 10), QPointF(8, 15)]))
    elif kind == "chevron-down":        # an open section
        p.drawPolyline(QPolygonF([QPointF(5, 8), QPointF(10, 13), QPointF(15, 8)]))
    elif kind == "back":
        p.drawPolyline(QPolygonF([QPointF(12, 5), QPointF(7, 10), QPointF(12, 15)]))
    elif kind == "info":
        p.drawEllipse(QPointF(10, 10), 7, 7)
        p.drawLine(QPointF(10, 9), QPointF(10, 13.5))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawEllipse(QPointF(10, 6.3), 1.1, 1.1)
    elif kind == "tools":               # two sliders: things to set
        for y, knob in ((6.5, 12.5), (13.5, 7.5)):
            p.drawLine(QPointF(3.5, y), QPointF(knob - 2.2, y))
            p.drawLine(QPointF(knob + 2.2, y), QPointF(16.5, y))
            p.drawEllipse(QPointF(knob, y), 2.2, 2.2)
    elif kind == "view":                # an eye
        eye = QPainterPath(QPointF(2.5, 10))
        eye.quadTo(QPointF(10, 2.5), QPointF(17.5, 10))
        eye.quadTo(QPointF(10, 17.5), QPointF(2.5, 10))
        p.drawPath(eye)
        p.drawEllipse(QPointF(10, 10), 2.5, 2.5)
    elif kind == "mic":
        p.drawRoundedRect(QRectF(7.5, 2.5, 5, 9.5), 2.5, 2.5)
        p.drawArc(QRectF(4.5, 5.5, 11, 10), 180 * 16, 180 * 16)
        p.drawLine(QPointF(10, 15.5), QPointF(10, 17.5))
        p.drawLine(QPointF(7, 17.5), QPointF(13, 17.5))
    elif kind == "close":               # a small X
        p.drawLine(QPointF(6, 6), QPointF(14, 14))
        p.drawLine(QPointF(14, 6), QPointF(6, 14))
    p.end()
    return QIcon(px)
