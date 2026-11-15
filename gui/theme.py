"""VS Code Dark Modern colors (same tokens as HDLSimulator) and the Qt style sheet."""
import math
import re

C = {
    "editor": "#1f1f1f", "sidebar": "#181818", "activity": "#181818", "border": "#2b2b2b",
    "fg": "#cccccc", "fg_hi": "#ffffff", "muted": "#9d9d9d", "dim": "#8b8b8b",
    "accent": "#0078d4", "input": "#313131", "input_border": "#3c3c3c",
    "select": "#04395e", "hover": "#2a2d2e", "error": "#f14c4c", "warning": "#cca700",
    "success": "#89d185", "button2": "#313131",
    "block_bg": "#252526", "block_head": "#2d2d30", "block_border": "#454545", "pin": "#8b8b8b",
}
# wire colors by kind
KIND = {"digital": "#4fc1ff", "voltage": "#4ec9b0", "time": "#c586c0", "current": "#dcdcaa",
        "clock": "#ce9178"}
TRACE = ["#4fc1ff", "#4ec9b0", "#ce9178", "#c586c0", "#dcdcaa", "#89d185", "#f14c4c", "#d7ba7d"]

QSS = """
* {{ color: {fg}; outline: 0; }}
QMainWindow, QWidget#editor {{ background: {editor}; }}
QWidget#sidebar, QScrollArea#sidebar, QWidget#sidebarInner {{ background: {sidebar}; }}
QWidget#activity {{ background: {activity}; border-right: 1px solid {border}; }}
QWidget#sidebar {{ border-right: 1px solid {border}; }}
QLabel#sideTitle {{ color: {fg}; font-size: 11px; letter-spacing: 1px; padding: 10px 16px 6px 16px; }}
QPushButton#section {{ background: transparent; border: none; color: {fg}; font-weight: bold;
    font-size: 11px; text-align: left; padding: 5px 6px; }}
QPushButton#section:hover {{ background: {hover}; }}
QLabel#hint {{ color: {dim}; font-size: 11px; }}
QLabel#paramName {{ color: {fg}; }}
QLabel#docText {{ color: {dim}; font-size: 11px; }}
QLineEdit {{ background: {input}; border: 1px solid {input_border}; padding: 3px 6px; border-radius: 2px;
    selection-background-color: {select}; font-family: "{mono}"; }}
QLineEdit:focus {{ border: 1px solid {accent}; }}
QLineEdit[error="true"] {{ border: 1px solid {error}; }}
QPushButton {{ background: {accent}; color: {fg_hi}; border: none; padding: 5px 12px; border-radius: 2px; }}
QPushButton:hover {{ background: #026ec1; }}
QPushButton:disabled {{ background: {button2}; color: {dim}; }}
QPushButton#seg {{ background: transparent; color: {muted}; padding: 2px 10px; border-radius: 3px; font-size: 11px; }}
QPushButton#seg:hover {{ color: {fg}; background: {hover}; }}
QPushButton#seg:checked {{ color: {fg_hi}; background: {select}; }}
QPushButton#secondary {{ background: {button2}; color: {fg}; }}
QPushButton#secondary:hover {{ background: #3c3c3c; }}
QToolButton#activityBtn {{ background: transparent; border: none; border-left: 2px solid transparent;
    padding: 10px 0; }}
QToolButton#activityBtn:checked {{ border-left: 2px solid {accent}; }}
QListWidget {{ background: {sidebar}; border: none; }}
QListWidget::item {{ padding: 3px 8px; }}
QListWidget::item:hover {{ background: {hover}; }}
QListWidget::item:selected {{ background: {select}; color: {fg_hi}; }}
QTabWidget::pane {{ border: none; background: {editor}; }}
QTabBar {{ background: {sidebar}; }}
QTabBar::tab {{ background: {sidebar}; color: {muted}; padding: 0 10px 0 14px; height: 34px; border: none;
    border-right: 1px solid {border}; border-top: 1px solid transparent; }}
QTabBar::tab:selected {{ background: {editor}; color: {fg_hi}; border-top: 1px solid {accent}; }}
QToolButton#tabClose {{ background: transparent; border: none; color: {muted}; font-size: 15px;
    padding: 0 3px; border-radius: 3px; }}
QToolButton#tabClose:hover {{ color: {fg_hi}; background: rgba(255,255,255,0.1); }}
QTabBar::tab:hover:!selected {{ color: {fg}; background: {hover}; }}
QTabWidget#panel QTabBar::tab {{ background: {sidebar}; border: none; border-bottom: 1px solid transparent;
    padding: 0 12px; height: 30px; font-size: 11px; letter-spacing: 1px; }}
QTabWidget#panel QTabBar::tab:selected {{ color: {fg_hi}; border-bottom: 1px solid {accent}; }}
QWidget#panelBox {{ background: {sidebar}; border-top: 1px solid {border}; }}
QPlainTextEdit {{ background: {editor}; border: none; font-family: "{mono}";
    selection-background-color: #264f78; }}
QPlainTextEdit#log {{ background: {sidebar}; }}
QStatusBar {{ background: {sidebar}; color: {fg}; border-top: 1px solid {border}; }}
QStatusBar[state="run"] {{ background: {accent}; color: {fg_hi}; }}
QStatusBar[state="error"] {{ background: #c72e0f; color: {fg_hi}; }}
QStatusBar QLabel {{ color: palette(window-text); padding: 0 8px; }}
QStatusBar::item {{ border: none; }}
QProgressBar {{ background: {input}; border: none; height: 3px; max-height: 3px; }}
QProgressBar::chunk {{ background: {accent}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: rgba(121,121,121,0.4); min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: rgba(100,100,100,0.7); }}
QScrollBar::add-line, QScrollBar::sub-line {{ height: 0; width: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: none; }}
QSplitter::handle {{ background: {border}; }}
QToolTip {{ background: {sidebar}; color: {fg}; border: 1px solid {input_border}; }}
QMenuBar {{ background: {sidebar}; border-bottom: 1px solid {border}; }}
QMenuBar::item {{ padding: 4px 8px; background: transparent; }}
QMenuBar::item:selected {{ background: {hover}; }}
QMenu {{ background: {sidebar}; border: 1px solid {input_border}; padding: 4px 0; }}
QMenu::item {{ padding: 4px 24px 4px 20px; }}
QMenu::item:selected {{ background: {select}; }}
QMenu::separator {{ height: 1px; background: {border}; margin: 4px 0; }}
QInputDialog, QMessageBox, QDialog {{ background: {sidebar}; }}
"""

# ------------------------------------------------------------------ engineering notation
_PREFIX = {"f": 1e-15, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3,
           "k": 1e3, "meg": 1e6, "g": 1e9, "t": 1e12}
_ENG = re.compile(r"([-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?)\s*(meg|[fpnuµmkgt])?\s*([a-zA-Z/]*)",
                  re.IGNORECASE)


def parse_eng(text):
    """'190p' -> 1.9e-10, '6.5g' -> 6.5e9, '2**-12' -> 0.000244 (M = milli, meg = 1e6)."""
    s = text.strip()
    m = _ENG.fullmatch(s)
    if m:
        num, pre, _ = m.groups()
        return float(num) * (_PREFIX[pre.lower()] if pre else 1.0)
    if re.fullmatch(r"[\d\s.eE+\-*/()]+", s):          # small arithmetic: 2**-12, 11/65536
        return float(eval(s, {"__builtins__": {}}))
    raise ValueError(f"cannot read '{s}'")


def fmt_eng(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, int) or (float(v).is_integer() and abs(v) < 1e6):
        return str(int(v))
    if v == 0 or not math.isfinite(v):
        return str(v)
    e = int(math.floor(math.log10(abs(v)) / 3))
    e = max(-5, min(4, e))
    pre = {-5: "f", -4: "p", -3: "n", -2: "u", -1: "m", 0: "", 1: "k", 2: "meg", 3: "g", 4: "t"}[e]
    return f"{v / 10 ** (3 * e):.6g}{pre}"
