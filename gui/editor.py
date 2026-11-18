"""Python code editor: line numbers, VS Code syntax colors (theme.SYNTAX), 4-space indent."""
import keyword
import re

from pyqtgraph.Qt import QtCore, QtGui, QtWidgets

from theme import C, SYNTAX

Qt = QtCore.Qt


def _fmt(color, bold=False, italic=False):
    f = QtGui.QTextCharFormat()
    f.setForeground(QtGui.QColor(color))
    if bold:
        f.setFontWeight(QtGui.QFont.Weight.Bold)
    f.setFontItalic(italic)
    return f


CONTROL = {"if", "elif", "else", "for", "while", "return", "break", "continue", "try", "except",
           "finally", "with", "raise", "yield", "import", "from", "as", "pass", "in"}


class Highlighter(QtGui.QSyntaxHighlighter):
    PATTERNS = [   # (regex, SYNTAX color)
        (re.compile(r"\b(" + "|".join(k for k in keyword.kwlist if k not in CONTROL) + r")\b"), "keyword"),
        (re.compile(r"\b(" + "|".join(CONTROL) + r")\b"), "control"),
        (re.compile(r"\bb\b"), "keyword"),
        (re.compile(r"\b(math|np)\b"), "module"),
        (re.compile(r"\b[A-Za-z_]\w*(?=\()"), "call"),
        (re.compile(r"\b(?:0x[0-9a-fA-F]+|\d+\.?\d*(?:e[-+]?\d+)?|\.\d+)\b"), "number"),
        (re.compile(r"(?<=\bclass )\w+"), "module"),
        (re.compile(r"(?<=\bdef )\w+"), "call"),
        (re.compile(r"@\w+"), "call"),
    ]
    STR_RE = re.compile(r"""[rbfRBF]?("[^"\\\n]*(?:\\.[^"\\\n]*)*"|'[^'\\\n]*(?:\\.[^'\\\n]*)*')""")

    def __init__(self, doc):
        super().__init__(doc)
        self.retheme()

    def retheme(self):
        """Take the colors of the current theme (call rehighlight() to repaint)."""
        self.RULES = [(rx, _fmt(SYNTAX[k])) for rx, k in self.PATTERNS]
        self.STRING, self.COMMENT = _fmt(SYNTAX["string"]), _fmt(SYNTAX["comment"])

    def highlightBlock(self, text):
        for rx, f in self.RULES:
            for m in rx.finditer(text):
                self.setFormat(m.start(), m.end() - m.start(), f)
        # triple-quoted strings across lines: state 1 = inside \"\"\", 2 = inside '''
        start, state = 0, self.previousBlockState()
        spans = []
        if state in (1, 2):
            q = '"""' if state == 1 else "'''"
            end = text.find(q)
            if end < 0:
                self.setFormat(0, len(text), self.STRING)
                self.setCurrentBlockState(state)
                return
            spans.append((0, end + 3))
            start = end + 3
        self.setCurrentBlockState(0)
        i = start
        while i < len(text):
            ch = text[i]
            if ch == "#":
                self.setFormat(i, len(text) - i, self.COMMENT)
                break
            if text.startswith('"""', i) or text.startswith("'''", i):
                q = text[i:i + 3]
                end = text.find(q, i + 3)
                if end < 0:
                    self.setFormat(i, len(text) - i, self.STRING)
                    self.setCurrentBlockState(1 if q == '"""' else 2)
                    break
                spans.append((i, end + 3))
                i = end + 3
                continue
            if ch in "\"'":
                m = self.STR_RE.match(text, i)
                if m:
                    spans.append((i, m.end()))
                    i = m.end()
                    continue
            i += 1
        for a, b in spans:
            self.setFormat(a, b - a, self.STRING)


class LineNumbers(QtWidgets.QWidget):
    def __init__(self, ed):
        super().__init__(ed)
        self.ed = ed

    def sizeHint(self):
        return QtCore.QSize(self.ed.gutter_width(), 0)

    def paintEvent(self, e):
        self.ed.paint_gutter(e)


class CodeEditor(QtWidgets.QPlainTextEdit):
    def __init__(self, path, mono):
        super().__init__()
        self.path = path
        f = QtGui.QFont(mono)
        f.setPixelSize(13)
        self.setFont(f)
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.setTabStopDistance(QtGui.QFontMetricsF(f).horizontalAdvance(" ") * 4)
        self.gutter = LineNumbers(self)
        self.hl = Highlighter(self.document())
        self.blockCountChanged.connect(lambda _: self.setViewportMargins(self.gutter_width(), 0, 0, 0))
        self.updateRequest.connect(self._update_gutter)
        self.cursorPositionChanged.connect(self._current_line)
        self.setViewportMargins(self.gutter_width(), 0, 0, 0)
        self.setPlainText(path.read_text())
        self.document().setModified(False)
        self._current_line()

    def retheme(self):
        self.hl.retheme()
        self.hl.rehighlight()
        self._current_line()

    def gutter_width(self):
        digits = max(3, len(str(self.blockCount())))
        return 24 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_gutter(self, rect, dy):
        if dy:
            self.gutter.scroll(0, dy)
        else:
            self.gutter.update(0, rect.y(), self.gutter.width(), rect.height())

    def resizeEvent(self, e):
        super().resizeEvent(e)
        cr = self.contentsRect()
        self.gutter.setGeometry(QtCore.QRect(cr.left(), cr.top(), self.gutter_width(), cr.height()))

    def paint_gutter(self, e):
        p = QtGui.QPainter(self.gutter)
        p.fillRect(e.rect(), QtGui.QColor(C["editor"]))
        block = self.firstVisibleBlock()
        n = block.blockNumber()
        top = round(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        h = round(self.blockBoundingRect(block).height())
        cur = self.textCursor().blockNumber()
        while block.isValid() and top <= e.rect().bottom():
            if block.isVisible():
                p.setPen(QtGui.QColor(C["gutter_hi"] if n == cur else C["gutter"]))
                p.drawText(0, top, self.gutter.width() - 14, h,
                           int(Qt.AlignmentFlag.AlignRight), str(n + 1))
            block = block.next()
            top += h
            n += 1

    def _current_line(self):
        sel = QtWidgets.QTextEdit.ExtraSelection()
        sel.format.setBackground(QtGui.QColor(C["line_hi"]))
        sel.format.setProperty(QtGui.QTextFormat.Property.FullWidthSelection, True)
        sel.cursor = self.textCursor()
        sel.cursor.clearSelection()
        extra = [sel] + getattr(self, "err_sel", [])
        self.setExtraSelections(extra)
        self.gutter.update()

    def mark_error(self, line):
        """Underline line (1-based) in red; None clears."""
        self.err_sel = []
        if line:
            blk = self.document().findBlockByNumber(line - 1)
            if blk.isValid():
                s = QtWidgets.QTextEdit.ExtraSelection()
                s.format.setBackground(QtGui.QColor(241, 76, 76, 45))
                s.format.setProperty(QtGui.QTextFormat.Property.FullWidthSelection, True)
                s.cursor = QtGui.QTextCursor(blk)
                self.err_sel = [s]
        self._current_line()

    def keyPressEvent(self, e):
        c = self.textCursor()
        if e.key() == Qt.Key.Key_Tab and not c.hasSelection():
            c.insertText("    ")
            return
        if e.key() == Qt.Key.Key_Backtab or (e.key() == Qt.Key.Key_Tab and c.hasSelection()):
            self._indent(-1 if e.key() == Qt.Key.Key_Backtab else 1)
            return
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            line = c.block().text()[:c.positionInBlock()]
            ind = len(line) - len(line.lstrip(" "))
            if line.rstrip().endswith(":"):
                ind += 4
            c.insertText("\n" + " " * ind)
            self.ensureCursorVisible()
            return
        if e.key() == Qt.Key.Key_Backspace and not c.hasSelection():
            line = c.block().text()[:c.positionInBlock()]
            if line and not line.strip(" ") and len(line) % 4 == 0:
                for _ in range(4):
                    c.deletePreviousChar()
                return
        if e.key() == Qt.Key.Key_Slash and e.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self._toggle_comment()
            return
        super().keyPressEvent(e)

    def _lines(self):
        c = self.textCursor()
        doc = self.document()
        a = doc.findBlock(c.selectionStart()).blockNumber()
        b = doc.findBlock(c.selectionEnd() - (1 if c.hasSelection() and c.selectionEnd() > c.selectionStart() else 0)).blockNumber()
        return [doc.findBlockByNumber(i) for i in range(a, b + 1)]

    def _indent(self, d):
        c = self.textCursor()
        c.beginEditBlock()
        for blk in self._lines():
            cur = QtGui.QTextCursor(blk)
            if d > 0:
                cur.insertText("    ")
            else:
                n = len(blk.text()) - len(blk.text().lstrip(" "))
                for _ in range(min(4, n)):
                    cur.deleteChar()
        c.endEditBlock()

    def _toggle_comment(self):
        blocks = [b for b in self._lines() if b.text().strip()]
        if not blocks:
            return
        off = all(b.text().lstrip().startswith("#") for b in blocks)
        c = self.textCursor()
        c.beginEditBlock()
        col = min(len(b.text()) - len(b.text().lstrip()) for b in blocks)
        for b in blocks:
            cur = QtGui.QTextCursor(b)
            if off:
                i = b.text().index("#")
                cur.setPosition(b.position() + i)
                cur.setPosition(b.position() + i + (2 if b.text()[i:i + 2] == "# " else 1),
                                QtGui.QTextCursor.MoveMode.KeepAnchor)
                cur.removeSelectedText()
            else:
                cur.setPosition(b.position() + col)
                cur.insertText("# ")
        c.endEditBlock()

    def save(self):
        self.path.write_text(self.toPlainText())
        self.document().setModified(False)
