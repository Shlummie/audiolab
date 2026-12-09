"""The inspector: the right-hand column that is the app's one control surface, and the rows and buttons its
pages are built from.

Segment pages (Tools, View, Mic) are picked in the header; any other page opens over them with a breadcrumb
back. Anchors name places on a page (often a `Collapsible`) so the picture can open the settings it shows.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPalette
from PySide6.QtWidgets import (QButtonGroup, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy,
                               QStackedWidget, QStyle, QStyleOptionButton, QStylePainter, QToolButton, QToolTip,
                               QVBoxLayout, QWidget)

from . import theme
from .widgets import Collapsible, field_row

__all__ = ["PREVIOUS", "Inspector", "NavRow", "field_row", "info_tip", "page_box", "primary_button"]

WIDTH = 340                     # the inspector's preferred width (px)
MIN_WIDTH = 320
PREVIOUS = "<previous>"         # add_page(back=PREVIOUS): back goes to whichever page was open before
FLASH_MS = 1200                 # show_page(focus=…): how long the opened section's header stays lit
BADGE_H = 16                    # set_page_badge: the count's pill height (px)


@dataclass
class _Page:
    title: str
    widget: QWidget
    holder: QWidget             # what the stack shows: the widget, or the scroll area around it
    segment: bool
    back: str | None


class Inspector(QFrame):
    """Pages in a stack under a segmented header (segment pages) or a breadcrumb (every other page)."""

    pageChanged = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("inspector")
        self.setMinimumWidth(MIN_WIDTH)
        self._pages: dict[str, _Page] = {}
        self._anchors: dict[str, dict[str, QWidget]] = {}
        self._current: str | None = None
        self._segment: str | None = None        # the last segment page shown
        self._back: str | None = None           # where the breadcrumb goes back to

        self._segbar = QFrame()
        self._segbar.setObjectName("segbar")
        self._segbar.setFixedHeight(36)
        self._segbar.hide()
        seg = QHBoxLayout(self._segbar)
        seg.setContentsMargins(3, 3, 3, 3)
        seg.setSpacing(3)
        self._segs = QButtonGroup(self)
        self._seg_buttons: dict[str, QPushButton] = {}
        self._badges: dict[str, QLabel] = {}

        self._crumb = QWidget()
        self._crumb.setObjectName("crumb")
        self._crumb.hide()
        self._back_btn = QToolButton()
        self._back_btn.setObjectName("back")
        self._back_btn.setIcon(theme.glyph("back"))
        self._back_btn.setIconSize(QSize(16, 16))
        self._back_btn.setFixedSize(28, 28)
        self._back_btn.clicked.connect(self.go_back)
        self._back_btn.setAccessibleName("Back")
        self._crumb_link = QPushButton()
        self._crumb_link.setObjectName("crumbLink")
        self._crumb_link.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self._crumb_link.clicked.connect(self.go_back)
        self._crumb_sep = QLabel()
        self._crumb_sep.setPixmap(theme.glyph("chevron", theme.MUTED).pixmap(QSize(14, 14)))
        self._crumb_title = QLabel()
        self._crumb_title.setObjectName("crumbTitle")
        self._crumb_title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        crumb = QHBoxLayout(self._crumb)
        crumb.setContentsMargins(0, 0, 0, 0)
        crumb.setSpacing(4)
        crumb.addWidget(self._back_btn)
        crumb.addSpacing(4)
        crumb.addWidget(self._crumb_link)
        crumb.addWidget(self._crumb_sep)
        crumb.addWidget(self._crumb_title, 1)

        header = QVBoxLayout()
        header.setContentsMargins(theme.PAGE_MARGIN, theme.PAGE_MARGIN, theme.PAGE_MARGIN, 4)
        header.setSpacing(12)
        header.addWidget(self._segbar)
        header.addWidget(self._crumb)
        self._stack = QStackedWidget()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addLayout(header)
        lay.addWidget(self._stack, 1)

    def sizeHint(self) -> QSize:
        return QSize(WIDTH, super().sizeHint().height())

    def add_page(self, key: str, title: str, widget: QWidget, *, segment: bool = False, back: str | None = None,
                 scroll: bool = True, scroll_focus: bool = False) -> None:
        """Add a page. Segment pages join the header in the order added (the first is shown at once); other
        pages go back to `back`, to the page open before when PREVIOUS, or to the last segment page shown when
        None. `scroll` wraps the widget in a vertical scroll area whose content follows its width, so text wraps
        instead of clipping; the area is no Tab stop unless `scroll_focus` (a reading page scrolled by keys,
        with a Signal Blue edge while focused). Tab runs header pills → Back → the breadcrumb link → the page."""
        holder = _scroll_area(widget, scroll_focus) if scroll else widget
        self._stack.addWidget(holder)
        self._pages[key] = _Page(title, widget, holder, segment, back)
        if segment:
            b = QPushButton(title)
            b.setObjectName("pill")
            b.setCheckable(True)
            b.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            b.clicked.connect(lambda _=False, k=key: self.show_page(k))
            self._segs.addButton(b)
            self._segbar.layout().addWidget(b)
            self._seg_buttons[key] = b
            self._segbar.show()
            if self._segment is None:
                self.show_page(key)
        self._order_tabs()

    def _order_tabs(self) -> None:
        """The Tab order follows the screen: the pills, Back, the breadcrumb link, then each page's controls (one
        page shows) in the order they were added. Qt orders only widgets that take the focus, so the pages'
        controls are chained one by one. (Not by walking nextInFocusChain(): in PySide that leaves other Python
        wrappers in the window invalid.)"""
        top = self.window()
        chain = [*self._seg_buttons.values(), self._back_btn, self._crumb_link]
        for page in self._pages.values():
            for w in page.holder.findChildren(QWidget):
                parent = w.parentWidget()
                if (w.focusPolicy() != Qt.FocusPolicy.NoFocus and w.window() is top
                        and (parent is None or parent.focusProxy() is not w)):     # a spin box's own line edit
                    chain.append(w)
        for first, second in zip(chain, chain[1:]):
            QWidget.setTabOrder(first, second)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._order_tabs()                      # controls a window added to the pages after add_page

    def set_page_badge(self, key: str, count: int) -> None:
        """A count (99 at most) in a small blue pill at the right end of segment `key`'s button, e.g. unread
        messages; 0 hides it. Screen readers get "<count> unread" as the button's description."""
        button = self._seg_buttons[key]
        badge = self._badges.get(key)
        if count <= 0:
            if badge is not None and not badge.isHidden():
                badge.hide()
                button.setStyleSheet("")
                button.setAccessibleDescription("")
            return
        if badge is None:
            badge = self._badges[key] = QLabel(button)
            badge.setObjectName("segBadge")
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            button.installEventFilter(self)
        badge.setText(str(min(count, 99)))
        badge.ensurePolished()
        badge.resize(max(BADGE_H, badge.sizeHint().width()), BADGE_H)
        button.setStyleSheet(f"QPushButton#pill {{ padding-right: {badge.width() + 8}px; }}")   # title beside it
        button.setAccessibleDescription(f"{count} unread")
        badge.show()
        self._place_badge(button, badge)

    @staticmethod
    def _place_badge(button: QPushButton, badge: QLabel) -> None:
        badge.move(button.width() - badge.width() - 6, (button.height() - badge.height()) // 2)

    def eventFilter(self, obj, ev) -> bool:
        if ev.type() == QEvent.Type.Resize:
            for key, badge in self._badges.items():
                if obj is self._seg_buttons[key]:
                    self._place_badge(obj, badge)
        return super().eventFilter(obj, ev)

    def add_anchor(self, page: str, name: str, widget: QWidget) -> None:
        """Name a place on `page` that show_page(page, focus=name) scrolls to (and opens, if a Collapsible)."""
        self._anchors.setdefault(page, {})[name] = widget

    def show_page(self, key: str, focus: str | None = None) -> None:
        """Show page `key`; `focus` names an anchor on it to scroll to (and open, if a Collapsible)."""
        page = self._pages[key]
        self._stack.setCurrentWidget(page.holder)
        if page.segment:
            self._segment = key
            self._back = None
        elif page.back == PREVIOUS:
            if key != self._current:
                self._back = self._current
        else:
            self._back = page.back or self._segment
        changed = key != self._current
        self._current = key
        self._show_header()
        if focus is not None:
            self._focus(key, focus)
        if changed:
            self.pageChanged.emit(key)

    def go_back(self) -> None:
        """Back to where the breadcrumb points (nothing on a segment page)."""
        if self._back is not None:
            self.show_page(self._back)

    def current(self) -> str | None:
        return self._current

    def page(self, key: str) -> QWidget:
        """The widget added as page `key` (not its scroll area)."""
        return self._pages[key].widget

    def set_page_title(self, key: str, title: str) -> None:
        self._pages[key].title = title
        if key in self._seg_buttons:
            self._seg_buttons[key].setText(title)
        if self._current is not None:
            self._show_header()

    def _show_header(self) -> None:
        """Light the current segment (a sub-page lights the segment it leads back to) and fill the breadcrumb."""
        page = self._pages[self._current]
        self._crumb.setVisible(not page.segment)
        lit = self._current if page.segment else self._segment_of(self._back)
        if not page.segment:
            self._crumb_title.setText(page.title)
            back = self._pages[self._back].title if self._back is not None else ""
            for w in (self._back_btn, self._crumb_link, self._crumb_sep):
                w.setVisible(bool(back))
            self._crumb_link.setText(back)
            self._back_btn.setToolTip(f"Back to {back}")
            self._back_btn.setAccessibleName(f"Back to {back}")
            self._crumb_link.setToolTip(f"Back to {back}")
        if lit is not None:
            self._seg_buttons[lit].setChecked(True)
        elif self._segs.checkedButton() is not None:
            self._segs.setExclusive(False)
            self._segs.checkedButton().setChecked(False)
            self._segs.setExclusive(True)

    def _segment_of(self, key: str | None) -> str | None:
        """The segment page a chain of back links from `key` ends at."""
        for _ in range(len(self._pages)):
            if key is None or self._pages[key].segment:
                return key
            back = self._pages[key].back
            key = self._segment if back in (None, PREVIOUS) else back
        return None

    def _focus(self, key: str, name: str) -> None:
        widget = self._anchors[key][name]
        if isinstance(widget, Collapsible):
            widget.set_expanded(True)
            _flash(widget.button)               # light the header the picture's ruler or bar maps to
        holder = self._pages[key].holder
        if isinstance(holder, QScrollArea):
            QTimer.singleShot(0, lambda: _scroll_to(holder, widget))       # once the opened section is laid out


def _flash(button: QWidget) -> None:
    """Light `button` in Selection Slate for FLASH_MS (the `flash` property in the style sheet)."""
    def lit(on: bool) -> None:
        button.setProperty("flash", on)
        button.style().unpolish(button)
        button.style().polish(button)
    lit(True)
    QTimer.singleShot(FLASH_MS, button, lambda: lit(False))


def _scroll_area(widget: QWidget, focus: bool = False) -> QScrollArea:
    area = QScrollArea()
    area.setFrameShape(QFrame.Shape.NoFrame)
    area.setWidgetResizable(True)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(widget)
    if focus:
        area.setObjectName("focusScroll")
    else:
        area.setFocusPolicy(Qt.FocusPolicy.NoFocus)     # no dead Tab stop; the page's controls take the focus
    return area


def _scroll_to(area: QScrollArea, widget: QWidget) -> None:
    """Scroll so `widget` sits at the top of the area's view (as far as the content allows)."""
    content = area.widget()
    content.layout().activate()
    area.verticalScrollBar().setValue(widget.mapTo(content, QPoint(0, 0)).y() - 8)


class NavRow(QPushButton):
    """A full-width row that opens a page: the title on the left, an optional muted value and a chevron on the
    right (`opens_window`: a window glyph, for a row that opens a separate window). Active (running): an accent dot
    before the title and the value in ACCENT. Screen readers get the value as the description."""

    HEIGHT = 38
    PAD = 8

    def __init__(self, title: str, value: str = "", parent=None, opens_window: bool = False):
        super().__init__(title, parent)
        self.setObjectName("navrow")
        self.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._value = value
        self._active = False
        self._glyph = "window" if opens_window else "chevron"
        self.setAccessibleDescription(value)

    def value(self) -> str:
        return self._value

    def set_value(self, text: str) -> None:
        if text != self._value:
            self._value = text
            self.setAccessibleDescription(text)
            self.update()

    def active(self) -> bool:
        return self._active

    def set_active(self, on: bool) -> None:
        if on != self._active:
            self._active = on
            self.update()

    def _value_font(self) -> QFont:
        f = QFont(self.font())
        f.setPointSizeF(f.pointSizeF() - 1)
        return f

    def sizeHint(self) -> QSize:
        w = 2 * self.PAD + 14 + self.fontMetrics().horizontalAdvance(self.text()) + 16 + 8
        if self._value:
            w += 12 + QFontMetrics(self._value_font()).horizontalAdvance(self._value)
        return QSize(w, self.HEIGHT)

    def minimumSizeHint(self) -> QSize:
        return QSize(80, self.HEIGHT)

    def paintEvent(self, event) -> None:
        opt = QStyleOptionButton()
        self.initStyleOption(opt)
        opt.text = ""
        p = QStylePainter(self)
        p.drawControl(QStyle.ControlElement.CE_PushButton, opt)        # the background, hover and focus ring
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        h, cy = self.height(), self.height() / 2
        left, right = self.PAD + 1, self.width() - self.PAD - 1
        enabled = self.isEnabled()
        if self._active:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(theme.ACCENT if enabled else theme.DISABLED))
            p.drawEllipse(QPointF(left + 3, cy), 3, 3)
            left += 14
        theme.glyph(self._glyph, theme.MUTED if enabled else theme.DISABLED).paint(
            p, QRect(right - 16, int(cy) - 8, 16, 16))
        right -= 16 + 8
        fm = self.fontMetrics()
        title = fm.elidedText(self.text(), Qt.TextElideMode.ElideRight, right - left)
        p.setPen(self.palette().color(QPalette.ColorRole.ButtonText))
        p.drawText(QRect(left, 0, right - left, h), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, title)
        room = right - (left + fm.horizontalAdvance(title) + 12)
        if self._value and room > 24:
            f = self._value_font()
            p.setFont(f)
            colour = theme.DISABLED if not enabled else theme.ACCENT if self._active else theme.MUTED
            p.setPen(QColor(colour))
            value = QFontMetrics(f).elidedText(self._value, Qt.TextElideMode.ElideRight, room)
            p.drawText(QRect(right - room, 0, room, h), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                       value)
        p.end()


def primary_button(text: str, icon: str | None = None) -> QPushButton:
    """The page's main action: full width, 38 px tall, in PRIMARY. `icon` is a theme.glyph kind."""
    b = QPushButton(text)
    b.setObjectName("primary")
    b.setMinimumHeight(38)
    b.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    if icon is not None:
        b.setIcon(theme.glyph(icon))
        b.setIconSize(QSize(18, 18))
    return b


class _InfoTip(QLabel):
    """info_tip's icon: a Tab stop with a Signal Blue edge that shows its tooltip while it has the focus."""

    def focusInEvent(self, event) -> None:
        super().focusInEvent(event)
        if self.toolTip():
            QToolTip.showText(self.mapToGlobal(self.rect().bottomLeft()), self.toolTip(), self)

    def focusOutEvent(self, event) -> None:
        super().focusOutEvent(event)
        QToolTip.hideText()

    def event(self, ev) -> bool:
        if ev.type() == QEvent.Type.ToolTipChange:
            self.setAccessibleDescription(self.toolTip())       # screen readers read the tip as set now
        return super().event(ev)


def info_tip(text: str) -> QLabel:
    """A small info icon whose tooltip is `text`: where the detail behind a control lives. Keyboard users reach
    it with Tab, which shows the tip."""
    label = _InfoTip()
    label.setObjectName("infotip")
    label.setPixmap(theme.glyph("info", theme.MUTED).pixmap(QSize(16, 16)))
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    label.setFixedSize(16, 16)
    label.setFocusPolicy(Qt.FocusPolicy.TabFocus)
    label.setToolTip(text)
    label.setCursor(Qt.CursorShape.WhatsThisCursor)
    label.setAccessibleName("More information")
    label.setAccessibleDescription(text)
    return label


def page_box() -> tuple[QWidget, QVBoxLayout]:
    """A page and its layout with the inspector's margins and row gap; end it with `addStretch(1)`."""
    page = QWidget()
    lay = QVBoxLayout(page)
    lay.setContentsMargins(theme.PAGE_MARGIN, 8, theme.PAGE_MARGIN, theme.PAGE_MARGIN)
    lay.setSpacing(theme.ROW_GAP)
    return page, lay
