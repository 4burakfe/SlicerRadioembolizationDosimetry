"""Small Qt helpers shared by the Taranis modules."""

import qt
import slicer

MIN_CONTENTS_CHARACTERS = 8   # a combo box shows at least this many characters, but never asks for more


def allowNarrowPanel(root):
    """Long volume / segment names must not widen the module panel: every combo box below root (also the ones
    inside node and segment selectors) sizes itself from a few characters instead of its longest item, and long
    items are elided. Safe to call repeatedly (e.g. after rows were added)."""
    if root is None:
        return
    for combo in root.findChildren("QComboBox"):
        try:
            combo.setSizeAdjustPolicy(qt.QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(MIN_CONTENTS_CHARACTERS)
            policy = combo.sizePolicy
            policy.setHorizontalPolicy(qt.QSizePolicy.Expanding)
            combo.setSizePolicy(policy)
            # Qt caches the minimum size hint from the longest item; an explicit minimum width replaces it
            if combo.minimumWidth == 0:
                combo.setMinimumWidth(60)
            # node selectors (ctkComboBox) keep asking for their current item's full width whatever the policy;
            # containers that may not shrink below their preferred width (collapsible sections) would pass that on
            parent = combo.parentWidget()
            while parent is not None:
                policy = parent.sizePolicy
                if policy.horizontalPolicy() == qt.QSizePolicy.Minimum:
                    policy.setHorizontalPolicy(qt.QSizePolicy.Preferred)
                    parent.setSizePolicy(policy)
                if parent is root:
                    break
                parent = parent.parentWidget()
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------------------------
# Panels that never squeeze their controls
# ---------------------------------------------------------------------------------------------------------------
# Slicer's module panel is a resizable scroll area: when the content is taller than the panel it is first compressed
# down to its minimum size and only then scrolled. Word-wrapped labels, collapsible sections and widgets inside
# group boxes report minimums far below their natural height, so after going back and forth between steps buttons
# and labels became thin and unreadable. Every control below a protected panel gets its natural height as its
# minimum: the panel scrolls instead.

PROTECTED_CONTROLS = ("QAbstractButton", "QComboBox", "QLineEdit", "QAbstractSpinBox", "QSlider", "QProgressBar",
                      "ctkSliderWidget", "ctkRangeWidget", "ctkPathLineEdit", "QDateTimeEdit")
NOT_PROTECTED = ("ctkCollapsibleButton", "ctkCollapsibleGroupBox", "QScrollBar", "QTabBar")
_BASE_MINIMUM = "taranisBaseMinimumHeight"
_GUARDS = []


def _baseMinimum(widget):
    value = widget.property(_BASE_MINIMUM)
    if value is None:
        value = int(widget.minimumHeight)
        widget.setProperty(_BASE_MINIMUM, value)
    return int(value)


def _protect(widget, height):
    if height <= 0 or widget.maximumHeight == widget.minimumHeight and widget.property(_BASE_MINIMUM) is None:
        return   # fixed height set by the module: leave it
    wanted = max(_baseMinimum(widget), int(height))
    if widget.minimumHeight != wanted:
        widget.setMinimumHeight(wanted)


def _skip(widget):
    for name in NOT_PROTECTED:
        if widget.inherits(name):
            return True
    return False


def protectHeights(root, guard=None):
    """Natural height as minimum height for the controls and labels below root (see above). Safe to repeat.
    With a guard, the containers of word-wrapped labels are watched too: when a label's text gets shorter its
    minimum follows (otherwise the space of a long text stays after the text is replaced)."""
    if root is None:
        return
    for className in PROTECTED_CONTROLS:
        for widget in root.findChildren(className):
            try:
                if _skip(widget):
                    continue
                if widget.inherits("QSlider") and widget.orientation == qt.Qt.Vertical:
                    continue
                _protect(widget, widget.sizeHint.height())
            except Exception:
                pass
    for label in root.findChildren("QLabel"):
        try:
            if label.wordWrap:
                if guard is not None:
                    _watchContainer(label, guard)
                if not label.isVisible() or label.width < 30:
                    continue
                height = label.heightForWidth(label.width)
                if height <= 0:
                    height = label.sizeHint.height()
            else:
                height = label.sizeHint.height()
            _protect(label, height)
        except Exception:
            pass


def _watchContainer(label, guard):
    parent = label.parentWidget()
    if parent is not None and not parent.property("taranisLabelWatch"):
        parent.installEventFilter(guard)   # a label's text change posts a layout request to its parent
        parent.setProperty("taranisLabelWatch", True)


def compactForms(root):
    """Form rows put the field under its label when the panel is too narrow for both side by side, so long labels
    do not keep the panel wide."""
    if root is None:
        return
    for form in root.findChildren("QFormLayout"):
        try:
            if form.rowWrapPolicy == qt.QFormLayout.DontWrapRows:
                form.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        except Exception:
            pass


class _PanelGuard(qt.QObject):
    """Re-applies the panel rules shortly after the panel is resized, shown or re-laid out (rows added, sections
    expanded, Segment Editor effect options changed)."""

    def __init__(self, root):
        qt.QObject.__init__(self)
        self.root = root
        self.timer = qt.QTimer()
        self.timer.setSingleShot(True)
        self.timer.setInterval(60)
        self.timer.connect("timeout()", self.apply)

    def eventFilter(self, obj, event):
        try:
            if event.type() in (qt.QEvent.Resize, qt.QEvent.Show, qt.QEvent.LayoutRequest) \
                    and not self.timer.isActive():
                self.timer.start()
        except Exception:
            pass
        return False

    def apply(self):
        try:
            allowNarrowPanel(self.root)
            compactForms(self.root)
            protectHeights(self.root, self)
        except Exception:
            pass   # the panel was deleted (module reloaded)


def tidyPanel(root):
    """All panel rules of the Taranis modules: narrow combo boxes, wrapping form rows, controls never squeezed.
    Call from enter(); the rules are re-applied automatically while the panel is used."""
    if root is None:
        return
    guard = None
    for existing in _GUARDS:
        try:
            if existing.root == root:
                guard = existing
                break
        except Exception:
            pass
    if guard is None:
        guard = _PanelGuard(root)
        root.installEventFilter(guard)
        root.setProperty("taranisPanelGuard", True)
        _GUARDS.append(guard)
    allowNarrowPanel(root)
    compactForms(root)
    protectHeights(root, guard)


class ResponsiveRow(qt.QWidget):
    """Widgets side by side when the row is wide enough for all of them, otherwise one above the other. The switch
    happens a little above the side-by-side minimum width, so the panel can always be made narrower."""

    MARGIN = 24   # px above the side-by-side minimum before switching

    def __init__(self, widgets, stretches=None, minimumSwitchWidth=0, parent=None):
        qt.QWidget.__init__(self, parent)
        self._widgets = list(widgets)
        self._minimumSwitchWidth = minimumSwitchWidth
        self._layout = qt.QBoxLayout(qt.QBoxLayout.TopToBottom, self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        stretches = stretches or [1] * len(self._widgets)
        for widget, stretch in zip(self._widgets, stretches):
            self._layout.addWidget(widget, stretch)

    def _sideBySideWidth(self):
        widths = [max(w.minimumSizeHint.width(), w.minimumWidth) for w in self._widgets if not w.isHidden()]
        return sum(widths) + self._layout.spacing * max(0, len(widths) - 1)

    def resizeEvent(self, event):
        qt.QWidget.resizeEvent(self, event)
        needed = max(self._minimumSwitchWidth, self._sideBySideWidth() + self.MARGIN)
        wanted = qt.QBoxLayout.LeftToRight if self.width >= needed else qt.QBoxLayout.TopToBottom
        if self._layout.direction() != wanted:
            self._layout.setDirection(wanted)


class BottomPanel:
    """A panel below the views (bottom dock of the main window, no title bar) with columns that share its width
    equally; smaller text than the module panel. Shown only while its module or step is active."""

    def __init__(self, objectName, columns, height=250, fontScale=0.85, stretches=None):
        self._height = height
        self._sized = False
        content = qt.QWidget()
        font = qt.QFont(content.font)
        if font.pointSizeF() > 0:
            font.setPointSizeF(max(7.0, font.pointSizeF() * fontScale))
        else:
            font.setPixelSize(max(9, int(round(font.pixelSize() * fontScale))))
        content.setFont(font)
        row = qt.QHBoxLayout(content)
        row.setContentsMargins(4, 2, 4, 2)
        self._columns = list(columns)
        self._stretches = list(stretches or [1] * len(columns))
        for column, stretch in zip(self._columns, self._stretches):
            column.setFont(font)
            row.addWidget(column, stretch)
        for column in columns:   # widths follow the stretches, whatever the columns' preferred widths
            column.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        self._applyMinimumWidths()
        scroll = qt.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(qt.QFrame.NoFrame)
        scroll.setWidget(content)
        self.dock = qt.QDockWidget(objectName)
        self.dock.setObjectName(objectName)
        self.dock.setTitleBarWidget(qt.QWidget())
        self.dock.setFeatures(qt.QDockWidget.NoDockWidgetFeatures)
        self.dock.setWidget(scroll)
        self.content = content
        mainWindow = slicer.util.mainWindow()
        if mainWindow is not None:
            mainWindow.addDockWidget(qt.Qt.BottomDockWidgetArea, self.dock)
        self.dock.hide()
        tidyPanel(content)

    def _applyMinimumWidths(self):
        """Minimum widths in the same ratio as the stretches, so every column narrows at the same rate and all of
        them reach their minimum together (below that the panel scrolls sideways)."""
        columns = self._columns
        for column in columns:
            column.setMinimumWidth(0)
        unit = max(column.minimumSizeHint.width() / float(max(1, stretch))
                   for column, stretch in zip(columns, self._stretches))
        for column, stretch in zip(columns, self._stretches):
            column.setMinimumWidth(int(round(unit * max(1, stretch))))

    def setVisible(self, show):
        dock = self.dock
        if dock is None:
            return
        if show and dock.isHidden():
            dock.show()
            if not self._sized:
                self._sized = True
                self._applyMinimumWidths()   # now polished, with the panel's own font
                try:
                    slicer.util.mainWindow().resizeDocks([dock], [self._height], qt.Qt.Vertical)
                except Exception:
                    pass
        elif not show and not dock.isHidden():
            dock.hide()

    def remove(self):
        dock, self.dock = self.dock, None
        if dock is None:
            return
        try:
            dock.hide()
            mainWindow = slicer.util.mainWindow()
            if mainWindow is not None:
                mainWindow.removeDockWidget(dock)
            dock.deleteLater()
        except Exception:
            pass
