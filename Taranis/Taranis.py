"""Taranis hub: welcomes the user, manages the case and guides the radioembolization dosimetry workflow.

Steps: 1 Data & roles, 2 Registration, 3 Segmentation, 4 CBCT planning (only with a CBCT), 5 Lung shunt fraction,
6 Dosimetry, 7 Report.
The step modules (EasyReg, LSF calculator, patient-relative and absolute dosimetry) stay usable on their own; from
here they are opened with the inputs of the case.
"""

import contextlib
import datetime
import importlib.util
import json
import logging
import os
import re

import qt
import ctk
import vtk
import slicer
from slicer.ScriptedLoadableModule import *
from slicer.util import VTKObservationMixin

import TaranisLib
from TaranisLib import roles as R
from TaranisLib import workflow as W
from TaranisLib import dosekernel as DK
from TaranisLib.case import (TaranisCase, candidateVolumes, volumeInfo, settingBool, settingText, setSetting,
                             SETTING_SHOW_AT_STARTUP, DEFAULT_SHOW_AT_STARTUP, SETTING_MODELS_FOLDER, P_MICROSPHERES, P_DOSE_METHOD,
                             P_DOSE_NUCLIDE,
                             P_TREATMENT_DATETIME, P_LSF_SKIPPED, P_REGISTRATION_SKIPPED, P_REGISTRATION_CHECKED,
                             P_NAME, P_ID, P_LSF_LUNG_MASS, P_PLANNED_ACTIVITY, P_PLANNING_SKIPPED)
from TaranisLib.controller import (WorkflowController, setSegmentRole, segmentIDs, segmentRole,
                                   persistSegmentRoles)
from TaranisLib.toolbar import WorkflowToolbar, badgeIcon
from TaranisLib import ai, segtools, memory
from TaranisLib import views as V
from TaranisLib import lsf as L
from TaranisLib import timing
from TaranisLib.widgets import allowNarrowPanel, tidyPanel, ResponsiveRow
from TaranisLib.case import _dicomHeader

MODULE_VERSION = "0.1"
HOME = "home"

EASYREG_MODULE = "easy_reg"
LSF_MODULE = "LSFcalc"
PLANNING_MODULE = "CBCTPlanning"
SAMPLE_DATA = [("RadioembolizationDosimetry2", "CT + Tc-99m MAA SPECT (patient-relative)"),
               ("RadioembolizationDosimetry1", "MRI + Y-90 PET (absolute)")]
SETTING_TOTALSEG_QUALITY = "Taranis/TotalSegmentatorQuality"
SETTING_SEGMENT_FILL = "Taranis/SegmentationFillOpacity"          # Segmentation step, Display tab
SETTING_SEGMENT_OUTLINE = "Taranis/SegmentationOutlineThickness"
SETTING_LIVER_OUTLINE_ONLY = "Taranis/SegmentationLiverOutlineOnly"
AUTO_COMPLETE_EFFECTS = ("Fill between slices", "Grow from seeds")   # filled preview: fill raised while active
DOCK_FONT_SCALE = 0.85   # text of the bottom panel relative to the application font
DOCK_HEIGHT = 250   # px, first height of the bottom panel of the Segmentation step
SETTING_PERFUSED_PERCENT = "Taranis/PerfusedUptakePercentOfMax"   # new key: default changed from 15 to 5 %
DEFAULT_PERFUSED_PERCENT = 5.0   # empirical starting point (no derivation): adjust and review every result
EDITOR_NODE_TAG = "TaranisSegmentEditor"
EDITOR_TABLE_MIN_HEIGHT = 120   # px, segment list of the embedded Segment Editor (never squeezed away)
TOTALSEG_LIVER = "totalseg_liver"
TOTALSEG_LUNGS = "totalseg_lungs"
TOTALSEG_TUMOR = "totalseg_tumor"
FUNCTIONAL_ROLES = (R.ROLE_DOSIMETRY, R.ROLE_METABOLIC)   # SPECT/PET roles, always shown in inferno
TOTALSEG_KEYS = {TOTALSEG_LIVER: W.SEGMENT_LIVER, TOTALSEG_LUNGS: W.SEGMENT_LUNGS, TOTALSEG_TUMOR: W.SEGMENT_TUMOR}
TOTALSEG_DESCRIPTIONS = {
    TOTALSEG_LIVER: "TotalSegmentator on a CT (task 'total') or an MRI (task 'total_mr'); needs the TotalSegmentator "
                    "extension.",
    TOTALSEG_LUNGS: "TotalSegmentator lungs (CT: the five lobes merged; MRI: left and right lung).",
    TOTALSEG_TUMOR: "TotalSegmentator liver lesions on a CT ('liver_lesions') or an MRI ('liver_lesions_mr'). These "
                    "tasks need a TotalSegmentator licence (free for non-commercial use).",
}
# AI segmentation: structure first, then the models that can segment it (Taranis model first)
AI_STRUCTURES = [(W.SEGMENT_LIVER, "Whole liver", ["liver_ct", TOTALSEG_LIVER]),
                 (W.SEGMENT_LUNGS, "Lungs", ["lungs_ct", TOTALSEG_LUNGS]),
                 (W.SEGMENT_TUMOR, "Tumours", [TOTALSEG_TUMOR]),
                 (W.SEGMENT_VIABLE, "Viable tumours (FDG PET)", ["tumor_fdg"])]
CANDIDATE_SUFFIX = re.compile(r"\s*\([^()]*evaluate\)\s*$")
STRUCTURE_ROLES = [W.SEGMENT_LIVER, W.SEGMENT_PERFUSED, W.SEGMENT_TUMOR, W.SEGMENT_VIABLE, W.SEGMENT_NORMAL,
                   W.SEGMENT_LUNGS]
STRUCTURE_HINTS = {
    W.SEGMENT_LIVER: "CT model (with ROI), TotalSegmentator (CT or MRI) or draw it.",
    W.SEGMENT_PERFUSED: "'Perfused volume from uptake' (Tools) or draw the territory.",
    W.SEGMENT_TUMOR: "TotalSegmentator (CT or MRI) or draw them.",
    W.SEGMENT_VIABLE: "FDG PET model (optional): reported separately, may overlap the tumours.",
    W.SEGMENT_NORMAL: "'Normal liver = liver − tumours' and 'Perfused normal = perfused − tumours' (Tools; the "
                      "tumour-to-normal ratio uses the perfused normal liver).",
    W.SEGMENT_LUNGS: "needed to calculate the LSF from the image.",
}
LSF_SOURCE_IMAGE = "image"   # LSF box: calculated from the dosimetry image of the case
LSF_SOURCES = ["Planar scintigraphy", "SPECT/CT (other software)", "Pre-therapy value", "Other"]

STEP_TITLES = {
    HOME: "Case overview",
    W.STEP_DATA: "Data and imaging roles",
    W.STEP_REGISTRATION: "Registration",
    W.STEP_SEGMENTATION: "Segmentation",
    W.STEP_PLANNING: "CBCT territory planning",
    W.STEP_LSF: "Lung shunt fraction",
    W.STEP_DOSIMETRY: "Dosimetry",
    W.STEP_REPORT: "Review and report",
}

WELCOME_HTML = """
<h2>Welcome to Taranis</h2>
<p>Voxel-based dosimetry for liver radioembolization (TARE / SIRT), from pre-therapy planning with
Tc-99m MAA SPECT to post-therapy verification with Y-90 SPECT or Y-90 PET.</p>
<p>A case guides you through seven steps. The toolbar at the top shows where you are, which steps are done and
any errors or warnings. Every step can be opened at any time.</p>
<ol>
<li><b>Data</b> &ndash; assign the images: the dosimetry image and at least one anatomical image are required;
a reference CT/MRI and a metabolic PET (FDG, DOTATATE) are optional.</li>
<li><b>Registration</b> &ndash; bring all images into one space (can be skipped when not needed).</li>
<li><b>Segmentation</b> &ndash; whole liver, perfused volumes, tumours and lungs.</li>
<li><b>Planning</b> &ndash; with a CBCT only: arterial tree, planned catheter tips and their predicted territories
(perfused volumes).</li>
<li><b>Lung shunt fraction</b> &ndash; calculate or enter manually.</li>
<li><b>Dosimetry</b> &ndash; patient-relative (all images) or absolute (Y-90, post-therapy only).</li>
<li><b>Report</b> &ndash; review and save.</li>
</ol>
"""

RED_DISCLAIMER = "\u26a0 THIS SOFTWARE IS NOT A CERTIFIED MEDICAL DEVICE. IT IS INTENDED FOR RESEARCH PURPOSES ONLY."
DISCLAIMER = ("Taranis is NOT a medical device. Research use only. "
              "Developed by Burak Demir, MD, FEBNM – 4burakfe@gmail.com")


def _startup():
    try:
        TaranisLib.startup()
    except Exception as e:
        logging.exception(f"Taranis: could not start the workflow toolbar: {e}")


# ---------------------------------------------------------------------------------------------------------------
# Module
# ---------------------------------------------------------------------------------------------------------------

class Taranis(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "Taranis"
        parent.categories = ["Nuclear Medicine"]
        parent.dependencies = []
        parent.contributors = ["Burak Demir, MD, FEBNM"]
        parent.helpText = (
            "Radioembolization dosimetry workflow: case management, imaging roles, registration, segmentation, "
            "lung shunt fraction, dosimetry and report. The workflow toolbar shows the status of every step.<br>"
            "NOT a medical device. Research use only.")
        parent.acknowledgementText = "Developed by Burak Demir, MD, FEBNM."
        iconPath = os.path.join(os.path.dirname(__file__), "Resources", "Icons", "Taranis.png")
        if os.path.exists(iconPath):
            parent.icon = qt.QIcon(iconPath)
        if not slicer.app.commandOptions().noMainWindow:
            slicer.app.connect("startupCompleted()", _startup)


# ---------------------------------------------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------------------------------------------

def moduleAvailable(moduleName):
    return hasattr(slicer.modules, moduleName.lower())


def moduleWidget(moduleName):
    """Select a module and return its widget (None with an error message if it is not loaded)."""
    if not moduleAvailable(moduleName):
        slicer.util.errorDisplay(f"The module '{moduleName}' is not loaded.")
        return None
    slicer.util.selectModule(moduleName)
    return slicer.util.getModuleWidget(moduleName)


def settingFloat(key, default):
    try:
        return float(slicer.util.settingsValue(key, default))
    except (TypeError, ValueError):
        return default


def trySet(description, function, *args):
    try:
        function(*args)
        return True
    except Exception as e:
        logging.warning(f"Taranis: could not set {description}: {e}")
        return False


def environmentChecks():
    """[(ok, text)] for the modules and packages the suite relies on."""
    checks = []
    for label, moduleName in (("EasyReg (registration)", EASYREG_MODULE), ("LSF calculator", LSF_MODULE),
                              ("CBCT planning", PLANNING_MODULE),
                              ("Patient-relative dosimetry", R.MODE_MODULES[R.MODE_RELATIVE]),
                              ("Absolute dosimetry", R.MODE_MODULES[R.MODE_ABSOLUTE]),
                              ("BRAINSFit (General Registration)", "BRAINSFit")):
        ok = moduleAvailable(moduleName)
        checks.append((ok, f"{label}: {'available' if ok else 'not loaded'}"))
    for label, package in (("PyTorch", "torch"), ("MONAI", "monai"), ("pydicom", "pydicom"),
                           ("scikit-image", "skimage")):
        ok = importlib.util.find_spec(package) is not None
        text = "installed" if ok else "not installed"
        if not ok and package in ("torch", "monai"):
            text += " (needed only for AI segmentation)"
        if not ok and package == "skimage":
            text += " (needed only for CBCT centerlines; installed on first use)"
        checks.append((ok, f"{label}: {text}"))
    for spec in ai.MODELS:
        path = ai.findModel(spec)
        checks.append((path is not None, f"AI model {spec.label}: " +
                       (f"found in {os.path.dirname(path)}" if path else "not found (download it in the Segmentation "
                                                                          "step)")))
    ok = ai.totalSegmentatorAvailable()
    checks.append((ok, "TotalSegmentator: " + ("available" if ok else "not installed (optional: liver on MRI)")))
    return checks


def styledLabel(text="", style="", wordWrap=True):
    label = qt.QLabel(text)
    label.setWordWrap(wordWrap)
    if style:
        label.setStyleSheet(style)
    return label


def fitTypeCombo(combo, popupTexts=()):
    """A short type selector that is never squeezed below its longest (short) item; its drop-down list is wide
    enough for the full names (popupTexts)."""
    metrics = combo.fontMetrics()

    def width(text):
        try:
            return metrics.horizontalAdvance(text)
        except AttributeError:
            return metrics.width(text)

    items = [combo.itemText(i) for i in range(combo.count)]
    combo.setMinimumWidth(max(width(t) for t in items) + 40)   # arrow and frame
    policy = combo.sizePolicy
    policy.setHorizontalPolicy(qt.QSizePolicy.Minimum)
    combo.setSizePolicy(policy)
    if popupTexts:
        combo.view().setMinimumWidth(max(width(t) for t in list(popupTexts) + items) + 30)


def smallGray(text=""):
    return styledLabel(text, "color: #6b7280;")


def nodeComboBox(nodeTypes, toolTip, noneEnabled=True):
    combo = slicer.qMRMLNodeComboBox()
    combo.nodeTypes = nodeTypes
    combo.selectNodeUponCreation = True
    combo.addEnabled = False
    combo.removeEnabled = False
    combo.renameEnabled = True
    combo.noneEnabled = noneEnabled
    combo.showHidden = False
    combo.showChildNodeTypes = False
    combo.setMRMLScene(slicer.mrmlScene)
    combo.setToolTip(toolTip)
    return combo


def infoLine(info):
    """Short description of a volume: modality, units, date, frame of reference."""
    if info is None:
        return ""
    parts = []
    modality = R.guessModality(info)
    if modality:
        parts.append(modality if info.modality else f"{modality} (guessed)")
    if info.units:
        parts.append(info.units)
    if info.radiopharmaceutical or info.radionuclide:
        parts.append(info.radiopharmaceutical or info.radionuclide)
    when = info.dateTime()
    if when:
        parts.append(when.strftime("%Y-%m-%d %H:%M"))
    if info.frameOfReferenceUID:
        parts.append("FoR …" + info.frameOfReferenceUID[-6:])
    if not info.fromDicom:
        parts.append("no DICOM information")
    return " · ".join(parts)


class PageStack(qt.QWidget):
    """Pages of the hub, one shown at a time. Unlike QStackedWidget its height is that of the shown page only
    (QStackedWidget keeps the height of the tallest page when pages contain word-wrapped labels, which left a large
    gap above Back / Next on the short pages)."""

    def __init__(self, parent=None):
        qt.QWidget.__init__(self, parent)
        self._layout = qt.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._pages = []
        self._current = None

    def addWidget(self, page):
        self._pages.append(page)
        self._layout.addWidget(page)
        page.visible = self._current is None
        if self._current is None:
            self._current = page

    def setCurrentWidget(self, page):
        if page is self._current:
            return
        for other in self._pages:
            if other is not page:
                other.visible = False
        page.visible = True
        self._current = page

    def currentWidget(self):
        return self._current


class CaseDialog(qt.QDialog):
    """Asks for the case name and ID."""

    def __init__(self, title, name="", caseID="", parent=None):
        qt.QDialog.__init__(self, parent or slicer.util.mainWindow())
        self.setWindowTitle(title)
        layout = qt.QFormLayout(self)
        intro = styledLabel("Name the case and give it an ID (e.g. patient, study or research ID). Both are "
                            "shown on the toolbar and printed in the report.")
        layout.addRow(intro)
        self.nameEdit = qt.QLineEdit(name)
        self.nameEdit.setPlaceholderText("e.g. Patient 12 - MAA planning")
        layout.addRow("Case name:", self.nameEdit)
        self.idEdit = qt.QLineEdit(caseID)
        self.idEdit.setPlaceholderText("e.g. TARE-2026-012")
        layout.addRow("Case ID:", self.idEdit)
        buttons = qt.QDialogButtonBox()
        okButton = buttons.addButton(qt.QDialogButtonBox.Ok)
        okButton.setDefault(True)
        buttons.addButton(qt.QDialogButtonBox.Cancel)
        buttons.connect("accepted()", self.onAccept)
        buttons.connect("rejected()", self.reject)
        layout.addRow(buttons)
        self.setMinimumWidth(420)

    def onAccept(self):
        if not self.nameEdit.text.strip():
            slicer.util.warningDisplay("Enter a case name.", parent=self)
            return
        self.accept()

    def values(self):
        return self.nameEdit.text.strip(), self.idEdit.text.strip()


# ---------------------------------------------------------------------------------------------------------------
# Widget
# ---------------------------------------------------------------------------------------------------------------

class _BannerLabel(qt.QLabel):
    """The extension banner, as wide as the module panel (aspect ratio kept, sharp on scaled displays)."""

    def __init__(self, path):
        qt.QLabel.__init__(self)
        self._pixmap = qt.QPixmap(path)
        self._shownWidth = -1
        self.setAlignment(qt.Qt.AlignCenter)
        self.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Fixed)
        self.setMinimumWidth(1)
        self.setFixedHeight(120)

    def resizeEvent(self, event):
        qt.QLabel.resizeEvent(self, event)
        width = self.contentsRect().width()
        if width < 20 or width == self._shownWidth or self._pixmap.isNull():
            return
        self._shownWidth = width
        try:
            ratio = float(self.devicePixelRatioF())
        except Exception:
            ratio = 1.0
        scaled = self._pixmap.scaledToWidth(int(round(width * ratio)), qt.Qt.SmoothTransformation)
        try:
            scaled.setDevicePixelRatio(ratio)
        except Exception:
            pass
        self.setFixedHeight(int(round(scaled.height() / ratio)))
        self.setPixmap(scaled)


class TaranisWidget(ScriptedLoadableModuleWidget, VTKObservationMixin):

    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        VTKObservationMixin.__init__(self)
        self._updating = False
        self._step = HOME
        self._jobsKey = None
        self._segmentsKey = None
        self._aiDefaultsKey = None
        self._editorShortcuts = False
        self._segLayoutShown = False
        self._segLayoutSegmentation = None
        self._filledSegments = None
        self._retiredJobWidgets = []

    # -- Setup --

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        _startup()
        self.controller = WorkflowController.instance()

        bannerPath = os.path.join(os.path.dirname(__file__), "Resources", "Images", "banner.jpg")
        if os.path.exists(bannerPath):
            banner = _BannerLabel(bannerPath)     # as wide as the panel
            self.layout.addWidget(banner)
            self.banner = banner

        # Step header: title, state badge, summary, issues of the step
        header = qt.QFrame()
        header.setFrameShape(qt.QFrame.StyledPanel)
        headerLayout = qt.QGridLayout(header)
        self.stepBadge = qt.QLabel()
        self.stepTitle = styledLabel("", "font-size: 15px; font-weight: bold;")
        self.stepSummary = smallGray()
        headerLayout.addWidget(self.stepBadge, 0, 0, 2, 1, qt.Qt.AlignTop)
        headerLayout.addWidget(self.stepTitle, 0, 1)
        headerLayout.addWidget(self.stepSummary, 1, 1)
        headerLayout.setColumnStretch(1, 1)
        self.issuesList = qt.QListWidget()
        self.issuesList.setWordWrap(True)
        self.issuesList.setMaximumHeight(110)
        self.issuesList.setSelectionMode(qt.QAbstractItemView.NoSelection)
        headerLayout.addWidget(self.issuesList, 2, 0, 1, 2)
        self.layout.addWidget(header)
        self.header = header

        self.stack = PageStack()
        self.layout.addWidget(self.stack)
        self.pages = {}
        for key, builder in ((HOME, self._buildHomePage), (W.STEP_DATA, self._buildDataPage),
                             (W.STEP_REGISTRATION, self._buildRegistrationPage),
                             (W.STEP_SEGMENTATION, self._buildSegmentationPage),
                             (W.STEP_PLANNING, self._buildPlanningPage), (W.STEP_LSF, self._buildLsfPage),
                             (W.STEP_DOSIMETRY, self._buildDosimetryPage), (W.STEP_REPORT, self._buildReportPage)):
            page = qt.QWidget()
            pageLayout = qt.QVBoxLayout(page)
            pageLayout.setContentsMargins(0, 4, 0, 0)
            builder(pageLayout)
            pageLayout.addStretch(1)
            self.stack.addWidget(page)
            self.pages[key] = page

        navigation = qt.QHBoxLayout()
        self.backButton = qt.QPushButton("◀ Back")
        self.nextButton = qt.QPushButton("Next ▶")
        self.backButton.connect("clicked()", lambda: self._moveStep(-1))
        self.nextButton.connect("clicked()", lambda: self._moveStep(+1))
        navigation.addWidget(self.backButton)
        navigation.addStretch(1)
        navigation.addWidget(self.nextButton)
        self.layout.addLayout(navigation)

        self.layout.addWidget(smallGray(DISCLAIMER + f" – Taranis hub {MODULE_VERSION}"))
        self.layout.addStretch(1)

        self.controller.addListener(self.onControllerUpdated)
        self.onControllerUpdated(self.controller)

    def cleanup(self):
        try:
            self.controller.removeListener(self.onControllerUpdated)
        except Exception:
            pass
        self._entered = False
        self._updateEditorShortcuts()
        self._removeSegmentationDock()
        self.removeObservers()

    def enter(self):
        self._entered = True
        tidyPanel(self.parent)   # long names must not widen the panel; controls are never squeezed
        toolbar = WorkflowToolbar.instance(create=False)
        if toolbar is not None:
            toolbar.onHubOpened()
        self._refreshEnvironment()
        self.controller.update()
        self._updateEditorShortcuts()

    def exit(self):
        self._entered = False
        self._updateEditorShortcuts()
        try:
            self._releaseEditor()   # undo history and working images of the embedded Segment Editor
        except Exception as e:
            logging.warning(f"Taranis: {e}")

    def _updateEditorShortcuts(self):
        """Segment Editor keyboard shortcuts only while its page is shown (and no effect left active); the
        segmentation layout while the Segmentation step is shown."""
        entered = getattr(self, "_entered", False)
        onSegmentation = entered and self._step == W.STEP_SEGMENTATION
        self._setEditorActive(onSegmentation)
        self._showSegmentationDock(onSegmentation and self.controller.isActive)
        if onSegmentation and getattr(self, "_editorHeightTimer", None) is not None:
            self._editorHeightTimer.start()   # natural height of the Segment Editor (active effect's options)
        self._fitStack()
        # the segmentation layout (fusion, reference + segments, 3D) is also used to check the LSF segments
        active = entered and self._step in (W.STEP_SEGMENTATION, W.STEP_LSF) and self.controller.isActive
        if active and not self._segLayoutShown:
            self._segLayoutShown = True
            qt.QTimer.singleShot(0, self._showSegmentationLayout)
        elif not active and self._segLayoutShown:
            self._segLayoutShown = False
            V.leaveLayout(self._segLayoutSegmentation)
            self._segLayoutSegmentation = None

    def _scrollToTop(self):
        """Show the top of the new page: the module panel keeps its scroll position, so after the long
        Segmentation page a short page appeared empty (scrolled past its end)."""
        widget = self.parent
        while widget is not None and not widget.inherits("QScrollArea"):
            widget = widget.parentWidget()
        if widget is not None:
            widget.verticalScrollBar().setValue(0)

    def _fitStack(self):
        """The page stack takes the height of the current page only (otherwise short pages get the height of the
        tallest one, the Segmentation page, and a large gap above Back / Next)."""
        stack = getattr(self, "stack", None)
        if stack is not None:
            stack.updateGeometry()

    def onSegmentationMonitorMode(self, mode):
        """Single / Dual monitor layout of the Segmentation step (the same choice as in the dosimetry modules)."""
        V.setLayoutMode(mode)
        self._updateMonitorButtons()
        if self._segLayoutShown:
            self._showSegmentationLayout(placeWindow=True)

    def _updateMonitorButtons(self):
        mode = V.layoutMode()
        for button, buttonMode in ((self.segSingleMonitorButton, "single"), (self.segDualMonitorButton, "dual")):
            button.blockSignals(True)
            button.setChecked(mode == buttonMode)
            button.blockSignals(False)

    def _showSegmentationLayout(self, placeWindow=False):
        self._updateMonitorButtons()
        if not self._segLayoutShown or not self.controller.isActive:
            return
        case = self.controller.case
        anatomy = case.primaryVolume()
        functional = case.roleNode(R.ROLE_DOSIMETRY)
        if functional is anatomy:
            functional = None
        segmentationNode = case.roleNode(R.ROLE_SEGMENTATION)
        self._colorFunctionalImages()   # the metabolic PET too, in case it is put in the foreground
        try:
            if segmentationNode is not None:
                segtools.extendSegmentationGeometry(segmentationNode, anatomy, segtools.caseVolumes(case))
            V.showLayout(anatomy, functional, segmentationNode, fusionOpacity=self.fusionOpacitySlider.value,
                         placeWindow=placeWindow)
            self._segLayoutSegmentation = segmentationNode
            self._style3D(force=True)
            if self._editorShortcuts:
                self.segmentEditorWidget.setupViewObservations()   # the layout's views did not exist before
        except Exception as e:
            logging.exception(f"Taranis: could not show the segmentation layout: {e}")

    def _style3D(self, force=False):
        """Wireframe segments in the 3D view of the segmentation layout (per role, candidates brighter)."""
        if not self._segLayoutShown:
            return
        case = self.controller.case
        segmentationNode = case.roleNode(R.ROLE_SEGMENTATION)
        if segmentationNode is not self._segLayoutSegmentation:
            V.leaveLayout(self._segLayoutSegmentation)
            self._segLayoutSegmentation = segmentationNode
            if segmentationNode is not None:
                V.showSegmentation(segmentationNode)
        viewNode = V.viewNodes().get("3d")
        snapshot = self.controller.snapshot
        if segmentationNode is None or viewNode is None or snapshot is None:
            return
        roles, candidates = {}, set()
        for segment in snapshot.segments:
            if segment.candidate:
                candidates.add(segment.segmentID)
                roles[segment.segmentID] = self._candidateRole(segmentationNode, segment.segmentID)
            else:
                roles[segment.segmentID] = segment.role
        try:
            V.styleSegmentation3D(segmentationNode, viewNode.GetID(), roles, candidates)
        except Exception as e:
            logging.warning(f"Taranis: could not show the segments in 3D: {e}")
        try:
            # whole liver: outline only (a candidate keeps its fill while it is evaluated)
            V.styleSegmentation2D(segmentationNode, {i: r for i, r in roles.items() if i not in candidates})
        except Exception as e:
            logging.warning(f"Taranis: could not style the segments in 2D: {e}")
        # a new (non-empty) segment: centre the 3D view on all segments once its surface is there
        # (also the first segment: the view was centred on an empty scene, e.g. before the first AI result)
        filled = {segment.segmentID for segment in snapshot.segments if segment.voxels}
        previous = self._filledSegments or set()
        added = filled - previous
        firstLook = self._filledSegments is None or force
        self._filledSegments = filled
        if added and (not firstLook or not previous):
            qt.QTimer.singleShot(300, lambda: V.resetThreeDView(viewNode, rotate=False))

    def onReload(self):
        """Developer reload: also reload the shared library (toolbar and controller are rebuilt)."""
        self.cleanup()
        TaranisLib.reloadLibrary()
        ScriptedLoadableModuleWidget.onReload(self)

    # -- Navigation --

    def showStep(self, step):
        if step != HOME and not self.controller.isActive:
            step = HOME
        self._step = step
        self.stack.setCurrentWidget(self.pages[step])
        if step != HOME:
            self.controller.setCurrentStep(step)
        else:
            self.controller.setCurrentStep(HOME)
        self._updateEditorShortcuts()
        self._refresh()
        qt.QTimer.singleShot(0, self._scrollToTop)

    def _moveStep(self, delta):
        order = [HOME] + W.STEP_KEYS
        index = order.index(self._step) + delta
        if delta > 0 and self._step == W.STEP_DATA and not self._confirmData():
            return
        if delta > 0 and self._step == W.STEP_SEGMENTATION and not self._confirmSegmentation():
            return
        if 0 <= index < len(order):
            self.showStep(order[index])

    def _confirmData(self):
        """Continue from the Data step: show its errors (e.g. absolute dosimetry on an F-18 PET) and a wrong
        radionuclide of the dosimetry image in a pop-up. Returns False if the user stays to fix them (soft gating)."""
        if not self.controller.isActive:
            return True
        try:
            self.controller.update()
        except Exception as e:
            logging.warning(f"Taranis: data check before continuing failed: {e}")
        status = self.controller.status(W.STEP_DATA)
        issues = status.issues if status else []
        if not any(issue.severity == W.SEVERITY_ERROR or issue.text.startswith(W.WRONG_RADIONUCLIDE)
                   for issue in issues):
            return True
        findings = [issue for issue in issues if issue.severity in (W.SEVERITY_ERROR, W.SEVERITY_WARNING)]
        box = qt.QMessageBox(slicer.util.mainWindow())
        box.setIcon(qt.QMessageBox.Warning)
        box.setWindowTitle("Data check")
        box.setText("The data check found:")
        box.setInformativeText("\n".join(f"• {issue.text}" for issue in
                                          sorted(findings, key=lambda i: W.SEVERITY_ORDER[i.severity])))
        stayButton = box.addButton("Stay and fix", qt.QMessageBox.RejectRole)
        box.addButton("Continue anyway", qt.QMessageBox.AcceptRole)
        box.setDefaultButton(stayButton)
        box.exec_()
        return box.clickedButton() is not stayButton

    def _confirmSegmentation(self):
        """Continue from the Segmentation step: run the geometry check and show every error / warning of the step
        in a pop-up. Returns False if the user stays to fix them (soft gating: continuing is always possible)."""
        if not self.controller.isActive or self.controller.case.roleNode(R.ROLE_SEGMENTATION) is None:
            return True
        slicer.app.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            with self._grid() as grid:
                self._checkGeometry(grid)
            self.controller.update()
        except Exception as e:
            logging.warning(f"Taranis: geometry check before continuing failed: {e}")
        finally:
            slicer.app.restoreOverrideCursor()
        status = self.controller.status(W.STEP_SEGMENTATION)
        findings = [issue for issue in (status.issues if status else [])
                    if issue.severity in (W.SEVERITY_ERROR, W.SEVERITY_WARNING)]
        if not findings:
            return True
        box = qt.QMessageBox(slicer.util.mainWindow())
        box.setIcon(qt.QMessageBox.Warning)
        box.setWindowTitle("Segmentation check")
        box.setText("The segmentation check found:")
        box.setInformativeText("\n".join(f"• {issue.text}" for issue in
                                          sorted(findings, key=lambda i: W.SEVERITY_ORDER[i.severity])))
        stayButton = box.addButton("Stay and fix", qt.QMessageBox.RejectRole)
        box.addButton("Continue anyway", qt.QMessageBox.AcceptRole)
        box.setDefaultButton(stayButton)
        box.exec_()
        return box.clickedButton() is not stayButton

    # -- Controller updates --

    def onControllerUpdated(self, controller):
        if not controller.isActive and self._step != HOME:
            self._step = HOME
            self.stack.setCurrentWidget(self.pages[HOME])
        elif controller.isActive:
            wanted = controller.currentStep
            if wanted and wanted != self._step and wanted in self.pages:
                self._step = wanted
                self.stack.setCurrentWidget(self.pages[wanted])
                qt.QTimer.singleShot(0, self._scrollToTop)
        self._updateEditorShortcuts()
        self._refresh()

    def _refresh(self):
        if self._updating:
            return
        self._updating = True
        try:
            self._refreshHeader()
            self._refreshHome()
            if self.controller.isActive:
                self._refreshData()
                self._refreshRegistration()
                self._refreshSegmentation()
                self._refreshPlanning()
                self._refreshLsf()
                self._refreshDosimetry()
                self._refreshReport()
        except Exception as e:
            logging.exception(f"Taranis: could not refresh the hub: {e}")
        finally:
            self._updating = False

    def _refreshHeader(self):
        active = self.controller.isActive
        step = self._step
        order = [HOME] + W.STEP_KEYS
        self.backButton.enabled = active and order.index(step) > 0
        self.nextButton.enabled = active and order.index(step) < len(order) - 1
        self.backButton.visible = self.nextButton.visible = active
        self.header.visible = active
        if getattr(self, "banner", None) is not None:
            self.banner.visible = not active or step == HOME   # room for the step pages
        self.issuesList.clear()
        if not active:
            return
        if step == HOME:
            self.stepTitle.text = f"Case: {self.controller.case.title()}"
            self.stepSummary.text = "Overview of all steps."
            self.stepBadge.setPixmap(qt.QPixmap())
            self.issuesList.visible = False
            return
        number = W.STEP_KEYS.index(step) + 1
        status = self.controller.status(step)
        self.stepTitle.text = f"{number}. {STEP_TITLES[step]}"
        if status is None:
            return
        self.stepBadge.setPixmap(badgeIcon(status.state, str(number)).pixmap(28, 28))
        self.stepSummary.text = f"{W.STATE_STYLE[status.state][0]} – {status.summary}"
        self.issuesList.visible = bool(status.issues)
        for issue in sorted(status.issues, key=lambda i: W.SEVERITY_ORDER[i.severity]):
            state = {W.SEVERITY_ERROR: W.STATE_ERROR, W.SEVERITY_WARNING: W.STATE_WARNING}.get(
                issue.severity, W.STATE_IN_PROGRESS)
            item = qt.QListWidgetItem(badgeIcon(state), issue.text)
            self.issuesList.addItem(item)

    # =============================================================================================================
    # Home page: welcome (no case) or case overview
    # =============================================================================================================

    def _buildHomePage(self, layout):
        # -- Disclaimer (always on the Home page, as in the dosimetry modules) --
        disclaimer = qt.QLabel(RED_DISCLAIMER)
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color: #ff0000; font-weight: bold;")
        layout.addWidget(disclaimer)

        # -- Welcome (no case) --
        self.welcomeBox = qt.QWidget()
        welcomeLayout = qt.QVBoxLayout(self.welcomeBox)
        welcomeLayout.setContentsMargins(0, 0, 0, 0)
        welcomeText = styledLabel(WELCOME_HTML)
        welcomeText.setTextFormat(qt.Qt.RichText)
        welcomeLayout.addWidget(welcomeText)

        self.newCaseButton = qt.QPushButton("Start new case")
        self.newCaseButton.setStyleSheet("font-weight: bold; padding: 6px;")
        self.newCaseButton.connect("clicked()", self.onNewCaseClicked)
        welcomeLayout.addWidget(self.newCaseButton)

        loadRow = qt.QHBoxLayout()
        dicomButton = qt.QPushButton("DICOM browser")
        dicomButton.setToolTip("Import and load DICOM studies. DICOM tags are used to suggest the image roles.")
        dicomButton.connect("clicked()", lambda: slicer.util.selectModule("DICOM"))
        addDataButton = qt.QPushButton("Add data...")
        addDataButton.setToolTip("Load image files (NRRD, NIfTI, ...).")
        addDataButton.connect("clicked()", slicer.util.openAddDataDialog)
        sampleButton = qt.QPushButton("Sample data")
        sampleMenu = qt.QMenu(sampleButton)
        for sampleName, description in SAMPLE_DATA:
            action = sampleMenu.addAction(description)
            action.connect("triggered()", lambda name=sampleName: self.onLoadSample(name))
        sampleButton.setMenu(sampleMenu)
        for button in (dicomButton, addDataButton, sampleButton):
            loadRow.addWidget(button)
        welcomeLayout.addLayout(loadRow)
        layout.addWidget(self.welcomeBox)

        # -- Case overview (active case) --
        self.overviewBox = qt.QWidget()
        overviewLayout = qt.QVBoxLayout(self.overviewBox)
        overviewLayout.setContentsMargins(0, 0, 0, 0)
        self.caseInfoLabel = styledLabel()
        self.caseInfoLabel.setTextFormat(qt.Qt.RichText)
        overviewLayout.addWidget(self.caseInfoLabel)
        self.overviewTable = qt.QTableWidget(len(W.STEPS), 3)
        self.overviewTable.setHorizontalHeaderLabels(["Step", "Status", "Summary"])
        self.overviewTable.verticalHeader().visible = False
        self.overviewTable.horizontalHeader().setStretchLastSection(True)
        self.overviewTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.overviewTable.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.overviewTable.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.overviewTable.setMinimumHeight(200)
        self.overviewTable.connect("cellDoubleClicked(int,int)", lambda row, column: self.showStep(W.STEP_KEYS[row]))
        overviewLayout.addWidget(self.overviewTable)
        overviewLayout.addWidget(smallGray("Double-click a step to open it."))
        self.continueButton = qt.QPushButton()
        self.continueButton.setStyleSheet("font-weight: bold; padding: 6px;")
        self.continueButton.connect("clicked()", self.onContinueClicked)
        overviewLayout.addWidget(self.continueButton)
        caseRow = qt.QHBoxLayout()
        editButton = qt.QPushButton("Edit name / ID")
        editButton.connect("clicked()", self.onEditCaseClicked)
        saveButton = qt.QPushButton("Save scene...")
        saveButton.setToolTip("Save the scene, including the case, e.g. as a .mrb bundle.")
        saveButton.connect("clicked()", lambda: slicer.app.ioManager().openSaveDataDialog())
        closeButton = qt.QPushButton("Close case")
        closeButton.setToolTip("Close the case and the scene.")
        closeButton.connect("clicked()", self.onCloseCaseClicked)
        for button in (editButton, saveButton, closeButton):
            caseRow.addWidget(button)
        overviewLayout.addLayout(caseRow)
        layout.addWidget(self.overviewBox)

        # -- Environment and settings (always) --
        environmentBox = ctk.ctkCollapsibleButton()
        environmentBox.text = "Environment check"
        environmentBox.collapsed = True
        environmentLayout = qt.QVBoxLayout(environmentBox)
        self.environmentLabel = styledLabel()
        self.environmentLabel.setTextFormat(qt.Qt.RichText)
        environmentLayout.addWidget(self.environmentLabel)
        recheckButton = qt.QPushButton("Check again")
        recheckButton.connect("clicked()", self._refreshEnvironment)
        environmentLayout.addWidget(recheckButton)
        layout.addWidget(environmentBox)

        settingsBox = ctk.ctkCollapsibleButton()
        settingsBox.text = "Settings"
        settingsBox.collapsed = True
        settingsLayout = qt.QFormLayout(settingsBox)
        self.showAtStartupCheckBox = qt.QCheckBox("Show the workflow toolbar when Slicer starts")
        self.showAtStartupCheckBox.checked = settingBool(SETTING_SHOW_AT_STARTUP, DEFAULT_SHOW_AT_STARTUP)
        self.showAtStartupCheckBox.connect("toggled(bool)", self.onShowAtStartupToggled)
        settingsLayout.addRow(self.showAtStartupCheckBox)
        showToolbarButton = qt.QPushButton("Show workflow toolbar")
        showToolbarButton.connect("clicked()", self.onShowToolbarClicked)
        settingsLayout.addRow(showToolbarButton)
        self.modelsFolderEdit = ctk.ctkPathLineEdit()
        self.modelsFolderEdit.filters = ctk.ctkPathLineEdit.Dirs
        self.modelsFolderEdit.currentPath = settingText(SETTING_MODELS_FOLDER, "")
        self.modelsFolderEdit.setToolTip("Folder with the AI model files (.pth + .txt). Empty: the LSF calculator's "
                                         "folder.")
        self.modelsFolderEdit.connect("currentPathChanged(QString)", self.onModelsFolderChanged)
        settingsLayout.addRow("AI models folder:", self.modelsFolderEdit)
        layout.addWidget(settingsBox)

        memoryBox = ctk.ctkCollapsibleButton()
        memoryBox.text = "Memory"
        memoryBox.collapsed = True
        memoryLayout = qt.QVBoxLayout(memoryBox)
        self.memoryLabel = styledLabel("")
        memoryLayout.addWidget(self.memoryLabel)
        memoryButtons = qt.QHBoxLayout()
        reportButton = qt.QPushButton("Memory report")
        reportButton.setToolTip("What uses Slicer's memory: the largest images, segmentations and models of the "
                                "scene, temporary nodes left behind, arrays kept by the modules.")
        reportButton.connect("clicked()", self.onMemoryReport)
        memoryButtons.addWidget(reportButton)
        freeButton = qt.QPushButton("Free memory")
        freeButton.setToolTip("Remove temporary nodes left behind by interrupted operations, clear caches, collect "
                              "Python garbage and return unused memory to the system. Your data is not changed.")
        freeButton.connect("clicked()", self.onFreeMemory)
        memoryButtons.addWidget(freeButton)
        memoryLayout.addLayout(memoryButtons)
        memoryBox.connect("contentsCollapsed(bool)", lambda collapsed: None if collapsed else self._refreshMemoryLabel())
        layout.addWidget(memoryBox)

    def _refreshMemoryLabel(self):
        self.memoryLabel.text = f"Slicer: {memory.processMemoryText()}"

    def onMemoryReport(self):
        slicer.app.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            report = memory.memoryReport()
        finally:
            slicer.app.restoreOverrideCursor()
        logging.info("Taranis memory report:\n" + report)
        box = qt.QMessageBox(slicer.util.mainWindow())
        box.setWindowTitle("Taranis - memory report")
        box.setText("Memory use (also written to the Python console / log):")
        box.setDetailedText(report)
        box.setInformativeText(report.split("\n\n")[0] + "\n\n" + "\n".join(report.split("\n")[2:8]))
        box.exec_()
        self._refreshMemoryLabel()

    def onFreeMemory(self):
        slicer.app.setOverrideCursor(qt.Qt.WaitCursor)
        try:
            if self._step != W.STEP_SEGMENTATION or not getattr(self, "_entered", False):
                self._releaseEditor()
            text = memory.releaseMemory()
        finally:
            slicer.app.restoreOverrideCursor()
        self.memoryLabel.text = f"Slicer: {memory.processMemoryText()}<br>{text}"

    def _refreshHome(self):
        active = self.controller.isActive
        self.welcomeBox.visible = not active
        self.overviewBox.visible = active
        if not active:
            return
        case = self.controller.case
        snapshot = self.controller.snapshot
        lines = [f"<b>{case.name}</b> &nbsp; ID: {case.caseID or '&ndash;'}"]
        if snapshot is not None and snapshot.dosimetryType:
            scenario = R.SCENARIO_LABELS.get(snapshot.scenario, "")
            mode = R.MODE_LABELS.get(snapshot.mode, "mode not chosen")
            lines.append(f"{R.TYPE_LABELS[snapshot.dosimetryType]} &middot; {scenario} &middot; {mode}")
        created = case.param("Created")
        if created:
            lines.append(f"<span style='color:#6b7280'>Created {created.replace('T', ' ')}</span>")
        self.caseInfoLabel.text = "<br>".join(lines)
        for row, (key, label) in enumerate(W.STEPS):
            status = self.controller.status(key)
            stepItem = qt.QTableWidgetItem(badgeIcon(status.state if status else W.STATE_NOT_STARTED, str(row + 1)),
                                           f"{row + 1}. {label}")
            self.overviewTable.setItem(row, 0, stepItem)
            self.overviewTable.setItem(row, 1, qt.QTableWidgetItem(W.STATE_STYLE[status.state][0] if status else ""))
            summaryItem = qt.QTableWidgetItem(status.summary if status else "")
            if status and status.issues:
                summaryItem.setToolTip("\n".join(issue.text for issue in status.issues))
            self.overviewTable.setItem(row, 2, summaryItem)
        self.overviewTable.resizeColumnToContents(0)
        self.overviewTable.resizeColumnToContents(1)
        nextKey = W.nextStep(self.controller.statuses)
        if nextKey:
            self.continueButton.text = f"Continue: {W.STEP_KEYS.index(nextKey) + 1}. {STEP_TITLES[nextKey]}"
            self.continueButton.enabled = True
        else:
            self.continueButton.text = "All steps finished"
            self.continueButton.enabled = False

    def _refreshEnvironment(self):
        rows = []
        for ok, text in environmentChecks():
            color, symbol = ("#2e9e44", "✓") if ok else ("#e0a100", "⚠")
            rows.append(f"<span style='color:{color}'>{symbol}</span> {text}")
        self.environmentLabel.text = "<br>".join(rows)

    # --- Castor DICOM Browser handoff ----------------------------------------------------------------------
    # Optional: only Castor calls it (see Resources/Castor/handoff.json), after loading series for this module;
    # nodesByRole maps the roles of handoff.json to the loaded nodes. Without Castor nothing changes here.
    def castorHandoff(self, nodesByRole):
        """Castor loaded images for Taranis: with an open case, their roles are suggested on Data and imaging
        roles (roles already assigned are kept); without one, a new case is started from them (the same as New
        case: name and ID from the images, then the suggestions)."""
        if not self.controller.isActive:
            self.onNewCaseClicked()
            return
        self.showStep(W.STEP_DATA)
        self._autoAssign(silent=True)

    # -- Home actions --

    def onNewCaseClicked(self):
        if self.controller.isActive:
            answer = slicer.util.confirmYesNoDisplay(
                f"The scene already contains the case '{self.controller.case.title()}'. One case per scene is "
                "supported.\n\nClose the scene and start a new case?", windowTitle="Taranis")
            if not answer:
                self.showStep(HOME)
                return
            slicer.mrmlScene.Clear(0)
        infos = [volumeInfo(node) for node in candidateVolumes()]
        name, caseID = R.suggestCaseIdentity(infos)
        dialog = CaseDialog("New Taranis case", name, caseID)
        if not dialog.exec_():
            return
        name, caseID = dialog.values()
        self.controller.startCase(name, caseID)
        toolbar = WorkflowToolbar.instance(create=False)
        if toolbar is not None:
            toolbar.show()
        if infos:
            self._autoAssign(silent=True)
        self.showStep(W.STEP_DATA)

    def onEditCaseClicked(self):
        case = self.controller.case
        if case is None:
            return
        dialog = CaseDialog("Edit case", case.name, case.caseID)
        if dialog.exec_():
            name, caseID = dialog.values()
            case.setParameters({P_NAME: name, P_ID: caseID})

    def onCloseCaseClicked(self):
        box = qt.QMessageBox(slicer.util.mainWindow())
        box.setWindowTitle("Close case")
        box.setText("Closing the case closes the scene: all loaded images, segmentations and results are removed.\n"
                    "Save the scene first if you want to keep them.")
        saveButton = box.addButton("Save scene...", qt.QMessageBox.ActionRole)
        closeButton = box.addButton("Close case and scene", qt.QMessageBox.DestructiveRole)
        box.addButton(qt.QMessageBox.Cancel)
        box.exec_()
        clicked = box.clickedButton()
        if clicked == saveButton:
            slicer.app.ioManager().openSaveDataDialog()
        elif clicked == closeButton:
            slicer.mrmlScene.Clear(0)

    def onContinueClicked(self):
        nextKey = W.nextStep(self.controller.statuses)
        if nextKey:
            self.showStep(nextKey)

    def onLoadSample(self, sampleName):
        try:
            import SampleData
            with slicer.util.tryWithErrorDisplay(f"Could not load the sample data '{sampleName}'."):
                SampleData.SampleDataLogic().downloadSamples(sampleName)
        except ImportError:
            slicer.util.errorDisplay("The Sample Data module is not available.")
        if self.controller.isActive:
            self._autoAssign(silent=False)

    def onShowAtStartupToggled(self, checked):
        setSetting(SETTING_SHOW_AT_STARTUP, checked)
        toolbar = WorkflowToolbar.instance(create=False)
        if toolbar is not None:
            toolbar.visibility.setShowAtStartup(checked)
            toolbar.setShowAtStartup(checked)

    def onShowToolbarClicked(self):
        WorkflowToolbar.instance().show()

    def onModelsFolderChanged(self, path):
        setSetting(SETTING_MODELS_FOLDER, path)
        self._refreshEnvironment()

    # =============================================================================================================
    # 1. Data and roles
    # =============================================================================================================

    def _buildDataPage(self, layout):
        loadRow = qt.QHBoxLayout()
        dicomButton = qt.QPushButton("DICOM browser")
        dicomButton.connect("clicked()", lambda: slicer.util.selectModule("DICOM"))
        addDataButton = qt.QPushButton("Add data...")
        addDataButton.connect("clicked()", slicer.util.openAddDataDialog)
        autoButton = qt.QPushButton("Suggest roles")
        autoButton.setToolTip("Assign the loaded images to roles from DICOM tags (modality, radiopharmaceutical, "
                              "units, frame of reference, dates) or, without DICOM, from names and image values.")
        autoButton.connect("clicked()", lambda: self._autoAssign(silent=False))
        for button in (dicomButton, addDataButton, autoButton):
            loadRow.addWidget(button)
        layout.addLayout(loadRow)
        self.suggestionLabel = smallGray()
        layout.addWidget(self.suggestionLabel)

        rolesBox = ctk.ctkCollapsibleButton()
        rolesBox.text = "Imaging roles"
        rolesLayout = qt.QGridLayout(rolesBox)
        rolesLayout.setColumnStretch(1, 1)
        self.roleSelectors = {}
        self.roleTypeCombos = {}
        self.roleInfoLabels = {}
        row = 0
        for role in R.VOLUME_ROLES:
            label, requirement, toolTip = R.ROLE_INFO[role]
            nameLabel = styledLabel(f"<b>{label}</b><br><span style='color:#6b7280'>{requirement}</span>")
            nameLabel.setToolTip(toolTip)
            selector = nodeComboBox(["vtkMRMLScalarVolumeNode"], toolTip)
            selector.connect("currentNodeChanged(vtkMRMLNode*)", lambda node, role=role: self.onRoleNodeChanged(role, node))
            typeCombo = qt.QComboBox()
            typeCombo.addItem("(type)", "")
            for imageType in R.ROLE_TYPES[role]:
                typeCombo.addItem(R.TYPE_SHORT_LABELS.get(imageType, R.TYPE_LABELS[imageType]), imageType)
                typeCombo.setItemData(typeCombo.count - 1, R.TYPE_LABELS[imageType], qt.Qt.ToolTipRole)
            fitTypeCombo(typeCombo, [R.TYPE_LABELS[t] for t in R.ROLE_TYPES[role]])
            typeCombo.connect("currentIndexChanged(int)", lambda index, role=role: self.onRoleTypeChanged(role))
            infoLabel = smallGray()
            rolesLayout.addWidget(nameLabel, row, 0, 2, 1, qt.Qt.AlignTop)
            rolesLayout.addWidget(selector, row, 1)
            rolesLayout.addWidget(typeCombo, row, 2)
            rolesLayout.addWidget(infoLabel, row + 1, 1, 1, 2)
            if role in (R.ROLE_DOSIMETRY_ANATOMY, R.ROLE_METABOLIC_ANATOMY):
                nameLabel.setContentsMargins(14, 0, 0, 0)
            self.roleSelectors[role] = selector
            self.roleTypeCombos[role] = typeCombo
            self.roleInfoLabels[role] = infoLabel
            row += 2
        layout.addWidget(rolesBox)

        treatmentBox = ctk.ctkCollapsibleButton()
        treatmentBox.text = "Treatment and processing mode"
        treatmentLayout = qt.QFormLayout(treatmentBox)
        self.scenarioLabel = styledLabel()
        treatmentLayout.addRow("Scenario:", self.scenarioLabel)
        modeRow = qt.QVBoxLayout()
        self.modeButtons = {}
        self.modeGroup = qt.QButtonGroup()
        for mode in (R.MODE_RELATIVE, R.MODE_ABSOLUTE):
            button = qt.QRadioButton(R.MODE_LABELS[mode])
            self.modeGroup.addButton(button)
            button.connect("toggled(bool)", lambda checked, mode=mode: checked and self.onModeChosen(mode))
            self.modeButtons[mode] = button
            modeRow.addWidget(button)
        self.modeNoteLabel = smallGray()
        modeRow.addWidget(self.modeNoteLabel)
        treatmentLayout.addRow("Processing mode:", modeRow)
        self.microspheresCombo = qt.QComboBox()
        for key, label in R.MICROSPHERE_LABELS.items():
            self.microspheresCombo.addItem(label, key)
        self.microspheresCombo.setToolTip("Selects the isodose set used in the dosimetry modules.")
        self.microspheresCombo.connect("currentIndexChanged(int)", self.onMicrospheresChanged)
        treatmentLayout.addRow("Microspheres:", self.microspheresCombo)
        self.doseMethodCombo = qt.QComboBox()
        for method in DK.METHODS:
            self.doseMethodCombo.addItem(DK.METHOD_LABELS[method], method)
        self.doseMethodCombo.setToolTip(
            "Dose calculation method used in the dosimetry modules.\n"
            "Local deposition (LDM): the decay energy of a voxel is absorbed in that voxel (standard).\n"
            "Voxel S value / dose point kernel (experimental): the energy is spread to the neighbouring voxels.")
        self.doseMethodCombo.connect("currentIndexChanged(int)", self.onDoseMethodChanged)
        treatmentLayout.addRow("Dose calculation:", self.doseMethodCombo)
        self.doseNuclideLabel = qt.QLabel("Radionuclide:")
        self.doseNuclideCombo = qt.QComboBox()
        self.doseNuclideCombo.addItem("Auto (from the dosimetry image)", "")
        for nuclide, properties in DK.NUCLIDES.items():
            self.doseNuclideCombo.addItem(properties["label"], nuclide)
        self.doseNuclideCombo.setToolTip(
            "Therapy radionuclide: conversion factor and half-life of the dose calculation, the voxel S kernel and "
            "the lung dose.\nAuto: Ho-166 for a Ho-166 image (image type, DICOM half-life or names), otherwise Y-90.")
        self.doseNuclideCombo.connect("currentIndexChanged(int)", self.onDoseNuclideChanged)
        treatmentLayout.addRow(self.doseNuclideLabel, self.doseNuclideCombo)
        self.doseMethodNoteLabel = styledLabel("", "color: #d97706;")
        treatmentLayout.addRow("", self.doseMethodNoteLabel)
        dateRow = qt.QHBoxLayout()
        self.treatmentKnownCheckBox = qt.QCheckBox("Known")
        self.treatmentDateEdit = qt.QDateTimeEdit()
        self.treatmentDateEdit.calendarPopup = True
        self.treatmentDateEdit.displayFormat = "yyyy-MM-dd HH:mm"
        self.treatmentDateEdit.setDateTime(qt.QDateTime.currentDateTime())
        self.treatmentKnownCheckBox.connect("toggled(bool)", self.onTreatmentDateChanged)
        self.treatmentDateEdit.connect("dateTimeChanged(QDateTime)", self.onTreatmentDateChanged)
        dateRow.addWidget(self.treatmentKnownCheckBox)
        dateRow.addWidget(self.treatmentDateEdit, 1)
        treatmentLayout.addRow("Administration:", dateRow)
        treatmentLayout.addRow(smallGray("The administration time will be used to fill in the time since treatment "
                                         "in absolute dosimetry."))
        # Treatment and processing mode first: the scenario and mode frame how the roles below are read.
        layout.insertWidget(layout.indexOf(rolesBox), treatmentBox)

    def _refreshData(self):
        case = self.controller.case
        snapshot = self.controller.snapshot
        for role in R.VOLUME_ROLES:
            node = case.roleNode(role)
            selector = self.roleSelectors[role]
            if selector.currentNode() is not node:
                selector.setCurrentNode(node)
            combo = self.roleTypeCombos[role]
            index = max(0, combo.findData(case.roleType(role) or ""))
            if combo.currentIndex != index:
                combo.setCurrentIndex(index)
            combo.enabled = node is not None
            info = snapshot.roles.get(role) if snapshot else None
            self.roleInfoLabels[role].text = infoLine(info)

        imageType = case.roleType(R.ROLE_DOSIMETRY)
        scenario = R.scenarioForType(imageType)
        self.scenarioLabel.text = R.SCENARIO_LABELS.get(scenario, "Select the dosimetry image and its type.")
        notes = []
        self.modeGroup.setExclusive(False)  # allows showing "no mode chosen"
        for mode, allowed, note in R.modeOptions(imageType):
            button = self.modeButtons[mode]
            button.enabled = allowed
            button.checked = (case.mode == mode)
            if note:
                notes.append(f"{R.MODE_LABELS[mode]}: {note}")
        self.modeGroup.setExclusive(True)
        self.modeNoteLabel.text = "\n".join(notes)
        index = max(0, self.microspheresCombo.findData(case.microspheres))
        if self.microspheresCombo.currentIndex != index:
            self.microspheresCombo.setCurrentIndex(index)
        nuclideChoice = "" if case.doseNuclideIsAuto else case.doseNuclide
        for combo, value in ((self.doseMethodCombo, case.doseMethod), (self.doseNuclideCombo, nuclideChoice)):
            index = max(0, combo.findData(value))
            if combo.currentIndex != index:
                combo.setCurrentIndex(index)
        self.doseNuclideCombo.setItemText(
            0, f"Auto: {DK.NUCLIDES[case.doseNuclide]['label']}"
               + (" (from the dosimetry image)" if case.detectedNuclide() else " (default)"))
        voxelS = case.doseMethod == DK.METHOD_VOXEL_S
        nuclideLabel = DK.NUCLIDES[case.doseNuclide]["label"]
        notes = []
        if case.doseNuclide != DK.DEFAULT_NUCLIDE:
            notes.append(f"{nuclideLabel}: conversion factor {DK.NUCLIDES[case.doseNuclide]['conversionFactor']:g} "
                         f"J/GBq, half-life {DK.NUCLIDES[case.doseNuclide]['halfLifeH']:g} h. The glass / resin dose "
                         "checks are Y-90 values and are not applied.")
        if voxelS:
            notes.append(
                "Experimental: the energy of each voxel is spread with the "
                f"{nuclideLabel} dose point kernel ({DK.KERNEL_REFERENCE_SHORT}). The "
                "conversion factor and half-life are locked to this radionuclide in the dosimetry modules. Published "
                "dose thresholds were mostly derived with local deposition: compare with an LDM calculation.")
            if not DK.kernelAvailable(case.doseNuclide):
                notes.append(f"No {nuclideLabel} kernel files found: use local deposition.")
        self.doseMethodNoteLabel.setVisible(bool(notes))
        self.doseMethodNoteLabel.text = " ".join(notes)
        treatment = case.param(P_TREATMENT_DATETIME)
        self.treatmentKnownCheckBox.checked = bool(treatment)
        self.treatmentDateEdit.enabled = bool(treatment)
        if treatment:
            value = qt.QDateTime.fromString(treatment, qt.Qt.ISODate)
            if value.isValid() and value != self.treatmentDateEdit.dateTime:
                self.treatmentDateEdit.setDateTime(value)

    def onRoleNodeChanged(self, role, node):
        if self._updating or not self.controller.isActive:
            return
        case = self.controller.case
        wasModifying = case.node.StartModify()
        try:
            case.setRoleNode(role, node)
            if node is None:
                case.setRoleType(role, "")
            else:
                guessed = R.guessType(volumeInfo(node))
                if guessed in R.ROLE_TYPES[role]:
                    case.setRoleType(role, guessed)
                elif case.roleType(role) not in R.ROLE_TYPES[role]:
                    case.setRoleType(role, "")
            if role == R.ROLE_DOSIMETRY:
                self._ensureValidMode()
        finally:
            case.node.EndModify(wasModifying)
        if role in FUNCTIONAL_ROLES or role in R.AUXILIARY_ROLES:
            self._colorFunctionalImages()

    def _colorFunctionalImages(self):
        """Inferno for the dosimetry and metabolic images (and auxiliary SPECT / PET) as soon as they are assigned,
        so the fused views show them in colour whether or not the registration step was used."""
        case = self.controller.case
        anatomy = case.primaryVolume()
        auxiliary = [role for role in R.AUXILIARY_ROLES if R.isFunctionalType(case.roleType(role))]
        for role in list(FUNCTIONAL_ROLES) + auxiliary:
            node = case.roleNode(role)
            if node is not None and node is not anatomy:
                try:
                    V.applyFunctionalColormap(node)
                except Exception as e:
                    logging.warning(f"Taranis: could not colour {node.GetName()}: {e}")

    def onRoleTypeChanged(self, role):
        if self._updating or not self.controller.isActive:
            return
        case = self.controller.case
        case.setRoleType(role, self.roleTypeCombos[role].currentData or "")
        if role == R.ROLE_DOSIMETRY:
            self._ensureValidMode()
        if role in R.AUXILIARY_ROLES:
            self._colorFunctionalImages()

    def _ensureValidMode(self):
        case = self.controller.case
        imageType = case.roleType(R.ROLE_DOSIMETRY)
        if imageType and not R.modeAllowed(imageType, case.mode):
            case.setMode(R.defaultMode(imageType))
        elif imageType and not case.mode:
            case.setMode(R.defaultMode(imageType))

    def onModeChosen(self, mode):
        if not self._updating and self.controller.isActive:
            self.controller.case.setMode(mode)

    def onMicrospheresChanged(self, index):
        if not self._updating and self.controller.isActive:
            self.controller.case.setParam(P_MICROSPHERES, self.microspheresCombo.currentData)

    def onDoseMethodChanged(self, index):
        if not self._updating and self.controller.isActive:
            self.controller.case.setParam(P_DOSE_METHOD, self.doseMethodCombo.currentData)

    def onDoseNuclideChanged(self, index):
        if not self._updating and self.controller.isActive:
            self.controller.case.setParam(P_DOSE_NUCLIDE, self.doseNuclideCombo.currentData)

    def onTreatmentDateChanged(self, *args):
        if self._updating or not self.controller.isActive:
            return
        value = ""
        if self.treatmentKnownCheckBox.checked:
            value = self.treatmentDateEdit.dateTime.toString(qt.Qt.ISODate)
        self.controller.case.setParam(P_TREATMENT_DATETIME, value)

    def _autoAssign(self, silent):
        """Suggest roles for the loaded volumes. Roles the user already assigned are kept."""
        if not self.controller.isActive:
            return
        case = self.controller.case
        infos = [volumeInfo(node) for node in candidateVolumes()]
        suggestion = R.suggestAssignments(infos)
        assignedIDs = {node.GetID() for node in case.roleNodes().values() if node is not None}
        changes = []
        wasModifying = case.node.StartModify()
        try:
            for role in R.VOLUME_ROLES:
                nodeID = suggestion.assignments.get(role)
                if not nodeID or case.roleNode(role) is not None or nodeID in assignedIDs:
                    continue
                node = slicer.mrmlScene.GetNodeByID(nodeID)
                case.setRoleNode(role, node)
                case.setRoleType(role, suggestion.types.get(role) or "")
                assignedIDs.add(nodeID)
                changes.append(f"{R.ROLE_INFO[role][0]}: {node.GetName()}")
            self._ensureValidMode()
            segmentations = [node for node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode")
                             if not node.GetHideFromEditors()]
            if case.roleNode(R.ROLE_SEGMENTATION) is None and len(segmentations) == 1:
                case.setRoleNode(R.ROLE_SEGMENTATION, segmentations[0])
                changes.append(f"Segmentation: {segmentations[0].GetName()}")
        finally:
            case.node.EndModify(wasModifying)
        self._colorFunctionalImages()
        if case.roleNode(R.ROLE_SEGMENTATION) is not None:
            persistSegmentRoles(case.roleNode(R.ROLE_SEGMENTATION))
        text = "\n".join(changes + suggestion.notes) if (changes or suggestion.notes) else \
            "No new suggestions: all roles that could be recognized are assigned."
        self.suggestionLabel.text = text
        if not silent and not infos:
            slicer.util.infoDisplay("No images are loaded yet. Use the DICOM browser or Add data.")

    # =============================================================================================================
    # 2. Registration
    # =============================================================================================================

    def _buildRegistrationPage(self, layout):
        self.primarySpaceLabel = styledLabel()
        layout.addWidget(self.primarySpaceLabel)
        # SPECT/PET acquired together with a CT/MRI (PET/CT, SPECT/CT): no registration needed, but breathing or
        # patient motion between the two can be corrected by hand (EasyReg, move / rotate handles switched on)
        self.correctionBox = qt.QGroupBox("Motion correction (images acquired together)")
        correctionLayout = qt.QVBoxLayout(self.correctionBox)
        correctionLayout.setSpacing(3)
        self.correctionButtons = {}   # functional role -> button; its anatomical image is set by the refresh
        self._correctionTargets = {}
        for functionalRole in FUNCTIONAL_ROLES:
            button = qt.QPushButton()
            button.setToolTip("Opens EasyReg with the move / rotate handles already switched on, on the SPECT/PET, "
                              "with the CT/MRI it was acquired with as reference: drag the handles to correct a "
                              "breathing or patient-motion shift, then Harden transform in EasyReg.")
            button.connect("clicked()", lambda f=functionalRole: self.onCorrectAlignment(
                f, self._correctionTargets.get(f)))
            correctionLayout.addWidget(button)
            self.correctionButtons[functionalRole] = button
        correctionLayout.addWidget(smallGray("Optional: only when the SPECT/PET is visibly shifted against its CT."))
        layout.addWidget(self.correctionBox)
        self.jobsBox = qt.QWidget()
        self.jobsLayout = qt.QVBoxLayout(self.jobsBox)
        self.jobsLayout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.jobsBox)
        self.jobWidgets = {}
        self.skipRegistrationCheckBox = qt.QCheckBox("Skip registration (images are already aligned, or not needed)")
        self.skipRegistrationCheckBox.setToolTip("You are warned if an image still needs registration, but you can "
                                                 "continue.")
        self.skipRegistrationCheckBox.connect("toggled(bool)", self.onSkipRegistrationToggled)
        layout.addWidget(self.skipRegistrationCheckBox)
        layout.addWidget(smallGray(
            "Hybrid pairs (SPECT/CT, PET/CT) are registered anatomy-to-anatomy with EasyReg; the functional image "
            "follows its CT. A functional image without its own CT (SPECT only) is registered functional-only: "
            "body outline, landmarks, by hand, then optionally a rigid refinement inside the liver. Segment the "
            "whole liver on the reference first to use the liver-based steps."))

    def _refreshRegistration(self):
        case = self.controller.case
        snapshot = self.controller.snapshot
        self.skipRegistrationCheckBox.checked = case.flag(P_REGISTRATION_SKIPPED)
        if snapshot is None or snapshot.primaryRole is None:
            self.primarySpaceLabel.text = "Assign the images in the Data step first."
            jobs = []
        else:
            primaryNode = case.roleNode(snapshot.primaryRole)
            self.primarySpaceLabel.text = (f"Primary space: <b>{primaryNode.GetName()}</b> "
                                           f"({R.ROLE_INFO[snapshot.primaryRole][0].lower()}). Segmentations are "
                                           "drawn in this space.")
            jobs = snapshot.jobs
        pairs = dict(W.motionCorrectionPairs(snapshot.roles, snapshot.primaryRole)) if snapshot is not None else {}
        self._correctionTargets = pairs
        anyPair = False
        for functionalRole, button in self.correctionButtons.items():
            anatomyRole = pairs.get(functionalRole)
            functional = case.roleNode(functionalRole)
            anatomy = case.roleNode(anatomyRole) if anatomyRole else None
            # decide from the pair, never from button.visible: it reads isVisible(), which is False while the
            # (hidden) box is hidden, so the box would never be shown again
            show = functional is not None and anatomy is not None and functional is not anatomy
            button.setVisible(show)
            if show:
                anyPair = True
                button.text = f"Correct motion: {functional.GetName()} on {anatomy.GetName()}"
        self.correctionBox.visible = anyPair
        key = tuple((job.key, job.path, job.movingRole, job.fixedRole) for job in jobs)
        if key != self._jobsKey:
            self._jobsKey = key
            self._rebuildJobWidgets(jobs)
        nodes = case.roleNodes()
        for job in jobs:
            widgets = self.jobWidgets.get(job.key)
            if widgets is None:
                continue
            moving, fixed = nodes.get(job.movingRole), nodes.get(job.fixedRole)
            follower = nodes.get(job.followerRole) if job.followerRole else None
            text = f"Moving: <b>{moving.GetName() if moving else '?'}</b>"
            if follower is not None:
                text += f" (followed by {follower.GetName()})"
            text += f"<br>Fixed: <b>{fixed.GetName() if fixed else '?'}</b>"
            text += ("<br>Path: anatomy to anatomy (EasyReg)" if job.path == W.PATH_HYBRID
                     else "<br>Path: functional-only (no anatomical image of its own)")
            widgets["description"].text = text
            if job.alignedByAcquisition:
                state, status = W.STATE_DONE, "Aligned by acquisition (same DICOM frame of reference)."
            elif job.registered:
                state = W.STATE_WARNING if (job.path == W.PATH_FUNCTIONAL or not job.followerFollows) else W.STATE_DONE
                status = f"Registered ({job.method})."
                if not job.followerFollows:
                    status += " The functional image does not follow!"
            elif job.checked:
                state, status = W.STATE_WARNING, "Marked as aligned by the user."
            else:
                state, status = W.STATE_NOT_STARTED, "Not registered yet." + (" Optional." if job.optional else "")
            widgets["badge"].setPixmap(badgeIcon(state).pixmap(18, 18))
            widgets["status"].text = status
            widgets["check"].checked = job.checked
            widgets["check"].enabled = not job.alignedByAcquisition

    def _rebuildJobWidgets(self, jobs):
        # Old cards are hidden and deleted by Qt; their Python wrappers are kept until the next rebuild, because
        # freeing them before Qt processes deleteLater crashes Slicer.
        self._retiredJobWidgets = list(self.jobWidgets.values())
        for widgets in self._retiredJobWidgets:
            widgets["box"].hide()
            self.jobsLayout.removeWidget(widgets["box"])
            widgets["box"].deleteLater()
        self.jobWidgets = {}
        if not jobs:
            box = qt.QGroupBox("Nothing to register")
            boxLayout = qt.QVBoxLayout(box)
            boxLayout.addWidget(styledLabel("All assigned images are in the space of the dosimetry image. Motion "
                                            "between a SPECT/PET and its CT can still be corrected above."))
            self.jobsLayout.addWidget(box)
            self.jobWidgets["_none"] = {"box": box}
            return
        for job in jobs:
            box = qt.QGroupBox(f"{job.label} → {R.ROLE_INFO[job.fixedRole][0].lower()}")
            boxLayout = qt.QGridLayout(box)
            badge = qt.QLabel()
            description = styledLabel()
            description.setTextFormat(qt.Qt.RichText)
            status = styledLabel()
            boxLayout.addWidget(badge, 0, 0, qt.Qt.AlignTop)
            boxLayout.addWidget(description, 0, 1)
            boxLayout.addWidget(status, 1, 1)
            buttons = qt.QVBoxLayout()   # one above the other: the long button text must not widen the panel
            if job.path == W.PATH_HYBRID:
                openButton = qt.QPushButton("Register with EasyReg")
            else:
                openButton = qt.QPushButton("Register with EasyReg (functional-only)")
                openButton.setToolTip("Body outline, landmarks, manual adjustment and a rigid refinement inside the "
                                      "liver. The case segmentation and its whole-liver segment are filled in.")
            openButton.connect("clicked()", lambda job=job: self.onOpenEasyReg(job))
            buttons.addWidget(openButton)
            check = qt.QCheckBox("Alignment checked")
            check.setToolTip("Confirm that the images are aligned (e.g. registered elsewhere).")
            check.connect("toggled(bool)", lambda checked, job=job: self.onJobChecked(job, checked))
            buttons.addWidget(check)
            boxLayout.addLayout(buttons, 2, 1)
            boxLayout.setColumnStretch(1, 1)
            self.jobsLayout.addWidget(box)
            self.jobWidgets[job.key] = {"box": box, "badge": badge, "description": description, "status": status,
                                        "check": check}

    def onSkipRegistrationToggled(self, checked):
        if not self._updating and self.controller.isActive:
            self.controller.case.setFlag(P_REGISTRATION_SKIPPED, checked)

    def onJobChecked(self, job, checked):
        if self._updating or not self.controller.isActive:
            return
        case = self.controller.case
        moving = case.roleNode(job.movingRole)
        case.setParam(P_REGISTRATION_CHECKED + job.key, moving.GetID() if (checked and moving) else "")

    def onCorrectAlignment(self, functionalRole, anatomyRole):
        case = self.controller.case
        if not anatomyRole:
            return
        functional, anatomy = case.roleNode(functionalRole), case.roleNode(anatomyRole)
        if functional is None or anatomy is None:
            return
        widget = moduleWidget(EASYREG_MODULE)
        if widget is None:
            return
        if not hasattr(widget, "startManualCorrection"):
            slicer.util.warningDisplay("This version of EasyReg cannot correct an alignment by hand.")
            return
        try:
            widget.startManualCorrection(functional, anatomy)
        except Exception as e:
            logging.exception(f"Taranis: manual correction: {e}")
            slicer.util.errorDisplay(f"Could not start the manual correction: {e}")

    def onOpenEasyReg(self, job):
        case = self.controller.case
        nodes = case.roleNodes()
        widget = moduleWidget(EASYREG_MODULE)
        if widget is None:
            return
        functional = job.path == W.PATH_FUNCTIONAL
        if hasattr(widget, "setPath"):
            trySet("the registration path", widget.setPath, "functional" if functional else "hybrid")
        elif functional:
            slicer.util.warningDisplay("This version of EasyReg has no functional-only path.")
        if functional:
            trySet("the SPECT/PET", widget.spectSelector.setCurrentNode, nodes.get(job.movingRole))
        else:
            trySet("the moving image", widget.spectCTSelector.setCurrentNode, nodes.get(job.movingRole))
            trySet("the following image", widget.spectSelector.setCurrentNode,
                   nodes.get(job.followerRole) if job.followerRole else None)
        trySet("the reference image", widget.referenceSelector.setCurrentNode, nodes.get(job.fixedRole))
        if job.key in W.CBCT_JOBS and hasattr(widget, "finalSpacingComboBox"):
            # CBCT -> CT/MRI: rigid, fine final resolution (the vessels are small); a liver ROI on the reference helps
            for combo in (widget.finalSpacingComboBox, getattr(widget, "refineFinalSpacingComboBox", None)):
                index = combo.findData("1") if combo is not None else -1
                if index >= 0:
                    combo.setCurrentIndex(index)
        segmentationNode = case.roleNode(R.ROLE_SEGMENTATION)
        if functional and segmentationNode is not None and hasattr(widget, "liverSegmentationSelector"):
            trySet("the liver segmentation", widget.liverSegmentationSelector.setCurrentNode, segmentationNode)
            liver = [i for i in segmentIDs(segmentationNode) if segmentRole(segmentationNode, i) == W.SEGMENT_LIVER]
            if liver:
                index = widget.liverSegmentComboBox.findData(liver[0])
                if index >= 0:
                    widget.liverSegmentComboBox.setCurrentIndex(index)
        if hasattr(widget, "showFusionLayout"):
            trySet("the registration layout", widget.showFusionLayout)   # show the images in EasyReg's layout

    # =============================================================================================================
    # 3. Segmentation
    # =============================================================================================================

    def _buildSegmentationPage(self, layout):
        """Single column, most used first: segmentation, structures, segments with the editing options, Segment
        Editor. AI, tools and display are in a panel below the views (_buildSegmentationDock)."""
        row = qt.QHBoxLayout()
        self.segmentationSelector = nodeComboBox(["vtkMRMLSegmentationNode"], "Master segmentation of the case.")
        self.segmentationSelector.connect("currentNodeChanged(vtkMRMLNode*)", self.onSegmentationChanged)
        createButton = qt.QPushButton("Create")
        createButton.setToolTip("Create an empty segmentation on the primary image.")
        createButton.connect("clicked()", self.onCreateSegmentation)
        row.addWidget(qt.QLabel("Segmentation:"))
        row.addWidget(self.segmentationSelector, 1)
        row.addWidget(createButton)
        layout.addLayout(row)

        self.structureLabels = {}   # the structures checklist was removed (status: segment table, toolbar)


        # -- Segments and roles, with the editing options beside (wide panel) or below (narrow panel) --
        segmentsBox = ctk.ctkCollapsibleButton()
        segmentsBox.text = "Segments"
        segmentsLayout = qt.QVBoxLayout(segmentsBox)
        self.segmentsTable = qt.QTableWidget(0, 4)
        self.segmentsTable.setHorizontalHeaderLabels(["Segment", "Role", "Volume", ""])
        self.segmentsTable.verticalHeader().visible = False
        # columns follow the panel width: name and role share the free space, volume and buttons as needed
        header = self.segmentsTable.horizontalHeader()
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(40)
        for column, mode in ((0, qt.QHeaderView.Stretch), (1, qt.QHeaderView.Stretch),
                             (2, qt.QHeaderView.ResizeToContents), (3, qt.QHeaderView.ResizeToContents)):
            header.setSectionResizeMode(column, mode)
        self.segmentsTable.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        self.segmentsTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.segmentsTable.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.segmentsTable.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.segmentsTable.setVerticalScrollBarPolicy(qt.Qt.ScrollBarAlwaysOff)
        self.segmentsTable.setMinimumWidth(180)
        self.segmentsTable.setToolTip(
            "Roles are stored with the segmentation and used by the dosimetry modules. AI results appear in yellow "
            "until you accept or discard them; after accepting, an AI segment is an ordinary segment that you can "
            "edit freely in the Segment Editor below.")
        self.segmentsTable.connect("itemSelectionChanged()", self.onSegmentsTableSelection)
        self._fitSegmentsTable()
        segmentsLayout.addWidget(self.segmentsTable)
        layout.addWidget(segmentsBox)

        # -- Embedded Segment Editor: natural height (its controls are never squeezed, the panel scrolls); its own
        #    masking section is replaced by the editing options above --
        editorBox = ctk.ctkCollapsibleButton()
        editorBox.text = "Segment Editor"
        editorLayout = qt.QVBoxLayout(editorBox)
        self.segmentEditorWidget = slicer.qMRMLSegmentEditorWidget()
        self.segmentEditorWidget.setMRMLScene(slicer.mrmlScene)
        for propertyName, value in (("segmentationNodeSelectorVisible", False), ("maximumNumberOfUndoStates", 10),
                                    ("switchToSegmentationsButtonVisible", False)):
            try:
                setattr(self.segmentEditorWidget, propertyName, value)
            except Exception:
                pass
        self._hideEditorMasking()
        try:
            table = slicer.util.findChild(self.segmentEditorWidget, "SegmentsTableView")
            table.setMinimumHeight(EDITOR_TABLE_MIN_HEIGHT)
        except Exception:
            pass
        editorLayout.addWidget(self.segmentEditorWidget)
        layout.addWidget(editorBox)
        self.editorBox = editorBox
        # the editor keeps its natural height when an effect shows its options (e.g. Margin): the module panel
        # scrolls instead of squeezing the options
        self._editorHeightTimer = qt.QTimer()
        self._editorHeightTimer.setSingleShot(True)
        self._editorHeightTimer.setInterval(80)
        self._editorHeightTimer.connect("timeout()", self._fitEditorHeight)
        self._lastEditorEffect = None
        self._editorShortcuts = False

        # -- Editing options (in place of the editor's masking section), last on the page --
        self.editingOptionsBox = self._buildEditingOptions()
        layout.addWidget(self.editingOptionsBox)

        # -- AI | Tools | Display: a panel below the views (not in the module panel), three columns --
        self._buildSegmentationDock()

    def _buildSegmentationDock(self):
        """Bottom panel of the main window, shown only on the Segmentation step: AI segmentation, tools and
        display settings side by side, so the module panel keeps only what is used while segmenting."""
        content = qt.QWidget()
        font = qt.QFont(content.font)   # smaller text (and so smaller buttons and drop-downs) than the module panel
        if font.pointSizeF() > 0:
            font.setPointSizeF(max(7.0, font.pointSizeF() * DOCK_FONT_SCALE))
        else:
            font.setPixelSize(max(9, int(round(font.pixelSize() * DOCK_FONT_SCALE))))
        content.setFont(font)
        row = qt.QHBoxLayout(content)
        row.setContentsMargins(4, 2, 4, 2)
        boxes = []
        for title, builder in (("AI segmentation", self._buildAiTab), ("Tools", self._buildToolsTab),
                               ("Display", self._buildDisplayTab)):
            box = qt.QGroupBox(title)
            box.setFont(font)
            boxLayout = qt.QVBoxLayout(box)
            boxLayout.setContentsMargins(4, 4, 4, 4)
            boxLayout.setSpacing(3)
            builder(boxLayout)
            boxLayout.addStretch(1)
            row.addWidget(box, 1)
            boxes.append(box)
        # the three columns always share the width equally (their own preferred widths are ignored)
        for box in boxes:
            box.setMinimumWidth(box.minimumSizeHint.width())
            box.setSizePolicy(qt.QSizePolicy.Ignored, qt.QSizePolicy.Preferred)
        scroll = qt.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(qt.QFrame.NoFrame)
        scroll.setWidget(content)
        dock = qt.QDockWidget("Taranis - Segmentation: AI, tools and display")
        dock.setObjectName("TaranisSegmentationDock")
        dock.setTitleBarWidget(qt.QWidget())   # no title bar
        dock.setFeatures(qt.QDockWidget.DockWidgetMovable | qt.QDockWidget.DockWidgetFloatable)
        dock.setAllowedAreas(qt.Qt.BottomDockWidgetArea | qt.Qt.TopDockWidgetArea)
        dock.setWidget(scroll)
        self.segDock = dock
        self.segDockContent = content
        self._segDockSized = False
        mainWindow = slicer.util.mainWindow()
        if mainWindow is not None:
            mainWindow.addDockWidget(qt.Qt.BottomDockWidgetArea, dock)
        dock.hide()
        tidyPanel(content)

    def _showSegmentationDock(self, show):
        dock = getattr(self, "segDock", None)
        if dock is None:
            return
        if show and dock.isHidden():
            dock.show()
            if not self._segDockSized:
                self._segDockSized = True
                mainWindow = slicer.util.mainWindow()
                try:
                    mainWindow.resizeDocks([dock], [DOCK_HEIGHT], qt.Qt.Vertical)
                except Exception:
                    pass
        elif not show and not dock.isHidden():
            dock.hide()

    def _removeSegmentationDock(self):
        dock = getattr(self, "segDock", None)
        if dock is None:
            return
        self.segDock = None
        try:
            dock.hide()
            mainWindow = slicer.util.mainWindow()
            if mainWindow is not None:
                mainWindow.removeDockWidget(dock)
            dock.deleteLater()
        except Exception as e:
            logging.warning(f"Taranis: could not remove the segmentation panel: {e}")

    # -- Editing options (in place of the Segment Editor's masking section) --

    def _buildEditingOptions(self):
        box = ctk.ctkCollapsibleButton()
        box.text = "Editing options"
        boxLayout = qt.QVBoxLayout(box)
        boxLayout.setSpacing(3)
        areaRow = qt.QHBoxLayout()
        areaRow.addWidget(qt.QLabel("Editable area:"))
        self.maskModeCombo = qt.QComboBox()
        self.maskModeCombo.setToolTip("Where the Segment Editor effects may change the selected segment.")
        self.maskModeCombo.connect("activated(int)", self.onMaskModeChosen)
        areaRow.addWidget(self.maskModeCombo, 1)
        boxLayout.addLayout(areaRow)
        self.intensityMaskCheck = qt.QCheckBox("Editable intensity range")
        self.intensityMaskCheck.setToolTip("Effects only change voxels of the source image within this range "
                                           "(e.g. HU of the liver when painting on the CT).")
        self.intensityMaskCheck.connect("toggled(bool)", self.onIntensityMaskToggled)
        boxLayout.addWidget(self.intensityMaskCheck)
        self.intensityRange = ctk.ctkRangeWidget()
        self.intensityRange.singleStep = 1.0
        self.intensityRange.decimals = 0
        self.intensityRange.connect("valuesChanged(double,double)", self.onIntensityRangeChanged)
        boxLayout.addWidget(self.intensityRange)
        overlapLabel = smallGray("Overlap: allowed (segments never take voxels from each other).")
        overlapLabel.setToolTip("Tumours and perfused volumes lie inside the whole liver, so painting one segment "
                                "never removes voxels from another ('Modify other segments: Allow overlap').")
        boxLayout.addWidget(overlapLabel)
        return box

    def _hideEditorMasking(self):
        """The Segment Editor's masking section (last in the editor, the first thing squeezed out of reach) is
        replaced by the editing options at the end of the page."""
        for name in ("MaskingGroupBox", "MaskingCollapsibleButton"):
            try:
                slicer.util.findChild(self.segmentEditorWidget, name).visible = False
                return
            except Exception:
                pass

    def _intensityMaskApi(self, node):
        """(get flag, set flag, get range, set range) of the editor node: 'Source' names since Slicer 5.2, 'Master'
        before."""
        for prefix in ("SourceVolume", "MasterVolume"):
            if hasattr(node, f"Set{prefix}IntensityMask"):
                return (getattr(node, f"Get{prefix}IntensityMask"), getattr(node, f"Set{prefix}IntensityMask"),
                        getattr(node, f"Get{prefix}IntensityMaskRange"),
                        getattr(node, f"Set{prefix}IntensityMaskRange"))
        return None

    def _refreshEditingOptions(self, node=None):
        node = node or self._editorNode()
        if node is None or not hasattr(self, "maskModeCombo"):
            return
        S = slicer.vtkMRMLSegmentationNode
        modes = [("Everywhere", S.EditAllowedEverywhere, ""), ("Inside all segments", S.EditAllowedInsideAllSegments, ""),
                 ("Inside visible segments", S.EditAllowedInsideVisibleSegments, ""),
                 ("Outside all segments", S.EditAllowedOutsideAllSegments, ""),
                 ("Outside visible segments", S.EditAllowedOutsideVisibleSegments, "")]
        segmentationNode = node.GetSegmentationNode()
        if segmentationNode is not None and hasattr(S, "EditAllowedInsideSingleSegment"):
            segmentation = segmentationNode.GetSegmentation()
            for segmentID in segmentIDs(segmentationNode):
                segment = segmentation.GetSegment(segmentID)
                if segment is not None:
                    modes.append((f"Inside '{segment.GetName()}'", S.EditAllowedInsideSingleSegment, segmentID))
        current = (node.GetMaskMode(), node.GetMaskSegmentID() or "" if hasattr(node, "GetMaskSegmentID") else "")
        if current[0] != getattr(S, "EditAllowedInsideSingleSegment", -1):
            current = (current[0], "")
        self.maskModeCombo.blockSignals(True)
        self.maskModeCombo.clear()
        self._maskModes = []
        for label, mode, segmentID in modes:
            self.maskModeCombo.addItem(label)
            self._maskModes.append((mode, segmentID))
            if (mode, segmentID) == current:
                self.maskModeCombo.setCurrentIndex(self.maskModeCombo.count - 1)
        self.maskModeCombo.blockSignals(False)

        api = self._intensityMaskApi(node)
        self.intensityMaskCheck.enabled = api is not None
        if api is None:
            self.intensityRange.enabled = False
            return
        getFlag, _setFlag, getRange, _setRange = api
        source = self._editorSourceVolume()
        low, high = -1024.0, 3071.0
        if source is not None and source.GetImageData() is not None:
            low, high = source.GetImageData().GetScalarRange()
        values = getRange()
        self.intensityMaskCheck.blockSignals(True)
        self.intensityRange.blockSignals(True)
        try:
            self.intensityMaskCheck.checked = bool(getFlag())
            self.intensityRange.setRange(min(low, values[0]), max(high, values[1]))
            self.intensityRange.setValues(values[0], values[1])
            self.intensityRange.enabled = bool(getFlag())
        finally:
            self.intensityMaskCheck.blockSignals(False)
            self.intensityRange.blockSignals(False)

    def onMaskModeChosen(self, index):
        node = self._editorNode()
        if node is None or not (0 <= index < len(getattr(self, "_maskModes", []))):
            return
        mode, segmentID = self._maskModes[index]
        wasModifying = node.StartModify()
        try:
            if segmentID and hasattr(node, "SetMaskSegmentID"):
                node.SetMaskSegmentID(segmentID)
            node.SetMaskMode(mode)
        finally:
            node.EndModify(wasModifying)

    def onIntensityMaskToggled(self, checked):
        node = self._editorNode()
        api = self._intensityMaskApi(node) if node is not None else None
        if api is None:
            return
        if checked:
            api[3](self.intensityRange.minimumValue, self.intensityRange.maximumValue)
        api[1](checked)
        self.intensityRange.enabled = checked

    def onIntensityRangeChanged(self, low, high):
        node = self._editorNode()
        api = self._intensityMaskApi(node) if node is not None else None
        if api is not None:
            api[3](low, high)

    # -- Bottom tabs --

    def _buildAiTab(self, layout):
        grid = qt.QGridLayout()
        grid.setColumnStretch(1, 1)
        grid.setVerticalSpacing(3)
        self.aiStructureCombo = qt.QComboBox()
        for role, label, keys in AI_STRUCTURES:
            self.aiStructureCombo.addItem(label, role)
        self.aiStructureCombo.setToolTip("Structure to segment.")
        self.aiModelCombo = qt.QComboBox()
        self.aiModelCombo.setToolTip("Model that segments it: the Taranis model or TotalSegmentator.")
        self.aiInputCombo = nodeComboBox(["vtkMRMLScalarVolumeNode"], "Input image of the model (chosen from the "
                                         "imaging roles; change it if needed).")
        self.aiInputCombo.renameEnabled = False
        # input image first, then the structure, then the model (the model follows the image: MRI -> TotalSegmentator)
        grid.addWidget(qt.QLabel("Input:"), 0, 0)
        grid.addWidget(self.aiInputCombo, 0, 1)
        grid.addWidget(qt.QLabel("Structure:"), 1, 0)
        grid.addWidget(self.aiStructureCombo, 1, 1)
        grid.addWidget(qt.QLabel("Model:"), 2, 0)
        grid.addWidget(self.aiModelCombo, 2, 1)
        self.aiDownloadButton = qt.QPushButton("Download")
        self.aiDownloadButton.setToolTip("Download the model from the Taranis GitHub release.")
        self.aiDownloadButton.connect("clicked()", lambda: self.onDownloadModel(self._aiKey()))
        self.aiRoiButton = qt.QPushButton("ROI")
        self.aiRoiButton.setToolTip("Show the region of interest of this model (created on first use, centred on the "
                                    "slice views). Drag its handles so that it covers the whole organ, then Run.")
        self.aiRoiButton.connect("clicked()", lambda: self.onShowModelRoi(self._aiKey()))
        self.aiRunButton = qt.QPushButton("Run")
        self.aiRunButton.setStyleSheet("font-weight: bold;")
        self.aiRunButton.connect("clicked()", lambda: self.onRunAi(self._aiKey()))
        # Download / ROI / Run side by side below the model and quality (no extra column: the selectors keep the full width)
        actionRow = qt.QHBoxLayout()
        for button in (self.aiDownloadButton, self.aiRoiButton, self.aiRunButton):
            actionRow.addWidget(button, 1)
        grid.addLayout(actionRow, 4, 1)   # below the quality (row 3)
        layout.addLayout(grid)
        self.aiRoiLabel = styledLabel("", wordWrap=False)
        self.aiRoiLabel.setTextFormat(qt.Qt.RichText)
        layout.addWidget(self.aiRoiLabel)
        self.aiInfoLabel = smallGray()
        layout.addWidget(self.aiInfoLabel)
        self.aiStructureCombo.connect("currentIndexChanged(int)", self._fillAiModels)
        self.aiModelCombo.connect("currentIndexChanged(int)", self.onAiModelChanged)
        self.aiInputCombo.connect("currentNodeChanged(vtkMRMLNode*)", self.onAiInputChanged)
        self._fillAiModels()
        self.aiCpuCheck = qt.QCheckBox("Run on the CPU")
        self.aiCpuCheck.setToolTip("Slower; use when the GPU memory is too small.")
        grid.addWidget(self.aiCpuCheck, 5, 1)
        self.aiQualityLabel = qt.QLabel("Quality:")
        self.aiQualityCombo = qt.QComboBox()
        savedQuality = settingText(SETTING_TOTALSEG_QUALITY, ai.TOTALSEG_QUALITY_FULL)
        for quality in ai.totalSegmentatorQualities():
            self.aiQualityCombo.addItem(ai.TOTALSEG_QUALITY_LABELS[quality], quality)
        self.aiQualityCombo.setCurrentIndex(max(0, self.aiQualityCombo.findData(savedQuality)))
        self.aiQualityCombo.setToolTip("TotalSegmentator resolution: full (1.5 mm) is the most accurate and the "
                                       "slowest; fast (3 mm) and fastest (6 mm) need less time and memory but give "
                                       "coarser borders.")
        self.aiQualityCombo.connect("currentIndexChanged(int)", lambda index: setSetting(
            SETTING_TOTALSEG_QUALITY, self.aiQualityCombo.currentData or ai.TOTALSEG_QUALITY_FULL))
        grid.addWidget(self.aiQualityLabel, 3, 0)
        grid.addWidget(self.aiQualityCombo, 3, 1)
        self._refreshAiPanel()
        self.aiRunButton.setToolTip("Results are added as candidates (yellow, '… (AI - evaluate)'). Check them in the Segment "
                          "Editor, correct if needed, then Accept (or Discard) them in the segment table. The tumour "
                          "model needs the whole liver and a registered FDG PET.")
        self.aiStatus = styledLabel("")
        layout.addWidget(self.aiStatus)
        layout.addWidget(qt.QLabel("Dependencies:"))
        dependencyButtons = qt.QHBoxLayout()
        installMonaiButton = qt.QPushButton("MONAI + einops")
        installMonaiButton.setToolTip("Install the MONAI and einops Python packages into Slicer's Python (needed by "
                                      "the Taranis AI models). PyTorch is not changed. Restart Slicer afterwards.")
        installMonaiButton.connect("clicked()", self.onInstallMonai)
        dependencyButtons.addWidget(installMonaiButton)
        pytorchButton = qt.QPushButton("PyTorch")
        pytorchButton.setToolTip("Open the PyTorch Utils module (PyTorch extension) to install PyTorch for your "
                                 "computer (GPU or CPU).")
        pytorchButton.connect("clicked()", lambda: self.onOpenDependencyModule("PyTorchUtils", "PyTorch"))
        dependencyButtons.addWidget(pytorchButton)
        totalSegButton = qt.QPushButton("TotalSegmentator")
        totalSegButton.setToolTip("Open the TotalSegmentator module (TotalSegmentator extension), e.g. to install "
                                  "its Python package or a licence.")
        totalSegButton.connect("clicked()",
                               lambda: self.onOpenDependencyModule("TotalSegmentator", "TotalSegmentator"))
        dependencyButtons.addWidget(totalSegButton)
        layout.addLayout(dependencyButtons)

    def _buildAddSegmentTab(self, layout):
        layout.addWidget(qt.QLabel("Add empty segment:"))
        grid = qt.QGridLayout()
        grid.setVerticalSpacing(3)
        roles = [role for role in W.SEGMENT_ROLE_KEYS]
        for index, role in enumerate(roles):
            hint = STRUCTURE_HINTS.get(role, "")
            button = qt.QPushButton(W.SEGMENT_ROLES[role][0])
            button.setToolTip(f"Add an empty '{W.SEGMENT_ROLES[role][0]}' segment and select it in the Segment "
                              f"Editor." + (f"\n{hint}" if hint else ""))
            button.connect("clicked()", lambda role=role: self.onAddSegment(role))
            grid.addWidget(button, index // 2, index % 2)
        layout.addLayout(grid)

    def _buildToolsTab(self, layout):
        self._buildAddSegmentTab(layout)   # empty segments first, then the segment tools
        layout.addWidget(qt.QLabel("Segment tools:"))
        normalButton = qt.QPushButton("Normal liver (− tumours)")
        normalButton.setToolTip("Create or update the normal-liver segment: the whole liver without any tumour.")
        normalButton.connect("clicked()", lambda: self.runSegmentTool(segtools.makeNormalLiver))
        perfusedNormalButton = qt.QPushButton("Perfused normal (− tumours)")
        perfusedNormalButton.setToolTip("Create or update the perfused normal liver: each perfused volume (inside the "
                                        "whole liver) without any tumour, one segment per perfused volume. The dose "
                                        "checks use it for the tumour-to-normal ratio and the normal tissue dose.")
        perfusedNormalButton.connect("clicked()", lambda: self.runSegmentTool(segtools.makePerfusedNormal))

        perfusedRow = qt.QHBoxLayout()
        perfusedButton = qt.QPushButton("Perfused from uptake")
        perfusedButton.setToolTip("Candidate perfused volume: liver voxels of the dosimetry image (MAA / Y-90) "
                                  "with at least this percentage of the maximum uptake in the liver; holes filled, "
                                  "regions smaller than 5 mL removed.")
        perfusedButton.connect("clicked()", self.onPerfusedFromUptake)
        self.perfusedPercentSpin = qt.QDoubleSpinBox()
        self.perfusedPercentSpin.setRange(1.0, 90.0)
        self.perfusedPercentSpin.setDecimals(0)
        self.perfusedPercentSpin.setValue(settingFloat(SETTING_PERFUSED_PERCENT, DEFAULT_PERFUSED_PERCENT))
        self.perfusedPercentSpin.setToolTip("Empirical threshold (default 5 %, not derived from a calculation): "
                                            "percentage of the robust maximum (99.9th percentile) of the uptake "
                                            "inside the whole liver. Review the candidate in the views.")
        self.perfusedPercentSpin.setSuffix(" % of max")
        grid = qt.QGridLayout()
        grid.addWidget(normalButton, 0, 0)
        grid.addWidget(perfusedNormalButton, 0, 1)
        grid.addWidget(perfusedButton, 1, 0)
        perfusedRow.addWidget(qt.QLabel("threshold:"))
        perfusedRow.addWidget(self.perfusedPercentSpin, 1)
        grid.addLayout(perfusedRow, 1, 1)

        geometryButton = qt.QPushButton("Check geometry")
        geometryButton.setToolTip("Look for overlaps, segments outside the liver and unusual volumes. The result "
                                  "is shown on the toolbar until the segments change.")
        geometryButton.connect("clicked()", self.onCheckGeometry)
        grid.addWidget(geometryButton, 2, 0)
        layout.addLayout(grid)
        geometryButton.setToolTip(geometryButton.toolTip + "\nClipping to the liver and splitting into lesions: "
                                  "Logical operators and Islands in the Segment Editor.")
        self.toolStatus = styledLabel("")
        layout.addWidget(self.toolStatus)

    def _buildDisplayTab(self, layout):
        form = qt.QFormLayout()
        form.setVerticalSpacing(3)
        # window buttons in two rows each, so the column stays narrow
        presetGrid = qt.QGridLayout()
        presetGrid.setVerticalSpacing(2)
        perRow = (len(V.ANATOMY_WINDOW_PRESETS) + 1) // 2
        for index, preset in enumerate(V.ANATOMY_WINDOW_PRESETS):
            button = qt.QPushButton(preset[0])
            button.setToolTip(preset[4] + " (the anatomical image of the views)")
            button.connect("clicked()", lambda preset=preset: self.onAnatomyWindow(preset))
            presetGrid.addWidget(button, index // perRow, index % perRow)
        form.addRow("CT/MRI:", presetGrid)
        spectGrid = qt.QGridLayout()
        spectGrid.setVerticalSpacing(2)
        perRow = (len(V.FUNCTIONAL_WINDOW_PERCENTS) + 1) // 2
        for index, percent in enumerate(V.FUNCTIONAL_WINDOW_PERCENTS):
            button = qt.QPushButton(f"0-{percent}%")
            button.setToolTip(f"SPECT/PET window from 0 to {percent}% of its maximum")
            button.connect("clicked()", lambda percent=percent: self.onFunctionalWindow(percent))
            spectGrid.addWidget(button, index // perRow, index % perRow)
        form.addRow("SPECT/PET:", spectGrid)
        self.fusionOpacitySlider = ctk.ctkSliderWidget()
        self.fusionOpacitySlider.minimum = 0.0
        self.fusionOpacitySlider.maximum = 1.0
        self.fusionOpacitySlider.singleStep = 0.05
        self.fusionOpacitySlider.decimals = 2
        self.fusionOpacitySlider.value = V.FUSION_OPACITY
        self.fusionOpacitySlider.setToolTip("Opacity of the SPECT/PET over the anatomy in the fused views")
        self.fusionOpacitySlider.connect("valueChanged(double)", V.setFusionOpacity)
        form.addRow("Fusion:", self.fusionOpacitySlider)
        # segment display in the slice views (display only: the Segment Editor works on the label maps)
        V.SEGMENT_DISPLAY.update(fill=settingFloat(SETTING_SEGMENT_FILL, V.FILL_OPACITY_2D),
                                 thickness=int(settingFloat(SETTING_SEGMENT_OUTLINE, V.DEFAULT_OUTLINE_THICKNESS)),
                                 liverOutlineOnly=settingBool(SETTING_LIVER_OUTLINE_ONLY, True))
        self.segmentFillSlider = ctk.ctkSliderWidget()
        self.segmentFillSlider.minimum = 0.0
        self.segmentFillSlider.maximum = 1.0
        self.segmentFillSlider.singleStep = 0.05
        self.segmentFillSlider.decimals = 2
        self.segmentFillSlider.value = V.SEGMENT_DISPLAY["fill"]
        self.segmentFillSlider.setToolTip("Fill (infill) opacity of the segments in the reference slice views; 0 = "
                                          "outlines only. Fill between slices and Grow from seeds raise it while "
                                          "they are active, so their result stays visible.")
        self.segmentFillSlider.connect("valueChanged(double)", self.onSegmentDisplayChanged)
        form.addRow("Segment fill:", self.segmentFillSlider)
        outlineRow = qt.QHBoxLayout()
        self.segmentOutlineSpinBox = qt.QSpinBox()
        self.segmentOutlineSpinBox.setRange(1, 10)
        self.segmentOutlineSpinBox.setSuffix(" px")
        self.segmentOutlineSpinBox.value = V.SEGMENT_DISPLAY["thickness"]
        self.segmentOutlineSpinBox.setToolTip("Thickness of the segment outlines in the slice views (fused views "
                                              "too).")
        self.segmentOutlineSpinBox.connect("valueChanged(int)", self.onSegmentDisplayChanged)
        self.liverOutlineOnlyCheckBox = qt.QCheckBox("Whole liver: outline only")
        self.liverOutlineOnlyCheckBox.checked = V.SEGMENT_DISPLAY["liverOutlineOnly"]
        self.liverOutlineOnlyCheckBox.setToolTip("Draw the whole liver without fill, so the segments inside it stay "
                                                 "readable.")
        self.liverOutlineOnlyCheckBox.connect("toggled(bool)", self.onSegmentDisplayChanged)
        outlineRow.addWidget(self.segmentOutlineSpinBox)
        outlineRow.addWidget(self.liverOutlineOnlyCheckBox, 1)
        form.addRow("Outline:", outlineRow)
        monitorRow = qt.QHBoxLayout()
        self.segSingleMonitorButton = qt.QPushButton("Single monitor")
        self.segSingleMonitorButton.setToolTip("All views in the main window: 2 x 2 slice views and the 3D view.")
        self.segDualMonitorButton = qt.QPushButton("Dual monitor")
        self.segDualMonitorButton.setToolTip("2 x 2 slice views in the main window; the 3D view of the segments in "
                                             "its own window, maximized on the second screen.")
        for button, mode in ((self.segSingleMonitorButton, "single"), (self.segDualMonitorButton, "dual")):
            button.setCheckable(True)
            button.connect("clicked()", lambda mode=mode: self.onSegmentationMonitorMode(mode))
            monitorRow.addWidget(button)
        form.addRow("Layout:", monitorRow)
        layout.addLayout(form)

    def onSegmentDisplayChanged(self, *args):
        fill, thickness = self.segmentFillSlider.value, self.segmentOutlineSpinBox.value
        liverOutlineOnly = self.liverOutlineOnlyCheckBox.checked
        setSetting(SETTING_SEGMENT_FILL, f"{fill:g}")
        setSetting(SETTING_SEGMENT_OUTLINE, str(thickness))
        setSetting(SETTING_LIVER_OUTLINE_ONLY, "true" if liverOutlineOnly else "false")
        segmentationNode = self.controller.case.roleNode(R.ROLE_SEGMENTATION) if self.controller.isActive else None
        roles = None
        snapshot = self.controller.snapshot if self.controller.isActive else None
        if snapshot is not None:
            roles = {segment.segmentID: segment.role for segment in snapshot.segments if not segment.candidate}
        try:
            V.setSegmentDisplay(segmentationNode, fill, thickness, liverOutlineOnly, roles)
        except Exception as e:
            logging.warning(f"Taranis: could not change the segment display: {e}")

    # -- Segment Editor (embedded) --

    def _editorNode(self):
        node = slicer.mrmlScene.GetSingletonNode(EDITOR_NODE_TAG, "vtkMRMLSegmentEditorNode")
        if node is None:
            node = slicer.vtkMRMLSegmentEditorNode()
            node.SetSingletonTag(EDITOR_NODE_TAG)
            node = slicer.mrmlScene.AddNode(node)
        return node

    def _syncEditor(self):
        editor = self.segmentEditorWidget
        node = self._editorNode()
        if editor.mrmlSegmentEditorNode() is not node:
            editor.setMRMLSegmentEditorNode(node)
        if not self.hasObserver(node, vtk.vtkCommand.ModifiedEvent, self._enforceAllowOverlap):
            self.addObserver(node, vtk.vtkCommand.ModifiedEvent, self._enforceAllowOverlap)
        self._enforceAllowOverlap(node)
        case = self.controller.case
        segmentationNode = case.roleNode(R.ROLE_SEGMENTATION) if case is not None else None
        self._watchSegmentLayers(segmentationNode)
        if not (getattr(self, "_entered", False) and self._step == W.STEP_SEGMENTATION):
            self._releaseEditor()
            return
        if editor.segmentationNode() is not segmentationNode:
            editor.setSegmentationNode(segmentationNode)
            restored = getattr(self, "_releasedEditorState", None)
            self._releasedEditorState = None
            if restored and segmentationNode is not None and restored[0] == segmentationNode.GetID():
                source = slicer.mrmlScene.GetNodeByID(restored[1]) if restored[1] else None
                if source is not None and self._editorSourceVolume() is None:
                    self._setEditorSourceVolume(source)
                if restored[2] and segmentationNode.GetSegmentation().GetSegment(restored[2]) is not None:
                    editor.setCurrentSegmentID(restored[2])
        if segmentationNode is not None and self._editorSourceVolume() is None:
            primary = case.primaryVolume()
            if primary is not None:
                self._setEditorSourceVolume(primary)

    def _releaseEditor(self):
        """Outside the Segmentation step the embedded Segment Editor lets go of the segmentation and the source
        image: its undo history (copies of the edited segments) and working images (source image resampled to the
        segmentation, modifier and mask labelmaps) are freed. Segmentation, source image and selected segment are
        restored when the step is shown again."""
        editor = self.segmentEditorWidget
        segmentationNode = editor.segmentationNode()
        if segmentationNode is None:
            return
        source = self._editorSourceVolume()
        self._releasedEditorState = (segmentationNode.GetID(), source.GetID() if source is not None else "",
                                     editor.currentSegmentID())
        try:
            editor.setActiveEffect(None)
            editor.setSegmentationNode(None)
            self._setEditorSourceVolume(None)
        except Exception as e:
            logging.warning(f"Taranis: could not release the Segment Editor: {e}")
        memory.collectSoon()

    def _watchSegmentLayers(self, segmentationNode):
        """Every segment of the case segmentation on its own labelmap layer: now, and for each segment added later
        (the Segment Editor's Add button puts a new segment on the first segment's layer, where painting it takes
        voxels from that segment even with "Allow overlap")."""
        previous = getattr(self, "_layerWatched", None)
        if previous is not None and previous is not segmentationNode:
            self.removeObserver(previous, slicer.vtkSegmentation.SegmentAdded, self._onSegmentAddedLayer)
        self._layerWatched = segmentationNode
        if segmentationNode is None:
            return
        try:
            moved = segtools.separateSharedLayers(segmentationNode)
            if moved:
                logging.info(f"Taranis: {moved} segment(s) moved to their own labelmap layer.")
        except Exception as e:
            logging.warning(f"Taranis: could not separate the segment layers: {e}")
        self._alignLayers(segmentationNode)
        if not self.hasObserver(segmentationNode, slicer.vtkSegmentation.SegmentAdded, self._onSegmentAddedLayer):
            self.addObserver(segmentationNode, slicer.vtkSegmentation.SegmentAdded, self._onSegmentAddedLayer)

    def _onSegmentAddedLayer(self, caller, event):
        # after the event: the segment is fully added (and before the user can paint it)
        qt.QTimer.singleShot(0, lambda node=caller: self._separateLater(node))

    def _separateLater(self, segmentationNode):
        if segmentationNode is None or segmentationNode.GetScene() is None:
            return
        try:
            segtools.separateSharedLayers(segmentationNode)
        except Exception as e:
            logging.warning(f"Taranis: could not separate the segment layers: {e}")
        self._alignLayers(segmentationNode)

    def _alignLayers(self, segmentationNode):
        """All segment layers in the index space of the segmentation's reference geometry (see
        segtools.alignLayersToReference: otherwise Logical operators such as Intersect can do nothing)."""
        try:
            moved, otherLattice = segtools.alignLayersToReference(segmentationNode)
        except Exception as e:
            logging.warning(f"Taranis: could not align the segment layers: {e}")
            return
        if moved:
            logging.info(f"Taranis: {moved} segment layer(s) re-numbered in the segmentation's index space.")
        if otherLattice and otherLattice != getattr(self, "_otherLatticeReported", None):
            self._otherLatticeReported = otherLattice
            logging.warning("Taranis: segment(s) on a different voxel grid than the segmentation (Logical operators "
                            "may not work on them until they are edited once): " + ", ".join(otherLattice))

    def _enforceAllowOverlap(self, node, event=None):
        """Segments of the case may overlap (tumours and perfused volumes inside the whole liver, normal tissue):
        the editor never removes painted voxels from other segments ("Modify other segments: Allow overlap")."""
        allow = slicer.vtkMRMLSegmentEditorNode.OverwriteNone
        if node.GetOverwriteMode() != allow:
            node.SetOverwriteMode(allow)
        try:
            effect = node.GetActiveEffectName() if hasattr(node, "GetActiveEffectName") else ""
        except Exception:
            effect = ""
        timer = getattr(self, "_editorHeightTimer", None)
        if timer is not None and effect != self._lastEditorEffect:   # another effect: fit once its options exist
            self._lastEditorEffect = effect
            timer.start()
            qt.QTimer.singleShot(400, self._fitEditorHeight)
        self._isolateForFillBetweenSlices(node)
        try:
            self._refreshEditingOptions(node)
        except Exception as e:
            logging.warning(f"Taranis: could not update the editing options: {e}")

    FILL_BETWEEN_SLICES = "Fill between slices"

    def _protectAutoCompleteFill(self, editorNode, active):
        """Fill between slices / Grow from seeds: their preview and result are drawn filled. With a low fill (or the
        whole liver drawn as outline only) they look broken, so while one of them is active the fill is raised for
        the selected segment; the user's display comes back when another effect (or none) is selected."""
        segmentationNode = editorNode.GetSegmentationNode()
        previous = getattr(self, "_autoCompleteFillNode", None)
        if active in AUTO_COMPLETE_EFFECTS and segmentationNode is not None:
            if previous is not None and previous is not segmentationNode:
                V.restoreFillAfterAutoComplete(previous)
            V.protectFillForAutoComplete(segmentationNode, [editorNode.GetSelectedSegmentID()])
            self._autoCompleteFillNode = segmentationNode
        elif previous is not None:
            self._autoCompleteFillNode = None
            V.restoreFillAfterAutoComplete(previous)

    def _isolateForFillBetweenSlices(self, editorNode):
        """Slicer's Fill between slices interpolates all visible segments together in one label image, so
        overlapping segments (a tumour inside the whole liver) cannot be filled: the effect initialises but does
        nothing. While it is the active effect only the selected segment is shown; the others come back when
        another effect (or none) is selected."""
        try:
            active = editorNode.GetActiveEffectName() if hasattr(editorNode, "GetActiveEffectName") else ""
        except Exception:
            active = ""
        try:
            self._protectAutoCompleteFill(editorNode, active)
        except Exception as e:
            logging.warning(f"Taranis: could not keep the fill visible for {active}: {e}")
        if active != self.FILL_BETWEEN_SLICES:
            self._restoreFillIsolation()
            return
        segmentationNode = editorNode.GetSegmentationNode()
        selectedID = editorNode.GetSelectedSegmentID()
        if segmentationNode is None or not selectedID:
            return
        state = getattr(self, "_fillIsolation", None)
        if state is not None and (state["node"] is not segmentationNode):
            self._restoreFillIsolation()
            state = None
        if state is not None and state["selected"] == selectedID:
            return
        displayNode = segmentationNode.GetDisplayNode()
        if displayNode is None:
            return
        hidden = list(state["hidden"]) if state is not None else []
        if selectedID in hidden:   # another segment selected while the effect is active: show it
            hidden.remove(selectedID)
        displayNode.SetSegmentVisibility(selectedID, True)
        for segmentID in segmentIDs(segmentationNode):
            if segmentID != selectedID and displayNode.GetSegmentVisibility(segmentID):
                displayNode.SetSegmentVisibility(segmentID, False)
                hidden.append(segmentID)
        self._fillIsolation = {"node": segmentationNode, "selected": selectedID, "hidden": hidden}
        if hidden:
            slicer.util.showStatusMessage(
                "Fill between slices works on the visible segments and cannot handle overlapping ones: only the "
                "selected segment is shown; the others come back when you leave the effect.", 8000)

    def _restoreFillIsolation(self):
        state = getattr(self, "_fillIsolation", None)
        self._fillIsolation = None
        if state is None or state["node"].GetScene() is None:
            return
        displayNode = state["node"].GetDisplayNode()
        segmentation = state["node"].GetSegmentation()
        if displayNode is None:
            return
        for segmentID in state["hidden"]:
            if segmentation.GetSegment(segmentID) is not None:
                displayNode.SetSegmentVisibility(segmentID, True)

    def _editorSourceVolume(self):
        editor = self.segmentEditorWidget
        return editor.sourceVolumeNode() if hasattr(editor, "sourceVolumeNode") else editor.masterVolumeNode()

    def _setEditorSourceVolume(self, volume):
        editor = self.segmentEditorWidget
        if hasattr(editor, "setSourceVolumeNode"):
            editor.setSourceVolumeNode(volume)
        else:
            editor.setMasterVolumeNode(volume)

    def _setEditorActive(self, active):
        editor = getattr(self, "segmentEditorWidget", None)
        if editor is None or active == self._editorShortcuts:
            return
        try:
            if active:
                editor.installKeyboardShortcuts()
                editor.setupViewObservations()   # effects act in the slice views (as the Segment Editor module does)
            else:
                editor.setActiveEffect(None)
                editor.uninstallKeyboardShortcuts()
                editor.removeViewObservations()
        except Exception as e:
            logging.warning(f"Taranis: Segment Editor shortcuts: {e}")
        self._editorShortcuts = active

    def openSegmentEditor(self, segmentID=None):
        """Select a segment in the embedded Segment Editor (Segmentation step)."""
        if self._step != W.STEP_SEGMENTATION:
            self.showStep(W.STEP_SEGMENTATION)
        self._syncEditor()
        self.editorBox.collapsed = False
        if segmentID:
            self.segmentEditorWidget.setCurrentSegmentID(segmentID)

    # -- Refresh --

    def _refreshSegmentation(self):
        case = self.controller.case
        segmentationNode = case.roleNode(R.ROLE_SEGMENTATION)
        if self.segmentationSelector.currentNode() is not segmentationNode:
            self.segmentationSelector.setCurrentNode(segmentationNode)
        try:
            self._syncEditor()
        except Exception as e:
            logging.warning(f"Taranis: could not update the Segment Editor: {e}")
        snapshot = self.controller.snapshot
        segments = snapshot.segments if snapshot else []
        self._refreshStructures(snapshot, segments)
        self._refreshAiRows(case)
        try:
            self._refreshEditingOptions()
        except Exception as e:
            logging.warning(f"Taranis: could not update the editing options: {e}")
        key = tuple((s.segmentID, s.name, s.role, s.empty, s.candidate, s.voxels) for s in segments)
        if key == self._segmentsKey and (not self._segLayoutShown or segmentationNode is self._segLayoutSegmentation):
            return
        self._segmentsKey = key
        self._style3D()
        selected = self._selectedSegmentID()
        self.segmentsTable.setRowCount(len(segments))
        segmentationNode = case.roleNode(R.ROLE_SEGMENTATION)
        for row, segment in enumerate(segments):
            nameItem = qt.QTableWidgetItem(segment.name)
            nameItem.setData(qt.Qt.UserRole, segment.segmentID)
            self.segmentsTable.setItem(row, 0, nameItem)
            combo = qt.QComboBox()
            combo.addItem("(no role)", "")
            for role in W.SEGMENT_ROLE_KEYS:
                combo.addItem(W.SEGMENT_ROLES[role][0], role)
            if segment.candidate:
                intended = self._candidateRole(segmentationNode, segment.segmentID)
                combo.setCurrentIndex(max(0, combo.findData(intended)))
                combo.setToolTip("Role the AI result gets when accepted.")
                combo.connect("currentIndexChanged(int)",
                              lambda index, segmentID=segment.segmentID, combo=combo: self.onCandidateRoleChanged(
                                  segmentID, combo.itemData(index)))
            else:
                combo.setCurrentIndex(max(0, combo.findData(segment.role)))
                combo.connect("currentIndexChanged(int)",
                              lambda index, segmentID=segment.segmentID, combo=combo: self.onSegmentRoleChanged(
                                  segmentID, combo.itemData(index)))
            self.segmentsTable.setCellWidget(row, 1, combo)
            volume = "empty" if segment.empty else (f"{segment.volumeML:.1f} mL" if segment.volumeML else "")
            self.segmentsTable.setItem(row, 2, qt.QTableWidgetItem(volume))
            if segment.candidate:
                actions = qt.QWidget()
                actionsLayout = qt.QHBoxLayout(actions)
                actionsLayout.setContentsMargins(2, 0, 2, 0)
                acceptButton = qt.QPushButton("Accept")
                acceptButton.connect("clicked()", lambda segmentID=segment.segmentID: self.onAcceptCandidate(segmentID))
                discardButton = qt.QPushButton("Discard")
                discardButton.connect("clicked()",
                                      lambda segmentID=segment.segmentID: self.onDiscardCandidate(segmentID))
                actionsLayout.addWidget(acceptButton)
                actionsLayout.addWidget(discardButton)
                self.segmentsTable.setCellWidget(row, 3, actions)
            else:
                self.segmentsTable.removeCellWidget(row, 3)
                self.segmentsTable.setItem(row, 3, qt.QTableWidgetItem(""))
            if segment.segmentID == selected:
                self.segmentsTable.selectRow(row)
        self._fitSegmentsTable()

    def _fitEditorHeight(self):
        """Natural height of the embedded Segment Editor (segment list + effect buttons + the options of the active
        effect) as its minimum height, so nothing in it is squeezed; the module panel scrolls instead."""
        editor = getattr(self, "segmentEditorWidget", None)
        if editor is None:
            return
        try:
            editor.setMinimumHeight(0)
            height = max(editor.sizeHint.height(), editor.minimumSizeHint.height())
            editor.setMinimumHeight(height)
            self._fitStack()
        except Exception as e:
            logging.debug(f"Taranis: Segment Editor height: {e}")

    def _fitSegmentsTable(self):
        """The segment table is as tall as its rows (no inner scrolling; the module panel scrolls instead)."""
        table = self.segmentsTable
        table.resizeRowsToContents()
        header = table.horizontalHeader()
        height = header.sizeHint.height()
        rows = table.rowCount
        height += sum(table.rowHeight(row) for row in range(rows)) if rows else table.verticalHeader().defaultSectionSize
        height += 2 * table.frameWidth + 2
        table.setMinimumHeight(height)
        table.setMaximumHeight(height)

    def _refreshStructures(self, snapshot, segments):
        """One short line per structure; what to do when it is missing is in the tooltip."""
        relative = snapshot is not None and snapshot.mode == R.MODE_RELATIVE
        segmentationNode = self.controller.case.roleNode(R.ROLE_SEGMENTATION)
        for role, label in self.structureLabels.items():
            found = [s for s in segments if s.role == role]
            candidates = [s for s in segments if s.candidate and
                          self._candidateRole(segmentationNode, s.segmentID) == role]
            if found:
                total = sum(s.volumeML or 0.0 for s in found)
                text = f"<span style='color:#16a34a'>✔</span> {len(found)}"
                if total:
                    text += f" · {total:.0f} mL" if total >= 10 else f" · {total:.1f} mL"
                if any(s.empty for s in found):
                    text += " <span style='color:#d97706'>· empty</span>"
            else:
                required = role == W.SEGMENT_LIVER or (role == W.SEGMENT_PERFUSED and relative)
                color = "#dc2626" if role == W.SEGMENT_LIVER else "#d97706"
                text = f"<span style='color:{color}'>missing</span>" if required else "–"
            if candidates:
                text += f" <span style='color:#b45309'>· {len(candidates)} AI to review</span>"
            label.setText(text)

    def _aiKey(self):
        return self.aiModelCombo.currentData or ""

    def _aiModelLabel(self, key):
        if key in TOTALSEG_KEYS:
            return "TotalSegmentator (CT with or without contrast, or MRI)"
        spec = ai.MODELS_BY_KEY[key]
        return "Taranis model (FDG PET)" if spec.inputKind == ai.INPUT_PET else "Taranis model (non-contrast CT)"

    def _aiInputSuits(self, key, volume):
        """Whether volume is a usable input of the model: FDG PET for the PET model, a CT (not MRI) for the
        Taranis CT models, a CT or MRI for TotalSegmentator."""
        if volume is None or not key:
            return False
        try:
            functional = R.isFunctional(volumeInfo(volume))
        except Exception:
            functional = False
        case = self.controller.case if self.controller.isActive else None
        if case is not None:
            for role, node in case.roleNodes().items():
                if node is volume and case.roleType(role):
                    functional = R.isFunctionalType(case.roleType(role))
                    break
        if key == "tumor_fdg":
            return functional
        if functional:
            return False
        return key in TOTALSEG_KEYS or not self._isMRI(volume)

    def _selectModelForInput(self):
        """An MRI input: the TotalSegmentator model (the Taranis models are trained on non-contrast CT / PET)."""
        volume = self.aiInputCombo.currentNode()
        if volume is None or self._aiKey() in TOTALSEG_KEYS or not self._isMRI(volume):
            return
        for index in range(self.aiModelCombo.count):
            if self.aiModelCombo.itemData(index) in TOTALSEG_KEYS:
                wasBlocked = self.aiModelCombo.blockSignals(True)
                self.aiModelCombo.setCurrentIndex(index)
                self.aiModelCombo.blockSignals(wasBlocked)
                return

    def onAiInputChanged(self, node=None):
        self._selectModelForInput()   # an MRI: TotalSegmentator (signals blocked: the input is kept)
        self._refreshAiPanel()

    def _aiDescription(self, key):
        return TOTALSEG_DESCRIPTIONS[key] if key in TOTALSEG_KEYS else ai.MODELS_BY_KEY[key].description

    def _fillAiModels(self, *args):
        keys = AI_STRUCTURES[max(0, self.aiStructureCombo.currentIndex)][2]
        self.aiModelCombo.blockSignals(True)
        self.aiModelCombo.clear()
        for key in keys:
            self.aiModelCombo.addItem(self._aiModelLabel(key), key)
        self.aiModelCombo.blockSignals(False)
        self._selectModelForInput()   # MRI input: TotalSegmentator rather than the CT model
        self.onAiModelChanged()

    def onAiModelChanged(self, *args):
        """A new model: the input image is kept when it suits the model, otherwise chosen again from the imaging
        roles (then an MRI input selects the MRI-capable model)."""
        case = self.controller.case if self.controller.isActive else None
        key = self._aiKey()
        if case is not None and not self._aiInputSuits(key, self.aiInputCombo.currentNode()):
            default = self._defaultAiInput(case, key)
            if default is not None:
                self.aiInputCombo.setCurrentNode(default)
        self._refreshAiPanel()

    def _refreshAiRows(self, case):
        rolesKey = tuple((role, node.GetID() if node else "") for role, node in sorted(case.roleNodes().items()))
        if rolesKey != self._aiDefaultsKey:
            self._aiDefaultsKey = rolesKey
            default = self._defaultAiInput(case, self._aiKey())
            if default is not None:
                self.aiInputCombo.setCurrentNode(default)   # onAiInputChanged: MRI -> TotalSegmentator model
        self._refreshAiPanel()

    def _refreshAiPanel(self):
        """Buttons, ROI state (red: needed, green: placed) and the grey model information of the chosen model."""
        key = self._aiKey()
        if not key:
            return
        needsRoi = False
        roiPlaced = False
        totalSeg = key in TOTALSEG_KEYS
        if hasattr(self, "aiQualityCombo"):
            self.aiQualityLabel.visible = self.aiQualityCombo.visible = totalSeg
            if totalSeg:
                volume = self.aiInputCombo.currentNode()
                supported = ai.totalSegmentatorSupportsQuality(TOTALSEG_KEYS[key], volume is not None
                                                                and self._isMRI(volume))
                self.aiQualityCombo.enabled = supported and self.aiQualityCombo.count > 1
                self.aiQualityLabel.setToolTip("" if supported else "This task has only the full quality model.")
        if totalSeg:
            available = ai.totalSegmentatorAvailable()
            self.aiDownloadButton.visible = False
            self.aiRunButton.enabled = available
            state = ("TotalSegmentator installed (the first run of a task downloads its weights)." if available
                     else "Install the TotalSegmentator extension (Extensions Manager).")
            self.aiInfoLabel.setToolTip("")
        else:
            spec = ai.MODELS_BY_KEY[key]
            missingPackage = ai.missingPackage()
            path = ai.findModel(spec)
            self.aiDownloadButton.visible = path is None
            self.aiRunButton.enabled = path is not None and missingPackage is None
            if missingPackage:
                state = f"Python package '{missingPackage}' missing (PyTorch extension / MONAI)."
            elif path is None:
                state = f"{spec.fileName} not found: download it or set the AI models folder (Home)."
            else:
                state = f"Model {spec.fileName} found."
            self.aiInfoLabel.setToolTip(path or "")
            needsRoi = bool(spec.roiSizeMM)
            roiPlaced = needsRoi and ai.modelRoi(spec) is not None
        self.aiRoiButton.visible = needsRoi
        self.aiRoiLabel.visible = needsRoi
        if needsRoi:
            self.aiRoiLabel.text = ("<span style='color:#16a34a'>✔ ROI placed</span>" if roiPlaced else
                                    "<span style='color:#dc2626'>ROI needed: press ROI and cover the whole organ"
                                    "</span>")
        self.aiInfoLabel.text = f"{self._aiDescription(key)}\n{state}"

    def _defaultAiInput(self, case, key):
        def ofType(roles, wanted):
            for role in roles:
                node = case.roleNode(role)
                if node is not None and case.roleType(role) in wanted:
                    return node
            return None
        anatomical = [R.ROLE_DOSIMETRY_ANATOMY, R.ROLE_REFERENCE, R.ROLE_METABOLIC_ANATOMY]
        if key == "tumor_fdg":
            return case.roleNode(R.ROLE_METABOLIC)
        if key in TOTALSEG_KEYS:
            return ofType([R.ROLE_REFERENCE] + anatomical, (R.TYPE_CT, R.TYPE_MRI))
        # Taranis CT model: a CT; with only an MRI the MRI is offered and the model switches to TotalSegmentator
        return ofType(anatomical, (R.TYPE_CT,)) or ofType([R.ROLE_REFERENCE] + anatomical, (R.TYPE_MRI,))

    def _candidateRole(self, segmentationNode, segmentID):
        if segmentationNode is None:
            return ""
        segment = segmentationNode.GetSegmentation().GetSegment(segmentID)
        if segment is None:
            return ""
        role = ai.candidateRole(segment)
        return role or W.guessSegmentRole(CANDIDATE_SUFFIX.sub("", segment.GetName()))

    def _selectedSegmentID(self):
        rows = self.segmentsTable.selectionModel().selectedRows()
        if not rows:
            return None
        item = self.segmentsTable.item(rows[0].row(), 0)
        return item.data(qt.Qt.UserRole) if item is not None else None

    # -- Segment actions --

    def onSegmentsTableSelection(self):
        segmentID = self._selectedSegmentID()
        if segmentID and not self._updating:
            try:
                self.segmentEditorWidget.setCurrentSegmentID(segmentID)
            except Exception:
                pass

    def onSegmentationChanged(self, node):
        if not self._updating and self.controller.isActive:
            self.controller.case.setRoleNode(R.ROLE_SEGMENTATION, node)
            persistSegmentRoles(node)

    def onCreateSegmentation(self):
        case = self.controller.case
        primary = case.primaryVolume()
        if primary is None:
            slicer.util.errorDisplay("Assign the images in the Data step first.")
            return None
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{case.name} segmentation")
        node.CreateDefaultDisplayNodes()
        node.SetReferenceImageGeometryParameterFromVolumeNode(primary)
        # voxel size of the primary image, extent of all case images (e.g. lungs on a SPECT/CT above a liver MRI)
        segtools.extendSegmentationGeometry(node, primary, segtools.caseVolumes(case))
        case.setRoleNode(R.ROLE_SEGMENTATION, node)
        return node

    def _caseSegmentation(self, create=True):
        node = self.controller.case.roleNode(R.ROLE_SEGMENTATION)
        if node is None and create:
            node = self.onCreateSegmentation()
        return node

    def onAddSegment(self, role):
        segmentationNode = self._caseSegmentation()
        if segmentationNode is None:
            return
        baseName = W.SEGMENT_ROLES[role][1]
        if role in (W.SEGMENT_PERFUSED, W.SEGMENT_TUMOR, W.SEGMENT_OTHER):
            name = segtools.numberedName(segmentationNode, baseName)
        else:
            name = segtools.uniqueName(segmentationNode, baseName)
        segmentID = segmentationNode.GetSegmentation().AddEmptySegment("", name, W.SEGMENT_ROLES[role][2])
        segtools.ownLayer(segmentationNode, segmentID)   # else the first stroke carves it out of the whole liver
        setSegmentRole(segmentationNode, segmentID, role)
        self.openSegmentEditor(segmentID)

    def onSegmentRoleChanged(self, segmentID, role):
        if self._updating:
            return
        segmentationNode = self.controller.case.roleNode(R.ROLE_SEGMENTATION)
        if segmentationNode is not None:
            setSegmentRole(segmentationNode, segmentID, role or "")

    def onCandidateRoleChanged(self, segmentID, role):
        if self._updating:
            return
        segmentationNode = self.controller.case.roleNode(R.ROLE_SEGMENTATION)
        segment = segmentationNode.GetSegmentation().GetSegment(segmentID) if segmentationNode else None
        if segment is not None:
            segment.SetTag(ai.CANDIDATE_TAG, role or "1")

    def onAcceptCandidate(self, segmentID):
        segmentationNode = self.controller.case.roleNode(R.ROLE_SEGMENTATION)
        segment = segmentationNode.GetSegmentation().GetSegment(segmentID) if segmentationNode else None
        if segment is None:
            return
        role = self._candidateRole(segmentationNode, segmentID)
        existing = [i for i in segmentIDs(segmentationNode)
                    if i != segmentID and role in (W.SEGMENT_LIVER, W.SEGMENT_LUNGS)
                    and segmentRole(segmentationNode, i) == role]
        if existing:
            names = ", ".join(f"'{segmentationNode.GetSegmentation().GetSegment(i).GetName()}'" for i in existing)
            box = qt.QMessageBox(slicer.util.mainWindow())
            box.setWindowTitle("Accept AI result")
            box.setText(f"There is already a {W.SEGMENT_ROLES[role][0].lower()} segment: {names}.\n\n"
                        "Replace it with the AI result, or keep both?")
            replaceButton = box.addButton("Replace", qt.QMessageBox.AcceptRole)
            keepButton = box.addButton("Keep both", qt.QMessageBox.NoRole)
            box.addButton(qt.QMessageBox.Cancel)
            box.exec_()
            clicked = box.clickedButton()
            if clicked is replaceButton:
                for i in existing:
                    segmentationNode.GetSegmentation().RemoveSegment(i)
            elif clicked is not keepButton:
                return
        baseName = CANDIDATE_SUFFIX.sub("", segment.GetName()).strip() or (
            W.SEGMENT_ROLES[role][1] if role in W.SEGMENT_ROLES else "Segment")
        segment.SetName(baseName + "__accepting")  # so the new name can be the base name itself
        name = segtools.uniqueName(segmentationNode, baseName)
        ai.acceptCandidate(segmentationNode, segmentID, name, role)
        if role in (W.SEGMENT_LUNGS, W.SEGMENT_LIVER):
            try:
                with self._grid() as grid:
                    removed = segtools.removeLiverFromLungs(grid)
                if removed:
                    self.toolStatus.text = (f"{removed:.1f} mL shared by the lungs and the whole liver removed from "
                                            "the lungs.")
            except Exception as e:
                logging.warning(f"Taranis: could not separate the lungs from the liver: {e}")
        if role in (W.SEGMENT_TUMOR, W.SEGMENT_VIABLE):
            self.toolStatus.text = (f"'{name}' accepted. Use the Islands effect of the Segment Editor to report "
                                    "every lesion separately, and 'Normal liver = liver − tumours'.")
        self.aiStatus.text = (f"'{name}' accepted. It is now an ordinary segment: edit it freely in the Segment "
                              "Editor below.")
        self._showReferenceBackground()
        try:
            self.segmentEditorWidget.setCurrentSegmentID(segmentID)   # ready to be edited
        except Exception:
            pass

    def onDiscardCandidate(self, segmentID):
        segmentationNode = self.controller.case.roleNode(R.ROLE_SEGMENTATION)
        if segmentationNode is not None:
            segmentationNode.GetSegmentation().RemoveSegment(segmentID)
        self._showReferenceBackground()

    def _showReferenceBackground(self):
        """Back to the case's reference (primary) image in the segmentation layout after an AI result."""
        if self._segLayoutShown:
            V.showBackground(self.controller.case.primaryVolume())

    # -- AI --

    def onDownloadModel(self, key):
        spec = ai.MODELS_BY_KEY[key]
        with self._busy(self.aiStatus, f"Downloading {spec.fileName} …"):
            path = ai.downloadModel(spec)
            self.aiStatus.text = f"Downloaded to {path}."
        self._aiDefaultsKey = None
        self._refresh()

    def onInstallMonai(self):
        missing = ai.missingPackage()
        if missing is None:
            slicer.util.infoDisplay("PyTorch, MONAI and einops are already installed.", windowTitle="AI packages")
            return
        text = ("Install the MONAI and einops Python packages into Slicer's Python?\n\n"
                "PyTorch is not changed (the packages are installed without dependencies).")
        if missing == "torch":
            text += ("\n\nPyTorch is not installed yet: install it with the PyTorch Utils module as well, "
                     "otherwise AI segmentation will still not run.")
        if not slicer.util.confirmOkCancelDisplay(text, windowTitle="Install MONAI"):
            return
        try:
            with slicer.util.WaitCursor():
                slicer.util.pip_install(["monai", "einops", "--no-deps"])
        except Exception as error:
            slicer.util.errorDisplay(f"Installation of MONAI / einops failed: {error}")
            return
        importlib.invalidate_caches()
        self._refresh()
        if slicer.util.confirmYesNoDisplay("MONAI and einops are installed.\n\nRestart Slicer now so that they "
                                           "are loaded cleanly? (Save your scene first.)",
                                           windowTitle="Restart Slicer"):
            slicer.util.restart()

    def onOpenDependencyModule(self, moduleName, extensionName):
        if moduleAvailable(moduleName):
            slicer.util.selectModule(moduleName)
            return
        text = (f"The {moduleName} module is not available.\n\nInstall the '{extensionName}' extension from the "
                "Extensions Manager, then restart Slicer.")
        if slicer.util.confirmOkCancelDisplay(text + "\n\nOpen the Extensions Manager now?",
                                              windowTitle=f"{extensionName} extension required"):
            try:
                slicer.app.openExtensionsManagerDialog()
            except Exception as e:
                logging.warning(f"Taranis: could not open the Extensions Manager: {e}")

    def onShowModelRoi(self, key):
        spec = ai.MODELS_BY_KEY[key]
        roi = ai.modelRoi(spec, create=True, volumeNode=self.aiInputCombo.currentNode())
        roi.GetDisplayNode().SetVisibility(True)
        V.showBackground(self.aiInputCombo.currentNode())   # place the ROI on the model's input image
        center = [0.0] * 3
        roi.GetCenter(center)
        slicer.modules.markups.logic().JumpSlicesToLocation(center[0], center[1], center[2], True)
        self.aiStatus.text = (f"Adjust the ROI '{roi.GetName()}' so that it covers the whole "
                              f"{spec.segmentName.lower()} in all three views, then Run.")
        self._refresh()

    def onRunAi(self, key):
        case = self.controller.case
        if not key:
            return
        volume = self.aiInputCombo.currentNode()
        if volume is None:
            slicer.util.errorDisplay("Select the input image.")
            return
        segmentationNode = self._caseSegmentation()
        if segmentationNode is None:
            return
        forceCPU = self.aiCpuCheck.checked
        views = self._saveViews()
        with self._busy(self.aiStatus, f"Running on '{volume.GetName()}' … (this can take a few minutes)"):
            if key in TOTALSEG_KEYS:
                structure = TOTALSEG_KEYS[key]
                isMRI = self._isMRI(volume)
                quality = self.aiQualityCombo.currentData or ai.TOTALSEG_QUALITY_FULL
                labelmap, message = ai.runTotalSegmentator(volume, structure, isMRI, forceCPU, quality)
                name = "Tumors" if structure == W.SEGMENT_TUMOR else W.SEGMENT_ROLES[structure][1]
                role = structure
                if labelmap is None:
                    self._restoreViews(views)
                    self.aiStatus.text = message
                    return
            else:
                spec = ai.MODELS_BY_KEY[key]
                liverID = None
                if spec.maskWithLiver:
                    livers = [i for i in segmentIDs(segmentationNode)
                              if segmentRole(segmentationNode, i) == W.SEGMENT_LIVER]
                    if len(livers) != 1:
                        raise ValueError("The tumour model needs exactly one accepted whole-liver segment.")
                    liverID = livers[0]
                scale, unitsNote = 1.0, ""
                if spec.inputKind == ai.INPUT_PET:
                    scale, unitsNote = ai.suvScale(volume)
                roi = ai.modelRoi(spec) if spec.roiSizeMM else None
                if spec.roiSizeMM and roi is None:
                    self.onShowModelRoi(key)
                    return
                labelmap, message = ai.runModel(spec, volume, segmentationNode, liverID, roi, scale, forceCPU)
                if roi is not None and roi.GetDisplayNode():
                    roi.GetDisplayNode().SetVisibility(False)   # the box would hide the result
                if unitsNote:
                    message += " " + unitsNote
                name, role = spec.segmentName, spec.role
            self._restoreViews(views)   # temporary volumes may have replaced the displayed images
            # the segmentation's geometry must cover the result, or the import crops it (e.g. lungs vs liver MRI)
            segtools.extendSegmentationGeometry(segmentationNode, case.primaryVolume(),
                                                segtools.caseVolumes(case) + [labelmap])
            segmentID = ai.importCandidate(segmentationNode, labelmap, name, role)
            if segmentID is None:
                self.aiStatus.text = message + " No candidate added."
            else:
                self.aiStatus.text = (message + " Review the yellow candidate, then accept or discard it in the "
                                      "segment table; once accepted you can edit it freely in the Segment Editor "
                                      "below.")
                self.openSegmentEditor(segmentID)

    def onAnatomyWindow(self, preset):
        volume = self.controller.case.primaryVolume()
        if volume is None:
            slicer.util.errorDisplay("Assign the images in the Data step first.")
            return
        try:
            V.applyAnatomyWindow(volume, preset)
        except Exception as e:
            slicer.util.errorDisplay(f"Could not set the window: {e}")

    def onFunctionalWindow(self, percent):
        volume = self.controller.case.roleNode(R.ROLE_DOSIMETRY)
        if volume is None:
            slicer.util.errorDisplay("Assign the dosimetry image in the Data step first.")
            return
        try:
            V.applyFunctionalWindow(volume, percent)
        except Exception as e:
            slicer.util.errorDisplay(f"Could not set the window: {e}")

    def _isMRI(self, volume):
        case = self.controller.case if self.controller.isActive else None
        for role, node in (case.roleNodes().items() if case is not None else ()):
            if node is volume and case.roleType(role) in (R.TYPE_CT, R.TYPE_MRI):
                return case.roleType(role) == R.TYPE_MRI
        return R.guessModality(volumeInfo(volume)) == "MR"

    @staticmethod
    def _saveViews():
        return {node.GetID(): (node.GetBackgroundVolumeID(), node.GetForegroundVolumeID(), node.GetForegroundOpacity())
                for node in slicer.util.getNodesByClass("vtkMRMLSliceCompositeNode")}

    @staticmethod
    def _restoreViews(views):
        for nodeID, (background, foreground, opacity) in views.items():
            node = slicer.mrmlScene.GetNodeByID(nodeID)
            if node is None:
                continue
            node.SetBackgroundVolumeID(background if background and slicer.mrmlScene.GetNodeByID(background) else None)
            node.SetForegroundVolumeID(foreground if foreground and slicer.mrmlScene.GetNodeByID(foreground) else None)
            node.SetForegroundOpacity(opacity)

    # -- Tools --

    def _grid(self):
        """Primary-image voxel grid covering the segmentation (tight: every tool works inside existing segments;
        falls back to the grid extended to all case images and segments). Use with 'with'."""
        case = self.controller.case
        return segtools.SegmentGrid(case.roleNode(R.ROLE_SEGMENTATION), case.primaryVolume(),
                                    segtools.caseVolumes(case), tight=True)

    def runSegmentTool(self, function, *args, check=True):
        with self._busy(self.toolStatus, "Working …"), self._grid() as grid:
            result = function(grid, *args)
            message = result[1] if isinstance(result, tuple) else result
            if check:
                issues = self._checkGeometry(grid)
                message += f" Geometry check: {len(issues)} finding(s)." if issues else " Geometry check: no findings."
            self.toolStatus.text = message
            return result

    def onPerfusedFromUptake(self):
        case = self.controller.case
        uptake = segtools.uptakeVolume(case)
        if uptake is None:
            slicer.util.errorDisplay("Assign the dosimetry image in the Data step first.")
            return
        percent = self.perfusedPercentSpin.value
        setSetting(SETTING_PERFUSED_PERCENT, percent)
        result = self.runSegmentTool(segtools.perfusedFromUptake, uptake, percent, check=False)
        if result:
            self.openSegmentEditor(result[0])

    def onCheckGeometry(self):
        with self._busy(self.toolStatus, "Checking …"):
            with self._grid() as grid:
                issues = self._checkGeometry(grid)
            if not issues:
                self.toolStatus.text = "Geometry check: no overlaps, nothing outside the liver, volumes plausible."
            else:
                self.toolStatus.text = "Geometry check:<br>" + "<br>".join(
                    f"• {text}" for severity, text in issues)

    def _checkGeometry(self, grid):
        case = self.controller.case
        issues = segtools.geometryCheck(grid, case.mode, segtools.ctImages(case))
        segtools.storeGeometryCheck(self.controller.case, grid.node, issues)
        return issues

    # -- Busy helper --

    @contextlib.contextmanager
    def _busy(self, statusLabel, text):
        statusLabel.text = text
        slicer.app.setOverrideCursor(qt.Qt.WaitCursor)
        slicer.app.processEvents()
        try:
            yield
        except Exception as e:
            logging.exception(f"Taranis: {e}")
            statusLabel.text = f"<span style='color:#dc2626'>{e}</span>"
            slicer.app.restoreOverrideCursor()
            slicer.util.errorDisplay(str(e))
            return
        slicer.app.restoreOverrideCursor()

    # =============================================================================================================
    # 4. CBCT territory planning
    # =============================================================================================================

    def _buildPlanningPage(self, layout):
        self.planningLabel = styledLabel()
        self.planningLabel.setTextFormat(qt.Qt.RichText)
        layout.addWidget(self.planningLabel)
        self.planningTable = qt.QTableWidget(0, 3)
        self.planningTable.setHorizontalHeaderLabels(["Tip", "Territory", "Tumours covered"])
        self.planningTable.verticalHeader().visible = False
        self.planningTable.horizontalHeader().setStretchLastSection(True)
        self.planningTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.planningTable.setMaximumHeight(140)
        layout.addWidget(self.planningTable)
        self.openPlanningButton = qt.QPushButton("Open CBCT planning")
        self.openPlanningButton.setStyleSheet("font-weight: bold; padding: 6px;")
        self.openPlanningButton.setToolTip("Arterial tree, planned catheter tips, predicted territories, feeder "
                                           "finder and perfused volume from CBCT enhancement, with the CBCT and the "
                                           "segmentation of the case filled in.")
        self.openPlanningButton.connect("clicked()", self.onOpenPlanning)
        layout.addWidget(self.openPlanningButton)
        self.skipPlanningCheckBox = qt.QCheckBox("Skip planning (no CBCT territory needed)")
        self.skipPlanningCheckBox.connect("toggled(bool)", self.onSkipPlanningToggled)
        layout.addWidget(self.skipPlanningCheckBox)
        layout.addWidget(smallGray(
            "Predicted territories arrive as yellow perfused-volume candidates in the case segmentation: review them "
            "and accept them in the Segmentation step, then use them as perfused volumes in patient-relative "
            "dosimetry. The prediction follows the visible arterial tree only (no flow model): compare it with the "
            "angiography and the MAA uptake."))

    def _refreshPlanning(self):
        case = self.controller.case
        snapshot = self.controller.snapshot
        cbct = case.roleNode(R.ROLE_CBCT) or case.roleNode(R.ROLE_CBCT_PARENCHYMAL)
        self.skipPlanningCheckBox.checked = case.flag(P_PLANNING_SKIPPED)
        self.openPlanningButton.enabled = cbct is not None
        self.skipPlanningCheckBox.enabled = cbct is not None
        if cbct is None:
            self.planningLabel.text = ("No CBCT in this case: planning is not needed. Assign a CBCT (arterial phase, "
                                       "from catheter angiography) in the Data step to predict the territory of a "
                                       "planned catheter position.")
            self.planningTable.setRowCount(0)
            self.planningTable.visible = False
            return
        results = snapshot.planningResults if snapshot is not None else None
        lines = [f"CBCT: <b>{cbct.GetName()}</b>"]
        if snapshot is not None:
            lines.append(f"Injection point: {'placed' if snapshot.planningHasInjection else 'not placed'} &middot; "
                         f"arterial tree: {'extracted' if snapshot.planningHasTree else 'not extracted'} &middot; "
                         f"planned tips: {snapshot.planningTips}")
        if results and results.get("maa"):
            maa = results["maa"]
            lines.append(f"MAA comparison: Dice {maa['dice']:.2f}, {100 * maa['countsFraction']:.0f}% of the liver "
                         "counts inside the territories.")
        self.planningLabel.text = "<br>".join(lines)
        positions = [p for p in (results or {}).get("positions", [])]
        self.planningTable.visible = bool(positions)
        self.planningTable.setRowCount(len(positions))
        for row, position in enumerate(positions):
            territory = (f"{position['territoryML']:.0f} mL" if position.get("territoryML") is not None
                         else "not on the tree")
            tumours = ", ".join(f"{name} {percent:.0f}%" for name, percent in position.get("tumours", []))
            for column, text in enumerate((position.get("label", ""), territory, tumours or "–")):
                self.planningTable.setItem(row, column, qt.QTableWidgetItem(text))
        self.planningTable.resizeColumnToContents(0)
        self.planningTable.resizeColumnToContents(1)

    def onOpenPlanning(self):
        widget = moduleWidget(PLANNING_MODULE)
        if widget is not None and hasattr(widget, "enter"):
            try:
                widget.onShowLayout()
            except Exception as e:
                logging.warning(f"Taranis: could not show the planning layout: {e}")

    def onSkipPlanningToggled(self, checked):
        if not self._updating and self.controller.isActive:
            self.controller.case.setFlag(P_PLANNING_SKIPPED, checked)

    # =============================================================================================================
    # 5. Lung shunt fraction
    # =============================================================================================================

    def _buildLsfPage(self, layout):
        self.lsfValueLabel = styledLabel("", "font-size: 14px;")
        self.lsfValueLabel.setTextFormat(qt.Qt.RichText)
        layout.addWidget(self.lsfValueLabel)

        # -- Calculate from the case --
        imageBox = ctk.ctkCollapsibleButton()
        imageBox.text = "Lung shunt fraction"
        imageLayout = qt.QVBoxLayout(imageBox)
        imageLayout.addWidget(smallGray("Counts of the dosimetry image (MAA SPECT) in the lung segment(s) and the "
                                        "whole liver of the case segmentation: LSF = lungs / (lungs + liver). "
                                        "Voxels claimed by both are counted for the liver."))
        self.lsfInputsLabel = styledLabel()
        self.lsfInputsLabel.setTextFormat(qt.Qt.RichText)
        imageLayout.addWidget(self.lsfInputsLabel)
        row = qt.QHBoxLayout()
        self.lsfCalculateButton = qt.QPushButton("Calculate LSF")
        self.lsfCalculateButton.setToolTip("Count the dosimetry image in the lungs and the whole liver.")
        self.lsfCalculateButton.connect("clicked()", self.onCalculateLsf)
        self.lsfClipCheck = qt.QCheckBox("Negative voxel values = 0")
        self.lsfClipCheck.checked = True
        row.addWidget(self.lsfCalculateButton)
        row.addWidget(self.lsfClipCheck)
        row.addStretch(1)
        imageLayout.addLayout(row)
        self.lsfResultsTable = qt.QTableWidget(0, 2)
        self.lsfResultsTable.horizontalHeader().visible = False
        self.lsfResultsTable.verticalHeader().visible = False
        self.lsfResultsTable.horizontalHeader().setStretchLastSection(True)
        self.lsfResultsTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.lsfResultsTable.visible = False
        imageLayout.addWidget(self.lsfResultsTable)
        self.lsfResultNotes = styledLabel()
        self.lsfResultNotes.setTextFormat(qt.Qt.RichText)
        imageLayout.addWidget(self.lsfResultNotes)
        # one value for both: the calculation fills it in, or the user types it (other software, planar, ...)
        valueRow = qt.QHBoxLayout()
        valueRow.addWidget(qt.QLabel("LSF:"))
        self.lsfSpinBox = qt.QDoubleSpinBox()
        self.lsfSpinBox.setRange(0.0, 100.0)
        self.lsfSpinBox.setDecimals(2)
        self.lsfSpinBox.setSuffix(" %")
        self.lsfSpinBox.setToolTip("Filled in by 'Calculate LSF'; you can also type a value (e.g. from planar "
                                   "scintigraphy or other software) and choose its source.")
        valueRow.addWidget(self.lsfSpinBox)
        self.lsfSourceCombo = qt.QComboBox()
        self.lsfSourceCombo.addItem("Calculated from this image", LSF_SOURCE_IMAGE)
        for source in LSF_SOURCES:
            self.lsfSourceCombo.addItem(source, source)
        self.lsfSourceCombo.setToolTip("Where the value comes from (stored with the LSF and printed in the report).")
        valueRow.addWidget(self.lsfSourceCombo, 1)
        self.lsfUseResultButton = qt.QPushButton("Use this LSF")
        self.lsfUseResultButton.setToolTip("Store this LSF (with the lung mass below) in the case.")
        self.lsfUseResultButton.connect("clicked()", self.onUseLsf)
        valueRow.addWidget(self.lsfUseResultButton)
        imageLayout.addLayout(valueRow)
        layout.addWidget(imageBox)

        # -- Lung mass and lung dose --
        doseBox = ctk.ctkCollapsibleButton()
        doseBox.text = "Lung mass and lung dose"
        doseLayout = qt.QFormLayout(doseBox)
        massRow = qt.QHBoxLayout()
        self.lungMassSpinBox = qt.QDoubleSpinBox()
        self.lungMassSpinBox.setRange(100.0, 5000.0)
        self.lungMassSpinBox.setDecimals(0)
        self.lungMassSpinBox.setSuffix(" g")
        self.lungMassSpinBox.value = L.DEFAULT_LUNG_MASS_G
        self.lungMassSpinBox.setToolTip("Lung mass used for the lung dose (default 1000 g).")
        self.lungMassSpinBox.connect("editingFinished()", self.onLungMassEdited)
        estimateButton = qt.QPushButton("Estimate from CT")
        estimateButton.setToolTip("Lung mass from the CT numbers inside the lung segment: density = (HU + 1000) / "
                                  "1000 g/mL (CT densitovolumetry, Kao et al., EJNMMI Res 2014). Needs the whole "
                                  "lungs inside the CT.")
        estimateButton.connect("clicked()", self.onEstimateLungMass)
        massRow.addWidget(self.lungMassSpinBox, 1)
        massRow.addWidget(estimateButton)
        doseLayout.addRow("Lung mass:", massRow)
        self.lungMassNote = smallGray()
        doseLayout.addRow(self.lungMassNote)
        citation = smallGray(L.LUNG_MASS_METHOD_HTML)
        citation.setTextFormat(qt.Qt.RichText)
        citation.setOpenExternalLinks(True)
        doseLayout.addRow(citation)
        self.activitySpinBox = qt.QDoubleSpinBox()
        self.activitySpinBox.setRange(0.0, 20.0)
        self.activitySpinBox.setDecimals(2)
        self.activitySpinBox.setSingleStep(0.1)
        self.activitySpinBox.setSuffix(" GBq")
        self.activitySpinBox.setSpecialValueText("not known")
        self.activitySpinBox.setToolTip("Planned (pre-therapy) or administered Y-90 activity, for the lung dose.")
        self.activitySpinBox.connect("editingFinished()", self.onActivityEdited)
        doseLayout.addRow("Y-90 activity:", self.activitySpinBox)
        self.lungDoseLabel = styledLabel()
        self.lungDoseLabel.setTextFormat(qt.Qt.RichText)
        doseLayout.addRow("Lung dose:", self.lungDoseLabel)
        layout.addWidget(doseBox)


        # -- LSF calculator module (advanced) --
        calculatorBox = ctk.ctkCollapsibleButton()
        calculatorBox.text = "LSF calculator module"
        calculatorBox.collapsed = True
        calculatorLayout = qt.QVBoxLayout(calculatorBox)
        calculatorLayout.addWidget(smallGray("The stand-alone LSF calculator (its own layout with a SPECT MIP), "
                                             "filled with the case images and segmentation."))
        row = qt.QHBoxLayout()
        openButton = qt.QPushButton("Open LSF calculator")
        openButton.connect("clicked()", self.onOpenLsfCalculator)
        takeButton = qt.QPushButton("Use the calculator's result")
        takeButton.setToolTip("Take the accepted LSF of the LSF calculator into the case.")
        takeButton.connect("clicked()", self.onTakeLsfFromCalculator)
        row.addWidget(openButton)
        row.addWidget(takeButton)
        calculatorLayout.addLayout(row)
        layout.addWidget(calculatorBox)

        row = qt.QHBoxLayout()
        self.skipLsfButton = qt.QPushButton("Skip this step")
        self.skipLsfButton.connect("clicked()", self.onSkipLsf)
        clearButton = qt.QPushButton("Clear LSF")
        clearButton.connect("clicked()", self.onClearLsf)
        row.addWidget(self.skipLsfButton)
        row.addWidget(clearButton)
        layout.addLayout(row)
        self._lsfResult = None
        self._lsfResultKey = None

    def _refreshLsf(self):
        case = self.controller.case
        snapshot = self.controller.snapshot
        caseKey = (case.node.GetID() if case.node is not None else "", case.param("Created"))
        if caseKey != getattr(self, "_lsfCaseKey", None):
            self._lsfCaseKey = caseKey
            self._resetLsfWidgets()
        value = case.lsfValue()
        if value != getattr(self, "_lsfShownValue", None):   # only when the stored LSF changes (keeps typed values)
            self._lsfShownValue = value
            if value is not None and self._lsfResult is None:
                self.lsfSpinBox.value = value
        segments = snapshot.segments if snapshot else []
        value = case.lsfValue()
        if case.mode == R.MODE_ABSOLUTE:
            self.lsfValueLabel.text = "Not used in absolute mode (the lung activity is measured in the image)."
        elif value is not None:
            mass = case.lungMassG()
            massText = f", lung mass {mass:.0f} g" if mass else ""
            outdated = " <span style='color:#b45309'>(outdated: calculate again)</span>" if (
                snapshot is not None and snapshot.lsfOutdated) else ""
            self.lsfValueLabel.text = (f"LSF: <b>{value:.2f} %</b> ({case.param('LSF.Source') or 'unknown source'}"
                                       f"{massText}){outdated}")
        elif case.flag(P_LSF_SKIPPED):
            self.lsfValueLabel.text = "Skipped."
        else:
            self.lsfValueLabel.text = "No LSF yet."
        self.skipLsfButton.enabled = value is None and not case.flag(P_LSF_SKIPPED)

        image, segmentationNode, lungs, liver, message = L.caseInputs(case, segments)
        byID = {s.segmentID: s for s in segments}
        lines = []
        if image is not None:
            imageType = R.TYPE_LABELS.get(case.roleType(R.ROLE_DOSIMETRY), "type not set")
            lines.append(f"Dosimetry image: <b>{image.GetName()}</b> ({imageType})")
        if lungs:
            volume = sum(byID[i].volumeML or 0.0 for i in lungs)
            lines.append("Lungs: " + ", ".join(f"'{byID[i].name}'" for i in lungs) + f" ({volume:.0f} mL)")
        if liver:
            lines.append(f"Whole liver: '{byID[liver].name}' ({(byID[liver].volumeML or 0.0):.0f} mL)")
        if message:
            lines.append(f"<span style='color:#b45309'>{message}</span>")
        self.lsfInputsLabel.text = "<br>".join(lines)
        self.lsfCalculateButton.enabled = not message and case.mode != R.MODE_ABSOLUTE
        # a calculation shown but not used becomes stale when the inputs change
        if self._lsfResult is not None and self._lsfResultKey != L.inputsKey(segments, image.GetID() if image else ""):
            self._showLsfResult(None)
            self.lsfResultNotes.text = "The inputs changed: calculate again."

        if not self.lungMassSpinBox.hasFocus():
            self.lungMassSpinBox.value = case.lungMassG() or self.lungMassSpinBox.value
        if not self.activitySpinBox.hasFocus():
            self.activitySpinBox.value = case.plannedActivityGBq() or 0.0
        self._refreshLungDose()

    def _refreshLungDose(self):
        case = self.controller.case
        lsfValue = case.lsfValue()
        if lsfValue is None and self._lsfResult is not None:
            lsfValue = self._lsfResult["lsfPercent"]
        mass = self.lungMassSpinBox.value
        if lsfValue is None:
            self.lungDoseLabel.text = "needs the LSF"
            return
        factor = case.conversionFactor()
        perGBq = L.lungDosePerGBq(lsfValue, mass, factor)
        activity = self.activitySpinBox.value
        if activity <= 0:
            self.lungDoseLabel.text = f"{perGBq:.1f} Gy per GBq (LSF {lsfValue:.2f} %, {mass:.0f} g)"
            return
        dose = L.lungDoseGy(activity, lsfValue, mass, factor)
        color = ("#dc2626" if dose > L.LUNG_DOSE_CUMULATIVE_LIMIT_GY else
                 "#d97706" if dose > L.LUNG_DOSE_SESSION_LIMIT_GY else "#16a34a")
        self.lungDoseLabel.text = (f"<b style='color:{color}'>{dose:.1f} Gy</b> ({perGBq:.1f} Gy/GBq; limits commonly "
                                   f"{L.LUNG_DOSE_SESSION_LIMIT_GY:g} Gy per session, "
                                   f"{L.LUNG_DOSE_CUMULATIVE_LIMIT_GY:g} Gy cumulative)")

    def _showLsfResult(self, result):
        self._lsfResult = result
        self.lsfResultsTable.visible = result is not None
        if result is None:
            self.lsfResultsTable.setRowCount(0)
            self.lsfResultNotes.text = ""
            self._refreshLungDose()
            return
        rows = [("Lung shunt fraction", f"{result['lsfPercent']:.2f} %"),
                ("Lung counts", f"{result['lungCounts']:.6g}"),
                ("Liver counts", f"{result['liverCounts']:.6g}"),
                ("Lungs on the image grid", f"{result['lungML']:.0f} mL"),
                ("Liver on the image grid", f"{result['liverML']:.0f} mL")]
        if result.get("lungCoverage") is not None:
            rows.append(("Lung segment inside the image", f"{100 * result['lungCoverage']:.0f} %"))
        self.lsfResultsTable.setRowCount(len(rows))
        for index, (label, text) in enumerate(rows):
            self.lsfResultsTable.setItem(index, 0, qt.QTableWidgetItem(label))
            self.lsfResultsTable.setItem(index, 1, qt.QTableWidgetItem(text))
        self.lsfResultsTable.resizeColumnToContents(0)
        self.lsfResultsTable.setFixedHeight(self.lsfResultsTable.verticalHeader().length() + 6)
        notes = [f"<span style='color:{'#b45309' if severity == W.SEVERITY_WARNING else '#6b7280'}'>{text}</span>"
                 for severity, text in result.get("issues", [])]
        if result.get("sharedVoxels"):
            notes.append(f"{result['sharedVoxels']} boundary voxels claimed by both segments were counted for the "
                         "liver.")
        notes.append("Check the lung and liver outlines on the fused views, then press 'Use this LSF'.")
        self.lsfResultNotes.text = "<br>".join(notes)
        self.lsfSpinBox.value = round(result["lsfPercent"], 2)
        self.lsfSourceCombo.setCurrentIndex(max(0, self.lsfSourceCombo.findData(LSF_SOURCE_IMAGE)))
        self._refreshLungDose()

    def onCalculateLsf(self):
        case = self.controller.case
        snapshot = self.controller.snapshot
        segments = snapshot.segments if snapshot else []
        with self._busy(self.lsfResultNotes, "Counting …"):
            result = L.calculateFromCase(case, segments, self.lsfClipCheck.checked)
            issues = L.lsfIssues(result, result.get("lungSegmentML"))
            if case.roleType(R.ROLE_DOSIMETRY) != R.TYPE_MAA_SPECT:
                issues.append((W.SEVERITY_INFO, "The LSF is usually calculated on the Tc-99m MAA SPECT; this dosimetry "
                                                "image is " + R.TYPE_LABELS.get(case.roleType(R.ROLE_DOSIMETRY),
                                                                                "of unknown type") + "."))
            result["issues"] = issues
            image = case.roleNode(R.ROLE_DOSIMETRY)
            self._lsfResultKey = L.inputsKey(segments, image.GetID())
            self._showLsfResult(result)

    def onUseCalculatedLsf(self):
        result = self._lsfResult
        if result is None:
            return
        issues = list(result.get("issues", []))
        if self.lungMassNote.text:
            issues.append((W.SEVERITY_INFO, self.lungMassNote.text))
        self.controller.case.setLsf(result["lsfPercent"], L.SOURCE_IMAGE, self.lungMassSpinBox.value,
                                    L.detailsJson(result, self._lsfResultKey), json.dumps(issues))
        self._showLsfResult(None)
        self.lsfResultNotes.text = f"LSF {result['lsfPercent']:.2f} % stored in the case."

    def onEstimateLungMass(self):
        snapshot = self.controller.snapshot
        with self._busy(self.lungMassNote, "Estimating …"):
            mass, ctName, note = L.lungMassFromCase(self.controller.case, snapshot.segments if snapshot else [])
            self.lungMassSpinBox.value = round(mass)
            self.lungMassNote.text = note or f"From the CT numbers of '{ctName}' inside the lung segment."
            self.onLungMassEdited()

    def onLungMassEdited(self):
        case = self.controller.case
        if case is not None and case.lsfValue() is not None:
            case.setParam(P_LSF_LUNG_MASS, f"{self.lungMassSpinBox.value:.1f}")
        self._refreshLungDose()

    def onActivityEdited(self):
        case = self.controller.case
        if case is not None:
            value = self.activitySpinBox.value
            case.setParam(P_PLANNED_ACTIVITY, f"{value:.3f}" if value > 0 else "")
        self._refreshLungDose()

    def onOpenLsfCalculator(self):
        case = self.controller.case
        widget = moduleWidget(LSF_MODULE)
        if widget is None or case is None:
            return
        trySet("the SPECT", widget.spectSelector.setCurrentNode, case.roleNode(R.ROLE_DOSIMETRY))
        ct = case.roleNode(R.ROLE_DOSIMETRY_ANATOMY) or case.roleNode(R.ROLE_REFERENCE)
        trySet("the CT", widget.ctSelector.setCurrentNode, ct)
        segmentationNode = case.roleNode(R.ROLE_SEGMENTATION)
        if segmentationNode is not None:
            trySet("the segmentation", widget.segmentationSelector.setCurrentNode, segmentationNode)

    def onTakeLsfFromCalculator(self):
        if not moduleAvailable(LSF_MODULE):
            slicer.util.errorDisplay("The LSF calculator is not loaded.")
            return
        widget = slicer.util.getModuleWidget(LSF_MODULE)
        result = getattr(widget, "_result", None)
        if not result or not getattr(widget, "_accepted", False):
            slicer.util.warningDisplay("The LSF calculator has no accepted result yet. Calculate and accept it there.")
            return
        self.controller.case.setLsf(result["lsfPercent"], "LSF calculator", self.lungMassSpinBox.value)

    def onApplyManualLsf(self):
        self.controller.case.setLsf(self.lsfSpinBox.value, self.lsfSourceCombo.currentText, self.lungMassSpinBox.value)

    def onUseLsf(self):
        """The value of the LSF box: the calculated one (with its details) unless the user changed it or chose
        another source."""
        source = self.lsfSourceCombo.currentData
        result = self._lsfResult
        if source == LSF_SOURCE_IMAGE:
            if result is None:
                slicer.util.warningDisplay("Calculate the LSF first, or choose where the typed value comes from.")
                return
            if abs(self.lsfSpinBox.value - round(result["lsfPercent"], 2)) < 0.005:
                self.onUseCalculatedLsf()
                return
            value = self.lsfSpinBox.value
            self.controller.case.setLsf(value, "Calculated from the image, edited by hand",
                                        self.lungMassSpinBox.value, L.detailsJson(result, self._lsfResultKey))
            self._showLsfResult(None)
            self.lsfResultNotes.text = f"LSF {value:.2f} % (edited) stored in the case."
            return
        self.onApplyManualLsf()
        self.lsfResultNotes.text = f"LSF {self.lsfSpinBox.value:.2f} % ({self.lsfSourceCombo.currentText}) stored."

    def _resetLsfWidgets(self):
        """A new case (e.g. after closing the scene): nothing of the previous patient stays on the LSF step."""
        self._showLsfResult(None)
        self._lsfResultKey = None
        self.lsfResultNotes.text = ""
        self.lungMassNote.text = ""
        self.lungMassSpinBox.value = L.DEFAULT_LUNG_MASS_G
        self.activitySpinBox.value = 0.0
        self.lsfSpinBox.value = 0.0
        self.lsfSourceCombo.setCurrentIndex(0)
        self.lsfClipCheck.checked = True
        self._lsfShownValue = None

    def onSkipLsf(self):
        case = self.controller.case
        case.setLsf(None, "")
        case.setFlag(P_LSF_SKIPPED, True)

    def onClearLsf(self):
        self.controller.case.setLsf(None, "")

    # =============================================================================================================
    # 6. Dosimetry
    # =============================================================================================================

    def _buildDosimetryPage(self, layout):
        self.dosimetryModeLabel = styledLabel()
        self.dosimetryModeLabel.setTextFormat(qt.Qt.RichText)
        layout.addWidget(self.dosimetryModeLabel)
        self.dosimetryButtons = {}
        for mode in (R.MODE_RELATIVE, R.MODE_ABSOLUTE):
            button = qt.QPushButton(f"Open {R.MODE_LABELS[mode].lower()} dosimetry")
            button.setToolTip("Opens the module with the images, segmentation, liver, perfused volumes, LSF and "
                              "isodose set of the case filled in.")
            button.connect("clicked()", lambda mode=mode: self.onOpenDosimetry(mode))
            layout.addWidget(button)
            self.dosimetryButtons[mode] = button
        layout.addWidget(smallGray("The inputs are filled in each time you open the module from here; you can "
                                   "still change them in the module. The step becomes 'Outdated' when images, "
                                   "registration or segments change after the calculation."))

    def _refreshDosimetry(self):
        case = self.controller.case
        mode = case.mode
        imageType = case.roleType(R.ROLE_DOSIMETRY)
        if mode:
            self.dosimetryModeLabel.text = (f"Mode: <b>{R.MODE_LABELS[mode]}</b>"
                                            + (f" &middot; {R.TYPE_LABELS[imageType]}" if imageType else ""))
        else:
            self.dosimetryModeLabel.text = "Choose the processing mode in the Data step."
        for buttonMode, button in self.dosimetryButtons.items():
            button.enabled = (not imageType or R.modeAllowed(imageType, buttonMode))
            font = button.font
            font.setBold(buttonMode == mode)
            button.setFont(font)

    def onOpenDosimetry(self, mode):
        case = self.controller.case
        moduleName = R.MODE_MODULES[mode]
        widget = moduleWidget(moduleName)
        if widget is None:
            return
        if case.mode != mode:
            case.setMode(mode)
        segmentationNode = case.roleNode(R.ROLE_SEGMENTATION)
        trySet("the dosimetry image", widget.spectSelector.setCurrentNode, case.roleNode(R.ROLE_DOSIMETRY))
        trySet("the reference image", widget.referenceSelector.setCurrentNode, case.primaryVolume())
        if segmentationNode is None:
            return
        persistSegmentRoles(segmentationNode)
        trySet("the segmentation", widget.segmentationSelector.setCurrentNode, segmentationNode)
        if hasattr(widget, "onSegmentationNodeChanged"):
            # reloads the segment categories even if the segmentation was already selected
            trySet("the segment categories", widget.onSegmentationNodeChanged, segmentationNode)
        roleOf = {segmentID: segmentRole(segmentationNode, segmentID) for segmentID in segmentIDs(segmentationNode)}
        liver = [s for s, role in roleOf.items() if role == W.SEGMENT_LIVER]
        if liver:
            trySet("the whole liver", widget.liverSegmentSelector.setCurrentSegmentID, liver[0])
        if mode == R.MODE_RELATIVE:
            perfused = [s for s, role in roleOf.items() if role == W.SEGMENT_PERFUSED]
            if perfused and hasattr(widget, "perfusedRows"):
                while len(widget.perfusedRows) < len(perfused):
                    widget.addPerfusedVolumeRow()
                while len(widget.perfusedRows) > len(perfused) and hasattr(widget, "removePerfusedVolumeRow"):
                    widget.removePerfusedVolumeRow(widget.perfusedRows[-1])
                for row, segmentID in zip(widget.perfusedRows, perfused):
                    trySet("a perfused volume", row["selector"].setCurrentSegmentID, segmentID)
            lsf = case.lsfValue()
            if lsf is not None:
                trySet("the LSF", setattr, widget.lungShuntSlider, "value", lsf)
            mass = case.lungMassG()
            if mass:
                trySet("the lung mass", setattr, widget.lungMassSpinBox, "value", mass)
        preset = R.MICROSPHERE_LABELS.get(case.microspheres)
        if preset and hasattr(widget, "isodosePresetComboBox"):
            index = widget.isodosePresetComboBox.findText(preset)
            if index >= 0:
                widget.isodosePresetComboBox.setCurrentIndex(index)
        if hasattr(widget, "setDoseMethod"):
            trySet("the dose calculation method", widget.setDoseMethod, case.doseMethod, case.doseNuclide)
        self._showDosimetryNotice(widget, mode, roleOf)

    def _showDosimetryNotice(self, widget, mode, roleOf):
        """Fill in what the case knows beyond the inputs (hours after treatment, activity) and list everything that
        was filled in, in a box at the top of the dosimetry module: the user reviews every value."""
        if not hasattr(widget, "showCaseNotice"):
            return
        case = self.controller.case
        filled = ["dosimetry and reference images", "segmentation and whole liver", "segment categories"]
        if preset := R.MICROSPHERE_LABELS.get(case.microspheres):
            filled.append(f"isodose set ({preset})")
        check, fields = [], []
        if hasattr(widget, "setDoseMethod"):
            filled.append(f"radionuclide {DK.NUCLIDES[case.doseNuclide]['label']}")
            filled.append(f"dose calculation method ({DK.METHOD_SHORT_LABELS[case.doseMethod]})")
            if case.doseMethod == DK.METHOD_VOXEL_S:
                check.append(f"<b>Voxel S (experimental)</b> with the {DK.NUCLIDES[case.doseNuclide]['label']} "
                             "dose point kernel: the conversion factor and half-life are locked to it. Compare with "
                             "an LDM calculation before interpreting the doses.")
        if mode == R.MODE_RELATIVE:
            perfused = [s for s, role in roleOf.items() if role == W.SEGMENT_PERFUSED]
            if perfused:
                filled.append(f"{len(perfused)} perfused volume{'s' if len(perfused) > 1 else ''}")
            if case.lsfValue() is not None:
                filled.append(f"LSF {case.lsfValue():.1f} %")
            if case.lungMassG():
                filled.append(f"lung mass {case.lungMassG():.0f} g")
            activity = case.plannedActivityGBq()
            rows = getattr(widget, "perfusedRows", [])
            if activity and len(perfused) == 1 and len(rows) == 1:
                trySet("the activity", setattr, rows[0]["activitySlider"], "value", round(activity * 1000.0))
                check.append(f"<b>Activity {activity * 1000.0:.0f} MBq</b>: the activity entered in the LSF step "
                             "(planned). Use the activity actually prescribed or administered to this perfused "
                             "volume.")
                fields.append((rows[0]["activitySlider"], rows[0].get("activityLabel")))
            elif activity and len(perfused) > 1:
                check.append(f"Activity: {activity * 1000.0:.0f} MBq was entered in the LSF step, but there are "
                             f"{len(perfused)} perfused volumes: enter the activity of each one.")
        elif mode == R.MODE_ABSOLUTE and hasattr(widget, "hourSlider"):
            text = self._hoursAfterTreatmentText(widget)
            check.append(text)
            fields.append((widget.hourSlider, None))
        html = ["<b>Filled in from the Taranis case</b> – review every input before calculating:<br>"
                + ", ".join(filled) + "."]
        if check:
            html.append("<ul style='margin-top:4px; margin-bottom:0px'>"
                        + "".join(f"<li>{item}</li>" for item in check) + "</ul>")
        try:
            widget.showCaseNotice("".join(html), fields)
        except Exception as e:
            logging.warning(f"Taranis: could not show the review box in the dosimetry module: {e}")

    def _hoursAfterTreatmentText(self, widget):
        """Fill the absolute module's hours after treatment from the administration time and the image header;
        returns the explanation for the review box."""
        case = self.controller.case
        caveat = ("Check it: the scanner clock may differ from the time of the administration record, the series may "
                  "have been reconstructed later, and the decay-correction reference depends on the scanner and the "
                  "reconstruction.")
        text = case.param(P_TREATMENT_DATETIME)
        if not text:
            return ("<b>Hours after treatment</b> not filled in: the administration time is not set (Data step). "
                    "Enter the time from the administration to the time the image is decay-corrected to.")
        try:
            administration = datetime.datetime.fromisoformat(text.split("+")[0].rstrip("Z"))
        except ValueError:
            return f"<b>Hours after treatment</b> not filled in: administration time '{text}' not understood."
        image = case.roleNode(R.ROLE_DOSIMETRY)
        dataset = _dicomHeader(image) if image is not None else None
        if dataset is None:
            return ("<b>Hours after treatment</b> not filled in: the dosimetry image has no DICOM header (not loaded "
                    "from the DICOM database), so its acquisition time is unknown.")
        result = timing.hoursAfterTreatment(administration, timing.headerTimes(dataset))
        notes = "".join(f"<br>⚠ {note}" for note in result["notes"])
        if result["hours"] is None:
            return f"<b>Hours after treatment</b> not filled in.{notes}"
        hours = round(result["hours"], 2)
        trySet("the hours after treatment", setattr, widget.hourSlider, "value", hours)
        return (f"<b>Hours after treatment {hours:.2f} h</b>: administration {administration:%Y-%m-%d %H:%M} → "
                f"{result['reference']:%Y-%m-%d %H:%M}, {result['basis']}. {caveat}{notes}")

    # =============================================================================================================
    # 7. Report
    # =============================================================================================================

    def _buildReportPage(self, layout):
        self.summaryBrowser = qt.QTextBrowser()
        self.summaryBrowser.setMinimumHeight(320)
        layout.addWidget(self.summaryBrowser)
        row = qt.QGridLayout()   # 2 x 2: four buttons in one row kept the panel wide
        reportButton = qt.QPushButton("Save dosimetry report (RTF)...")
        reportButton.setToolTip("Saves the report of the last calculation from the dosimetry module.")
        reportButton.connect("clicked()", self.onSaveReport)
        pdfReportButton = qt.QPushButton("Save dosimetry report (PDF)...")
        pdfReportButton.setToolTip("Saves the report of the last calculation from the dosimetry module as a PDF.")
        pdfReportButton.connect("clicked()", lambda: self.onSaveReport("pdf"))
        sceneButton = qt.QPushButton("Save scene...")
        sceneButton.connect("clicked()", lambda: slicer.app.ioManager().openSaveDataDialog())
        copyButton = qt.QPushButton("Copy summary")
        copyButton.connect("clicked()", lambda: qt.QApplication.clipboard().setText(self.summaryBrowser.toPlainText()))
        row.addWidget(reportButton, 0, 0)
        if hasattr(qt, "QPdfWriter") or hasattr(qt, "QPrinter"):   # Qt only, no extra library
            row.addWidget(pdfReportButton, 0, 1)
        row.addWidget(sceneButton, 1, 0)
        row.addWidget(copyButton, 1, 1)
        layout.addLayout(row)
        layout.addWidget(smallGray("A consolidated case report (registration, segment provenance, LSF, dosimetry and "
                                   "all warnings) is planned; for now the dosimetry module's report is saved."))

    def _refreshReport(self):
        if self._step != W.STEP_REPORT:
            return  # built only when visible
        self.summaryBrowser.setHtml(self.summaryHtml())

    def summaryHtml(self):
        controller = self.controller
        case, snapshot = controller.case, controller.snapshot
        if case is None or snapshot is None:
            return ""
        html = [f"<h3>{case.name}</h3><p>ID: {case.caseID or '&ndash;'}<br>"
                f"Created: {case.param('Created').replace('T', ' ')}<br>"
                f"Summary made: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}</p>"]
        html.append("<h4>Images</h4><ul>")
        for role in R.VOLUME_ROLES:
            info = snapshot.roles.get(role)
            if info is not None:
                imageType = R.TYPE_LABELS.get(snapshot.roleTypes.get(role), "type not set")
                html.append(f"<li><b>{R.ROLE_INFO[role][0]}</b>: {info.name} ({imageType})</li>")
        html.append("</ul>")
        if snapshot.mode:
            html.append(f"<p>Mode: {R.MODE_LABELS[snapshot.mode]} &middot; "
                        f"{R.MICROSPHERE_LABELS.get(case.microspheres, '')} &middot; "
                        f"Dose calculation: {DK.METHOD_SHORT_LABELS[case.doseMethod]}</p>")
        html.append("<h4>Steps</h4><table cellspacing='4'>")
        for number, (key, label) in enumerate(W.STEPS, start=1):
            status = controller.status(key)
            if status is None:
                continue
            color = W.STATE_STYLE[status.state][1]
            html.append(f"<tr><td>{number}. {label}</td><td style='color:{color}'><b>"
                        f"{W.STATE_STYLE[status.state][0]}</b></td><td>{status.summary}</td></tr>")
        html.append("</table>")
        if snapshot.segments:
            html.append("<h4>Segments</h4><ul>")
            for segment in snapshot.segments:
                role = W.SEGMENT_ROLES[segment.role][0] if segment.role else "no role"
                html.append(f"<li>{segment.name} &ndash; {role}</li>")
            html.append("</ul>")
        planning = snapshot.planningResults
        if planning and not snapshot.planningSkipped:
            html.append(f"<h4>CBCT territory planning</h4><p>Rule: {planning.get('rule', '')}; liver inside the CBCT "
                        f"field of view: {100 * (planning.get('liverCoverage') or 0):.0f}%"
                        + (" (outdated)" if snapshot.planningOutdated else "") + "</p><ul>")
            for position in planning.get("positions", []):
                if position.get("territoryML") is None:
                    html.append(f"<li>{position.get('label')}: not on the arterial tree</li>")
                    continue
                tumours = ", ".join(f"{name} {percent:.0f}%" for name, percent in position.get("tumours", []))
                ras = ", ".join(f"{v:.1f}" for v in position.get("ras", []))
                html.append(f"<li>{position.get('label')} (RAS {ras}): territory {position['territoryML']:.0f} mL"
                            + (f"; tumour coverage {tumours}" if tumours else "") + "</li>")
            for item in planning.get("enhancement", []):
                html.append(f"<li>Perfused volume from CBCT enhancement ({item.get('image')}, {item.get('percent'):g}%):"
                            f" {item.get('volumeML', 0):.0f} mL</li>")
            maa = planning.get("maa")
            if maa:
                html.append(f"<li>MAA comparison: Dice {maa['dice']:.2f}, {100 * maa['countsFraction']:.0f}% of the "
                            "liver counts inside the territories</li>")
            html.append("</ul>")
        issues = W.allIssues(controller.statuses)
        if issues:
            html.append("<h4>Errors and warnings</h4><ul>")
            for issue in issues:
                html.append(f"<li><b>{W.STEP_LABELS[issue.step]}</b> ({issue.severity}): {issue.text}</li>")
            html.append("</ul>")
        return "".join(html)

    def onSaveReport(self, fileFormat="rtf"):
        snapshot = self.controller.snapshot
        moduleName = snapshot.dosimetryResultsModule if snapshot else ""
        if not moduleName:
            slicer.util.warningDisplay("There is no dosimetry calculation yet.")
            return
        widget = moduleWidget(moduleName)
        if widget is not None:
            widget.onSaveReportClicked(fileFormat)


# ---------------------------------------------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------------------------------------------

class TaranisTest(ScriptedLoadableModuleTest):

    def setUp(self):
        slicer.mrmlScene.Clear(0)

    def runTest(self):
        self.setUp()
        self.test_pureRules()
        self.setUp()
        self.test_caseAndStatuses()
        self.setUp()
        self.test_segmentRoles()
        self.setUp()
        self.test_segmentTools()
        self.setUp()
        self.test_segmentLayers()
        self.setUp()
        self.test_layersAlignedToReference()
        self.setUp()
        self.test_segmentationLayout()
        self.setUp()
        self.test_lsfFromCase()
        self.setUp()
        self.test_toolbarVisibility()
        self.delayDisplay("Taranis tests passed")

    def test_segmentLayers(self):
        """A new segment shares the whole liver's labelmap layer; writing it then took voxels from the liver."""
        import numpy as np
        ct = self._volume("CT", 0.0)
        segmentationNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        segmentationNode.SetReferenceImageGeometryParameterFromVolumeNode(ct)
        segmentation = segmentationNode.GetSegmentation()
        liverID = segmentation.AddEmptySegment("", "Whole liver")
        liver = np.zeros((20, 20, 20), np.uint8)
        liver[5:15, 5:15, 5:15] = 1
        slicer.util.updateSegmentBinaryLabelmapFromArray(liver, segmentationNode, liverID, ct)
        tumorID = segmentation.AddEmptySegment("", "Tumor 1")
        if segmentation.GetLayerIndex(tumorID) == segmentation.GetLayerIndex(liverID):   # Slicer's behaviour
            self.assertTrue(segtools.ownLayer(segmentationNode, tumorID))
        self.assertNotEqual(segmentation.GetLayerIndex(tumorID), segmentation.GetLayerIndex(liverID))
        tumor = np.zeros((20, 20, 20), np.uint8)
        tumor[8:11, 8:11, 8:11] = 1
        slicer.util.updateSegmentBinaryLabelmapFromArray(tumor, segmentationNode, tumorID, ct)
        liverAfter = slicer.util.arrayFromSegmentBinaryLabelmap(segmentationNode, liverID, ct)
        self.assertEqual(int(liverAfter.sum()), int(liver.sum()))   # the liver keeps the tumour voxels
        # shared layers of an existing scene are separated without changing any voxel
        otherID = segmentation.AddEmptySegment("", "Normal")
        segtools.separateSharedLayers(segmentationNode)
        layers = [segmentation.GetLayerIndex(i) for i in (liverID, tumorID, otherID)]
        self.assertEqual(len(set(layers)), 3)
        self.assertEqual(int(slicer.util.arrayFromSegmentBinaryLabelmap(segmentationNode, liverID, ct).sum()),
                         int(liver.sum()))
        self.delayDisplay("Every segment on its own layer; a new segment no longer carves the liver")

    def test_layersAlignedToReference(self):
        """A segment written on a tight grid gets the segmentation's index space (Intersect compares index ranges)."""
        import numpy as np
        ct = self._volume("CT", 0.0)
        segmentationNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        segmentationNode.SetReferenceImageGeometryParameterFromVolumeNode(ct)
        segmentation = segmentationNode.GetSegmentation()
        tumorID = segmentation.AddEmptySegment("", "Tumor")
        tumor = np.zeros((20, 20, 20), np.uint8)
        tumor[8:12, 8:12, 8:12] = 1
        slicer.util.updateSegmentBinaryLabelmapFromArray(tumor, segmentationNode, tumorID, ct)
        liverID = segmentation.AddEmptySegment("", "Whole liver")
        segtools.ownLayer(segmentationNode, liverID)
        liver = np.zeros((20, 20, 20), bool)
        liver[4:16, 4:16, 4:16] = True
        # a tool writes the liver through a tight grid (other origin, same lattice)
        tight = segtools.gridVolume(ct, (), None, "tight")
        ijkToRas = vtk.vtkMatrix4x4()
        ct.GetIJKToRASMatrix(ijkToRas)
        ijkToRas.SetElement(0, 3, ijkToRas.GetElement(0, 3) + 3 * ct.GetSpacing()[0])
        tight.SetIJKToRASMatrix(ijkToRas)
        slicer.util.updateSegmentBinaryLabelmapFromArray(np.roll(liver, -3, axis=2).astype(np.uint8),
                                                         segmentationNode, liverID, tight)
        slicer.mrmlScene.RemoveNode(tight)
        before = slicer.util.arrayFromSegmentBinaryLabelmap(segmentationNode, liverID, ct).copy()
        moved, other = segtools.alignLayersToReference(segmentationNode)
        self.assertEqual(other, [])
        name = slicer.vtkSegmentationConverter.GetBinaryLabelmapRepresentationName()
        reference = slicer.vtkOrientedImageData()
        slicer.vtkSegmentationConverter.DeserializeImageGeometry(segmentation.GetConversionParameter(
            slicer.vtkSegmentationConverter.GetReferenceImageGeometryParameterName()), reference, False)
        expected, actual = vtk.vtkMatrix4x4(), vtk.vtkMatrix4x4()
        reference.GetImageToWorldMatrix(expected)
        segmentation.GetSegment(liverID).GetRepresentation(name).GetImageToWorldMatrix(actual)
        self.assertTrue(all(abs(expected.GetElement(r, c) - actual.GetElement(r, c)) < 1e-6
                            for r in range(4) for c in range(4)))
        after = slicer.util.arrayFromSegmentBinaryLabelmap(segmentationNode, liverID, ct)
        np.testing.assert_array_equal(after, before)   # same voxels, same place
        np.testing.assert_array_equal(after > 0, liver)
        self.assertEqual(segtools.alignLayersToReference(segmentationNode)[0], 0)   # nothing left to do
        self.delayDisplay(f"Segment layers aligned to the segmentation's index space ({moved} re-numbered)")

    def _volume(self, name, value, origin=(0.0, 0.0, 0.0)):
        import numpy as np
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", name)
        array = np.full((20, 20, 20), value, dtype=np.float32)
        slicer.util.updateVolumeFromArray(node, array)
        node.SetOrigin(*origin)
        return node

    def test_pureRules(self):
        """The unit tests of the rules (roles, workflow, visibility) also run inside Slicer."""
        import unittest
        testsPath = os.path.join(os.path.dirname(__file__), "Testing", "Python")
        if not os.path.isdir(testsPath):
            return  # installed extension: the unit test files are not installed
        suite = unittest.defaultTestLoader.discover(testsPath, pattern="test_*.py", top_level_dir=testsPath)
        result = unittest.TextTestRunner(verbosity=1).run(suite)
        self.assertTrue(result.wasSuccessful())

    def test_caseAndStatuses(self):
        controller = WorkflowController.instance()
        controller.update()
        self.assertFalse(controller.isActive)
        spect = self._volume("Patient SPECT MAA", 5.0)
        ct = self._volume("Patient CT", -1000.0)
        controller.startCase("Test case", "T-1")
        self.assertTrue(controller.isActive)
        case = controller.case
        self.assertEqual(controller.status(W.STEP_DATA).state, W.STATE_NOT_STARTED)

        suggestion = R.suggestAssignments([volumeInfo(spect), volumeInfo(ct)])
        self.assertEqual(suggestion.assignments[R.ROLE_DOSIMETRY], spect.GetID())
        self.assertEqual(suggestion.assignments[R.ROLE_DOSIMETRY_ANATOMY], ct.GetID())
        case.setRoleNode(R.ROLE_DOSIMETRY, spect)
        case.setRoleType(R.ROLE_DOSIMETRY, R.TYPE_MAA_SPECT)
        case.setRoleNode(R.ROLE_DOSIMETRY_ANATOMY, ct)
        case.setRoleType(R.ROLE_DOSIMETRY_ANATOMY, R.TYPE_CT)
        case.setMode(R.MODE_RELATIVE)
        controller.update()
        self.assertIn(controller.status(W.STEP_DATA).state, (W.STATE_DONE, W.STATE_WARNING))
        # SPECT + its CT: nothing to register, optional motion correction
        self.assertEqual(controller.status(W.STEP_REGISTRATION).state, W.STATE_DONE)
        self.assertEqual(controller.status(W.STEP_SEGMENTATION).state, W.STATE_NOT_STARTED)

        # A reference image makes registration necessary
        mri = self._volume("Liver MRI", 100.0, origin=(5.0, 0.0, 0.0))
        case.setRoleNode(R.ROLE_REFERENCE, mri)
        case.setRoleType(R.ROLE_REFERENCE, R.TYPE_MRI)
        controller.update()
        self.assertEqual(controller.status(W.STEP_REGISTRATION).state, W.STATE_NOT_STARTED)
        case.setFlag(P_REGISTRATION_SKIPPED, True)
        controller.update()
        registration = controller.status(W.STEP_REGISTRATION)
        self.assertEqual(registration.state, W.STATE_SKIPPED)
        self.assertEqual(registration.count(W.SEVERITY_WARNING), 1)

        # Manual LSF completes the step
        case.setLsf(7.5, "Planar scintigraphy", 1000)
        controller.update()
        self.assertEqual(controller.status(W.STEP_LSF).state, W.STATE_DONE)
        case.setMode(R.MODE_ABSOLUTE)  # not allowed for MAA
        controller.update()
        self.assertEqual(controller.status(W.STEP_DATA).state, W.STATE_ERROR)
        self.assertEqual(controller.status(W.STEP_LSF).state, W.STATE_NOT_APPLICABLE)

        # Closing the scene ends the case
        slicer.mrmlScene.Clear(0)
        controller.update()
        self.assertFalse(controller.isActive)

    def test_segmentRoles(self):
        controller = WorkflowController.instance()
        ct = self._volume("CT", -1000.0)
        case = controller.startCase("Segments", "S-1")
        case.setRoleNode(R.ROLE_DOSIMETRY_ANATOMY, ct)
        segmentationNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        segmentationNode.SetReferenceImageGeometryParameterFromVolumeNode(ct)
        segmentation = segmentationNode.GetSegmentation()
        liverID = segmentation.AddEmptySegment("", "Liver")
        tumorID = segmentation.AddEmptySegment("", "Segment_2")
        case.setRoleNode(R.ROLE_SEGMENTATION, segmentationNode)
        self.assertEqual(segmentRole(segmentationNode, liverID), W.SEGMENT_LIVER)
        self.assertEqual(segmentRole(segmentationNode, tumorID), "")
        setSegmentRole(segmentationNode, tumorID, W.SEGMENT_TUMOR)
        self.assertEqual(segmentRole(segmentationNode, tumorID), W.SEGMENT_TUMOR)
        import json
        self.assertEqual(json.loads(segmentationNode.GetAttribute("Taranis.SegmentCategories")), {tumorID: "tumor"})
        controller.update()
        status = controller.status(W.STEP_SEGMENTATION)
        self.assertTrue(any("Empty" in issue.text for issue in status.issues))

    def test_segmentTools(self):
        """Normal liver, clip, split, perfused volume from uptake, candidates and the geometry check."""
        import numpy as np
        from TaranisLib import segmentops as S
        ct = self._volume("CT", 0.0)
        spect = self._volume("SPECT MAA", 0.0)
        for node in (ct, spect):
            node.SetSpacing(5.0, 5.0, 5.0)   # 0.125 mL voxels: the small test parts exceed the reporting limit
        k, j, i = np.mgrid[0:20, 0:20, 0:20]
        liver = (k - 10) ** 2 + (j - 10) ** 2 + (i - 10) ** 2 <= 49
        uptake = np.where(liver & (i < 10), 100.0, 2.0).astype(np.float32)
        slicer.util.updateVolumeFromArray(spect, uptake)
        segmentationNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        segmentationNode.SetReferenceImageGeometryParameterFromVolumeNode(ct)
        grid = segtools.SegmentGrid(segmentationNode, ct)
        liverID = grid.add("Whole liver", W.SEGMENT_LIVER, liver)
        tumours = np.zeros_like(liver)
        tumours[8:11, 8:11, 8:11] = True
        tumours[13:15, 13:15, 15:19] = True           # second lesion, partly outside the liver
        tumourID = grid.add("Tumors (AI)", W.SEGMENT_TUMOR, tumours)
        self.assertEqual(segmentRole(segmentationNode, liverID), W.SEGMENT_LIVER)

        issues = segtools.geometryCheck(grid)
        self.assertTrue(any("outside the whole liver" in text for _, text in issues))
        self.assertIn("−", segtools.clipToLiver(grid))
        self.assertFalse((grid.mask(tumourID) & ~liver).any())
        segtools.makeNormalLiver(grid)
        normals = grid.ids(W.SEGMENT_NORMAL)
        self.assertEqual(len(normals), 1)
        self.assertFalse((grid.mask(normals[0]) & grid.mask(tumourID)).any())
        segtools.splitSegment(grid, tumourID, minML=0.0)
        self.assertEqual(len(grid.ids(W.SEGMENT_TUMOR)), 2)
        self.assertTrue(all(grid.name(x).startswith("Tumor ") for x in grid.ids(W.SEGMENT_TUMOR)))

        candidateID, _ = segtools.perfusedFromUptake(grid, spect, 20.0, minML=0.0)
        segment = segmentationNode.GetSegmentation().GetSegment(candidateID)
        self.assertEqual(segmentRole(segmentationNode, candidateID), "")   # candidates have no role yet
        self.assertEqual(ai.candidateRole(segment), W.SEGMENT_PERFUSED)
        ai.acceptCandidate(segmentationNode, candidateID, "Perfused volume 1", W.SEGMENT_PERFUSED)
        self.assertEqual(segmentRole(segmentationNode, candidateID), W.SEGMENT_PERFUSED)
        perfused = grid.mask(candidateID)
        self.assertGreater(S.volumeML(perfused, grid.voxelML), 0)
        self.assertFalse((perfused & ~liver).any())
        self.assertFalse(perfused[10, 10, 15])       # low-uptake half of the liver excluded

        # the perfused candidate is the high-uptake half (i < 10): the first lesion (i 8-10) is partly outside it,
        # the second (i 15-18) not at all
        issues = segtools.geometryCheck(grid, R.MODE_RELATIVE)
        texts = [text for _, text in issues]
        self.assertTrue(any("does not intersect any perfused volume (0 Gy" in t for t in texts), texts)
        self.assertTrue(any("is outside the perfused volume(s)" in t for t in texts), texts)
        self.assertFalse(any("unusual" in t for t in texts))   # liver size: checked by the workflow validator

        # perfused normal liver: perfused volume minus the tumours, tagged; the whole normal liver stays separate
        segtools.makePerfusedNormal(grid)
        normals = grid.ids(W.SEGMENT_NORMAL)
        self.assertEqual(len(normals), 2)
        perfusedNormal = [n for n in normals if grid.tag(n, W.NORMAL_SCOPE_TAG) == W.NORMAL_SCOPE_PERFUSED]
        self.assertEqual(len(perfusedNormal), 1)
        self.assertEqual(grid.tag(perfusedNormal[0], W.NORMAL_SOURCE_TAG), candidateID)
        normalMask = grid.mask(perfusedNormal[0])
        self.assertFalse((normalMask & ~perfused).any())
        self.assertFalse(any((normalMask & grid.mask(t)).any() for t in grid.ids(W.SEGMENT_TUMOR)))
        segtools.makePerfusedNormal(grid)                      # updated, not duplicated
        self.assertEqual(len(grid.ids(W.SEGMENT_NORMAL)), 2)
        for segmentID in grid.ids(W.SEGMENT_NORMAL):
            grid.remove(segmentID)                           # keep the rest of the test as before
        grid.close()

        # tight grid (hub tools): only the bounds of the segmentation, same masks
        with segtools.SegmentGrid(segmentationNode, ct, tight=True) as tightGrid:
            self.assertLessEqual(max(tightGrid.shape), 20 + 2 * segtools.TIGHT_MARGIN_VOXELS)
            self.assertEqual(int(tightGrid.mask(liverID).sum()), int(liver.sum()))
            self.assertEqual(int(tightGrid.mask(candidateID).sum()), int(perfused.sum()))
            segtools.makeNormalLiver(tightGrid)
            normalID = tightGrid.ids(W.SEGMENT_NORMAL)[0]
        with segtools.SegmentGrid(segmentationNode, ct) as fullGrid:   # written on the tight grid, read on the full
            self.assertEqual(int(fullGrid.mask(normalID).sum()),
                             int((liver & ~fullGrid.union(fullGrid.ids(W.SEGMENT_TUMOR))).sum()))
            self.assertEqual(int(fullGrid.mask(liverID).sum()), int(liver.sum()))   # other segments untouched
            fullGrid.remove(normalID)

        # Segments beyond the primary image (lungs of a SPECT/CT above a liver MRI) are not cropped
        chestCT = self._volume("Chest CT", 0.0, origin=(0.0, 0.0, 60.0))
        chestCT.SetSpacing(5.0, 5.0, 5.0)
        with segtools.SegmentGrid(segmentationNode, ct, [chestCT]) as extended:
            self.assertGreater(extended.shape[0], 20)
            lungs = np.zeros(extended.shape, bool)
            lungs[15:30, 5:15, 5:15] = True   # from the liver (overlap) up into the chest CT
            lungsID = extended.add("Lungs", W.SEGMENT_LUNGS, lungs)
            before = int(extended.mask(lungsID).sum())
            removed = segtools.removeLiverFromLungs(extended)
            self.assertGreater(removed, 0)
            after = int(extended.mask(lungsID).sum())
            self.assertEqual(before - after, round(removed / extended.voxelML))
        with segtools.SegmentGrid(segmentationNode, ct, [chestCT]) as reread:
            self.assertEqual(int(reread.mask(lungsID).sum()), after)   # nothing lost outside the liver image
        # the hub's tight grid covers the lungs beyond the primary image (accepting AI lungs removes the liver from
        # them on this grid): writing does not crop them
        with segtools.SegmentGrid(segmentationNode, ct, tight=True) as tightGrid:
            self.assertEqual(int(tightGrid.mask(lungsID).sum()), after)
            tightGrid.write(lungsID, tightGrid.mask(lungsID))
        with segtools.SegmentGrid(segmentationNode, ct, [chestCT]) as reread:
            self.assertEqual(int(reread.mask(lungsID).sum()), after)
        # a grid that does not cover a segment refuses to write it (the part outside would be lost)
        with segtools.SegmentGrid(segmentationNode, ct) as primaryOnly:
            slicer.mrmlScene.RemoveNode(primaryOnly.reference)   # shrink the grid to the liver image
            primaryOnly.reference = segtools._gridNode(ct, np.zeros(3, int),
                                                       np.array(ct.GetImageData().GetDimensions()), "Taranis grid")
            primaryOnly.shape = tuple(slicer.util.arrayFromVolume(primaryOnly.reference).shape)
            primaryOnly._cache = {}
            with self.assertRaises(RuntimeError):
                primaryOnly.write(lungsID, np.zeros(primaryOnly.shape, bool))
        with segtools.SegmentGrid(segmentationNode, ct, [chestCT]) as reread:
            self.assertEqual(int(reread.mask(lungsID).sum()), after)   # the refused write changed nothing
        self.assertTrue(segtools.extendSegmentationGeometry(segmentationNode, ct, [ct, chestCT]))

    def test_segmentationLayout(self):
        """Own views; segments in the reference views, outlines in the fused views, wireframe in 3D; slice views linked; foreign renderings kept out;
        the segmentation's view list is restored when leaving."""
        import numpy as np
        ct = self._volume("CT", 0.0)
        spect = self._volume("SPECT", 5.0)
        segmentationNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        segmentationNode.CreateDefaultDisplayNodes()
        with segtools.SegmentGrid(segmentationNode, ct) as grid:
            mask = np.zeros(grid.shape, bool)
            mask[5:15, 5:15, 5:15] = True
            liverID = grid.add("Whole liver", W.SEGMENT_LIVER, mask)
        foreign = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLModelNode", "Other module model")
        foreign.CreateDefaultDisplayNodes()
        layoutManager = slicer.app.layoutManager()
        previousLayout = layoutManager.layout
        nodes = V.showLayout(ct, spect, segmentationNode)
        try:
            self.assertIn(layoutManager.layout, V.SEGMENTATION_LAYOUT_IDS)   # single or dual monitor
            self.assertTrue(all(nodes[key] is not None for key in list(V.SLICE_VIEWS) + ["3d"]))
            main = segmentationNode.GetDisplayNode()
            self.assertEqual(sorted(V._viewIDs(main)),
                             sorted([nodes["axialReference"].GetID(), nodes["coronalReference"].GetID()]))
            self.assertIs(segmentationNode.GetDisplayNode(), main)   # Fill between slices works with the first one
            fused = V.fusedDisplayNode(segmentationNode, create=False)
            self.assertEqual(sorted(V._viewIDs(fused)),
                             sorted([nodes["axialFused"].GetID(), nodes["coronalFused"].GetID()]))
            self.assertFalse(fused.GetVisibility2DFill())
            self.assertTrue(fused.GetVisibility2DOutline())
            main.SetSegmentVisibility(liverID, False)   # eye button / Fill between slices isolation
            self.assertFalse(fused.GetSegmentVisibility(liverID))
            main.SetSegmentVisibility(liverID, True)
            self.assertTrue(fused.GetSegmentVisibility(liverID))
            for tag, _, _, _, _ in V.SLICE_VIEWS.values():
                self.assertTrue(layoutManager.sliceWidget(tag).mrmlSliceCompositeNode().GetLinkedControl())
            V.styleSegmentation3D(segmentationNode, nodes["3d"].GetID(), {liverID: W.SEGMENT_LIVER}, set())
            extra = V.segmentation3DDisplayNode(segmentationNode, create=False)
            self.assertEqual(V._viewIDs(extra), [nodes["3d"].GetID()])
            self.assertEqual(extra.GetRepresentation(), slicer.vtkMRMLDisplayNode.WireframeRepresentation)
            foreignViews = V._viewIDs(foreign.GetDisplayNode())
            self.assertTrue(foreignViews)   # explicit list now, without the layout's views
            self.assertNotIn(nodes["3d"].GetID(), foreignViews)
            composite = layoutManager.sliceWidget("TaranisSegAxialFused").mrmlSliceCompositeNode()
            self.assertEqual(composite.GetForegroundVolumeID(), spect.GetID())
        finally:
            V.leaveLayout(segmentationNode)
            layoutManager.setLayout(previousLayout)
        self.assertEqual(V._viewIDs(segmentationNode.GetDisplayNode()), [])   # all views again
        self.assertFalse(V.segmentation3DDisplayNode(segmentationNode, create=False).GetVisibility())
        self.assertFalse(V.fusedDisplayNode(segmentationNode, create=False).GetVisibility())

    def test_lsfFromCase(self):
        """Image-based LSF of the case, lung mass from the CT, outdated when the segments change."""
        import numpy as np
        controller = WorkflowController.instance()
        spect = self._volume("SPECT MAA", 0.0)
        ct = self._volume("CT", 0.0)
        for node in (spect, ct):
            node.SetSpacing(10.0, 10.0, 10.0)            # 1 mL voxels
        liver = np.zeros((20, 20, 20), bool)
        liver[2:8, 5:15, 5:15] = True                    # 600 mL
        lungs = np.zeros_like(liver)
        lungs[10:18, 5:15, 5:15] = True                  # 800 mL
        values = np.zeros(liver.shape, np.float32)
        values[liver] = 9.0
        values[lungs] = 0.25
        slicer.util.updateVolumeFromArray(spect, values)
        slicer.util.updateVolumeFromArray(ct, np.where(lungs, -800.0, 40.0).astype(np.float32))
        controller.startCase("LSF test", "L-1")
        case = controller.case
        case.setRoleNode(R.ROLE_DOSIMETRY, spect)
        case.setRoleType(R.ROLE_DOSIMETRY, R.TYPE_MAA_SPECT)
        case.setRoleNode(R.ROLE_DOSIMETRY_ANATOMY, ct)
        case.setRoleType(R.ROLE_DOSIMETRY_ANATOMY, R.TYPE_CT)
        case.setMode(R.MODE_RELATIVE)
        segmentationNode = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode")
        segmentationNode.SetReferenceImageGeometryParameterFromVolumeNode(ct)
        with segtools.SegmentGrid(segmentationNode, ct) as grid:
            grid.add("Whole liver", W.SEGMENT_LIVER, liver)
            lungsID = grid.add("Lungs", W.SEGMENT_LUNGS, lungs)
        case.setRoleNode(R.ROLE_SEGMENTATION, segmentationNode)
        controller.update()
        segments = controller.snapshot.segments
        result = L.calculateFromCase(case, segments)
        self.assertAlmostEqual(result["lsfPercent"], 100 * 200 / (200 + 5400), places=6)
        self.assertAlmostEqual(result["lungCoverage"], 1.0, places=6)
        mass, _, note = L.lungMassFromCase(case, segments)
        self.assertAlmostEqual(mass, 800 * 0.2, places=3)
        self.assertIn("cut", note)                        # 800 mL of lungs: probably cut by the field of view
        key = L.inputsKey(segments, spect.GetID())
        case.setLsf(result["lsfPercent"], L.SOURCE_IMAGE, mass, L.detailsJson(result, key), "[]")
        controller.update()
        self.assertEqual(controller.status(W.STEP_LSF).state, W.STATE_DONE)
        with segtools.SegmentGrid(segmentationNode, ct) as grid:
            smaller = lungs.copy()
            smaller[17] = False
            grid.write(lungsID, smaller)
        controller.update()
        self.assertEqual(controller.status(W.STEP_LSF).state, W.STATE_OUTDATED)

    def test_toolbarVisibility(self):
        toolbar = WorkflowToolbar.instance()
        visibility = toolbar.visibility
        saved = (visibility.initialized, visibility.showAtStartup, visibility.closedByUser, visibility.visible)
        try:
            visibility.showAtStartup = False
            visibility.visible = True
            controller = WorkflowController.instance()
            controller.startCase("Toolbar", "")
            self.assertTrue(toolbar.toolbar.visible or not slicer.util.mainWindow().visible)
            slicer.mrmlScene.Clear(0)
            controller.update()
            self.assertFalse(visibility.visible)
        finally:
            (visibility.initialized, visibility.showAtStartup, visibility.closedByUser, visibility.visible) = saved
            toolbar.applyVisibility()
