"""The Taranis case: one scene-saved parameter node holding the case identity, image roles, processing choices
and workflow flags. Also reads DICOM metadata of volumes and the suite's application settings."""

import datetime
import logging
import os

import qt
import slicer

from . import roles as R
from . import dosekernel as DK

CASE_ATTRIBUTE = "Taranis.Case"
CASE_VERSION = "1"

# Case node parameters
P_VERSION = "Version"
P_NAME = "CaseName"
P_ID = "CaseID"
P_CREATED = "Created"
P_MODE = "Mode"
P_MICROSPHERES = "Microspheres"
P_DOSE_METHOD = "DoseMethod"                         # dosekernel.METHOD_LDM / METHOD_VOXEL_S (experimental)
P_DOSE_NUCLIDE = "DoseNuclide"                       # therapy radionuclide (Y-90 / Ho-166); "" = from the image
P_TREATMENT_DATETIME = "TreatmentDateTime"
P_CURRENT_STEP = "CurrentStep"
P_LSF_VALUE = "LSF.Value"
P_LSF_SOURCE = "LSF.Source"
P_LSF_LUNG_MASS = "LSF.LungMassG"
P_LSF_SKIPPED = "LSF.Skipped"
P_LSF_DETAILS = "LSF.Details"                        # JSON of an image-based calculation (+ inputs key)
P_LSF_ISSUES = "LSF.Issues"                          # JSON [[severity, text]] of that calculation
P_PLANNED_ACTIVITY = "Activity.GBq"                  # planned / administered activity (lung dose)
P_REGISTRATION_SKIPPED = "Registration.Skipped"
P_REGISTRATION_CHECKED = "Registration.Checked."     # + job key
P_SEGMENT_GEOMETRY = "Segmentation.GeometryCheck"   # JSON {"key": segments key, "issues": [[severity, text]]}
P_DOSIMETRY_RESULT_KEY = "Dosimetry.ResultKey"
P_DOSIMETRY_FINGERPRINT = "Dosimetry.Fingerprint"
P_ROLE_TYPE = "RoleType."                            # + role
P_PLANNING_SKIPPED = "Planning.Skipped"
P_PLANNING_RESULTS = "Planning.Results"              # JSON of the last territory prediction (+ inputs key)
P_PLANNING_REVIEWED = "Planning.Reviewed"            # inputs key of the results whose extrahepatic flags were reviewed
P_PLANNING_SETTINGS = "Planning.Settings"            # JSON: working resolution, thresholds, territory rule

# Node references of the CBCT planning (on the case node, or on the planning module's node without a case)
REF_PLANNING_INJECTION = "PlanningInjectionPoint"    # markups: injection point (catheter tip during the CBCT)
REF_PLANNING_TIPS = "PlanningTips"                   # markups: planned catheter tip positions P1, P2, ...
REF_PLANNING_TREE = "PlanningArterialTree"           # segmentation: arterial tree on the CBCT working grid
REF_PLANNING_CENTERLINES = "PlanningCenterlines"     # model: centerlines of the arterial tree

# Application settings
SETTING_TOOLBAR_INITIALIZED = "Taranis/ToolbarInitialized"
SETTING_SHOW_AT_STARTUP = "Taranis/ShowToolbarAtStartup"
DEFAULT_SHOW_AT_STARTUP = False   # the toolbar appears when Taranis is opened or a case is started
SETTING_MODELS_FOLDER = "Taranis/ModelsFolder"
SETTING_DISCLAIMER_ACCEPTED = "Taranis/DisclaimerAccepted"


def settingBool(key, default):
    return slicer.util.settingsValue(key, default, converter=slicer.util.toBool)


def settingText(key, default=""):
    value = slicer.util.settingsValue(key, default)
    return value if isinstance(value, str) else default


def setSetting(key, value):
    settings = qt.QSettings()
    settings.setValue(key, value)
    settings.sync()


# -- Case node ---------------------------------------------------------------------------------------------------

class TaranisCase:
    """Wrapper around the case parameter node (vtkMRMLScriptedModuleNode). One case per scene."""

    def __init__(self, node):
        self.node = node

    # -- Finding and creating --

    @staticmethod
    def findNode():
        for node in slicer.util.getNodesByClass("vtkMRMLScriptedModuleNode"):
            if node.GetAttribute(CASE_ATTRIBUTE) == "1":
                return node
        return None

    @classmethod
    def find(cls):
        node = cls.findNode()
        return cls(node) if node is not None else None

    @classmethod
    def create(cls, name, caseID):
        node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScriptedModuleNode", "Taranis case")
        node.SetAttribute(CASE_ATTRIBUTE, "1")
        node.SetHideFromEditors(True)
        case = cls(node)
        case.setParameters({P_VERSION: CASE_VERSION, P_NAME: name, P_ID: caseID,
                            P_CREATED: datetime.datetime.now().isoformat(timespec="seconds")})
        return case

    def isValid(self):
        return self.node is not None and self.node.GetScene() is not None

    # -- Parameters --

    def param(self, key, default=""):
        value = self.node.GetParameter(key)
        return value if value else default

    def setParam(self, key, value):
        value = "" if value is None else str(value)
        if self.node.GetParameter(key) != value:
            self.node.SetParameter(key, value)

    def setParameters(self, values):
        wasModifying = self.node.StartModify()
        try:
            for key, value in values.items():
                self.setParam(key, value)
        finally:
            self.node.EndModify(wasModifying)

    def flag(self, key):
        return self.param(key) == "true"

    def setFlag(self, key, value):
        self.setParam(key, "true" if value else "")

    @property
    def name(self):
        return self.param(P_NAME)

    @property
    def caseID(self):
        return self.param(P_ID)

    def title(self):
        return f"{self.name} ({self.caseID})" if self.caseID else self.name

    # -- Roles --

    def roleNode(self, role):
        return self.node.GetNodeReference(role)

    def setRoleNode(self, role, node):
        newID = node.GetID() if node is not None else None
        oldNode = self.roleNode(role)
        if (oldNode.GetID() if oldNode else None) != newID:
            self.node.SetNodeReferenceID(role, newID)

    def roleType(self, role):
        return self.param(P_ROLE_TYPE + role) or None

    def setRoleType(self, role, imageType):
        self.setParam(P_ROLE_TYPE + role, imageType or "")

    def roleNodes(self):
        return {role: self.roleNode(role) for role in R.VOLUME_ROLES}

    # -- Processing choices --

    @property
    def mode(self):
        return self.param(P_MODE)

    def setMode(self, mode):
        self.setParam(P_MODE, mode)

    @property
    def microspheres(self):
        return self.param(P_MICROSPHERES, R.MICROSPHERES_GLASS)

    @property
    def doseMethod(self):
        method = self.param(P_DOSE_METHOD, DK.METHOD_LDM)
        return method if method in DK.METHODS else DK.METHOD_LDM

    @property
    def doseNuclide(self):
        """Therapy radionuclide: the user's choice, else the one of the dosimetry image (detectedNuclide), else
        Y-90."""
        nuclide = self.param(P_DOSE_NUCLIDE, "")
        if nuclide in DK.NUCLIDES:
            return nuclide
        return self.detectedNuclide() or DK.DEFAULT_NUCLIDE

    @property
    def doseNuclideIsAuto(self):
        return self.param(P_DOSE_NUCLIDE, "") not in DK.NUCLIDES

    def detectedNuclide(self):
        """Therapy radionuclide of the dosimetry image (its type, DICOM half-life or names), or ""."""
        node = self.roleNode(R.ROLE_DOSIMETRY)
        if node is None:
            return ""
        try:
            info = volumeInfo(node)
        except Exception as e:
            logging.warning(f"Taranis: could not read the radionuclide of '{node.GetName()}': {e}")
            info = R.VolumeInfo(nodeID=node.GetID())
        nuclide = R.therapyNuclide(self.roleType(R.ROLE_DOSIMETRY), info.radionuclideHalfLife,
                                   f"{info.radionuclide} {info.radiopharmaceutical} {node.GetName()} "
                                   f"{getattr(info, 'seriesDescription', '') or ''}")
        return nuclide if nuclide in DK.NUCLIDES else ""

    def conversionFactor(self):
        """J/GBq of the therapy radionuclide (lung dose of the LSF step)."""
        return DK.NUCLIDES[self.doseNuclide]["conversionFactor"]

    def lsfValue(self):
        text = self.param(P_LSF_VALUE)
        try:
            return float(text) if text else None
        except ValueError:
            return None

    def setLsf(self, value, source, lungMassG=None, details="", issues=""):
        self.setParameters({P_LSF_VALUE: "" if value is None else f"{float(value):.4f}", P_LSF_SOURCE: source or "",
                            P_LSF_LUNG_MASS: "" if lungMassG is None else f"{float(lungMassG):.1f}",
                            P_LSF_SKIPPED: "", P_LSF_DETAILS: details or "", P_LSF_ISSUES: issues or ""})

    def plannedActivityGBq(self):
        try:
            value = float(self.param(P_PLANNED_ACTIVITY))
        except ValueError:
            return None
        return value if value > 0 else None

    def lungMassG(self):
        try:
            return float(self.param(P_LSF_LUNG_MASS))
        except ValueError:
            return None

    def primaryVolume(self):
        for role in (R.ROLE_REFERENCE, R.ROLE_DOSIMETRY_ANATOMY, R.ROLE_DOSIMETRY):
            node = self.roleNode(role)
            if node is not None:
                return node
        return None


# -- Volume metadata -----------------------------------------------------------------------------------------------

_dicomCache = {}


def _sourceFile(volumeNode):
    """DICOM file a volume was made from: its first instance when loaded from the DICOM database, otherwise the
    raw projection file of a SPECT reconstructed on load by DICOMSpectRecon (attribute SPECTRecon.SourceFile: the
    reconstructed volume has no DICOM.instanceUIDs). "" if neither."""
    uids = (volumeNode.GetAttribute("DICOM.instanceUIDs") or "").split()
    if uids and slicer.dicomDatabase is not None:
        try:
            fileName = slicer.dicomDatabase.fileForInstance(uids[0])
        except Exception:
            fileName = ""
        if fileName and os.path.exists(fileName):
            return fileName
    fileName = volumeNode.GetAttribute("SPECTRecon.SourceFile") or ""
    return fileName if fileName and os.path.exists(fileName) else ""


# Voxel units of a DICOMSpectRecon reconstruction (attribute SPECTRecon.Units) as DICOM Units (0054,1001)
_SPECT_RECON_UNITS = {"Bq/ml": "BQML", "SUVbw": "GML", "SUL": "GML", "counts": "CNTS"}


def _dicomHeader(volumeNode):
    """pydicom dataset of the first instance of a DICOM-loaded volume, or of the raw projections of a SPECT
    reconstructed on load by DICOMSpectRecon (None if not from DICOM)."""
    fileName = _sourceFile(volumeNode)
    if not fileName:
        return None
    try:
        import pydicom
        return pydicom.dcmread(fileName, stop_before_pixels=True, force=True)
    except Exception as e:
        logging.warning(f"Taranis: could not read DICOM header of '{volumeNode.GetName()}': {e}")
        return None


def _dicomFields(volumeNode):
    key = (volumeNode.GetID(), volumeNode.GetAttribute("DICOM.instanceUIDs") or "",
           volumeNode.GetAttribute("SPECTRecon.SourceFile") or "")
    if key in _dicomCache:
        return _dicomCache[key]
    fields = {}
    dataset = _dicomHeader(volumeNode)
    if dataset is not None:
        def text(name):
            value = dataset.get(name, "")
            return str(value).strip() if value is not None else ""
        fields = {
            "modality": text("Modality"),
            "seriesDescription": text("SeriesDescription"),
            "units": text("Units"),
            "frameOfReferenceUID": text("FrameOfReferenceUID"),
            "studyUID": text("StudyInstanceUID"),
            "patientName": text("PatientName"),
            "patientID": text("PatientID"),
            "acquisitionDateTime": (R.dicomDateTime(text("AcquisitionDate"), text("AcquisitionTime"))
                                    or R.dicomDateTime(text("SeriesDate"), text("SeriesTime"))
                                    or R.dicomDateTime(text("StudyDate"), text("StudyTime"))),
            "fromDicom": True,
        }
        try:
            sequence = dataset.get("RadiopharmaceuticalInformationSequence")
            if sequence:
                item = sequence[0]
                fields["radiopharmaceutical"] = str(item.get("Radiopharmaceutical", "") or "")
                codes = item.get("RadionuclideCodeSequence")
                if codes:
                    fields["radionuclide"] = str(codes[0].get("CodeMeaning", "") or "")
                halfLife = item.get("RadionuclideHalfLife")
                if halfLife not in (None, ""):
                    fields["radionuclideHalfLife"] = float(halfLife)
        except Exception:
            pass
        # A SPECT reconstructed on load: the header is that of its raw projections, so the units of the
        # reconstruction come from DICOMSpectRecon (counts, or Bq/ml with its calibration)
        reconUnits = volumeNode.GetAttribute("SPECTRecon.Units")
        if reconUnits and not volumeNode.GetAttribute("DICOM.instanceUIDs"):
            fields["units"] = _SPECT_RECON_UNITS.get(reconUnits, fields["units"])
            if not fields.get("radionuclide"):
                fields["radionuclide"] = volumeNode.GetAttribute("SPECTRecon.Isotope") or ""
    _dicomCache[key] = fields
    return fields


def volumeInfo(volumeNode):
    """roles.VolumeInfo for a scalar volume node."""
    info = R.VolumeInfo(nodeID=volumeNode.GetID(), name=volumeNode.GetName() or "")
    for key, value in _dicomFields(volumeNode).items():
        setattr(info, key, value)
    imageData = volumeNode.GetImageData()
    if imageData is not None and imageData.GetNumberOfPoints() > 0:
        info.minValue = float(imageData.GetScalarRange()[0])
        bounds = [0.0] * 6
        volumeNode.GetRASBounds(bounds)
        info.bounds = tuple(bounds)
    return info


def candidateVolumes():
    """Scalar volumes the user can assign to a role (no label maps, no hidden helper volumes)."""
    volumes = []
    for node in slicer.util.getNodesByClass("vtkMRMLScalarVolumeNode"):
        if node.IsA("vtkMRMLLabelMapVolumeNode") or node.GetHideFromEditors():
            continue
        if node.GetAttribute("Taranis.Role") or node.GetAttribute("EasyReg.OverlayOf"):
            continue  # dose maps and display copies made by the suite
        volumes.append(node)
    return volumes
