"""Imaging roles of a Taranis case, image types, processing modes and automatic role suggestion.

Pure Python (no Slicer imports), so the rules can be unit tested outside Slicer.
"""

import dataclasses
import datetime
import re

# -- Roles -------------------------------------------------------------------------------------------------

ROLE_DOSIMETRY = "DosimetryImage"
ROLE_DOSIMETRY_ANATOMY = "DosimetryAnatomy"
ROLE_REFERENCE = "ReferenceImage"
ROLE_METABOLIC = "MetabolicImage"
ROLE_METABOLIC_ANATOMY = "MetabolicAnatomy"
ROLE_CBCT = "CBCTImage"                       # arterial-phase CBCT (catheter angiography), for territory planning
ROLE_CBCT_PARENCHYMAL = "CBCTParenchymal"     # optional parenchymal / delayed phase or selective CBCT
ROLE_SEGMENTATION = "Segmentation"
# Auxiliary volumes: any other images the user keeps with the case (registered like the others, not used by dosimetry)
AUXILIARY_ROLES = ["AuxiliaryImage1", "AuxiliaryImage2", "AuxiliaryImage3"]

VOLUME_ROLES = [ROLE_DOSIMETRY, ROLE_DOSIMETRY_ANATOMY, ROLE_REFERENCE, ROLE_METABOLIC, ROLE_METABOLIC_ANATOMY,
                ROLE_CBCT, ROLE_CBCT_PARENCHYMAL] + AUXILIARY_ROLES
CBCT_ROLES = [ROLE_CBCT, ROLE_CBCT_PARENCHYMAL]
NON_DOSIMETRY_ROLES = CBCT_ROLES + AUXILIARY_ROLES   # their changes do not make the dosimetry outdated

# -- Image types -------------------------------------------------------------------------------------------

TYPE_MAA_SPECT = "MAA_SPECT"
TYPE_Y90_SPECT = "Y90_SPECT"
TYPE_Y90_PET = "Y90_PET"
TYPE_HO166_SCOUT = "HO166_SCOUT"     # Ho-166 scout dose SPECT (pre-therapy, Ho-166 microspheres)
TYPE_HO166_SPECT = "HO166_SPECT"     # Ho-166 SPECT after the treatment dose
TYPE_FDG_PET = "FDG_PET"
TYPE_DOTATATE_PET = "DOTATATE_PET"
TYPE_OTHER_PET = "OTHER_PET"
TYPE_CT = "CT"
TYPE_MRI = "MRI"
TYPE_CBCT = "CBCT"
TYPE_OTHER = "OTHER"

TYPE_LABELS = {
    TYPE_MAA_SPECT: "Tc-99m MAA SPECT",
    TYPE_Y90_SPECT: "Y-90 SPECT (bremsstrahlung)",
    TYPE_Y90_PET: "Y-90 PET",
    TYPE_HO166_SCOUT: "Ho-166 scout SPECT",
    TYPE_HO166_SPECT: "Ho-166 SPECT (post-therapy)",
    TYPE_FDG_PET: "FDG PET",
    TYPE_DOTATATE_PET: "DOTATATE PET (SSTR)",
    TYPE_OTHER_PET: "Other PET",
    TYPE_CT: "CT",
    TYPE_MRI: "MRI",
    TYPE_CBCT: "CBCT",
    TYPE_OTHER: "Other",
}

# Short names for the narrow type selectors of the Data step (the full name is the item's tooltip)
TYPE_SHORT_LABELS = {
    TYPE_MAA_SPECT: "MAA SPECT",
    TYPE_Y90_SPECT: "Y-90 SPECT",
    TYPE_Y90_PET: "Y-90 PET",
    TYPE_HO166_SCOUT: "Ho-166 scout",
    TYPE_HO166_SPECT: "Ho-166 SPECT",
    TYPE_FDG_PET: "FDG PET",
    TYPE_DOTATATE_PET: "DOTATATE",
    TYPE_OTHER_PET: "Other PET",
}

DOSIMETRY_TYPES = [TYPE_MAA_SPECT, TYPE_Y90_SPECT, TYPE_Y90_PET, TYPE_HO166_SCOUT, TYPE_HO166_SPECT]
HO166_TYPES = (TYPE_HO166_SCOUT, TYPE_HO166_SPECT)

# Therapy radionuclides (the physics of the dose calculation: see dosekernel.NUCLIDES and doseguard.ISOTOPES)
NUCLIDE_Y90 = "Y-90"
NUCLIDE_HO166 = "Ho-166"
METABOLIC_TYPES = [TYPE_FDG_PET, TYPE_DOTATATE_PET, TYPE_OTHER_PET]
ANATOMY_TYPES = [TYPE_CT, TYPE_MRI]

ROLE_TYPES = {
    ROLE_DOSIMETRY: DOSIMETRY_TYPES,
    ROLE_DOSIMETRY_ANATOMY: ANATOMY_TYPES,
    ROLE_REFERENCE: ANATOMY_TYPES,
    ROLE_METABOLIC: METABOLIC_TYPES,
    ROLE_METABOLIC_ANATOMY: ANATOMY_TYPES,
    ROLE_CBCT: [TYPE_CBCT],
    ROLE_CBCT_PARENCHYMAL: [TYPE_CBCT],
}
ROLE_TYPES.update({role: DOSIMETRY_TYPES + METABOLIC_TYPES + ANATOMY_TYPES + [TYPE_CBCT, TYPE_OTHER]
                   for role in AUXILIARY_ROLES})

# role -> (label, requirement text, tooltip)
ROLE_INFO = {
    ROLE_DOSIMETRY: (
        "Dosimetry image", "Required",
        "Tc-99m MAA SPECT or Ho-166 scout SPECT (pre-therapy), Y-90 SPECT, Y-90 PET or Ho-166 SPECT "
        "(post-therapy). The dose is calculated on this image."),
    ROLE_DOSIMETRY_ANATOMY: (
        "Its anatomical image", "Required: this or the reference",
        "The CT (or MRI) acquired together with the dosimetry image, e.g. the CT of the SPECT/CT or PET/CT."),
    ROLE_REFERENCE: (
        "Reference image", "Required: this or the anatomical image above",
        "Diagnostic CT or MRI. When present, segmentations are drawn on it and the other images are registered "
        "to it."),
    ROLE_METABOLIC: (
        "Metabolic image", "Optional",
        "FDG or DOTATATE PET, used to delineate tumours."),
    ROLE_METABOLIC_ANATOMY: (
        "Its anatomical image", "Optional (recommended with a metabolic image)",
        "The CT (or MRI) of the metabolic PET/CT. Makes registration of the metabolic image robust."),
    ROLE_CBCT: (
        "CBCT (arterial)", "Optional: territory planning",
        "Cone-beam CT acquired during catheter angiography with contrast injected at the catheter tip. Used to "
        "extract the arterial tree and predict the territory of a planned catheter position (Planning step)."),
    ROLE_CBCT_PARENCHYMAL: (
        "CBCT (parenchymal)", "Optional",
        "Parenchymal / delayed phase of a dual-phase CBCT, or a selective CBCT from the planned position. Used "
        "for the perfused volume from contrast enhancement."),
    ROLE_SEGMENTATION: (
        "Segmentation", "Required for dosimetry",
        "The master segmentation of the case (whole liver, perfused volumes, tumours, lungs, ...)."),
}
ROLE_INFO.update({role: (
    f"Auxiliary volume {index + 1}", "Optional",
    "Any other image to keep with the case, e.g. another MRI phase, a prior CT or another PET. It can be registered "
    "to the primary image (Registration step, optional) and shown with the case; it is not used by the dosimetry.")
    for index, role in enumerate(AUXILIARY_ROLES)})


def isFunctionalType(imageType):
    return imageType in DOSIMETRY_TYPES or imageType in METABOLIC_TYPES

# -- Scenario and processing mode ------------------------------------------------------------------------

SCENARIO_PRE = "pre"
SCENARIO_POST = "post"
SCENARIO_LABELS = {SCENARIO_PRE: "Pre-therapy planning", SCENARIO_POST: "Post-therapy verification"}

MODE_RELATIVE = "relative"
MODE_ABSOLUTE = "absolute"
MODE_LABELS = {MODE_RELATIVE: "Patient-relative", MODE_ABSOLUTE: "Absolute"}
MODE_MODULES = {MODE_RELATIVE: "RadioembolizationDosimetryRelative",
                MODE_ABSOLUTE: "RadioembolizationDosimetryAbsolute"}

MICROSPHERES_GLASS = "glass"
MICROSPHERES_RESIN = "resin"
MICROSPHERE_LABELS = {MICROSPHERES_GLASS: "Glass microspheres", MICROSPHERES_RESIN: "Resin microspheres"}


def scenarioForType(imageType):
    if imageType in (TYPE_MAA_SPECT, TYPE_HO166_SCOUT):
        return SCENARIO_PRE
    if imageType in (TYPE_Y90_SPECT, TYPE_Y90_PET, TYPE_HO166_SPECT):
        return SCENARIO_POST
    return None


def modeOptions(imageType):
    """[(mode, allowed, note)] for a dosimetry image type."""
    if imageType == TYPE_MAA_SPECT:
        return [(MODE_RELATIVE, True, ""),
                (MODE_ABSOLUTE, False, "Not possible: MAA activity is not the Y-90 activity.")]
    if imageType == TYPE_Y90_SPECT:
        return [(MODE_RELATIVE, True, "Recommended for bremsstrahlung SPECT."),
                (MODE_ABSOLUTE, True, "Only for a quantitatively calibrated reconstruction (Bq/mL).")]
    if imageType == TYPE_Y90_PET:
        return [(MODE_RELATIVE, True, ""),
                (MODE_ABSOLUTE, True, "Recommended for quantitative Y-90 PET.")]
    if imageType == TYPE_HO166_SCOUT:
        return [(MODE_RELATIVE, True, ""),
                (MODE_ABSOLUTE, False, "Not possible: the scout activity is not the treatment activity.")]
    if imageType == TYPE_HO166_SPECT:
        return [(MODE_RELATIVE, True, ""),
                (MODE_ABSOLUTE, True, "Only for a quantitatively calibrated Ho-166 reconstruction (Bq/mL).")]
    return [(MODE_RELATIVE, True, ""), (MODE_ABSOLUTE, False, "Select the dosimetry image type first.")]


def unitsAreActivityConcentration(unitText):
    """True for voxel units such as Bq/mL, kBq/ml or MBq/mL (DICOM BQML)."""
    text = (unitText or "").strip().lower().replace(" ", "")
    return text == "bqml" or text.endswith("bq/ml")


# Physical half-lives (s) used to name the radionuclide a PET was acquired with (DICOM (0018,1075))
Y90_HALF_LIFE_S = 230580.0
_HALF_LIVES_S = [("Y-90", Y90_HALF_LIFE_S), ("F-18", 6586.2), ("Ga-68", 4062.6), ("C-11", 1223.4),
                 ("N-13", 597.9), ("O-15", 122.2), ("Rb-82", 76.4), ("Cu-64", 45720.0), ("Zr-89", 282276.0),
                 ("I-124", 360806.0)]
_HALF_LIFE_TOLERANCE = 0.02
_NON_Y90_NUCLIDE_WORDS = ["fluor", "f18", "f-18", "18f", "^18^f", "fdg", "fludeoxyglucose", "psma", "choline", "gallium", "ga68",
                          "ga-68", "68ga", "^68^ga", "dota", "carbon", "c11", "c-11", "11c", "nitrogen", "n13",
                          "ammonia", "oxygen", "o15", "water", "rubidium", "rb82", "copper", "cu64", "zirconium",
                          "zr89", "iodine", "i124"]


def radionuclideProblem(modality, halfLifeSeconds, nuclideText):
    """Description of the wrong radionuclide a PET was acquired with (e.g. "F-18 (half-life 109.8 min)"),
    or "" when it is Y-90 or unknown.

    The scanner takes both the decay correction and the positron branching ratio from the selected radionuclide,
    so a Y-90 PET acquired as F-18 has Bq/mL values about 30 000 times too low. The DICOM half-life (0018,1075) is
    the number the scanner actually used and decides; without it the radionuclide / radiopharmaceutical names are
    used. Only PET is checked: bremsstrahlung SPECT is often acquired with a Tc-99m protocol and calibrated
    separately."""
    if (modality or "").upper() != "PT":
        return ""
    if halfLifeSeconds and halfLifeSeconds > 0:
        if abs(halfLifeSeconds / Y90_HALF_LIFE_S - 1) <= _HALF_LIFE_TOLERANCE:
            return ""
        name = next((n for n, t in _HALF_LIVES_S if abs(halfLifeSeconds / t - 1) <= _HALF_LIFE_TOLERANCE), "")
        minutes = halfLifeSeconds / 60.0
        duration = f"{minutes:.1f} min" if minutes < 120 else f"{minutes / 60.0:.1f} h"
        return f"{name} (half-life {duration})" if name else f"a radionuclide with a half-life of {duration}"
    text = (nuclideText or "").strip()
    lowered = text.lower()
    if not text or _contains(lowered, _Y90_WORDS):
        return ""
    if _contains(lowered, _NON_Y90_NUCLIDE_WORDS):
        return text
    return ""


HO166_HALF_LIFE_S = 96566.0   # 26.824 h


def therapyNuclide(imageType=None, halfLifeSeconds=None, nuclideText=""):
    """Therapy radionuclide of a dosimetry image: NUCLIDE_HO166, NUCLIDE_Y90, or "" when the image does not tell
    (e.g. Tc-99m MAA: the treatment radionuclide is then the default, Y-90, or the user's choice).
    The image type decides; then the DICOM half-life (0018,1075); then the radionuclide / radiopharmaceutical
    names."""
    if imageType in HO166_TYPES:
        return NUCLIDE_HO166
    if imageType in (TYPE_Y90_SPECT, TYPE_Y90_PET):
        return NUCLIDE_Y90
    if imageType == TYPE_MAA_SPECT:
        return ""
    if halfLifeSeconds and halfLifeSeconds > 0:
        if abs(halfLifeSeconds / HO166_HALF_LIFE_S - 1) <= _HALF_LIFE_TOLERANCE:
            return NUCLIDE_HO166
        if abs(halfLifeSeconds / Y90_HALF_LIFE_S - 1) <= _HALF_LIFE_TOLERANCE:
            return NUCLIDE_Y90
    text = (nuclideText or "").lower()
    if _contains(text, _HO166_WORDS):
        return NUCLIDE_HO166
    if _contains(text, ["y90", "y-90", "90y", "^90^y", "yttrium"]):
        return NUCLIDE_Y90
    return ""


def absoluteDosimetryProblem(inputName, hasCase, caseImageName, isCaseImage, caseImageType, voxelUnits, dicomUnits,
                             modality="", halfLifeSeconds=None, nuclideText=""):
    """Reason why absolute dosimetry must not run on the selected input image, or "" when it may.

    With a Taranis case in the scene, the input must be the case's dosimetry image and its type must allow absolute
    dosimetry (as on the hub's Dosimetry step). Without a case, the image must carry activity-concentration units
    (Bq/mL) in its metadata. voxelUnits: the volume's voxel value units (e.g. "Bq/ml", "{SUVbw}g/ml");
    dicomUnits: DICOM (0054,1001) Units of its series (BQML, CNTS, GML...), used only when voxelUnits are not
    recognised. modality, halfLifeSeconds, nuclideText: see radionuclideProblem."""
    if hasCase:
        if not caseImageName:
            return ("Absolute dosimetry is locked: no dosimetry image is assigned in the Taranis case. Assign the "
                    "quantitative Y-90 PET or calibrated Y-90 SPECT in the Taranis Data step.")
        if not isCaseImage:
            return (f"Absolute dosimetry is locked: the input '{inputName}' is not the dosimetry image of the Taranis "
                    f"case ('{caseImageName}'). Select it, or change the assignment in the Taranis Data step.")
        if not caseImageType:
            return ("Absolute dosimetry is locked: the type of the dosimetry image is not set. Set it (Y-90 PET or "
                    "Y-90 SPECT) in the Taranis Data step.")
        if not modeAllowed(caseImageType, MODE_ABSOLUTE):
            note = next((n for m, _, n in modeOptions(caseImageType) if m == MODE_ABSOLUTE), "")
            return (f"Absolute dosimetry is locked for a {TYPE_LABELS.get(caseImageType, caseImageType)}"
                    + (f": {note}" if note else ".") + " Use patient-relative dosimetry.")
    nuclide = radionuclideProblem(modality, halfLifeSeconds, nuclideText)
    if nuclide:
        return (f"Absolute dosimetry is locked: '{inputName}' was acquired as {nuclide}, not Y-90. The scanner used "
                "the wrong decay and positron branching ratio, so its Bq/mL values are not Y-90 activity. Use "
                "patient-relative dosimetry, or reconstruct the PET with Y-90 as the radionuclide.")
    # The voxel units describe the array as loaded and win over the series' DICOM Units: a PET loaded as SUV keeps
    # the BQML header of its series. The header decides only when the array carries no recognised units.
    voxelIsSuv = "suv" in (voxelUnits or "").lower()
    if unitsAreActivityConcentration(voxelUnits):
        return ""
    if not voxelIsSuv and (dicomUnits or "").upper() == UNITS_QUANTITATIVE:
        return ""
    if hasCase and not voxelUnits and not dicomUnits:
        return ""   # e.g. loaded from a file without metadata: the user assigned it as quantitative in the case
    if voxelIsSuv or (dicomUnits or "").upper() == UNITS_SUV:
        return (f"Absolute dosimetry is locked: '{inputName}' is in SUV, not in activity concentration (Bq/mL). "
                "Load the PET in Bq/mL.")
    if (dicomUnits or "").upper() == UNITS_COUNTS:
        return (f"Absolute dosimetry is locked: '{inputName}' is in counts, not in activity concentration (Bq/mL). "
                "Use patient-relative dosimetry, or a quantitatively reconstructed image.")
    return (f"Absolute dosimetry is locked: '{inputName}' is not recognised as a quantitative image (no Bq/mL "
            "units in its metadata). Load the quantitative Y-90 PET / SPECT from DICOM, or start a Taranis case and "
            "assign it as the dosimetry image (Data step).")


def defaultMode(imageType):
    return MODE_ABSOLUTE if imageType == TYPE_Y90_PET else MODE_RELATIVE


def modeAllowed(imageType, mode):
    return any(m == mode and allowed for m, allowed, _ in modeOptions(imageType))


# -- Volume information -------------------------------------------------------------------------------------

UNITS_QUANTITATIVE = "BQML"
UNITS_COUNTS = "CNTS"
UNITS_SUV = "GML"


@dataclasses.dataclass
class VolumeInfo:
    """What Taranis knows about a loaded volume (from DICOM tags when available, otherwise from its name)."""
    nodeID: str
    name: str = ""
    modality: str = ""               # DICOM modality: NM, PT, CT, MR ("" if unknown)
    seriesDescription: str = ""
    units: str = ""                  # DICOM (0054,1001): BQML, CNTS, GML, ...
    radiopharmaceutical: str = ""
    radionuclide: str = ""
    radionuclideHalfLife: float = None   # s, DICOM (0018,1075) (None if unknown)
    frameOfReferenceUID: str = ""
    studyUID: str = ""
    acquisitionDateTime: str = ""    # ISO format, "" if unknown
    patientName: str = ""
    patientID: str = ""
    minValue: float = None
    bounds: tuple = None             # world RAS bounds (xmin, xmax, ymin, ymax, zmin, zmax)
    fromDicom: bool = False

    def dateTime(self):
        return parseDateTime(self.acquisitionDateTime)


def parseDateTime(text):
    if not text:
        return None
    try:
        return datetime.datetime.fromisoformat(text)
    except ValueError:
        return None


def dicomDateTime(date, time=""):
    """ISO date-time from DICOM DA and TM strings ("" if the date is invalid)."""
    date = (date or "").strip()
    time = (time or "").strip().split(".")[0]
    if len(date) != 8 or not date.isdigit():
        return ""
    time = (time + "000000")[:6] if time.isdigit() else "000000"
    try:
        value = datetime.datetime(int(date[:4]), int(date[4:6]), int(date[6:8]),
                                  int(time[:2]), int(time[2:4]), int(time[4:6]))
    except ValueError:
        return ""
    return value.isoformat()


# -- Classification ---------------------------------------------------------------------------------------

_Y90_WORDS = ["y90", "y-90", "90y", "yttrium", "bremss", "brems", "sirt", "tare", "theraspheres", "therasphere",
              "sirspheres", "sir-spheres"]
_HO166_WORDS = ["ho166", "ho-166", "166ho", "^166^ho", "holmium", "quirem"]
_SCOUT_WORDS = ["scout"]
_MAA_WORDS = ["maa", "technetium", "tc99", "tc-99", "99mtc", "tc99m", "shunt", "lsf", "macroaggregated"]
_FDG_WORDS = ["fdg", "fluorodeoxyglucose", "fludeoxyglucose"]
_DOTA_WORDS = ["dota", "tate", "dotatoc", "dotanoc", "gallium", "ga68", "ga-68", "68ga", "cu64", "64cu",
               "copper", "somatostatin", "sstr"]
_MR_TOKENS = {"mr", "mri", "t1", "t2", "t1w", "t2w", "dixon", "vibe", "lava", "thrive", "flair", "dwi", "adc",
              "hbp", "eob", "primovist", "gadoxetic"}
_CT_TOKENS = {"ct", "cect", "ldct", "ctac", "ac_ct", "ctpv", "cta"}
_REFERENCE_WORDS = ["diagnostic", "contrast", "arterial", "portal", "venous", "cect", "triphasic", "late",
                    "delayed", "hbp", "eob", "dynamic"]
_SUV_WORDS = ["suv"]
# Cone-beam CT: generic words only (no product names in the code); DICOM XA (or CT) with these words in the name
_CBCT_WORDS = ["cbct", "cone beam", "cone-beam", "conebeam", "rotational", "c-arm", "carm", "3d angio",
               "3dra", "3d-ra"]
_CBCT_TOKENS = {"cbct", "xa", "dyna", "dynact", "xper", "xperct", "innova"}
_CBCT_PARENCHYMAL_WORDS = ["parench", "delay", "late", "venous", "2nd", "second", "phase 2", "pv", "selective"]


def _text(info):
    return " ".join([info.name or "", info.seriesDescription or "", info.radiopharmaceutical or "",
                     info.radionuclide or ""]).lower()


def _tokens(text):
    return set(t for t in re.split(r"[^a-z0-9]+", text) if t)


def _contains(text, words):
    return any(word in text for word in words)


def isCbct(info):
    """Cone-beam CT from catheter angiography: DICOM XA (3D), or a CT / unknown series named as a CBCT."""
    if (info.modality or "").upper() == "XA":
        return True
    if info.modality and info.modality not in ("CT", "OT"):
        return False
    text = _text(info)
    return _contains(text, _CBCT_WORDS) or bool(_tokens(text) & _CBCT_TOKENS)


def looksParenchymal(info):
    return _contains(_text(info), _CBCT_PARENCHYMAL_WORDS)


def guessModality(info):
    """NM, PT, CT, MR, XA (cone-beam CT) or "" (DICOM modality wins; otherwise the name and the value range are
    used). A CT-labelled series named as a CBCT is XA: its grey values are not calibrated HU."""
    if isCbct(info):
        return "XA"
    if info.modality in ("NM", "PT", "CT", "MR"):
        return info.modality
    text = _text(info)
    tokens = _tokens(text)
    functional = ""
    if "spect" in text or "nm" in tokens or _contains(text, ["maa", "bremss"]):
        functional = "NM"
    elif "pet" in tokens or re.search(r"pet(?![a-z])", text):
        functional = "PT"
    anatomical = ""
    if tokens & _MR_TOKENS:
        anatomical = "MR"
    elif tokens & _CT_TOKENS:
        anatomical = "CT"
    lowValues = info.minValue is not None and info.minValue <= -500
    if functional and anatomical:
        # e.g. "PET/CT": decide from the values (CT has air at about -1000 HU)
        return anatomical if (anatomical == "CT" and lowValues) else functional
    if functional:
        return functional
    if anatomical:
        return anatomical
    return "CT" if lowValues else ""


def guessType(info):
    """Suggested image type (one of TYPE_*) or None."""
    modality = guessModality(info)
    text = _text(info)
    if modality == "NM":
        if _contains(text, _HO166_WORDS):
            return TYPE_HO166_SCOUT if _contains(text, _SCOUT_WORDS) else TYPE_HO166_SPECT
        if _contains(text, _MAA_WORDS):
            return TYPE_MAA_SPECT
        if _contains(text, _Y90_WORDS):
            return TYPE_Y90_SPECT
        return None
    if modality == "PT":
        if _contains(text, _Y90_WORDS):
            return TYPE_Y90_PET
        if _contains(text, _FDG_WORDS):
            return TYPE_FDG_PET
        if _contains(text, _DOTA_WORDS):
            return TYPE_DOTATATE_PET
        return None
    if modality == "CT":
        return TYPE_CT
    if modality == "MR":
        return TYPE_MRI
    if modality == "XA":
        return TYPE_CBCT
    return None


def isFunctional(info):
    return guessModality(info) in ("NM", "PT")


def isAnatomical(info):
    return guessModality(info) in ("CT", "MR")


def looksLikeReference(info):
    return guessModality(info) == "MR" or _contains(_text(info), _REFERENCE_WORDS)


def looksLikeSuv(info):
    return info.units == UNITS_SUV or _contains(_text(info), _SUV_WORDS)


# -- Pairing -----------------------------------------------------------------------------------------------

HYBRID_TIME_WINDOW_HOURS = 2.0


def boundsOverlapFraction(boundsA, boundsB):
    """Intersection volume divided by the smaller box volume (0 if either is missing)."""
    if not boundsA or not boundsB:
        return 0.0
    intersection, volumeA, volumeB = 1.0, 1.0, 1.0
    for axis in range(3):
        lowA, highA = boundsA[2 * axis], boundsA[2 * axis + 1]
        lowB, highB = boundsB[2 * axis], boundsB[2 * axis + 1]
        volumeA *= max(0.0, highA - lowA)
        volumeB *= max(0.0, highB - lowB)
        intersection *= max(0.0, min(highA, highB) - max(lowA, lowB))
    smaller = min(volumeA, volumeB)
    return intersection / smaller if smaller > 0 else 0.0


def pairingEvidence(functional, anatomical):
    """(is hybrid pair, reason) for a functional image and a candidate anatomical image."""
    if functional.frameOfReferenceUID and anatomical.frameOfReferenceUID:
        if functional.frameOfReferenceUID == anatomical.frameOfReferenceUID:
            return True, "same DICOM frame of reference"
        return False, ""
    if functional.studyUID and anatomical.studyUID and functional.studyUID == anatomical.studyUID:
        timeA, timeB = functional.dateTime(), anatomical.dateTime()
        if timeA and timeB and abs((timeA - timeB).total_seconds()) <= HYBRID_TIME_WINDOW_HOURS * 3600:
            return True, "same study, acquired together"
    if (not functional.fromDicom and not anatomical.fromDicom and guessModality(anatomical) == "CT"
            and boundsOverlapFraction(functional.bounds, anatomical.bounds) >= 0.7):
        return True, "guessed from image position (no DICOM information)"
    return False, ""


@dataclasses.dataclass
class Suggestion:
    assignments: dict   # role -> nodeID
    types: dict         # role -> image type
    notes: list         # human readable explanations


def suggestAssignments(infos):
    """Suggest roles for a list of VolumeInfo. Never assigns one volume to two roles."""
    assignments, types, notes = {}, {}, []
    used = set()

    functional = [info for info in infos if isFunctional(info)]
    anatomical = [info for info in infos if isAnatomical(info)]

    def newest(candidates):
        dated = [c for c in candidates if c.dateTime()]
        if len(dated) == len(candidates) and dated:
            return max(dated, key=lambda c: c.dateTime())
        return candidates[0]

    # 1. Dosimetry image
    dosimetryCandidates = [f for f in functional if guessType(f) in DOSIMETRY_TYPES]
    if not dosimetryCandidates:
        dosimetryCandidates = [f for f in functional if guessType(f) is None and guessModality(f) == "NM"]
    if not dosimetryCandidates:
        dosimetryCandidates = [f for f in functional if guessType(f) is None]
    dosimetry = None
    if dosimetryCandidates:
        dosimetry = newest(dosimetryCandidates)
        assignments[ROLE_DOSIMETRY] = dosimetry.nodeID
        types[ROLE_DOSIMETRY] = guessType(dosimetry)
        used.add(dosimetry.nodeID)
        if len(dosimetryCandidates) > 1:
            notes.append(f"Several possible dosimetry images; '{dosimetry.name}' was chosen (most recent).")
        if types[ROLE_DOSIMETRY] is None:
            notes.append(f"Select the type of the dosimetry image '{dosimetry.name}'.")

    # 2. Metabolic image
    metabolicCandidates = [f for f in functional if f.nodeID not in used and guessType(f) in METABOLIC_TYPES]
    metabolic = None
    if metabolicCandidates:
        metabolic = newest(metabolicCandidates)
        assignments[ROLE_METABOLIC] = metabolic.nodeID
        types[ROLE_METABOLIC] = guessType(metabolic)
        used.add(metabolic.nodeID)

    # 3. Anatomical images acquired with the functional images
    for functionalInfo, role in ((dosimetry, ROLE_DOSIMETRY_ANATOMY), (metabolic, ROLE_METABOLIC_ANATOMY)):
        if functionalInfo is None:
            continue
        for candidate in anatomical:
            if candidate.nodeID in used:
                continue
            paired, reason = pairingEvidence(functionalInfo, candidate)
            if paired:
                assignments[role] = candidate.nodeID
                types[role] = guessType(candidate)
                used.add(candidate.nodeID)
                notes.append(f"'{candidate.name}' paired with '{functionalInfo.name}': {reason}.")
                break

    # 4. CBCT (arterial, then a second CBCT as the parenchymal / selective one)
    cbcts = [info for info in infos if info.nodeID not in used and isCbct(info)]
    if cbcts:
        arterial = [c for c in cbcts if not looksParenchymal(c)] or cbcts
        first = arterial[0] if len(arterial) == 1 else min(
            arterial, key=lambda c: c.dateTime() or datetime.datetime.max)
        assignments[ROLE_CBCT] = first.nodeID
        types[ROLE_CBCT] = TYPE_CBCT
        used.add(first.nodeID)
        rest = [c for c in cbcts if c.nodeID not in used]
        if rest:
            second = ([c for c in rest if looksParenchymal(c)] or rest)[0]
            assignments[ROLE_CBCT_PARENCHYMAL] = second.nodeID
            types[ROLE_CBCT_PARENCHYMAL] = TYPE_CBCT
            used.add(second.nodeID)

    # 5. Reference image: remaining anatomical image, preferring diagnostic-looking ones, then the newest
    remaining = [a for a in anatomical if a.nodeID not in used]
    if remaining:
        preferred = [a for a in remaining if looksLikeReference(a)] or remaining
        reference = newest(preferred)
        assignments[ROLE_REFERENCE] = reference.nodeID
        types[ROLE_REFERENCE] = guessType(reference)
        used.add(reference.nodeID)

    unassigned = [info.name for info in infos if info.nodeID not in used]
    if unassigned:
        notes.append("Not assigned: " + ", ".join(f"'{n}'" for n in unassigned) + ".")
    return Suggestion(assignments, types, notes)


def suggestCaseIdentity(infos):
    """(case name, case ID) from the DICOM patient of the loaded volumes ("" when unknown)."""
    for info in infos:
        if info.patientName or info.patientID:
            name = (info.patientName or "").replace("^", " ").strip()
            return name, (info.patientID or "").strip()
    return "", ""
