"""Radioactive decay, activity units and draw-volume math of the Radionuclide Decay Calc module.

Pure Python (no Slicer), so it can be unit tested outside Slicer. Activities are handled in Bq internally.
Half-lives: NNDC NuDat 3 / DDEP (LNHB) recommended values.
"""

import datetime
import math

# -- Activity units --------------------------------------------------------------------------------------------------
CI_IN_BQ = 3.7e10
UNITS = {                 # unit -> Bq
    "µCi": 3.7e4,
    "mCi": 3.7e7,
    "Ci": CI_IN_BQ,
    "kBq": 1e3,
    "MBq": 1e6,
    "GBq": 1e9,
}
UNIT_ORDER = ["kBq", "MBq", "GBq", "µCi", "mCi", "Ci"]
DEFAULT_UNIT = "MBq"
# Decimals shown in the spin boxes of each unit (enough to keep ~5 significant digits for typical activities)
UNIT_DECIMALS = {"kBq": 1, "MBq": 3, "GBq": 5, "µCi": 2, "mCi": 4, "Ci": 7}


def toBq(value, unit):
    if unit not in UNITS:
        raise ValueError(f"Unknown activity unit '{unit}'")
    return float(value) * UNITS[unit]


def fromBq(bq, unit):
    if unit not in UNITS:
        raise ValueError(f"Unknown activity unit '{unit}'")
    return float(bq) / UNITS[unit]


def convert(value, fromUnit, toUnit):
    return fromBq(toBq(value, fromUnit), toUnit)


# -- Half-life units -------------------------------------------------------------------------------------------------
TIME_UNITS = {"s": 1.0 / 3600.0, "min": 1.0 / 60.0, "h": 1.0, "d": 24.0}   # unit -> hours

# name, half-life value, unit of that value (the unit it is shown in)
NUCLIDES = [
    ("F-18", 109.77, "min"),
    ("Ga-68", 67.71, "min"),
    ("Tc-99m", 6.0067, "h"),
    ("Lu-177", 6.647, "d"),
    ("I-131", 8.0252, "d"),
    ("Y-90", 64.05, "h"),
    ("Ho-166", 26.824, "h"),
    ("C-11", 20.364, "min"),
    ("N-13", 9.965, "min"),
    ("O-15", 122.24, "s"),
    ("Rb-82", 1.2575, "min"),
    ("Cu-64", 12.701, "h"),
    ("Zr-89", 78.41, "h"),
    ("Ga-67", 3.2617, "d"),
    ("In-111", 2.8047, "d"),
    ("I-123", 13.2232, "h"),
    ("I-124", 4.176, "d"),
    ("Tl-201", 3.0421, "d"),
    ("Xe-133", 5.2475, "d"),
    ("Sm-153", 46.284, "h"),
    ("Re-188", 17.004, "h"),
    ("Sr-89", 50.563, "d"),
    ("Ra-223", 11.43, "d"),
    ("Ac-225", 9.920, "d"),
]
CUSTOM = "Custom"
DEFAULT_NUCLIDE = "F-18"


def nuclideHalfLifeHours(name):
    for nuclide, value, unit in NUCLIDES:
        if nuclide == name:
            return value * TIME_UNITS[unit]
    raise ValueError(f"Unknown radionuclide '{name}'")


def halfLifeToHours(value, unit):
    if unit not in TIME_UNITS:
        raise ValueError(f"Unknown time unit '{unit}'")
    return float(value) * TIME_UNITS[unit]


# -- Decay -----------------------------------------------------------------------------------------------------------
def decayFactor(elapsedHours, halfLifeHours):
    """A(t)/A0 = 2^(-t/T). Negative elapsed time (back-calculation) gives a factor > 1."""
    if halfLifeHours <= 0:
        raise ValueError("Half-life must be positive")
    return math.pow(2.0, -float(elapsedHours) / float(halfLifeHours))


def decayedActivity(activity, elapsedHours, halfLifeHours):
    """Activity after elapsedHours (any unit in, same unit out)."""
    return float(activity) * decayFactor(elapsedHours, halfLifeHours)


def aware(dt, offsetMinutes):
    """Naive wall-clock datetime + UTC offset (minutes) -> timezone-aware datetime."""
    return dt.replace(tzinfo=datetime.timezone(datetime.timedelta(minutes=int(offsetMinutes))))


def elapsedHours(calibration, calibrationOffsetMinutes, current, currentOffsetMinutes):
    """Hours from the calibration to the current time, each given as wall clock + its own UTC offset.
    Negative when the current time is before the calibration (back-calculation)."""
    delta = aware(current, currentOffsetMinutes) - aware(calibration, calibrationOffsetMinutes)
    return delta.total_seconds() / 3600.0


def localOffsetMinutes(when=None):
    """UTC offset of this computer's time zone at 'when' (naive local time; default now), in minutes."""
    when = when or datetime.datetime.now()
    offset = when.astimezone().utcoffset()
    return int(round(offset.total_seconds() / 60.0)) if offset is not None else 0


# Offsets in use around the world (minutes)
UTC_OFFSETS = [m * 60 for m in range(-12, 15)] + [-570, -210, 210, 270, 330, 345, 390, 525, 570, 630, 765]
UTC_OFFSETS = sorted(set(UTC_OFFSETS))


def formatOffset(minutes):
    sign = "+" if minutes >= 0 else "−"
    minutes = abs(int(minutes))
    return f"UTC{sign}{minutes // 60:02d}:{minutes % 60:02d}"


def formatDuration(hours):
    """'1 d 2 h 05 min' style (sign kept), for the elapsed-time label."""
    sign = "−" if hours < 0 else ""
    totalMinutes = int(round(abs(hours) * 60.0))
    days, rest = divmod(totalMinutes, 24 * 60)
    h, m = divmod(rest, 60)
    if days:
        return f"{sign}{days} d {h} h {m:02d} min"
    if h:
        return f"{sign}{h} h {m:02d} min"
    return f"{sign}{m} min"


def formatNumber(value, significant=4):
    """Readable number with about 'significant' digits, no scientific notation for usual ranges."""
    if value == 0 or not math.isfinite(value):
        return f"{value:g}"
    magnitude = int(math.floor(math.log10(abs(value))))
    decimals = max(0, significant - 1 - magnitude)
    if decimals > 9:
        return f"{value:.{significant - 1}e}"
    return f"{value:,.{decimals}f}"


# -- Volume to draw --------------------------------------------------------------------------------------------------
def concentration(vialActivity, vialVolumeML):
    """Activity per mL (unit of vialActivity)."""
    if vialVolumeML <= 0:
        raise ValueError("Vial volume must be positive")
    return float(vialActivity) / float(vialVolumeML)


def volumeToDraw(vialActivity, vialVolumeML, drawActivity):
    """mL to draw for drawActivity, both activities in the same unit (convert with toBq first)."""
    if vialActivity <= 0:
        raise ValueError("Vial activity must be positive")
    return float(drawActivity) / concentration(vialActivity, vialVolumeML)
