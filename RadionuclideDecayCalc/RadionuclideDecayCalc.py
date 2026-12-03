import datetime
import os
import unittest

import ctk
import qt
import slicer
from slicer.ScriptedLoadableModule import (ScriptedLoadableModule, ScriptedLoadableModuleLogic,
                                           ScriptedLoadableModuleTest, ScriptedLoadableModuleWidget)

from DecayCalcLib import decaymath as DM

# Status colours readable on both light and dark Slicer themes (text colour only, the background stays themed)
WARNING_COLOR = "#e67e22"
ERROR_COLOR = "#e74c3c"
LIVE_REFRESH_MS = 15000


#
# RadionuclideDecayCalc
#
class RadionuclideDecayCalc(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        self.parent.title = "Radionuclide Decay Calc"
        self.parent.categories = ["Nuclear Medicine"]
        self.parent.dependencies = []
        self.parent.contributors = ["Burak Demir"]
        self.parent.helpText = (
            "Decays a calibrated activity from its calibration date/time (with its time zone) to another date/time "
            "(with its own time zone), and finds the volume to draw from a vial for a wanted activity. "
            "Units: µCi, mCi, Ci, kBq, MBq, GBq; changing a unit converts the value. Half-lives: NNDC / DDEP."
        )
        self.parent.acknowledgementText = "Part of the Taranis radioembolization dosimetry suite."


#
# Small widgets
#
class ActivityInput(qt.QWidget):
    """Spin box + unit combo. Keeps the activity in Bq, so switching units only changes how it is shown."""

    def __init__(self, bq, unit=DM.DEFAULT_UNIT, readOnly=False, parent=None):
        qt.QWidget.__init__(self, parent)
        self.bq = float(bq)
        self.callbacks = []
        layout = qt.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.spin = qt.QDoubleSpinBox()
        self.spin.setRange(0.0, 1e12)
        self.spin.setReadOnly(readOnly)
        if readOnly:
            self.spin.setButtonSymbols(qt.QAbstractSpinBox.NoButtons)
        self.spin.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Fixed)
        self.combo = qt.QComboBox()
        self.combo.addItems(DM.UNIT_ORDER)
        self.combo.setCurrentText(unit)
        layout.addWidget(self.spin, 1)
        layout.addWidget(self.combo, 0)
        self._show()
        self.spin.connect("valueChanged(double)", self._onValue)
        self.combo.connect("currentIndexChanged(int)", lambda i: self._show())

    def unit(self):
        return self.combo.currentText

    def _show(self):
        unit = self.unit()
        self.spin.blockSignals(True)
        self.spin.setDecimals(DM.UNIT_DECIMALS[unit])
        self.spin.setValue(DM.fromBq(self.bq, unit))
        self.spin.blockSignals(False)

    def _onValue(self, value):
        self.bq = DM.toBq(value, self.unit())
        for callback in self.callbacks:
            callback()

    def setBq(self, bq):
        self.bq = float(bq)
        self._show()
        for callback in self.callbacks:
            callback()

    def onChanged(self, callback):
        self.callbacks.append(callback)


class ZonedDateTime(qt.QWidget):
    """Date/time edit + UTC offset combo (+ optional 'Now' checkbox that follows the clock)."""

    def __init__(self, withNow=False, parent=None):
        qt.QWidget.__init__(self, parent)
        self.callbacks = []
        layout = qt.QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.edit = qt.QDateTimeEdit()
        self.edit.setCalendarPopup(True)
        self.edit.setDisplayFormat("yyyy-MM-dd HH:mm")
        self.edit.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Fixed)
        self.zone = qt.QComboBox()
        local = DM.localOffsetMinutes()
        offsets = sorted(set(DM.UTC_OFFSETS + [local]))
        for minutes in offsets:
            label = DM.formatOffset(minutes) + (" (local)" if minutes == local else "")
            self.zone.addItem(label, minutes)
        self.zone.setCurrentIndex(offsets.index(local))
        self.zone.setToolTip("Time zone (UTC offset) of this date and time")
        layout.addWidget(self.edit, 1)
        layout.addWidget(self.zone, 0)
        self.nowCheck = None
        self.timer = None
        if withNow:
            self.nowCheck = qt.QCheckBox("Now")
            self.nowCheck.setToolTip("Follow the computer clock (refreshed every 15 s)")
            self.nowCheck.setChecked(True)
            layout.addWidget(self.nowCheck, 0)
            self.timer = qt.QTimer(self)
            self.timer.setInterval(LIVE_REFRESH_MS)
            self.timer.connect("timeout()", self._tick)
            self.nowCheck.connect("toggled(bool)", self._onNowToggled)
        self.setNow()
        self.edit.connect("dateTimeChanged(QDateTime)", lambda d: self._emit())
        self.zone.connect("currentIndexChanged(int)", lambda i: self._emit())
        if withNow:
            self._onNowToggled(True)

    def _emit(self):
        for callback in self.callbacks:
            callback()

    def onChanged(self, callback):
        self.callbacks.append(callback)

    def setDateTime(self, dt):
        self.edit.setDateTime(qt.QDateTime(qt.QDate(dt.year, dt.month, dt.day),
                                           qt.QTime(dt.hour, dt.minute, dt.second)))

    def setNow(self):
        now = datetime.datetime.now().replace(microsecond=0)
        self.setDateTime(now)
        local = DM.localOffsetMinutes(now)
        index = self.zone.findData(local)
        if index >= 0:
            self.zone.setCurrentIndex(index)

    def dateTime(self):
        d = self.edit.date
        t = self.edit.time
        return datetime.datetime(d.year(), d.month(), d.day(), t.hour(), t.minute(), t.second())

    def offsetMinutes(self):
        return int(self.zone.currentData)

    def _onNowToggled(self, on):
        self.edit.setEnabled(not on)
        self.zone.setEnabled(not on)
        if on:
            self.setNow()
            self.timer.start()
        else:
            self.timer.stop()
        self._emit()

    def _tick(self):
        if self.nowCheck is not None and self.nowCheck.checked:
            self.setNow()

    def stop(self):
        if self.timer is not None:
            self.timer.stop()


#
# RadionuclideDecayCalcWidget
#
class RadionuclideDecayCalcWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.decayedBq = None

        # -- Decay ------------------------------------------------------------------------------------------------
        decayBox = ctk.ctkCollapsibleButton()
        decayBox.text = "Decay"
        self.layout.addWidget(decayBox)
        form = qt.QFormLayout(decayBox)
        form.setFieldGrowthPolicy(qt.QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)

        self.nuclideCombo = qt.QComboBox()
        for name, value, unit in DM.NUCLIDES:
            self.nuclideCombo.addItem(name, name)
        self.nuclideCombo.addItem(DM.CUSTOM, DM.CUSTOM)
        self.nuclideCombo.setCurrentIndex(self.nuclideCombo.findData(DM.DEFAULT_NUCLIDE))
        form.addRow("Radionuclide:", self.nuclideCombo)

        halfRow = qt.QWidget()
        halfLayout = qt.QHBoxLayout(halfRow)
        halfLayout.setContentsMargins(0, 0, 0, 0)
        halfLayout.setSpacing(4)
        self.halfLifeSpin = qt.QDoubleSpinBox()
        self.halfLifeSpin.setRange(0.0001, 1e9)
        self.halfLifeSpin.setDecimals(4)
        self.halfLifeSpin.setSizePolicy(qt.QSizePolicy.Expanding, qt.QSizePolicy.Fixed)
        self.halfLifeUnit = qt.QComboBox()
        self.halfLifeUnit.addItems(list(DM.TIME_UNITS))
        halfLayout.addWidget(self.halfLifeSpin, 1)
        halfLayout.addWidget(self.halfLifeUnit, 0)
        form.addRow("Half-life:", halfRow)

        self.calibrationActivity = ActivityInput(DM.toBq(3000, "MBq"))
        form.addRow("Calibrated activity:", self.calibrationActivity)
        self.calibrationTime = ZonedDateTime(withNow=False)
        form.addRow("Calibration time:", self.calibrationTime)
        self.currentTime = ZonedDateTime(withNow=True)
        form.addRow("Current time:", self.currentTime)

        self.elapsedLabel = qt.QLabel()
        self.elapsedLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        form.addRow("Elapsed:", self.elapsedLabel)
        self.decayedActivity = ActivityInput(0.0, readOnly=True)
        self.decayedActivity.spin.setToolTip("Activity at the current time")
        boldFont = self.decayedActivity.spin.font
        boldFont.setBold(True)
        self.decayedActivity.spin.setFont(boldFont)
        form.addRow("Activity now:", self.decayedActivity)
        self.decayWarning = qt.QLabel()
        self.decayWarning.setWordWrap(True)
        self.decayWarning.visible = False
        form.addRow(self.decayWarning)

        # -- Volume calculator ------------------------------------------------------------------------------------
        volumeBox = ctk.ctkCollapsibleButton()
        volumeBox.text = "Volume calculator"
        self.layout.addWidget(volumeBox)
        vform = qt.QFormLayout(volumeBox)
        vform.setFieldGrowthPolicy(qt.QFormLayout.AllNonFixedFieldsGrow)
        vform.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)

        vialRow = qt.QWidget()
        vialLayout = qt.QHBoxLayout(vialRow)
        vialLayout.setContentsMargins(0, 0, 0, 0)
        vialLayout.setSpacing(4)
        self.vialActivity = ActivityInput(DM.toBq(3000, "MBq"))
        self.useDecayedButton = qt.QPushButton("← Now")
        self.useDecayedButton.setToolTip("Use the decayed activity (Activity now) as the vial activity")
        vialLayout.addWidget(self.vialActivity, 1)
        vialLayout.addWidget(self.useDecayedButton, 0)
        vform.addRow("Vial activity:", vialRow)

        self.vialVolume = qt.QDoubleSpinBox()
        self.vialVolume.setRange(0.001, 10000.0)
        self.vialVolume.setDecimals(3)
        self.vialVolume.setValue(5.0)
        self.vialVolume.setSuffix(" mL")
        vform.addRow("Vial volume:", self.vialVolume)
        self.drawActivity = ActivityInput(DM.toBq(370, "MBq"))
        vform.addRow("Activity to draw:", self.drawActivity)

        self.volumeLabel = qt.QLabel()
        volumeFont = self.volumeLabel.font
        volumeFont.setBold(True)
        self.volumeLabel.setFont(volumeFont)
        self.volumeLabel.setTextInteractionFlags(qt.Qt.TextSelectableByMouse)
        vform.addRow("Volume to draw:", self.volumeLabel)
        self.concentrationLabel = qt.QLabel()
        vform.addRow("Concentration:", self.concentrationLabel)
        self.volumeWarning = qt.QLabel()
        self.volumeWarning.setWordWrap(True)
        self.volumeWarning.visible = False
        vform.addRow(self.volumeWarning)

        self.layout.addStretch(1)

        # -- Connections ------------------------------------------------------------------------------------------
        self.nuclideCombo.connect("currentIndexChanged(int)", lambda i: self.onNuclideChanged())
        self.halfLifeSpin.connect("valueChanged(double)", lambda v: self.updateDecay())
        self.halfLifeUnit.connect("currentIndexChanged(int)", lambda i: self.updateDecay())
        self.calibrationActivity.onChanged(self.updateDecay)
        self.calibrationTime.onChanged(self.updateDecay)
        self.currentTime.onChanged(self.updateDecay)
        self.useDecayedButton.connect("clicked()", self.onUseDecayed)
        self.vialActivity.onChanged(self.updateVolume)
        self.drawActivity.onChanged(self.updateVolume)
        self.vialVolume.connect("valueChanged(double)", lambda v: self.updateVolume())

        self.onNuclideChanged()
        self.updateVolume()

    def cleanup(self):
        self.currentTime.stop()

    def enter(self):
        if self.currentTime.nowCheck.checked:
            self.currentTime.setNow()
            self.currentTime.timer.start()

    def exit(self):
        self.currentTime.stop()

    # -- Decay --------------------------------------------------------------------------------------------------------
    def onNuclideChanged(self):
        name = self.nuclideCombo.currentData
        custom = name == DM.CUSTOM
        # Read-only (not disabled) so the selected nuclide's half-life stays clearly readable
        self.halfLifeSpin.setReadOnly(not custom)
        self.halfLifeSpin.setButtonSymbols(qt.QAbstractSpinBox.UpDownArrows if custom else qt.QAbstractSpinBox.NoButtons)
        self.halfLifeUnit.setEnabled(custom)
        if not custom:
            for nuclide, value, unit in DM.NUCLIDES:
                if nuclide == name:
                    self.halfLifeSpin.blockSignals(True)
                    self.halfLifeUnit.blockSignals(True)
                    self.halfLifeUnit.setCurrentText(unit)
                    self.halfLifeSpin.setValue(value)
                    self.halfLifeSpin.blockSignals(False)
                    self.halfLifeUnit.blockSignals(False)
                    break
        self.updateDecay()

    def halfLifeHours(self):
        return DM.halfLifeToHours(self.halfLifeSpin.value, self.halfLifeUnit.currentText)

    def updateDecay(self):
        try:
            hours = DM.elapsedHours(self.calibrationTime.dateTime(), self.calibrationTime.offsetMinutes(),
                                    self.currentTime.dateTime(), self.currentTime.offsetMinutes())
            halfLife = self.halfLifeHours()
            factor = DM.decayFactor(hours, halfLife)
        except (ValueError, OverflowError) as error:
            self.elapsedLabel.text = ""
            self.showWarning(self.decayWarning, str(error), ERROR_COLOR)
            return
        self.decayedBq = self.calibrationActivity.bq * factor
        self.decayedActivity.setBq(self.decayedBq)
        self.elapsedLabel.text = (f"{DM.formatDuration(hours)}  ({DM.formatNumber(hours / halfLife, 3)} half-lives, "
                                  f"factor {DM.formatNumber(factor, 4)})")
        if hours < 0:
            self.showWarning(self.decayWarning,
                             "⚠ Back-calculation: the current time is before the calibration time. "
                             "The activity shown is higher than the calibrated activity.", WARNING_COLOR)
        else:
            self.decayWarning.visible = False

    # -- Volume -------------------------------------------------------------------------------------------------------
    def onUseDecayed(self):
        if self.decayedBq is not None:
            self.vialActivity.combo.setCurrentText(self.decayedActivity.unit())
            self.vialActivity.setBq(self.decayedBq)

    def updateVolume(self):
        vialBq = self.vialActivity.bq
        drawBq = self.drawActivity.bq
        volume = self.vialVolume.value
        if vialBq <= 0:
            self.volumeLabel.text = "—"
            self.concentrationLabel.text = "—"
            self.showWarning(self.volumeWarning, "Enter the vial activity.", ERROR_COLOR)
            return
        drawML = DM.volumeToDraw(vialBq, volume, drawBq)
        unit = self.vialActivity.unit()
        self.volumeLabel.text = f"{drawML:.3f} mL"
        self.concentrationLabel.text = f"{DM.formatNumber(DM.fromBq(DM.concentration(vialBq, volume), unit))} {unit}/mL"
        if drawBq > vialBq:
            self.showWarning(self.volumeWarning,
                             "⚠ The activity to draw is more than the vial activity.", ERROR_COLOR)
        else:
            self.volumeWarning.visible = False

    @staticmethod
    def showWarning(label, text, color):
        label.text = text
        label.setStyleSheet(f"QLabel {{ color: {color}; font-weight: bold; }}")
        label.visible = True


#
# RadionuclideDecayCalcLogic
#
class RadionuclideDecayCalcLogic(ScriptedLoadableModuleLogic):
    """The math is in DecayCalcLib.decaymath (pure Python)."""


#
# RadionuclideDecayCalcTest
#
class RadionuclideDecayCalcTest(ScriptedLoadableModuleTest):
    def setUp(self):
        slicer.mrmlScene.Clear()

    def runTest(self):
        self.setUp()
        from DecayCalcLib.tests import run
        result = run()
        self.assertTrue(result.wasSuccessful(), f"{len(result.failures)} failures, {len(result.errors)} errors")
        self.delayDisplay("Radionuclide Decay Calc math tests passed")
