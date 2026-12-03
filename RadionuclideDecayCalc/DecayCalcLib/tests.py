"""Unit tests of the decay / unit / volume math (run in Slicer by the module test, or with pytest / unittest)."""

import datetime
import math
import unittest

from DecayCalcLib import decaymath as DM


class DecayMathTest(unittest.TestCase):
    def test_units(self):
        self.assertAlmostEqual(DM.toBq(1, "mCi"), 37e6)
        self.assertAlmostEqual(DM.convert(1, "mCi", "MBq"), 37.0)
        self.assertAlmostEqual(DM.convert(1, "Ci", "GBq"), 37.0)
        self.assertAlmostEqual(DM.convert(1, "µCi", "kBq"), 37.0)
        self.assertAlmostEqual(DM.convert(3000, "MBq", "mCi"), 3000 / 37.0)
        self.assertAlmostEqual(DM.convert(DM.convert(123.456, "GBq", "µCi"), "µCi", "GBq"), 123.456)
        with self.assertRaises(ValueError):
            DM.toBq(1, "Bq/mL")

    def test_every_unit_has_decimals(self):
        self.assertEqual(set(DM.UNIT_ORDER), set(DM.UNITS))
        self.assertEqual(set(DM.UNIT_DECIMALS), set(DM.UNITS))

    def test_half_lives(self):
        self.assertAlmostEqual(DM.nuclideHalfLifeHours("F-18"), 109.77 / 60.0)
        self.assertAlmostEqual(DM.nuclideHalfLifeHours("Lu-177"), 6.647 * 24.0)
        self.assertAlmostEqual(DM.nuclideHalfLifeHours("O-15"), 122.24 / 3600.0)
        self.assertAlmostEqual(DM.halfLifeToHours(2, "d"), 48.0)
        names = [n for n, v, u in DM.NUCLIDES]
        self.assertEqual(len(names), len(set(names)))
        self.assertIn(DM.DEFAULT_NUCLIDE, names)
        for name, value, unit in DM.NUCLIDES:
            self.assertGreater(value, 0)
            self.assertIn(unit, DM.TIME_UNITS)

    def test_decay(self):
        self.assertAlmostEqual(DM.decayFactor(0, 6), 1.0)
        self.assertAlmostEqual(DM.decayFactor(6, 6), 0.5)
        self.assertAlmostEqual(DM.decayFactor(12, 6), 0.25)
        self.assertAlmostEqual(DM.decayFactor(-6, 6), 2.0)   # back-calculation
        f18 = DM.nuclideHalfLifeHours("F-18")
        self.assertAlmostEqual(DM.decayedActivity(370, 1.0, f18), 370 * math.exp(-math.log(2) / f18), places=9)
        with self.assertRaises(ValueError):
            DM.decayFactor(1, 0)

    def test_elapsed_with_time_zones(self):
        cal = datetime.datetime(2026, 12, 2, 8, 0)
        # same wall clock, calibration in UTC, current in UTC+03:00 -> current is 3 h EARLIER
        self.assertAlmostEqual(DM.elapsedHours(cal, 0, cal, 180), -3.0)
        # 10:00 UTC+03:00 (= 07:00 UTC) to 12:00 UTC+01:00 (= 11:00 UTC) -> 4 h
        self.assertAlmostEqual(DM.elapsedHours(datetime.datetime(2026, 12, 2, 10, 0), 180,
                                               datetime.datetime(2026, 12, 2, 12, 0), 60), 4.0)
        # across midnight and a half-hour zone
        self.assertAlmostEqual(DM.elapsedHours(datetime.datetime(2026, 12, 1, 23, 0), 330,
                                               datetime.datetime(2026, 12, 2, 1, 0), 0), 7.5)

    def test_volume(self):
        self.assertAlmostEqual(DM.concentration(3000, 5), 600.0)
        self.assertAlmostEqual(DM.volumeToDraw(3000, 5, 370), 370 / 600.0)
        # units mixed through Bq
        self.assertAlmostEqual(DM.volumeToDraw(DM.toBq(3000, "MBq"), 5, DM.toBq(10, "mCi")), 370 / 600.0)
        with self.assertRaises(ValueError):
            DM.volumeToDraw(0, 5, 1)
        with self.assertRaises(ValueError):
            DM.volumeToDraw(1, 0, 1)

    def test_formatting(self):
        self.assertEqual(DM.formatOffset(180), "UTC+03:00")
        self.assertEqual(DM.formatOffset(-570), "UTC−09:30")
        self.assertEqual(DM.formatDuration(1.5), "1 h 30 min")
        self.assertEqual(DM.formatDuration(-26.0), "−1 d 2 h 00 min")
        self.assertEqual(DM.formatDuration(0.25), "15 min")
        self.assertEqual(DM.formatNumber(3000.0), "3,000")
        self.assertEqual(DM.formatNumber(0.012345), "0.01235")
        self.assertIn(330, DM.UTC_OFFSETS)
        self.assertIn(180, DM.UTC_OFFSETS)


def run():
    suite = unittest.TestLoader().loadTestsFromTestCase(DecayMathTest)
    return unittest.TextTestRunner(verbosity=2).run(suite)


if __name__ == "__main__":
    run()
