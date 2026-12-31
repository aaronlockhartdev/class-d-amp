import unittest

from reference_loops import NCORE, fixture_loop, reconstructed

from socd.analysis import ModeStatus, check_mode
from socd.sim import Loop, Status, Switching


class ModeTests(unittest.TestCase):
    def test_competing_mode_and_transition(self):
        loop = fixture_loop(*reconstructed(NCORE))
        band = (400e3, 600e3)
        idle = Switching().run(loop, 0.0005)
        good = check_mode(idle, band, start_s=0.0002)
        self.assertTrue(good.in_band)
        self.assertIs(good.status, ModeStatus.IN_BAND)
        release = Switching().run(loop, 0.002, drive=[(0, 0), (0.0005, 2), (0.001, 0)])
        self.assertIs(release.status, Status.OK)
        self.assertIs(check_mode(release, band).status, ModeStatus.MIXED)
        low = check_mode(release, band, start_s=0.0015)
        self.assertFalse(low.in_band)
        self.assertIs(low.status, ModeStatus.OUT_OF_BAND)
        self.assertEqual(low.cycles, low.out_of_band_cycles)
        self.assertAlmostEqual(low.median_frequency_hz, 25585, delta=100)

    def test_unusable_window_is_not_a_mode(self):
        loop = Loop.from_zpk([], [-1e5], 1e5, delay=1e-6)
        band = (200e3, 300e3)
        for trace in (Switching().run(loop, 5e-6), Switching().run(loop, 0.001, drive=2)):
            self.assertIs(check_mode(trace, band).status, ModeStatus.INSUFFICIENT)
        stopped = Switching().run(loop, 0.001, drive=[(0, 0), (0.0009, 2)])
        self.assertIs(check_mode(stopped, band).status, ModeStatus.MIXED)
        partial = Switching(max_events=20).run(loop, 0.001)
        self.assertIs(check_mode(partial, band).status, ModeStatus.INCOMPLETE)
        for args in ({"start_s": -1}, {"start_s": 0.001}, {"min_cycles": 0}):
            with self.assertRaises(ValueError):
                check_mode(stopped, band, **args)
        with self.assertRaises(ValueError):
            check_mode(stopped, (100, 50))
