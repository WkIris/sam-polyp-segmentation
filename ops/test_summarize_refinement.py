import unittest

import numpy as np

from ops.summarize_refinement import check_candidate
from ops.summarize_trials import Protocol, SEEDS


class RefinementGateTest(unittest.TestCase):
    @staticmethod
    def material(e3=0.90, once=0.904, twice=0.9065):
        protocol = Protocol([], np.array([0, 2]), np.array([1, 3]), np.array([1]), np.array([0, 1]))
        result = {}
        for arm, value in (("base", e3), ("once", once), ("twice", twice)):
            for seed in SEEDS:
                result[arm, seed] = {name: np.full(4, value) for name in ("dice", "iou", "boundary_iou")}
        return protocol, result

    def test_requires_both_absolute_and_matched_gain(self):
        protocol, result = self.material()
        self.assertTrue(check_candidate('twice', 'once', 'base', result.__getitem__, protocol)['passes'])
        protocol, result = self.material(once=0.906)
        check = check_candidate('twice', 'once', 'base', result.__getitem__, protocol)
        self.assertEqual(check['status'], 'confirmed')
        self.assertFalse(check['passes'])

    def test_screen_only_uses_seed_42(self):
        protocol, result = self.material(twice=0.892)
        only_screen = {key: value for key, value in result.items() if key[1] == 42}
        check = check_candidate('twice', 'once', 'base', only_screen.__getitem__, protocol, screen_only=True)
        self.assertFalse(check['passes'])
        self.assertNotIn('rough_dice_bootstrap_95ci_pp', check)
