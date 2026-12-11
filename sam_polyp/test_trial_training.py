import unittest

from sam_polyp.train import trial_settings


class TrialTrainingTest(unittest.TestCase):
    def test_two_different_interventions_resolve_independently(self):
        self.assertEqual(
            trial_settings(['cosine', 'hq_fusion']).model_variant, 'hq_fusion'
        )
        self.assertEqual(
            trial_settings(['cosine', 'hard_background']).loss, 'hard_background'
        )

    def test_difficult_image_weighting_is_independent_of_schedule(self):
        config = trial_settings(['cosine', 'low_fill_weight'])
        self.assertTrue(config.low_fill_weight)
        self.assertTrue(config.cosine)
        self.assertIsNone(config.loss)
        self.assertFalse(trial_settings([]).low_fill_weight)

    def test_conflicting_interventions_are_rejected(self):
        for trials in (
            ['cosine', 'cosine'],
            ['hard_background', 'uncertain_points'],
            ['neck_norm', 'hq_fusion'],
        ):
            with self.subTest(trials=trials), self.assertRaises(ValueError):
                trial_settings(trials)


if __name__ == '__main__':
    unittest.main()
