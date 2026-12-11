import unittest

from sam_polyp.schedule import better_checkpoint, epoch_order


class TrainingScheduleTest(unittest.TestCase):
    def test_epoch_order_is_reproducible_after_process_restart(self):
        samples = list(range(20))
        first = epoch_order(samples, seed=42, epoch=1)
        second = epoch_order(samples, seed=42, epoch=2)
        self.assertEqual(second, epoch_order(samples, seed=42, epoch=2))
        self.assertNotEqual(first, second)
        self.assertEqual(sorted(second), samples)
        self.assertEqual(samples, list(range(20)))

    def test_best_checkpoint_replaces_only_for_strict_improvement(self):
        self.assertTrue(better_checkpoint(0.8, None))
        self.assertFalse(better_checkpoint(0.8, 0.8))
        self.assertFalse(better_checkpoint(0.79, 0.8))
        self.assertTrue(better_checkpoint(0.81, 0.8))
