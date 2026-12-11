import unittest

from ops.e4_loose_prompts import replay_training_box, stress_boxes, vote_boxes


class ReplayLoosePromptTests(unittest.TestCase):
    def test_replay_keeps_coco_and_unselected_kvasir_boxes(self):
        tight, rough = (0.0, 10.0, 90.0, 100.0), (1.5, 9.5, 89.5, 99.5)
        untouched = replay_training_box("coco", rough, tight, (100, 100), seed=42, epoch=1, image_id="example")
        self.assertIs(untouched, rough)
        values = [replay_training_box("kvasir", rough, tight, (100, 100), seed=42, epoch=1, image_id=str(i))
                  for i in range(200)]
        self.assertTrue(35 < sum(value != rough for value in values) < 70)
        for value in (box for box in values if box != rough):
            self.assertEqual(value[0], 0.0)
            self.assertEqual(value[3], 100.0)
            self.assertLessEqual(value[1], tight[1])
            self.assertGreaterEqual(value[2], tight[2])
        self.assertEqual(values, [replay_training_box("kvasir", rough, tight, (100, 100), seed=42, epoch=1, image_id=str(i))
                                  for i in range(200)])

    def test_pressure_uses_continuous_box_width_and_respects_image_edges(self):
        boxes = stress_boxes((4.0, 10.0, 44.0, 50.0), (50, 60))
        self.assertEqual(boxes, {"loose15": (0.0, 4.0, 50.0, 56.0), "loose30": (0.0, 0.0, 50.0, 60.0)})

    def test_rejects_invalid_training_source(self):
        with self.assertRaises(ValueError):
            replay_training_box("test", (1, 1, 3, 4), (1, 1, 3, 4), (10, 10), seed=42, epoch=1, image_id="example")

    def test_vote_preserves_continuous_coordinates_at_image_border(self):
        inside, outside = vote_boxes((0.0, 4.0, 20.0, 24.0), (20, 24))
        self.assertEqual(inside, (1.0, 5.0, 19.0, 23.0))
        self.assertEqual(outside, (0.0, 3.0, 20.0, 24.0))


if __name__ == "__main__":
    unittest.main()
