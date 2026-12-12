from collections import Counter
import unittest

from batchmargin import Recommendation, ShapeBatchSampler, ShapeRecommendation, VariableBatchPlan


SMALL = (3, 64, 64)
LARGE = (3, 128, 128)


def plan():
    return VariableBatchPlan("fp32", tuple(
        ShapeRecommendation(shape, Recommendation("cuda:0", size, size, 0, (), 0.))
        for shape, size in ((SMALL, 3), (LARGE, 2), ((3, 256, 256), None))
    ))


class ShapeBatchSamplerTests(unittest.TestCase):
    def test_groups_shapes_and_uses_verified_limits_including_short_batches(self):
        shapes = [SMALL, LARGE] * 5
        sampler = ShapeBatchSampler(shapes, plan(), shuffle=False)
        self.assertEqual(list(sampler), [[0, 2, 4], [6, 8], [1, 3], [5, 7], [9]])
        self.assertEqual(len(sampler), 5)
        self.assertEqual(sampler.short_tails, ((SMALL, 2), (LARGE, 1)))

    def test_epoch_shuffle_preserves_coverage_and_drops_tails_only_when_requested(self):
        shapes = [SMALL, LARGE] * 12
        sampler = ShapeBatchSampler(shapes, plan(), seed=42)
        before = list(sampler)
        self.assertEqual(list(sampler), before)
        sampler.set_epoch(1)
        after = list(sampler)
        self.assertNotEqual(after, before)
        self.assertEqual(sorted(index for batch in after for index in batch), list(range(len(shapes))))
        for batch in after:
            self.assertEqual(len({shapes[index] for index in batch}), 1)

        sampler = ShapeBatchSampler(shapes[:15], plan(), drop_last=True)
        batches = list(sampler)
        self.assertEqual(len(batches), len(sampler))
        self.assertEqual(sampler.short_tails, ())
        self.assertEqual(Counter(shapes[index] for batch in batches for index in batch), {SMALL: 6, LARGE: 6})

    def test_rejects_unplanned_or_unverified_shapes(self):
        with self.assertRaisesRegex(ValueError, "no plan entry"):
            ShapeBatchSampler([(3, 17, 33)], plan())
        with self.assertRaisesRegex(ValueError, "no verified batch size"):
            ShapeBatchSampler([(3, 256, 256)], plan())
