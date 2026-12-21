import unittest
from itertools import combinations

import torch

from utils.dataset import NeuromorphicEncryptionDataset as Dataset


class SplitTests(unittest.TestCase):
    def test_independent_sources(self):
        dataset = Dataset(image_size=128)
        parts = dataset.split()
        self.assertEqual([len(p) for p in parts], [320, 40, 40])
        self.assertEqual([p.augment for p in parts], [True, False, False])
        groups = [{img.tobytes() for img in p.images} for p in parts]
        for a, b in combinations(groups, 2):
            self.assertTrue(a.isdisjoint(b))
        self.assertEqual(set.union(*groups), {img.tobytes() for img in dataset.images})

    def test_duplicate_and_small_inputs(self):
        a, b, c = Dataset(image_size=32).images[:3]
        with self.assertRaisesRegex(ValueError, "three distinct"):
            Dataset(images=[a, a.copy(), b]).split()
        parts = Dataset(images=[a, a.copy(), b, c]).split()
        self.assertEqual(sorted(len(p.images) for p in parts), [1, 1, 2])
        self.assertTrue(all(len({i.tobytes() for i in p.images}) == 1 for p in parts))

    def test_reproducible_evaluation(self):
        def splits():
            return Dataset(image_size=32, samples_per_image=2, seed=7).split()

        first = splits()
        first[0][0]  # consume training randomness
        for left, right in zip(first[1:], splits()[1:]):
            for i in range(len(left)):
                for x, y in zip(left[i], right[i]):
                    self.assertTrue(torch.equal(x, y))
