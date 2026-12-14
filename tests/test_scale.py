import math
import unittest

import numpy as np

from fewstep.core import SEEDS
from fewstep.scale_control import METHODS, summarize, unit_rms


class ScaleControlTest(unittest.TestCase):
    def test_shared_factor_and_no_mutation(self):
        x = np.array([[0, 3], [4, 0]], dtype=np.float32)
        y, r = unit_rms(x)
        self.assertEqual(r, 2.5)
        self.assertAlmostEqual(float(np.square(y).mean()), 1.)
        np.testing.assert_allclose(y, [[0, 1.2], [1.6, 0]])
        np.testing.assert_array_equal(x, [[0, 3], [4, 0]])
        np.testing.assert_allclose(unit_rms(x * 9.)[0], y)

    def test_invalid_batches(self):
        for x in (np.zeros((4, 2)), [[math.inf]], [[math.nan]], [], [1, 2], [[]]):
            with self.assertRaises(ValueError):
                unit_rms(x)

    def test_pairing_by_seed(self):
        rows = [dict(data="checker", seed=i, nfe=8, sampler=s.name, original_rms=.8,
                     mmd2=float(i + (0 if s.name.endswith("_step") else 2)), rms=1.,
                     mmd2_unbiased=0., sw1=1., leak=0.)
                for s in METHODS for i in SEEDS]
        np.random.default_rng(314).shuffle(rows)
        summary, paired = summarize(rows)
        self.assertEqual(len(summary), 4)
        self.assertEqual(len(paired), 6)
        for r in paired:
            if r["metric"] == "mmd2":
                self.assertEqual(r["mean_diff"], -2)
                self.assertEqual(r["negative"], len(SEEDS))
                self.assertEqual(r["ci_low"], r["ci_high"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1])
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1])


if __name__ == "__main__":
    unittest.main()
