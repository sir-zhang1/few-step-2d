"""No GPU, data downloads, or saved weights needed."""
import math
import unittest

import numpy as np
import torch

from fewstep.core import (DATASETS, EDGE, MOON_SD, MLP, TrainConfig, data,
                          generator, training_pair)
from fewstep.metrics import BANDWIDTHS, Metrics, leakage
from fewstep.oracle import ConditionalMean, checker_noise
from fewstep.samplers import (DDIM, DDIM_STEP, FM, FM_MATCH, FM_STEP, MAIN,
                              MID, Sampler, sample)
from fewstep.train import lr_at


class DataTest(unittest.TestCase):
    def test_population_preprocessing(self):
        for name in DATASETS:
            x = data(name, 160_000, generator(185))
            self.assertLess(float(x.mean(dim=0).abs().max()), .01)
            self.assertLess(float((x.var(dim=0) - 1).abs().max()), .015)
            if name == "checker":
                self.assertEqual(leakage(name, x.numpy()), 0.)
            else:
                self.assertTrue(.04 < leakage(name, x.numpy()) < .055)

    def test_geometric_boundaries(self):
        p = np.array([[-.75, -.75], [-.25, .25], [.75, .75], [1.01, .75]]) * EDGE
        self.assertEqual(leakage("checker", p), .5)
        # Endpoints on the true upper arc and a point below it, near no valid arc.
        m = (np.array([[1., 0.], [-1., 0.], [-1., -.5], [0., 1.]]) -
             [.5, .25]) / MOON_SD
        self.assertEqual(leakage("moons", m), .25)

    def test_equal_random_streams(self):
        for kind in DATASETS:
            a, b = generator(7), generator(7)
            for _ in range(3):
                self.assertTrue(torch.equal(data(kind, 41, a), data(kind, 41, b)))

    def test_network_and_targets(self):
        net = MLP()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 36866)
        x = torch.tensor([[1., 3.], [2., 7.]])
        z = torch.tensor([[-1., 2.], [3., -2.]])
        t = torch.tensor([[0.], [1.]])
        for method, truth in [("fm", x - z), ("eps", z)]:
            inp, label = training_pair(method, x, z, t)
            torch.testing.assert_close(inp[0], z[0])
            torch.testing.assert_close(inp[1], x[1])
            torch.testing.assert_close(label, truth)
            self.assertEqual(net(inp, t).shape, x.shape)

    def test_lr_schedule(self):
        cfg = TrainConfig()
        self.assertAlmostEqual(lr_at(cfg.steps // 50, cfg), cfg.lr)
        self.assertAlmostEqual(lr_at(cfg.steps, cfg), cfg.lr * .05)


class SamplerTest(unittest.TestCase):
    def setUp(self):
        self.z = torch.randn(37, 2, dtype=torch.float64, generator=generator(12))

    def test_true_nfe_and_trace(self):
        for s in MAIN:
            for k in (1, 2, 4, 8, 16, 32, 64):
                calls = []

                def model(x, t):
                    calls.append(t[0, 0].item())
                    return torch.zeros_like(x)

                if not s.accepts(k):
                    with self.assertRaises(ValueError):
                        sample(model, self.z, s, k)
                    continue
                trace = sample(model, self.z, s, k, trace=True)
                self.assertEqual(len(calls), k)
                self.assertTrue(all(0 <= v < 1 for v in calls))
                self.assertEqual(len(trace), (k // 2 if s is MID else k) + 1)
                torch.testing.assert_close(trace[-1], sample(model, self.z, s, k))

    def test_endpoint_guards(self):
        with self.assertRaises(ValueError):
            Sampler("bad", "eps", "angle", a0=0.)
        with self.assertRaises(ValueError):
            FM.nodes(0)
        with self.assertRaises(ValueError):
            MID.nodes(3)

    def test_gaussian_contraction_and_compensation(self):
        def eps(x, t):
            return (t * (math.pi / 2)).cos() * x

        def flow(y, r):
            return (2 * r - 1) / (r.square() + (1 - r).square()) * y

        for s in MAIN:
            if s.midpoint:
                continue
            for k in (1, 2, 4, 8, 16, 64):
                if s.accepts(k):
                    actual = sample(flow if s.model == "fm" else eps, self.z, s, k)
                    ratio = s.contraction(k) if s.correction == "none" else 1.
                    torch.testing.assert_close(actual, ratio * self.z, atol=2e-12, rtol=1e-12)

    def test_midpoint_for_linear_ode(self):
        out = sample(lambda x, t: x, self.z, MID, 8)
        torch.testing.assert_close(out, self.z * (1 + .25 + .5 * .25**2)**4)

    def test_ddim_and_euler_equivalence_arbitrary_noise_field(self):
        def eps(x, t):
            return .4 * x.sin() + .1 * (4 * t).cos()

        def flow(y, r):
            time = torch.atan2(r, 1 - r) * (2 / math.pi)
            u = y / torch.hypot(r, 1 - r)
            return (y - eps(u, time)) / r
        for k in (1, 3, 8, 16):
            for ddim in (DDIM, DDIM_STEP):
                fm = Sampler("equiv", "fm", "angle", ddim.correction, ddim.a0)
                torch.testing.assert_close(sample(eps, self.z, ddim, k),
                                           sample(flow, self.z, fm, k), rtol=1e-11, atol=1e-11)

    def test_conditionals_match(self):
        for kind in DATASETS:
            for k in (4, 8, 16):
                a = sample(ConditionalMean(kind, "eps"), self.z, DDIM, k)
                b = sample(ConditionalMean(kind, "fm"), self.z, FM_MATCH, k)
                torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)

    def test_oracle_against_independent_monte_carlo(self):
        for kind in DATASETS:
            x = data(kind, 250_000, generator(555)).double().numpy()
            obs = self.z[:5]
            t = torch.full((5, 1), .5, dtype=torch.float64)
            exact = ConditionalMean(kind, "eps")(obs, t).numpy()
            estimates = []
            for point in obs.numpy():
                diff = point * math.sqrt(2) - x
                w = np.exp(-.5 * np.sum(diff**2, axis=1))
                estimates.append((w[:, None] * diff).sum(axis=0) / w.sum())
            np.testing.assert_allclose(exact, estimates, atol=.009)

    def test_checker_symmetry(self):
        obs = self.z.numpy()
        at = checker_noise(obs, .35, .65)
        np.testing.assert_allclose(at, -checker_noise(-obs, .35, .65), atol=1e-11)


class MetricTest(unittest.TestCase):
    def test_exact_kernel_including_partial_block(self):
        rng = np.random.default_rng(44)
        x = rng.normal(size=(537, 2))
        y = rng.normal(size=(537, 2)) + [.1, .1]
        res = Metrics("moons", y)(x)
        direct, us = [], []
        for h in BANDWIDTHS:
            def matrix(a, b):
                return np.exp(-np.sum((a[:, None] - b[None, :])**2, axis=2) / (2 * h**2))
            xx, yy, xy = matrix(x, x), matrix(y, y), matrix(x, y)
            direct.append(xx.mean() + yy.mean() - 2 * xy.mean())
            n = len(x)
            us.append((xx.sum() + yy.sum() - 2 * n) / (n * (n - 1)) - 2 * xy.mean())
        self.assertAlmostEqual(res["mmd2"], np.mean(direct), places=13)
        self.assertAlmostEqual(res["mmd2_unbiased"], np.mean(us), places=13)

    def test_permutation(self):
        x = data("checker", 600, generator(89)).numpy()
        res = Metrics("checker", x)(x[::-1])
        self.assertAlmostEqual(res["mmd2"], 0., places=13)
        self.assertAlmostEqual(res["sw1"], 0., places=13)

    def test_reject_nonfinite(self):
        with self.assertRaises(ValueError):
            Metrics("checker", np.zeros((4, 2)))(np.full((4, 2), np.nan))


if __name__ == "__main__":
    unittest.main()
