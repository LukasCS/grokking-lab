import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grokking_lab.analysis import mechanism_report, offset_signature  # noqa: E402
from grokking_lab.data import all_pairs, make_split  # noqa: E402
from grokking_lab.fourier import (fourier_basis, frequency_energy, key_frequencies, logit_formula_r2,  # noqa: E402
                                  participation_ratio, projector)
from grokking_lab.model import ModelConfig, OneLayerTransformer  # noqa: E402


def reference_forward(m: OneLayerTransformer, x: torch.Tensor) -> torch.Tensor:
    """Plain textbook version: every position, causal mask, then read the last position."""
    resid = m.W_E[x] + m.W_pos
    q = torch.einsum("btd,hdk->bhtk", resid, m.W_Q)
    k = torch.einsum("btd,hdk->bhtk", resid, m.W_K)
    v = torch.einsum("btd,hdk->bhtk", resid, m.W_V)
    s = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
    T = x.shape[1]
    s = s.masked_fill(~torch.tril(torch.ones(T, T, dtype=torch.bool)), float("-inf"))
    resid = resid + torch.einsum("bhtk,hkd->btd", s.softmax(-1) @ v, m.W_O)
    resid = resid + torch.relu(resid @ m.W_in + m.b_in) @ m.W_out + m.b_out
    return resid[:, -1] @ m.W_U


class TestData(unittest.TestCase):
    def test_labels_and_split(self):
        x, y = all_pairs(7)
        self.assertEqual(x.shape, (49, 3))
        self.assertTrue(torch.equal(y, (x[:, 0] + x[:, 1]) % 7))
        self.assertTrue(bool((x[:, 2] == 7).all()))
        s = make_split(11, 0.3, seed=3)
        self.assertEqual(len(s.y_train) + len(s.y_test), 121)
        self.assertEqual(len(s.y_train), round(0.3 * 121))
        self.assertEqual(int(s.train_mask.sum()), len(s.y_train))
        s2 = make_split(11, 0.3, seed=3)
        self.assertTrue(torch.equal(s.x_train, s2.x_train))
        train_pairs = {tuple(r[:2].tolist()) for r in s.x_train}
        test_pairs = {tuple(r[:2].tolist()) for r in s.x_test}
        self.assertFalse(train_pairs & test_pairs)


class TestFourier(unittest.TestCase):
    def test_basis_orthonormal(self):
        B, names = fourier_basis(13)
        self.assertTrue(torch.allclose(B @ B.T, torch.eye(13, dtype=torch.float64), atol=1e-10))
        self.assertEqual(names[:3], ["const", "cos1", "sin1"])

    def test_projector_and_energy(self):
        p = 13
        P = projector(p, [2, 5])
        self.assertTrue(torch.allclose(P @ P, P, atol=1e-10))
        xs = torch.arange(p, dtype=torch.float64)
        W = torch.stack([torch.cos(2 * math.pi * 3 * xs / p), torch.sin(2 * math.pi * 3 * xs / p)], 1)
        e = frequency_energy(W)
        self.assertEqual(int(e.argmax()) + 1, 3)
        self.assertAlmostEqual(float(e[2] / e.sum()), 1.0, places=8)
        self.assertEqual(key_frequencies(e), [3])
        self.assertAlmostEqual(participation_ratio(torch.tensor([1.0, 1.0, 0.0])), 2.0)

    def test_logit_formula_r2_is_one_for_exact_formula(self):
        p = 11
        x, _ = all_pairs(p)
        a, b = x[:, 0].double(), x[:, 1].double()
        c = torch.arange(p).double()
        s = (a + b)[:, None] - c[None]
        L = 2.0 * torch.cos(2 * math.pi * 2 * s / p) + 0.5 * torch.cos(2 * math.pi * 4 * s / p)
        self.assertAlmostEqual(logit_formula_r2(L, p, [2, 4]), 1.0, places=8)
        self.assertLess(logit_formula_r2(L, p, [1, 3]), 0.01)

    def test_offset_signature(self):
        p, k = 11, [3]
        counts = [0] * p
        counts[0] = 5  # all "errors" at offset 0 -> cos = 1
        self.assertAlmostEqual(offset_signature(counts, p, k), 1.0)


class TestModel(unittest.TestCase):
    def test_fast_forward_matches_reference(self):
        torch.manual_seed(0)
        m = OneLayerTransformer(ModelConfig(p=13, d_model=32, n_heads=4, d_mlp=64))
        x, _ = all_pairs(13)
        self.assertTrue(torch.allclose(m(x), reference_forward(m, x), atol=1e-5))

    def test_mechanism_report_runs(self):
        torch.manual_seed(0)
        m = OneLayerTransformer(ModelConfig(p=13, d_model=32, n_heads=4, d_mlp=64))
        r = mechanism_report(m, make_split(13, 0.5, 0))
        self.assertIn("key_frequencies", r)
        self.assertEqual(r["neurons_total"], 64)


if __name__ == "__main__":
    unittest.main()
