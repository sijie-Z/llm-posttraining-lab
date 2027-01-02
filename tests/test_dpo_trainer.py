"""CPU-only unit tests for scripts/train_dpo_qlora.py math and masking invariants."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import train_dpo_qlora as dpo_mod  # noqa: E402


class TestDPOMath(unittest.TestCase):
    def test_cosine_lr_schedule(self) -> None:
        self.assertAlmostEqual(dpo_mod._cosine_lr(0, 10, 2, 1e-5), 5e-6)
        self.assertAlmostEqual(dpo_mod._cosine_lr(1, 10, 2, 1e-5), 1e-5)
        self.assertAlmostEqual(dpo_mod._cosine_lr(10, 10, 2, 1e-5), 0.0)

    def test_sequence_logp_ignores_masked_tokens_and_dpo_loss_math(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")

        # 1 batch, 4 positions, vocab=3.
        logits = torch.zeros((1, 4, 3), dtype=torch.float32, requires_grad=True)
        # Only position 2 (shifted label index 1) and position 3 (shifted label index 2) supervised.
        labels = torch.tensor([[-100, -100, 1, 2]], dtype=torch.long)
        lp = dpo_mod.sequence_logp(logits, labels, average=False)
        # Uniform over 3 tokens => log(1/3) each * 2 supervised tokens.
        self.assertAlmostEqual(float(lp.item()), 2.0 * math.log(1.0 / 3.0), places=5)
        lp_avg = dpo_mod.sequence_logp(logits, labels, average=True)
        self.assertAlmostEqual(float(lp_avg.item()), math.log(1.0 / 3.0), places=5)

        # At pi == ref, DPO loss must equal ln(2) and margin == 0.
        pi_c = torch.tensor([-10.0], requires_grad=True)
        pi_r = torch.tensor([-12.0], requires_grad=True)
        ref_c = torch.tensor([-10.0])
        ref_r = torch.tensor([-12.0])
        out = dpo_mod.dpo_loss_terms(pi_c, pi_r, ref_c, ref_r, beta=0.1, rpo_alpha=0.0)
        self.assertAlmostEqual(float(out["dpo_loss"].item()), math.log(2.0), places=5)
        self.assertAlmostEqual(float(out["margin"].item()), 0.0, places=5)

        # Backward pushes chosen logp UP (negative grad) and rejected logp DOWN (positive grad).
        out["loss"].backward()
        self.assertLess(float(pi_c.grad.item()), 0.0)
        self.assertGreater(float(pi_r.grad.item()), 0.0)


if __name__ == "__main__":
    unittest.main()
