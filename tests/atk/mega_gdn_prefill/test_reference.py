"""Cross-check the vectorized, same-precision reference against the supplied task copy."""
import unittest

import torch

from mega_gdn_prefill_golden import GDNBlockWeights, mega_gdn_prefill_golden, _recurrent_gated_delta_rule
from model_inputs import model_inputs
from reference import benchmark_outputs


class ReferenceTests(unittest.TestCase):
    def test_decay_before_prediction(self):
        q = torch.zeros(1, 2, 128, dtype=torch.bfloat16)
        q[..., 0] = 1
        v = torch.zeros(1, 8, 128, dtype=q.dtype)
        h = torch.zeros(1, 8, 128, 128)
        h[..., 0, 0] = 1
        out, final = _recurrent_gated_delta_rule(q, q, v, torch.full((1, 8), 0.5).log(),
                                                torch.full((1, 8), 0.5), h, [1], 128**-0.5)
        self.assertEqual(final[0, 0, 0, 0].item(), 0.25)
        self.assertEqual(out[0, 0, 0].item(), 0.0220947265625)

    def test_packed_models(self):
        for model in ("35B", "397B", "27B"):
            with self.subTest(model=model):
                args, attrs = model_inputs(model, [2, 33])
                x, qkvz, qs, ba, bs, conv, a, dt, gamma, o, os, cc, ss, slots, warm, starts = args
                weights = GDNBlockWeights(qkvz, qs, ba, conv, a, dt, gamma, o, os, bs)
                actual = benchmark_outputs(*args, **attrs, high_precision=False)
                cc, ss = cc.clone(), ss.clone()
                expected = mega_gdn_prefill_golden(x, weights, cc, ss, slots, warm, starts, **attrs,
                                                    gdn_backend="recurrent")
                for lhs, rhs in zip(actual, (expected.attention_out, cc[slots.long(), :3], ss[slots.long()])):
                    torch.testing.assert_close(lhs.float(), rhs.float(), rtol=0.015625, atol=0.003)
                self.assertTrue(torch.equal(cc[:, 3:], args[11][:, 3:]))
                self.assertTrue(torch.equal(ss[0], args[12][0]))


if __name__ == "__main__":
    unittest.main()
