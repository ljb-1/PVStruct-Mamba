import unittest

import torch

from pvstruct_mamba import PVStructMamba
from pvstruct_mamba.scan import cross_merge, cross_scan, selective_scan_torch


class ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(min(4, cls.threads))

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_layout_and_parameters(self):
        for refine, count in [(True, 10165379), (False, 10147331)]:
            net = PVStructMamba(p1_with_refine=refine, return_p1_scheduler=True).eval()
            self.assertEqual(sum(p.numel() for p in net.parameters()), count)
            x = torch.randn(1, 3, 32, 48)
            with torch.no_grad():
                features = net.backbone(x)
                self.assertEqual([tuple(y.shape[1:]) for y in features],
                                 [(32, 16, 24), (64, 8, 12), (128, 4, 6), (256, 2, 3)])
                self.assertEqual(net.decode_head(features).shape, (1, 2, 8, 12))
                self.assertEqual(set(net.decode_head._last_scheduler), {"sgf", "sf", "app", "main"})
                self.assertEqual(net(x).shape, (1, 2, 32, 48))

    def test_backward_odd_tile(self):
        net = PVStructMamba()
        logits = net(torch.randn(2, 3, 33, 35))
        self.assertEqual(logits.shape, (2, 2, 33, 35))
        logits.square().mean().backward()
        for name, param in net.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_scan_directions(self):
        x = torch.arange(6).view(1, 1, 2, 3)
        xs = cross_scan(x)
        self.assertEqual(xs[0, 1, 0].tolist(), [0, 3, 1, 4, 2, 5])
        self.assertTrue(torch.equal(cross_merge(xs, 2, 3), 4 * x))

    def test_recurrence_across_chunk_boundary(self):
        # With delta = softplus(0) and A = -1, the state halves at each step.
        u = torch.ones(1, 8, 259)
        bc = torch.ones(1, 4, 1, 259)
        y = selective_scan_torch(u, torch.zeros_like(u), -torch.ones(8, 1),
                                 bc, bc, torch.zeros(8), torch.zeros(8))
        expected = 2 * torch.log(torch.tensor(2.0)) * (1 - 0.5 ** torch.arange(1, 260))
        torch.testing.assert_close(y, expected.expand_as(y))


if __name__ == "__main__":
    unittest.main()
