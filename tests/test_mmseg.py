import importlib.util
import unittest
from pathlib import Path

import torch

from pvstruct_mamba import PVStructMamba


@unittest.skipUnless(importlib.util.find_spec("mmseg"), "requires the training environment")
class IntegrationTest(unittest.TestCase):
    def test_configs_and_logits(self):
        from mmengine import Config
        from mmseg.registry import MODELS
        from mmseg.utils import register_all_modules

        register_all_modules()
        torch_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, torch_threads)
        torch.set_num_threads(min(4, torch_threads))
        config_dir = Path(__file__).resolve().parents[1] / "configs"
        for name, side, steps in (("hrpvs", 256, 88000), ("pv03", 512, 138000),
                                  ("pv01", 256, 9700), ("pv01_no_refine", 256, 9700)):
            with self.subTest(name=name), torch.no_grad():
                cfg = Config.fromfile(str(config_dir / f"{name}.py"))
                self.assertEqual(cfg.train_cfg.max_iters, steps)
                self.assertEqual(cfg.model.data_preprocessor.size, (side, side))
                self.assertEqual(cfg.model.backbone.hv_kernel_size, 5)
                self.assertEqual(cfg.model.backbone.depths, (2, 2, 4, 2))
                model = MODELS.build(cfg.model).eval()
                head = cfg.model.decode_head
                self.assertEqual(head.p1_with_refine, name in ("hrpvs", "pv03"))
                plain = PVStructMamba(p1_with_refine=head.p1_with_refine,
                                      return_p1_scheduler=head.return_p1_scheduler).eval()
                plain.load_state_dict(model.state_dict(), strict=True)
                x = torch.randn(1, 3, 32, 48)
                logits = model.encode_decode(x, [{"img_shape": (32, 48)}])
                torch.testing.assert_close(logits, plain(x), atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
