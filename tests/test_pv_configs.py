"""Check the PV01 seed 3 and PV03 seed 0 recipes without a GPU or datasets."""

import importlib.util
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("mmengine"), "requires MMEngine")
class PVConfigTest(unittest.TestCase):
    def test_experiment_settings(self):
        from mmengine.config import Config

        root = Path(__file__).resolve().parents[1] / "configs"
        for name, seed, side, refine, steps, interval, poly_end in (
            ("pv01", 3, 256, False, 9700, 97, 9700),
            ("pv03", 0, 512, True, 138000, 1380, 88000),
        ):
            with self.subTest(config=name):
                cfg = Config.fromfile(str(root / f"{name}.py"), import_custom_modules=False)
                self.assertEqual(cfg.randomness.seed, seed)
                self.assertIsNone(cfg.load_from)
                self.assertFalse(cfg.resume)
                self.assertEqual(cfg.model.data_preprocessor.size, (side, side))
                self.assertEqual(cfg.model.decode_head.p1_with_refine, refine)
                self.assertEqual(cfg.model.decode_head.return_p1_scheduler, refine)
                self.assertTrue(cfg.model.decode_head.use_adaptive_p1)
                self.assertEqual(cfg.train_cfg.max_iters, steps)
                self.assertEqual(cfg.train_cfg.val_interval, interval)
                self.assertEqual(cfg.default_hooks.checkpoint.interval, interval)
                self.assertEqual(cfg.param_scheduler[-1].end, poly_end)
                self.assertEqual(cfg.test_evaluator.iou_metrics, ["mIoU"])
                self.assertEqual(cfg.test_dataloader.dataset.pipeline, cfg.test_pipeline)
                self.assertEqual(cfg.test_dataloader.dataset.data_prefix.img_path, "img_dir/test")
                self.assertEqual(len(cfg.tta_pipeline[1].transforms[0]), 6)
                for split in ("train", "val", "test"):
                    dataset = cfg[f"{split}_dataloader"].dataset
                    self.assertEqual(dataset.metainfo.classes, ("background", "PV"))
                    self.assertEqual(dataset.data_root, cfg.data_root)
