"""Check the saved H-RPVS experiment and runner defaults without a GPU."""

import importlib.util
import io
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch


@unittest.skipUnless(importlib.util.find_spec("mmengine"), "requires MMEngine")
class HRPVSConfigTest(unittest.TestCase):
    def prepare(self, action, *options):
        from mmengine.config import Config
        from tools.run import parse_args, prepare_config

        path = Path(__file__).resolve().parents[1] / "configs" / "hrpvs.py"
        cfg = Config.fromfile(str(path), import_custom_modules=False)
        with patch.object(sys, "argv", ["run", action, str(path), *options]):
            return prepare_config(cfg, parse_args())

    def test_configs_start_without_weights(self):
        from mmengine.config import Config

        configs = Path(__file__).resolve().parents[1] / "configs"
        for path in configs.glob("*.py"):
            with self.subTest(config=path.stem):
                cfg = Config.fromfile(str(path), import_custom_modules=False)
                self.assertIsNone(cfg.load_from)
                self.assertFalse(cfg.resume)

    def test_explicit_checkpoint(self):
        with TemporaryDirectory() as output:
            cfg, checkpoint = self.prepare("test", "--checkpoint", "local.pth", "--pred-dir", output)
            self.assertEqual(cfg.randomness.seed, 2)
            self.assertEqual(checkpoint, Path("local.pth"))
            self.assertIsNone(cfg.load_from)
            self.assertTrue(cfg.model.decode_head.p1_with_refine)
            self.assertTrue(cfg.model.decode_head.return_p1_scheduler)
            self.assertEqual(cfg.test_evaluator.iou_metrics, ["mIoU"])
            self.assertEqual(cfg.test_evaluator.output_dir, output)
            self.assertEqual(cfg.test_dataloader.dataset.pipeline, cfg.test_pipeline)
            self.assertEqual(len(cfg.tta_pipeline[1].transforms[0]), 6)

    def test_training_and_overrides(self):
        cfg, checkpoint = self.prepare("train")
        self.assertEqual(cfg.randomness.seed, 2)
        self.assertIsNone(cfg.load_from)
        self.assertIsNone(checkpoint)
        cfg, _ = self.prepare("train", "--seed", "0")
        self.assertEqual(cfg.randomness.seed, 0)
        self.assertEqual(Path(cfg.work_dir), Path("work_dirs/hrpvs/seed0"))
        with patch("sys.stderr", new_callable=io.StringIO) as errors:
            with self.assertRaises(SystemExit) as stopped:
                self.prepare("test")
            self.assertEqual(stopped.exception.code, 2)
            self.assertIn("--checkpoint", errors.getvalue())
        with TemporaryDirectory() as output:
            cfg, checkpoint = self.prepare("test", "--seed", "1", "--checkpoint", "one.pth",
                                           "--pred-dir", output)
            self.assertEqual(checkpoint, Path("one.pth"))
            self.assertEqual(cfg.randomness.seed, 1)
            self.assertIsNone(cfg.load_from)
