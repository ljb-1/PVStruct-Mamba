import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from tools.evaluate_masks import evaluate


class MaskEvaluationTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.pred, self.gt, self.subset = root / "pred", root / "gt", root / "subset.txt"
        self.pred.mkdir()
        self.gt.mkdir()

    def scores(self, dataset="pv03", subset=None):
        return evaluate(self.pred, self.gt, dataset, subset)["scores_percent"]

    def test_pixel_shift(self):
        p = np.zeros((11, 11), np.uint8)
        p[5, 5] = 1
        Image.fromarray(p).save(self.pred / "a.png")
        Image.fromarray(np.roll(p, 1, axis=1) * 255).save(self.gt / "a.png")
        result = self.scores()
        self.assertEqual(result["IoU"], 0)
        self.assertEqual(result["Boundary_F1"], 100)
        # Two unit disks (5 pixels each) share two pixels.
        self.assertEqual(result["Boundary_IoU"], 25)
        Image.fromarray(np.roll(p, 3, axis=1)).save(self.gt / "a.png")
        self.assertEqual(self.scores("hrpvs")["Boundary_F1"], 0)
        self.assertEqual(self.scores("pv01")["Boundary_F1"], 100)

    def test_micro_average_and_subset(self):
        mask = np.ones((3, 3), np.uint8)
        for root in (self.pred, self.gt):
            Image.fromarray(mask).save(root / "a.png")
        Image.fromarray(mask[:1]).save(self.pred / "b.png")
        Image.fromarray(mask[:1] * 0).save(self.gt / "b.png")
        self.assertEqual(self.scores()["IoU"], 75)
        self.subset.write_text("a.png\n", encoding="utf-8")
        self.assertEqual(set(self.scores(subset=self.subset).values()), {100})
        self.subset.write_text("a.png\na.png\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.scores(subset=self.subset)

    def test_missing_invalid_and_empty_masks(self):
        mask = np.zeros((4, 4), np.uint8)
        Image.fromarray(mask).save(self.pred / "a.png")
        with self.assertRaises(FileNotFoundError):
            self.scores()
        for invalid in (mask[:1], mask + 2, np.stack([mask] * 3, axis=-1)):
            Image.fromarray(invalid).save(self.gt / "a.png")
            with self.assertRaises(ValueError):
                self.scores()
        Image.fromarray(mask).save(self.gt / "a.png")
        self.assertEqual(set(self.scores().values()), {None})

    def test_tiff_and_png_by_relative_stem(self):
        mask = np.eye(4, dtype=np.uint8)
        for root in (self.pred, self.gt):
            (root / "tiles").mkdir()
        for stem, extension in (("a", ".tif"), ("b", ".TIFF"), ("c.1", ".png")):
            Image.fromarray(mask).save(self.pred / "tiles" / (stem + ".png"))
            Image.fromarray(mask * 255).save(self.gt / "tiles" / (stem + extension))
        self.assertEqual(set(self.scores().values()), {100})
        self.subset.write_text("tiles/a.tif\ntiles/b\ntiles/c.1.png\n", encoding="utf-8")
        result = evaluate(self.pred, self.gt, "hrpvs", self.subset)
        self.assertEqual(result["images"], 3)
        self.subset.write_text("tiles/a.tif\ntiles/a.png\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.scores(subset=self.subset)
        Image.fromarray(mask).save(self.gt / "tiles/a.png")
        with self.assertRaises(ValueError):
            self.scores()
