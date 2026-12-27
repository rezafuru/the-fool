import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from experiments import arguments, check_detector, select, sha, write
from run_experiments import export, weights


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def args(self, *options, training=True):
        with patch.dict(os.environ), patch.object(sys, "argv", [
            "test", "--root", str(self.root), *options
        ]):
            return arguments("test", training=training)

    def test_dependency_order(self):
        jobs = select("all")
        self.assertEqual(len(set(jobs)), 29)
        self.assertEqual(len(jobs), len(set(jobs)))
        self.assertEqual(jobs[0], "detector")
        self.assertEqual(select("all", "lpips_only"),
                         ("detector", "restore-encoder", "base-charbonnier", "lpips_only"))
        self.assertEqual(select("all", "lpips_only", evaluate=True), ("lpips_only",))
        self.assertEqual(select("all", "FOOL-S", evaluate=True), ("detector", "FOOL-S"))

    def test_subset_can_read_full_inputs_without_overwriting_them(self):
        suite = self.args("--suite", "all")
        write(suite.plan, {})
        write(suite.weights / "weights.json", {})
        options = ("--suite", "all", "--only", "FOOL-S")
        partial = self.args(*options, training=False)
        self.assertNotEqual(partial.plan, suite.plan)
        self.assertEqual(self.args(*options).plan, suite.plan)
        write(partial.plan, {})
        self.assertEqual(self.args(*options).plan, partial.plan)
        evaluate = self.args(*options, "--eval-only")
        self.assertEqual(evaluate.weights, suite.weights)
        self.assertNotEqual(evaluate.results, suite.results)
        self.assertNotEqual(partial.weights, suite.weights)

    def test_export_checks_pair_and_rejects_smoke_detector_for_full_run(self):
        args = self.args()
        detector, codec = self.root / "d.pt", self.root / "c.pt"
        detector.write_bytes(b"detector")
        codec.write_bytes(b"codec")
        export(args, "detector", detector, sha(detector), {})
        export(args, "FOOL-M", codec, sha(codec), {"detector_sha256": sha(detector)})
        files = weights(self.args("--eval-only"))
        self.assertEqual(sha(files["FOOL-M"]), sha(codec))
        with self.assertRaisesRegex(ValueError, "smoke"):
            check_detector(files["detector"], smoke=False)
        detector.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "matching detector"):
            weights(self.args("--eval-only", "--detector", str(detector)))
        files["FOOL-M"].write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            weights(self.args("--eval-only"))

    def test_verified_sources_keep_order_and_exclusions(self):
        from PIL import Image
        from preprocess.prepare_fool import inventory

        roots = [self.root / name for name in ("first", "second")]
        checked = {}
        for i, root in enumerate(roots):
            folder = root / "images/train"
            folder.mkdir(parents=True)
            Image.new("RGB", (512, 512), (1, 2, i)).save(folder / "a.png")
            checked[str(root)] = {"train": inventory([root], "train", root / "files.jsonl")}
        expected = inventory(roots, "train")
        with patch.dict(os.environ, FOOL_VERIFIED_INPUTS=json.dumps(checked)):
            self.assertEqual(inventory(roots, "train"), expected)
            excluded = {sha(roots[1] / "images/train/a.png")}
            with self.assertRaisesRegex(ValueError, "Prediction image"):
                inventory(roots, "train", excluded=excluded)
            (roots[0] / "files.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "Changed inventory"):
                inventory(roots, "train")

    @unittest.skipUnless(importlib.util.find_spec("imagecodecs"), "needs the compression environment")
    def test_compressed_rgb_and_space_net_tiffs(self):
        import numpy as np
        import tifffile
        from PIL import Image
        from preprocess.sources import rgb

        path = self.root / "scene.tif"
        Image.new("RGB", (32, 32), (1, 2, 3)).save(path, compression="tiff_lzw")
        self.assertEqual(rgb(path)[0, 0].tolist(), [3, 2, 1])
        image = np.zeros((32, 32, 8), dtype=np.uint16)
        image[:16, :, 4] = 1000
        image[:, :16, 1] = 800
        tifffile.imwrite(path, image, compression="lzw", planarconfig="contig")
        bgr = rgb(path)
        self.assertEqual(bgr[0, 31].tolist(), [0, 0, 255])
        self.assertEqual(bgr[31, 0].tolist(), [255, 0, 0])
