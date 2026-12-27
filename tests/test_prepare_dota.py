import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import yaml

from preprocess import create_tiled_filtered
from preprocess.DOTA.qiyang import dota_utils
from preprocess.prepare_dota import prepare
from prepare import check_sources


class PrepareDotaTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / "source"
        self.output = self.root / "filtered"
        for split in ("train", "val"):
            for kind in ("images", "labels_orig"):
                (self.source / kind / split).mkdir(parents=True)
        self.train = self.source / "images/train/P001.png"
        self.val = self.source / "images/val/P002.png"
        self.label = self.source / "labels_orig/train/P001.txt"
        self.val_label = self.source / "labels_orig/val/P002.txt"
        cv2.imwrite(str(self.train), np.zeros((512, 1024, 3), np.uint8))
        cv2.imwrite(str(self.val), np.ones((256, 768), np.uint8))
        self.label.write_text(
            "imagesource:GoogleEarth\ngsd:None\n"
            "412 40 612 40 612 140 412 140 helipad 1\n"
            "432 50 532 50 532 90 432 90 plane 0\n"
            "0 0 1024 0 1024 20 0 20 airport 0\n"
        )
        self.val_label.write_text("")

    def build(self, output=None):
        with self.assertWarnsRegex(UserWarning, "Incomplete DOTA"):
            return prepare(self.source, output or self.output)

    def test_legacy_geometry_and_filtering(self):
        result = self.build()
        self.assertFalse(result["complete"])
        self.assertEqual(result["splits"]["train"], {
            "images": 1, "raw_instances": 3, "boxes": 2, "tiles": 2,
            "tile_instances": 3, "filtered_tiles": 0, "background_tiles": 0,
        })
        # A difficult object keeps both all-black tiles. Exactly 20% overlap is excluded.
        right = self.output / "labels/train/P001_1.txt"
        self.assertEqual(list(map(float, right.read_text().split())),
                         [17, 0, 90 / 512, 200 / 512, 100 / 512])
        self.assertEqual(result["splits"]["val"]["background_tiles"], 2)
        self.assertEqual((self.output / "labels/val/P002_1.txt").read_bytes(), b"")
        tile = cv2.imread(str(self.output / "images/val/P002_1.png"))
        self.assertEqual(tile.shape, (512, 512, 3))
        self.assertEqual(np.count_nonzero(tile[:, :, 0]), 256 * 256)
        self.assertTrue(tile[:256, :256].all())
        val = cv2.imread(str(self.val))
        val[-1, -1] = 0
        cv2.imwrite(str(self.val), val)
        filtered = self.build(self.root / "below")
        self.assertEqual(filtered["splits"]["val"]["filtered_tiles"], 1)

    def test_scene_narrower_than_one_tile(self):
        # P2294 is 476 pixels wide. Its second tile starts at y=512.
        cv2.imwrite(str(self.val), np.ones((548, 476, 3), np.uint8))
        self.val_label.write_text("410 520 470 520 470 540 410 540 ship 0\n")
        self.build()
        self.assertEqual((self.output / "labels/val/P002_0.txt").read_bytes(), b"")
        label = self.output / "labels/val/P002_1.txt"
        np.testing.assert_allclose(list(map(float, label.read_text().split())),
                                   [1, 440 / 512, 18 / 512, 60 / 512, 20 / 512])
        image = cv2.imread(str(self.output / "images/val/P002_1.png"))
        self.assertTrue(image[:36, :476].all())
        self.assertEqual(np.count_nonzero(image[:, :, 0]), 36 * 476)

    def test_corrected_source_invalidates_cached_tiles(self):
        self.build()
        check_sources(self.source, self.output)
        self.label.write_text(self.label.read_text().replace("plane", "ship"))
        with self.assertRaisesRegex(ValueError, "Changed DOTA source"):
            check_sources(self.source, self.output)

    def test_matches_original_conversion_and_tiling(self):
        self.build()
        # The legacy script imports dota_utils relative to its working directory.
        subprocess.run(
            [sys.executable, "-c", """
import sys
from pathlib import Path
from DOTA2YOLO import dota2darknet, util
root = Path(sys.argv[1])
for split in ("train", "val"):
    dota2darknet(root / "images" / split, root / "labels_orig" / split,
                 root / "labels" / split, util.CATEGORIES_DOTA_2)
""", str(self.source)],
            cwd=Path(dota_utils.__file__).parent, check=True,
        )
        legacy = self.root / "legacy"
        create_tiled_filtered.main(self.source, legacy, 512, 256 ** 2)

        def contents(root):
            return {p.relative_to(root): p.read_bytes() for kind in ("images", "labels")
                    for p in (root / kind).glob("*/*")}

        self.assertEqual(contents(legacy), contents(self.output))

    def test_reproducible_manifest_and_yaml(self):
        first = self.build()
        second = self.build(self.root / "second")
        self.assertEqual(first, second)
        self.assertFalse((self.source / "labels").exists())
        self.assertEqual(json.loads((self.output / "manifest.json").read_text()), first)
        files = (self.output / "files.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(files).hexdigest(), first["files_sha256"])
        self.assertEqual(len(files.splitlines()), 6)
        for line in files.splitlines():
            row = json.loads(line)
            root = self.source if row["kind"] == "source" else self.output
            for key in ("image", "label"):
                digest = hashlib.sha256((root / row[key]).read_bytes()).hexdigest()
                self.assertEqual(row[f"{key}_sha256"], digest)
        config = yaml.safe_load((self.output / "data.yaml").read_text())
        self.assertEqual(config["path"], str(self.output))
        self.assertEqual(config["names"], dict(enumerate(dota_utils.CATEGORIES_DOTA_2)))
        self.assertEqual(len(config["names"]), 18)
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.output)

    def test_rejects_bad_annotations_without_partial_output(self):
        for text, error in [
            ("1 2 plane 0", "expected eight"),
            ("gsd", "expected eight"),
            ("1 2 3 4 5 6 7 8 bogus 1", "unknown"),
            ("a 2 3 4 5 6 7 8 plane", "invalid"),
            ("nan 2 3 4 5 6 7 8 plane 0", "nonfinite"),
        ]:
            with self.subTest(text=text):
                self.val_label.write_text(text)
                with self.assertRaisesRegex(ValueError, error):
                    prepare(self.source, self.output)
                self.assertFalse(self.output.exists())

    def test_rejects_missing_pairs_and_corrupt_images(self):
        self.val.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Cannot decode"):
            prepare(self.source, self.output)
        _, jpeg = cv2.imencode(".jpg", np.ones((512, 512), np.uint8))
        self.val.write_bytes(jpeg.tobytes())
        with self.assertRaisesRegex(ValueError, "Cannot decode"):
            prepare(self.source, self.output)
        self.label.unlink()
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            prepare(self.source, self.output)
        self.assertFalse(self.label.exists())

    def test_rejects_split_overlap(self):
        self.val.write_bytes(self.train.read_bytes())
        with self.assertRaisesRegex(ValueError, "Same image"):
            prepare(self.source, self.output)
        self.val.rename(self.val.with_name(self.train.name))
        self.val_label.rename(self.val_label.with_name(self.label.name))
        with self.assertRaisesRegex(ValueError, "Image IDs"):
            prepare(self.source, self.output)


if __name__ == "__main__":
    unittest.main()
