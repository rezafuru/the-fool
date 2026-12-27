import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from preprocess.video import create_sequences_from_tiling as sequences


class SequenceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "scenes"
        self.source.mkdir()
        self.output = self.root / "tiles"
        self.tile = np.full((16, 16, 3), (10, 20, 30), dtype=np.uint8)

    def write(self, name, image):
        self.assertTrue(cv2.imwrite(str(self.source / name), image))

    def prepare(self, output=None, seed=42, threshold=64):
        sequences.main(
            self.source, 16, 5, output or self.output, threshold, True,
            img_prefix="test_", seed=seed,
        )

    def test_group_order_filtering_and_remainder(self):
        # A quarter of the last tile is padding, exactly the allowed black area.
        border = self.tile[:, :12]
        black = np.zeros_like(self.tile)
        scene = np.hstack([self.tile + i for i in range(5)] + [black, border])
        self.write("scene.1.png", scene)
        self.prepare()
        groups = (self.output / "train.list").read_text().splitlines()
        self.assertEqual(groups, ["test_scene.1/group0", "test_scene.1/group1"])
        split = self.output / "images/train_sequenced"
        self.assertEqual(
            sorted(p for p in split.rglob("*/*") if p.is_dir()),
            [split / name for name in groups],
        )
        first, last = [sorted((split / name).iterdir()) for name in groups]
        self.assertEqual((len(first), len(last)), (5, 5))
        for i, frame in enumerate(first):
            np.testing.assert_array_equal(cv2.imread(str(frame)), self.tile + i)
        padded = np.pad(border, ((0, 0), (0, 4), (0, 0)))
        np.testing.assert_array_equal(cv2.imread(str(last[0])), padded)
        rng = random.Random(42)
        for frame in last[1:]:
            expected = sequences.rotate_image(padded, rng.randint(15, 270))
            np.testing.assert_array_equal(cv2.imread(str(frame)), expected)

    def test_sorted_input_and_local_seed(self):
        self.write("B.png", self.tile)
        self.write("A.png", self.tile)
        (self.source / ".DS_Store").touch()
        outputs = []
        state = random.getstate()
        for seed in (5, 5, 9):
            dest = self.root / f"result-{len(outputs)}"
            self.prepare(dest, seed=seed, threshold=None)
            self.assertEqual(
                (dest / "train.list").read_text().splitlines(),
                ["test_A/group0", "test_B/group0"],
            )
            outputs.append({p.relative_to(dest): p.read_bytes() for p in dest.rglob("*.png")})
        self.assertEqual(random.getstate(), state)
        self.assertEqual(outputs[0], outputs[1])
        self.assertNotEqual(outputs[0], outputs[2])

    def test_existing_output_and_conflicting_stems(self):
        self.write("A.png", self.tile)
        self.write("A.jpg", self.tile)
        with self.assertRaisesRegex(ValueError, "stem"):
            self.prepare()
        self.assertFalse(self.output.exists())
        (self.source / "A.jpg").unlink()
        self.output.mkdir()
        sentinel = self.output / "train.list"
        sentinel.write_text("keep")
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(sentinel.read_text(), "keep")

    def test_no_partial_output_on_failure(self):
        self.write("A.png", self.tile)
        bad = self.source / "B.png"
        bad.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "B.png"):
            self.prepare()
        self.assertFalse(self.output.exists())
        bad.unlink()
        with patch.object(cv2, "imwrite", return_value=False):
            with self.assertRaises(OSError):
                self.prepare()
        self.assertFalse(self.output.exists())

    def test_reject_empty_groups_and_nested_output(self):
        self.write("black.png", np.zeros_like(self.tile))
        with self.assertRaisesRegex(ValueError, "No tiles"):
            self.prepare()
        self.assertFalse(self.output.exists())
        with self.assertRaisesRegex(ValueError, "outside"):
            self.prepare(self.source / "result", threshold=None)
        self.assertEqual(list(self.source.iterdir()), [self.source / "black.png"])

    def test_cli_with_historical_arguments(self):
        self.write("scene.png", np.full((512, 512, 3), 255, dtype=np.uint8))
        subprocess.run(
            [
                sys.executable, sequences.__file__, "--input_root", str(self.root),
                "--output_root", str(self.output), "--dataset", self.source.name,
                "--inplace", "--tile_size", "512", "--group_size", "5",
                "--threshold_zero_dim", "256", "--seed", "42",
            ],
            check=True,
        )
        group = self.output / "scenes_tiled_filtered_512x512/images/train_sequenced/scene/group0"
        self.assertEqual(len(list(group.glob("*.png"))), 5)


if __name__ == "__main__":
    unittest.main()
