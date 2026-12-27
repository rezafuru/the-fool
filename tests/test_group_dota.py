import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from make_fixture import make_fixture
from preprocess.prepare_dota import check_data, prepare, sha256


@unittest.skipUnless(importlib.util.find_spec("albumentations"), "needs the compression environment")
class GroupTest(unittest.TestCase):
    def setUp(self):
        from preprocess.group_dota import prepare as group

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        make_fixture(self.root / "fixture")
        self.flat = self.root / "flat"
        with self.assertWarnsRegex(UserWarning, "Incomplete DOTA"):
            self.original = prepare(self.root / "fixture/raw", self.flat)
        self.output = self.root / "grouped"
        self.grouped = group(self.flat, self.output, 42)

    def test_seeded_match_to_legacy_images_and_labels(self):
        from preprocess.video.create_detection_sequence_from_tiling import main as legacy

        random.seed(42)
        np.random.seed(42)
        dest = self.root / "legacy"
        legacy(self.flat, 5, dest)
        for split, expected in (("train", 20), ("val", 10)):
            counts = self.grouped["splits"][split]
            self.assertEqual(counts["tiles"], expected)
            self.assertEqual(counts["augmented"], expected - self.original["splits"][split]["tiles"])
            for kind in ("images", "labels"):
                key = Path(kind) / (split + "_sequenced")
                old = [p.read_bytes() for p in sorted((dest / key).glob("*/*/*"))]
                new = [p.read_bytes() for p in sorted((self.output / key).glob("*/*/*"))]
                self.assertEqual(len(new), expected)
                self.assertEqual(old, new)
        self.assertEqual(check_data(self.flat, True), self.original)
        self.assertEqual(check_data(self.output, True), self.grouped)
        self.assertEqual(self.grouped["flat_sha256"], self.original["files_sha256"])

    def test_numeric_gaps_and_group_boundaries(self):
        from preprocess.group_dota import prepare as group

        # A filtered gap before index 10 caused the legacy string sort to change groups.
        scene = self.root / "fixture/raw/images/val/val0.png"
        img = np.full((512, 12 * 512, 3), 255, dtype=np.uint8)
        img[:, 512 * 3:512 * 4] = 0
        Image.fromarray(img).save(scene)
        with self.assertWarns(UserWarning):
            prepare(self.root / "fixture/raw", self.root / "gapped")
        dest = self.root / "ordered"
        group(self.root / "gapped", dest, 42)
        rows = [json.loads(row) for row in (dest / "files.jsonl").read_text().splitlines()]
        tiles = [r for r in rows if r["kind"] == "tile" and r["tile"].startswith("val0_")]
        self.assertEqual([r["tile"] for r in tiles],
                         [f"val0_{i}.png" for i in [0, 1, 2, 4, 5, 6, 7, 8, 9, 10] + [11] * 5])
        self.assertEqual(sum(r["augmented"] for r in tiles), 4)
        self.assertEqual([r["image"] for r in tiles], sorted(r["image"] for r in tiles))

    def test_validation_without_training_images(self):
        from preprocess.group_dota import prepare as group

        validation = self.root / "val-only"
        with self.assertWarnsRegex(UserWarning, "Incomplete DOTA"):
            prepare(self.root / "fixture/raw", validation, validation_only=True)
        with self.assertRaisesRegex(ValueError, "only validation"):
            check_data(validation, smoke=True)
        records = []
        for flat in (self.flat, validation):
            output = flat.with_name(flat.name + "-independent")
            group(flat, output, 42, independent_splits=True)
            check_data(output, smoke=True, validation_only=True)
            records.append([row for row in map(json.loads, (output / "files.jsonl").read_text().splitlines())
                            if row["split"] == "val"])
        self.assertEqual(records[0], records[1])

    def test_detect_changed_label_and_refuse_regrouping(self):
        from preprocess.group_dota import prepare as group

        with self.assertRaisesRegex(ValueError, "original flat"):
            group(self.output, self.root / "again", 42)
        with self.assertRaisesRegex(ValueError, "new directory"):
            group(self.flat, self.output, 42)
        label = next((self.output / "labels/val_sequenced").rglob("*.txt"))
        label.write_text("")
        with self.assertRaisesRegex(ValueError, "changed"):
            check_data(self.output, True)

    def test_detector_provenance(self):
        from preprocess.prepare_fool import check_detector_run

        weights = self.root / "train/weights/best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"detector")
        report = {"smoke": True, "data": self.original, "best_sha256": sha256(weights)}
        (self.root / "run.json").write_text(json.dumps(report))
        self.assertEqual(check_detector_run(weights, self.grouped, True), "flat")
        with self.assertRaisesRegex(ValueError, "smoke checkpoint"):
            check_detector_run(weights, self.grouped, False)
        with self.assertRaisesRegex(ValueError, "different DOTA"):
            check_detector_run(weights, {"files_sha256": "bad", "flat_sha256": "bad"}, True)
        weights.write_bytes(b"different detector")
        with self.assertRaisesRegex(ValueError, "differs"):
            check_detector_run(weights, self.grouped, True)

    def test_loose_files_cannot_change_training_and_validation_order(self):
        import torch
        import train_main
        from preprocess.prepare_fool import bind, recipe, training_inventory, verify_inputs
        from preprocess.video.create_sequences_from_tiling import main as tile_scenes

        aux = self.root / "aux"
        tile_scenes(self.root / "fixture/aux", 512, 5, aux, 256 ** 2, True)
        training_inventory([aux], self.root, set())
        weights = self.root / "detector.pt"
        weights.write_bytes(b"fixture")
        config = recipe("t5-36")
        bind(config, self.root, weights, [aux], self.output, True)
        config["reproduction"] = {
            "detector_sha256": sha256(weights), "dota_sha256": self.grouped["files_sha256"],
            "training_sha256": sha256(self.root / "training.jsonl"), "smoke": True,
        }
        verify_inputs(config, test_only=False)
        datasets = train_main.dataset_util.get_all_datasets(config["datasets"])
        training = datasets["auxiliary/train"]
        folder = training.sample_folders[0]
        tensors = [torch.from_numpy(np.array(Image.open(f))).permute(2, 0, 1) / 255
                   for f in sorted(folder.glob("*.png"))]
        for seed, flip in ((0, True), (1, False)):
            torch.manual_seed(seed)
            frames, targets = training[0]
            self.assertEqual(len(frames), 5)
            for x, target, original in zip(frames, targets, tensors):
                self.assertTrue(torch.equal(x, original.flip(-1) if flip else original))
                self.assertTrue(torch.equal(x, target))
        validation = datasets[config["datasets"]["dota"]["splits"]["val"]["dataset_id"]]
        paths = [p for d in validation.sample_folders for p in sorted(d.iterdir())]
        self.assertEqual(paths, sorted((self.output / "images/val_sequenced").rglob("*.png")))
        (folder / "stray.png").touch()
        with self.assertRaisesRegex(ValueError, "five PNG"):
            verify_inputs(config, test_only=False)
        verify_inputs(config, test_only=True)

    def test_validation_cannot_diverge_from_rate_measurement(self):
        from preprocess.prepare_fool import bind, recipe, verify_validation
        from train.train_dota import clear_label_caches

        config = recipe("FOOL-M")
        bind(config, self.root, self.root / "dummy.pt", [], self.output, True)
        verify_validation(config, self.output)
        for phase in ("train", "test"):
            options = config[phase]["eval_metrics"][1]["params"]["eval_args"]["ultralytics_default_overrides"]
            for key, value in (("data", str(self.flat / "data.yaml")), ("rect", True), ("batch", 10)):
                original, options[key] = options[key], value
                with self.assertRaisesRegex(ValueError, "mAP"):
                    verify_validation(config, self.output)
                options[key] = original
        (self.output / "val_sequenced.list").touch()
        with self.assertRaisesRegex(ValueError, "list override"):
            verify_validation(config, self.output)

        cache = self.output / "labels/val_sequenced/val0/group00000.cache"
        cache.touch()
        clear_label_caches(self.output, splits=("val",))
        self.assertFalse(cache.exists())
        self.assertEqual(self.grouped, check_data(self.output, True))
