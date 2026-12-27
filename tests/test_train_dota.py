import tempfile
import unittest
from pathlib import Path

import yaml

from make_fixture import make_fixture
from preprocess.prepare_dota import prepare
from train.train_dota import check_data, clear_label_caches


class DetectorInputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name).resolve()
        make_fixture(root / "fixture")
        self.data = root / "flat"
        with self.assertWarnsRegex(UserWarning, "Incomplete DOTA"):
            prepare(root / "fixture/raw", self.data)

    def test_subset_needs_smoke(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            check_data(self.data, smoke=False)
        self.assertFalse(check_data(self.data, smoke=True)["complete"])

    def test_rebuild_stale_caches(self):
        caches = [self.data / f"labels/{split}.cache" for split in ("train", "val")]
        for cache in caches:
            cache.write_bytes(b"stale")
        check_data(self.data, smoke=True)
        self.assertTrue(all(path.exists() for path in caches))
        clear_label_caches(self.data)
        for cache in caches:
            self.assertFalse(cache.exists())

    def test_reject_edited_label(self):
        label = self.data / "labels/train/train0_0.txt"
        label.write_text("4" + label.read_text()[1:])
        with self.assertRaisesRegex(ValueError, "changed"):
            check_data(self.data, smoke=True)

    def test_reject_augmented_extra(self):
        (self.data / "images/val/extra.png").touch()
        with self.assertRaisesRegex(ValueError, "Unexpected file"):
            check_data(self.data, smoke=True)

    def test_reject_changed_class_order(self):
        yaml_path = self.data / "data.yaml"
        data = yaml.safe_load(yaml_path.read_text())
        data["names"][0], data["names"][1] = data["names"][1], data["names"][0]
        yaml_path.write_text(yaml.safe_dump(data))
        with self.assertRaisesRegex(ValueError, "class order"):
            check_data(self.data, smoke=True)
