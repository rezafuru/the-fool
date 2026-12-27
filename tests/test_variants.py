import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from make_fixture import make_fixture
from preprocess import prepare_dota, prepare_fool
from preprocess.prepare_fool import bind, recipe, verify_inputs, verify_validation
from preprocess.recipes import ABLATIONS, SVBI, TEMPLATES
from torchdistill.common.yaml_util import load_yaml_file


class VariantTest(unittest.TestCase):
    def test_all_unique_ablation_settings(self):
        release = TEMPLATES / "ablations"
        self.assertEqual(len(ABLATIONS), 11)
        self.assertEqual({p.read_bytes() for p in ABLATIONS.values()},
                         {p.read_bytes() for p in release.rglob("*.yaml")})
        for name in ABLATIONS:
            with self.subTest(name=name):
                config = recipe(name)
                self.assertEqual(name.split("-")[1], f"{config['model']['lmbda']:.3f}")
                roots = {"xview": Path("xview")}
                if name.startswith("fool_m-") or name == "fool_xl-0.160":
                    roots["spacenet3"] = Path("spacenet3")
                with self.assertRaisesRegex(ValueError, "--xview"):
                    bind(config, Path("out"), "model.pt", [], Path("dota"), False)
                bind(config, Path("out"), "model.pt", [], Path("dota"), False, roots)
                verify_validation(config, Path("dota"))
                for loaders in (config["train"]["val_data_loaders"], config["test"]["test_data_loaders"]):
                    self.assertEqual(set(loaders), {"dota/data.yaml", *roots})
                del config["test"]["test_data_loaders"]["xview"]
                with self.assertRaisesRegex(ValueError, "test validation loader"):
                    verify_validation(config, Path("dota"))

    def test_restoration_replacement(self):
        config = recipe("restore-encoder")
        params = config["model"]["student"]["params"]["compression_module_config"]["params"]
        self.assertEqual(params["analysis_config"]["params"]["block_channels"], [64, 96, 96])
        self.assertEqual(params["synthesis_config"]["params"]["channels"], [96, 96, 180, 180, 192])
        self.assertNotIn("small_ds", params)
        self.assertNotIn("ptemp_w", params["analysis_config"]["params"])
        self.assertEqual(config["train"]["num_epochs"], 15)
        for term in ("bitrate_y", "bitrate_z"):
            self.assertEqual(config["train"]["criterion"]["sub_terms"][term]["factor"], 0.072)


@unittest.skipUnless(importlib.util.find_spec("compressai"), "needs the compression environment")
class VariantInputTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        make_fixture(self.root / "fixture")
        self.flat = self.root / "flat"
        with self.assertWarns(UserWarning):
            prepare_dota.prepare(self.root / "fixture/raw", self.flat)
        self.weights = self.root / "detector.pt"
        self.weights.write_bytes(b"fixture")

    def config(self, name, dota, training=None, **extras):
        dest = self.root / name
        args = Namespace(recipe=name, dota=dota, smoke=True, weights=self.weights, output=dest,
                         training=[training] if training else [],
                         checkpoint=None if training else self.root / "saved.pt", **extras)
        if args.checkpoint:
            args.checkpoint.touch()
        with patch("ultralytics.YOLO") as yolo:
            yolo.return_value.names = dict(enumerate(prepare_dota.CATEGORIES_DOTA_2))
            yolo.return_value.model.model[3].conv.out_channels = 192
            prepare_fool.prepare(args)
        return load_yaml_file(dest / "fool.yaml")

    def test_svbi_flat_paths_and_provenance(self):
        import train_main

        aux = self.root / "aux"
        tiles = aux / "images/train"
        tiles.mkdir(parents=True)
        for i in [3, 1]:
            Image.new("RGB", (512, 512), (i, 1, 2)).save(tiles / f"{i}.png")
        for name in SVBI:
            with self.subTest(name=name):
                config = self.config(name, self.flat, aux)
                verify_inputs(config, test_only=False)
                self.assertEqual(prepare_fool.dota_root(config), self.flat)
                self.assertTrue(config["save_latest"])
                self.assertEqual(config["train"]["teacher"]["forward_hook"]["output"], ["model.3"])
                datasets = train_main.dataset_util.get_all_datasets(config["datasets"])
                self.assertEqual(datasets["auxiliary/train"].samples, [str(p) for p in sorted(tiles.iterdir())])
                dataset_id = config["datasets"]["dota"]["splits"]["val"]["dataset_id"]
                self.assertEqual(datasets[dataset_id].samples,
                                 [str(p) for p in sorted((self.flat / "images/val").iterdir())])
                opts = config["test"]["eval_metrics"][1]["params"]["eval_args"]["ultralytics_default_overrides"]
                self.assertEqual(opts["batch"], 1)
                opts["batch"] = 5
                with self.assertRaisesRegex(ValueError, "mAP"):
                    verify_validation(config, self.flat)
                opts["batch"] = 1
        (tiles / "1.png").unlink()
        with self.assertRaisesRegex(ValueError, "Auxiliary"):
            verify_inputs(config, test_only=False)
        verify_inputs(config, test_only=True)

    def test_validation_only_verifies_detector_and_codec(self):
        flat = self.root / "val-only"
        with self.assertWarns(UserWarning):
            prepare_dota.prepare(self.root / "fixture/raw", flat, validation_only=True)
        run = {"smoke": True, "best_sha256": prepare_dota.sha256(self.weights),
               "data": json.loads((self.flat / "manifest.json").read_text())}
        (self.root / "run.json").write_text(json.dumps(run))
        config = self.config("SVBI-S", flat)
        verify_inputs(config, test_only=True)
        (self.root / "saved.pt").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "checkpoint changed"):
            verify_inputs(config, test_only=True)
        self.weights.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Detector differs"):
            self.config("SVBI-M", flat)

    def test_detector_metrics_can_be_loaded_with_weights_only(self):
        import numpy as np
        import torch
        from misc.eval import UltralyticsmAPEvaluation

        with patch("misc.eval.DetectionValidator") as validator:
            validator.return_value.return_value = {"fitness": np.float64(0.25)}
            stats = UltralyticsmAPEvaluation.eval_func(torch.nn.Identity(), {"data": "unused.yaml"}, "cpu")
        path = self.root / "metrics.pt"
        torch.save(stats, path)
        self.assertEqual(torch.load(path, weights_only=True), {"fitness": 0.25})

    def test_validation_only_and_distinct_rates(self):
        import torch
        from misc.eval import BppEvaluation
        from preprocess.group_dota import prepare as group

        flat = self.root / "val-only"
        with self.assertWarns(UserWarning):
            prepare_dota.prepare(self.root / "fixture/raw", flat, validation_only=True)
        grouped = self.root / "grouped"
        group(flat, grouped, 42, independent_splits=True)
        extras = {"xview": self.root / "xview", "spacenet3": self.root / "spacenet3"}
        for i, root in enumerate(extras.values()):
            frames = root / "images/val_sequenced/scene/group0"
            frames.mkdir(parents=True)
            for j in range(5):
                Image.new("RGB", (512, 512), (i, j, 1)).save(frames / f"{j}.png")
        config = self.config("fool_m-0.156", grouped, **extras)
        verify_inputs(config, test_only=True)
        self.assertNotIn("training_sha256", config["reproduction"])
        model = Mock(compressor_updated=True)
        model.to.return_value = model
        model.compression_module.compress.side_effect = [
            {"strings": [[bytes(n)]]} for n in (1, 2, 3)
        ]
        loaders = {key: [(torch.zeros(1, 3, 2, 4), None)] for key in config["test"]["test_data_loaders"]}
        self.assertEqual(BppEvaluation.eval_func(model, loaders, "cpu", test_mode=True),
                         {"data_bpp": 1.0, "xview_bpp": 2.0, "spacenet3_bpp": 3.0})
        Image.new("RGB", (512, 512), (3, 1, 2)).save(frames / "2.png")
        with self.assertRaisesRegex(ValueError, "spacenet3 validation data changed"):
            verify_inputs(config, test_only=True)
