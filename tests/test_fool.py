import importlib.util
import unittest
from pathlib import Path
from unittest.mock import Mock

from torchdistill.common.yaml_util import load_yaml_file


class ReleaseTest(unittest.TestCase):
    def test_release_yaml(self):
        for path in Path("config/release").rglob("*.yaml"):
            with self.subTest(path=path):
                config = load_yaml_file(path)
                self.assertIn("model", config)
                if "xview" in config["datasets"]:
                    root = config["datasets"]["xview"]["splits"]["val"]["params"]["root"]
                    self.assertTrue(root.endswith(config["xview_filename"]))

    def test_five_frame_models(self):
        for size in ("S", "M", "L", "XL"):
            config = load_yaml_file(f"config/release/feature_compression/512x512/fool/FOOL-{size}.yaml")
            model = config["model"]
            student = model["student"]["params"]
            teacher = model["teacher"]["params"]
            self.assertEqual(teacher["name"], student["backbone_module_config"]["params"]["name"])
            self.assertEqual(teacher["split_idx"], 4)
            params = student["compression_module_config"]["params"]
            self.assertEqual(params["latent_channels"], model["secondary"])
            for component in ("analysis_config", "synthesis_config"):
                self.assertEqual(params[component]["params"]["seq_len"], 5)
                self.assertEqual(params[component]["params"]["ptemp_w"], 3)


@unittest.skipUnless(importlib.util.find_spec("compressai"), "needs the compression environment")
class CodecTest(unittest.TestCase):
    def test_registry(self):
        import train_main
        for name in ("VideoFolder", "MultiVideoFolder"):
            self.assertIn(name, train_main.dataset_util.DATASET_DICT)

    def test_all_streams_and_tiles_count_toward_rate(self):
        import torch
        from misc.eval import BppEvaluation
        from torchdistill.misc.log import MetricLogger

        logger = MetricLogger()
        model = Mock()
        model.compress.return_value = {"strings": [[b"1", b"22"], [b"333", b"4444"]]}
        frames = [torch.zeros(1, 3, 2, 2) for _ in range(2)]
        BppEvaluation._eval_inference(model, frames, logger)
        self.assertEqual(logger.meters["bpp"].global_avg, 10.0)

    def test_coded_rate_is_independent_of_dataset_order(self):
        import torch
        from misc.eval import BppEvaluation

        model = Mock(compressor_updated=True)
        model.to.return_value = model
        frame = torch.zeros(1, 3, 2, 4)
        lengths = {"a.yaml": 1, "b.yaml": 3}
        for order in (list(lengths), list(reversed(lengths))):
            with self.subTest(order=order):
                loaders = {key: [(frame, None)] for key in order}
                model.compression_module.compress.side_effect = [
                    {"strings": [[bytes(lengths[key])]]} for key in order
                ]
                rates = BppEvaluation.eval_func(model, loaders, "cpu", test_mode=True)
                self.assertEqual(rates, {"a_bpp": 1.0, "b_bpp": 3.0})

    def test_entropy_round_trip(self):
        import torch
        from kornia.feature import KeyNet
        from unittest.mock import patch
        from train_main import SideinfoWithKPCATT
        from preprocess.prepare_fool import recipe

        torch.manual_seed(7)
        model = recipe("t5-36")["model"]
        params = model["student"]["params"]["compression_module_config"]["params"]
        with patch("model.ntc.image.keypoint_catt.KF.KeyNet", return_value=KeyNet(pretrained=False)):
            codec = SideinfoWithKPCATT(**params).eval()
        self.assertEqual(sum(p.numel() for p in codec.parameters()), 4327351)
        codec.update()
        frames = [torch.rand(1, 3, 64, 64) for _ in range(5)]
        with torch.no_grad():
            reference = codec(frames)
            coded = codec.compress(frames)
            self.assertEqual([len(s) for s in coded["strings"]], [5, 5])
            decoded = codec.decompress(**coded)
            self.assertEqual(len(decoded), 5)
            torch.testing.assert_close(decoded, reference, rtol=0, atol=0)

    def test_validation_preserves_frozen_layers(self):
        from unittest.mock import patch
        from torch import nn
        from misc.eval import UltralyticsmAPEvaluation

        model = nn.Module()
        model.compression_module = nn.Sequential(nn.Linear(4, 2), nn.Linear(2, 1))
        model.compression_module[0].requires_grad_(False)
        before = [p.requires_grad for p in model.parameters()]
        with patch("misc.eval.DetectionValidator") as validator:
            validator.return_value.side_effect = lambda model: model.requires_grad_(False)
            UltralyticsmAPEvaluation.eval_func(model, {"data": "unused.yaml"}, "cpu")
        self.assertEqual(before, [p.requires_grad for p in model.parameters()])

    def test_reject_swapped_detector(self):
        from tempfile import TemporaryDirectory
        from preprocess.prepare_dota import sha256
        from preprocess.prepare_fool import recipe, bind, verify_inputs

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "detector.pt"
            weights.write_bytes(b"first")
            config = recipe("FOOL-M")
            bind(config, root, weights, [], root, True)
            config["reproduction"] = {"detector_sha256": sha256(weights)}
            weights.write_bytes(b"second")
            with self.assertRaisesRegex(ValueError, "Detector changed"):
                verify_inputs(config, test_only=True)
