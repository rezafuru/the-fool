import importlib.util
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from torchdistill.common.yaml_util import load_yaml_file


@unittest.skipUnless(importlib.util.find_spec("compressai"), "needs the compression environment")
class RestoreTest(unittest.TestCase):
    def test_recover_best_after_interrupted_rename(self):
        import torch
        from train.train_util import save_epoch, verify_epoch

        with tempfile.TemporaryDirectory() as tmp:
            best, latest = Path(tmp) / "best.pt", Path(tmp) / "latest.pt"
            save_epoch(latest, best, {"inputs": "run"}, {"epoch": 1})
            saved = torch.load(latest, weights_only=True)
            best.rename(best.with_suffix(".pending"))
            best.write_bytes(b"previous")
            verify_epoch(saved, best, "run")
            self.assertEqual(torch.load(best, weights_only=True)["epoch"], 1)
            best.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "changed best"):
                verify_epoch(saved, best, "run")

    def test_release_initializations(self):
        import torch
        from kornia.feature import KeyNet
        from model.ntc.image import synthesis
        from preprocess.prepare_fool import recipe
        from train import restore

        configs = {k: load_yaml_file(p) for k, p in restore.RECIPES.items()}
        self.assertEqual(len(configs), 9)
        params = configs["base-charbonnier"]["model"]["params"]
        for name, cfg in configs.items():
            with self.subTest(recipe=name):
                self.assertEqual(cfg["size"], [256, 256])
                self.assertEqual(cfg["model"]["params"]["feature_extractor_config"],
                                 params["feature_extractor_config"])
                if name.startswith("lpips"):
                    self.assertEqual(cfg["model"]["params"], params)
        codec = recipe("restore-encoder")["model"]["student"]["params"]["compression_module_config"]
        with patch("model.ntc.image.keypoint_catt.KF.KeyNet", side_effect=lambda **kw: KeyNet(pretrained=False)):
            encoder = restore.keypoint_catt.SideinfoWithKPCATT(**codec["params"])
            encoder.update()
            model = restore.SequenceReconModelWithFeatureExtractor(**params)
            clone = restore.SequenceReconModelWithFeatureExtractor(**params)
        state = encoder.state_dict()
        restore.load_weights(model, {"model": {"compressor": state}}, encoder_only=True)
        restore.load_weights(clone, {"model": model.state_dict()}, encoder_only=False)
        self.assertFalse(any(p.requires_grad for p in clone.feature_extractor.parameters()))
        for key, value in clone.feature_extractor.state_dict().items():
            self.assertTrue(torch.equal(state[key], value), key)
        del state["entropy_bottleneck.quantiles"]
        with self.assertRaisesRegex(ValueError, "Missing 1 extractor"):
            restore.load_weights(model, state, encoder_only=True)
        with self.assertRaisesRegex(ValueError, "extractor"):
            restore.load_weights(model, clone.recon_model.state_dict(), encoder_only=False)

    def test_aligned_targets(self):
        import torch
        from train.restore import loader

        with tempfile.TemporaryDirectory() as tmp:
            group = Path(tmp) / "images/train_sequenced/scene/group0"
            group.mkdir(parents=True)
            for idx in range(5):
                image = Image.new("RGB", (512, 512), (idx, 20, 40))
                image.paste((idx, 255, 40), (0, 0, 256, 512))
                image.save(group / f"{idx}.png")
            frames, targets = next(iter(loader([Path(tmp)], [256, 256], training=True)))
            self.assertEqual(len(frames), 5)
            for idx, frame in enumerate(frames):
                self.assertEqual(frame.shape, (1, 3, 256, 256))
                torch.testing.assert_close(frame, targets[idx])
                torch.testing.assert_close(frame[:, 1], frames[0][:, 1])
                self.assertAlmostEqual(frame[0, 0, 0, 0].item(), idx / 255)

    def test_resume_selects_lower_lpips_and_checks_inputs(self):
        import torch
        from torch import nn
        from train import restore

        model = nn.Module()
        model.feature_extractor = nn.Linear(1, 1)
        model.recon_model = nn.Linear(1, 1)
        model.forward = lambda frames: model.recon_model(frames[0])
        batches = [([torch.ones(1, 1)], [torch.zeros(1, 1)])]
        losses = [(1.0, lambda prediction, target: nn.L1Loss()(prediction, target[0]))]
        config = load_yaml_file(restore.RECIPES["lpips_only"])
        config["train"]["num_epochs"] = 3
        with tempfile.TemporaryDirectory() as tmp, patch.object(restore, "loader", return_value=batches):
            args = Namespace(output=Path(tmp), device="cpu", smoke=False, resume=False, training=[])
            with patch.object(restore, "evaluate", side_effect=[{"lpips": 0.3}, InterruptedError()]):
                with self.assertRaises(InterruptedError):
                    restore.fit(args, config, model, None, losses, None, {"seed": 1})
            args.resume = True
            with self.assertRaisesRegex(ValueError, "inputs"):
                restore.fit(args, config, model, None, losses, None, {"seed": 2})
            with patch.object(restore, "evaluate", side_effect=[{"lpips": 0.2}, {"lpips": 0.4}]):
                restore.fit(args, config, model, None, losses, None, {"seed": 1})
            self.assertEqual(torch.load(args.output / "best.pt", weights_only=True)["epoch"], 2)
            self.assertEqual(torch.load(args.output / "latest.pt", weights_only=True)["epoch"], 3)
