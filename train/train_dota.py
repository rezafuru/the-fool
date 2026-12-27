"""Reconstruct the frozen-prefix YOLOv8m detector on prepared DOTA-v2.0 tiles."""

import argparse
import json
import platform
from importlib.metadata import version
from pathlib import Path

from experiments import check_detector, read, write
from preprocess.prepare_dota import CATEGORIES_DOTA_2, check_data, sha256

# Official Ultralytics assets v8.3.0 release, yolov8m.pt.
INITIAL_SHA256 = "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"


def clear_label_caches(root, splits=("train", "val")):
    # Ultralytics checks paths and sizes, so a same-length edit can leave stale labels.
    for split in splits:
        (root / "labels" / f"{split}.cache").unlink(missing_ok=True)
        for cache in (root / "labels" / f"{split}_sequenced").glob("*/group*.cache"):
            cache.unlink()


def mps_validator():
    """Keep the MPS forward pass and avoid a device synchronization per detection."""
    import torch
    from ultralytics.models.yolo.detect import DetectionValidator

    class CPUPostprocessing(DetectionValidator):
        def postprocess(self, preds):
            output = preds[0] if isinstance(preds, (tuple, list)) else preds
            return super().postprocess(output.cpu())

        def update_metrics(self, preds, batch):
            original = self.device
            try:
                self.device = torch.device("cpu")
                for key in ("batch_idx", "cls", "bboxes"):
                    batch[key] = batch[key].cpu()
                super().update_metrics(preds, batch)
            finally:
                self.device = original

    return CPUPostprocessing


def paired_report(config, compressed, device):
    """Evaluate the full detector on the same ordered batches as the FOOL decoder."""
    from ultralytics import YOLO
    from misc.eval import UltralyticsmAPEvaluation

    detector = YOLO(config["model"]["teacher"]["params"]["name"], task="detect")
    metric = next(m for m in config["test"]["eval_metrics"] if m["name"] == "map")
    options = metric["params"]["eval_args"]["ultralytics_default_overrides"]
    raw = UltralyticsmAPEvaluation.eval_func(
        detector.model, dict(options, name="uncompressed"), device
    )
    key = "metrics/mAP50(B)"
    report = {
        **config["reproduction"],
        "codec_sha256": sha256(Path(config["checkpoint_path"])),
        "device": str(device),
        "raw_mAP50": float(raw[key]),
        "compressed_mAP50": float(compressed[key]),
        "predictive_loss_pp": 100 * (float(raw[key]) - float(compressed[key])),
        "raw_mAP50_95": float(raw["metrics/mAP50-95(B)"]),
        "compressed_mAP50_95": float(compressed["metrics/mAP50-95(B)"]),
        "coded_bpp": float(compressed[Path(options["data"]).stem + "_bpp"]),
    }
    for name in ("xview_bpp", "spacenet3_bpp"):
        if name in compressed:
            report[name] = float(compressed[name])
    return report


def run(args):
    root = args.data.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if (output.exists() and not args.resume) or root in output.parents:
        raise ValueError("Choose a new run directory outside the data")
    initial = args.weights.expanduser().resolve()
    if args.evaluate:
        check_detector(initial, args.smoke)
    if not args.evaluate and sha256(initial) != INITIAL_SHA256:
        raise ValueError("Expected the official v8.3.0 yolov8m.pt. See the reproduction guide.")
    manifest = check_data(root, args.smoke, validation_only=args.evaluate)

    import torch
    from ultralytics import YOLO

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable. Select --device cpu.")
    inputs = dict(data=manifest["files_sha256"], initial=sha256(initial), smoke=args.smoke,
                  batch=args.batch, device=args.device, evaluate=args.evaluate)
    marker = output / "inputs.json"
    if args.resume and (not marker.exists() or read(marker) != inputs):
        raise ValueError(f"Cannot resume {output} with different inputs")
    write(marker, inputs)
    clear_label_caches(root)
    best = initial
    optimizer = None
    if not args.evaluate:
        best = output / "train/weights/best.pt"
        last = best.with_name("last.pt")
        resume = args.resume and last.is_file()
        model = YOLO(str(last if resume else initial), task="detect")
        epochs = 1 if args.smoke else 10
        # Ultralytics strips optimizer state when the final epoch has finished.
        if not resume or 0 <= model.ckpt["epoch"] < epochs - 1:
            model.train(
                data=str(root / "data.yaml"), project=str(output), name="train",
                epochs=epochs, close_mosaic=epochs, imgsz=512, iou=0.65, freeze=5,
                device=args.device, batch=args.batch, seed=0, workers=0, plots=False,
                exist_ok=True, resume=resume,
            )
            optimizer = type(model.trainer.optimizer).__name__
    detector = YOLO(str(best), task="detect")
    if (detector.names != dict(enumerate(CATEGORIES_DOTA_2))
            or detector.model.model[3].conv.out_channels != 192):
        raise ValueError("Expected the 18-class DOTA YOLOv8m with 192 split channels")
    metrics = detector.val(
        validator=mps_validator() if args.device == "mps" else None,
        data=str(root / "data.yaml"), project=str(output), name="validation", rect=False,
        imgsz=512, iou=0.65, device=args.device, batch=args.batch, workers=0, plots=False,
    )
    report = {
        "smoke": args.smoke,
        "validation": {"rect": False, "imgsz": 512, "iou": 0.65, "batch": args.batch},
        "data": manifest,
        "initial_sha256": None if args.evaluate else INITIAL_SHA256,
        "best_sha256": sha256(best),
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("torch", "torchvision", "ultralytics", "numpy", "opencv-python")},
        "device": str(args.device),
        "optimizer": optimizer,
        "mAP50": metrics.box.map50,
        "mAP50_95": metrics.box.map,
        "class_mAP50": {detector.names[int(i)]: float(ap)
                        for i, ap in zip(metrics.box.ap_class_index, metrics.box.ap50)},
    }
    (output / "run.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"Detector: {best}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Prepared flat or grouped DOTA directory")
    parser.add_argument("--weights", type=Path, required=True, help="Official yolov8m.pt initialization")
    parser.add_argument("--output", type=Path, required=True, help="New run directory")
    parser.add_argument("--device", default="cpu", help="cpu, mps or CUDA index")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="One epoch, allow incomplete source counts")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate a trained detector directly")
    parser.add_argument("--resume", action="store_true", help="Continue this run from its last epoch")
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be positive")
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
