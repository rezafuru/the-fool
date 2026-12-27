"""Fit or evaluate a released SwinIR restorer on frozen, quantized FOOL features."""

import argparse
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

from loaders.registry import MultiVideoFolder
from misc.eval import compute_ms_ssim, compute_psnr
from misc.loss import LPIPSLoss, SeqLossWrapper
from model.ntc.image import analysis, keypoint_catt  # Register the YAML model classes.
from model.ntc.recon import swinir
from model.ntc.recon.recon_model import SequenceReconModelWithFeatureExtractor
from preprocess.prepare_dota import check_data, sha256
from preprocess.prepare_fool import inventory
from torchdistill.common.main_util import set_seed
from torchdistill.common.yaml_util import load_yaml_file
from train.train_util import restore_rng_state, rng_state, save_epoch, verify_epoch


ROOT = Path(__file__).resolve().parents[1] / "config/release/image_recovery/256x256/swinir/defaults"
RECIPES = {p.stem: p for p in ROOT.rglob("*.yaml")}


def load_weights(model, checkpoint, *, encoder_only):
    """Load through CompressAI so it resizes entropy buffers before strict checks."""
    state = checkpoint.get("model", checkpoint)
    if encoder_only:
        # A feature codec's synthesis network is replaced by the SwinIR decoder.
        codec = state.get("compressor", state)
        extractor = {k: v for k, v in codec.items() if not k.startswith("g_s.")}
    else:
        extractor = {k.removeprefix("feature_extractor."): v for k, v in state.items()
                     if k.startswith("feature_extractor.")}
    missing = model.feature_extractor.state_dict().keys() - extractor.keys()
    if missing:
        raise ValueError(f"Missing {len(missing)} extractor keys, including {min(missing)}")
    model.feature_extractor.load_state_dict(extractor, strict=True)
    if not encoder_only:
        model.load_state_dict(state, strict=True)
    model.feature_extractor.requires_grad_(False).eval()


def loader(roots, size, batch=1, *, training=False):
    # VideoFolder transforms the five concatenated tiles once, then clones the targets.
    steps = [transforms.ToTensor(), transforms.Resize(size, antialias=True)]
    if training:
        steps.append(transforms.RandomHorizontalFlip(p=0.5))
    dataset = MultiVideoFolder(
        roots, split="train_sequenced" if training else "val_sequenced",
        max_frames=5, transform=transforms.Compose(steps),
    )
    if not dataset:
        raise ValueError(f"No groups in {roots}")
    return DataLoader(dataset, batch_size=batch, shuffle=training)


@torch.no_grad()
def evaluate(model, validation, device, perceptual):
    """Average over groups as in FeatureToImageReconEvaluation, reusing one VGG."""
    model.eval()
    psnr = ssim = lpips = 0.0
    for frames, targets in validation:
        prediction = torch.cat(model([f.to(device) for f in frames])).clamp(0, 1)
        target = torch.cat(targets).to(device)
        if prediction.shape != target.shape:
            raise ValueError("Restored frame and target dimensions differ")
        psnr += compute_psnr(target, prediction, max_val=1).item()
        ssim += compute_ms_ssim(target, prediction, data_range=1).item()
        lpips += perceptual(2 * target - 1, 2 * prediction - 1).item()
    count = len(validation)
    return {"psnr": psnr / count, "ms_ssim_db": -10 * math.log10(1 - ssim / count),
            "lpips": lpips / count}


def train_epoch(model, batches, device, losses, optimizer, scaler, clip):
    model.recon_model.train()
    for frames, targets in batches:
        optimizer.zero_grad(set_to_none=True)
        targets = [t.to(device) for t in targets]
        with torch.autocast("cuda", enabled=scaler.is_enabled()):
            output = model([f.to(device) for f in frames])
            loss = sum(weight * term(output, targets) for weight, term in losses)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite restoration loss")
        scaler.scale(loss).backward()
        if clip is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.recon_model.parameters(), clip)
        scaler.step(optimizer)
        scaler.update()


def fit(args, config, model, validation, losses, perceptual, info):
    train = config["train"]
    batch = 1 if args.smoke else train["train_data_loader"]["batch_size"]
    batches = loader(args.training, config["size"], batch, training=True)
    optimizer = torch.optim.Adam(model.recon_model.parameters(), **train["optimizer"]["params"])
    schedule = train["scheduler"]
    params = {k: v for k, v in schedule["params"].items() if k != "verbose"}
    scheduler = getattr(torch.optim.lr_scheduler, schedule["type"])(optimizer, **params)
    amp = train["enable_mp"] and torch.device(args.device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    latest, best = args.output / "latest.pt", args.output / "best.pt"
    epochs = 1 if args.smoke else train["num_epochs"]
    start, best_score = 0, -math.inf
    if args.resume:
        saved = torch.load(latest, map_location="cpu", weights_only=True)
        verify_epoch(saved, best, info)
        load_weights(model, saved, encoder_only=False)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["lr_scheduler"])
        scaler.load_state_dict(saved["scaler"])
        start, best_score = saved["epoch"], saved["best_score"]
        restore_rng_state(saved["rng"])
    for epoch in range(start + 1, epochs + 1):
        train_epoch(model, batches, args.device, losses, optimizer, scaler,
                    train["optimizer"].get("max_grad_norm"))
        metrics = evaluate(model, validation, args.device, perceptual)
        # Both plateau schedules use mode=max. Lower LPIPS is better.
        score = metrics["psnr"] if config["model"]["main_metric"] == "psnr" else -metrics["lpips"]
        if not math.isfinite(score):
            raise ValueError("Non-finite restoration score")
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(score)
        else:
            scheduler.step()
        state = {"inputs": info, "epoch": epoch, "model": model.state_dict()}
        improvement = state if score > best_score else None
        best_score = max(score, best_score)
        save_epoch(latest, best, dict(state, best_score=best_score, optimizer=optimizer.state_dict(),
                                     lr_scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                                     rng=rng_state()), improvement)
        print(f"Epoch {epoch} {metrics}", flush=True)


def check_cache():
    cache = Path(torch.hub.get_dir()) / "checkpoints"
    for name in ("keynet_pytorch.pth", "vgg16-397923af.pth"):
        if not (cache / name).is_file():
            raise FileNotFoundError(f"Pre-stage {cache / name} before running restoration")


def run(args):
    config = load_yaml_file(RECIPES[args.recipe])
    output = args.output
    if any(output.is_relative_to(root) for root in [args.dota, *args.training]):
        raise ValueError("Use an output directory outside the datasets")
    if not args.resume and any((output / name).exists() for name in ("best.pt", "latest.pt", "metrics.json")):
        raise ValueError("Use a new output directory or --resume")
    if len(set(args.training)) != len(args.training):
        raise ValueError("Duplicate training root")
    info = dict(recipe=args.recipe, seed=args.seed, device=args.device, smoke=args.smoke,
                weights_sha256=sha256(args.weights), recipe_sha256=sha256(RECIPES[args.recipe]))
    check_cache()
    manifest = check_data(args.dota, args.smoke, validation_only=args.eval_only)
    if manifest.get("group_size") != 5:
        raise ValueError("Use grouped DOTA validation data")
    info["dota_sha256"] = manifest["files_sha256"]
    set_seed(args.seed)
    model = SequenceReconModelWithFeatureExtractor(**config["model"]["params"])
    weights = torch.load(args.weights, map_location="cpu", weights_only=True)
    source = weights.get("inputs", {})
    if source.get("smoke") and not args.smoke:
        raise ValueError("Smoke weights cannot initialize a full run")
    if args.eval_only and source.get("recipe", args.recipe) != args.recipe:
        raise ValueError("Checkpoint belongs to another restoration recipe")
    encoder_only = not args.eval_only and RECIPES[args.recipe].parent == ROOT
    load_weights(model, weights, encoder_only=encoder_only)
    model.to(args.device)
    validation = loader([args.dota], config["size"])
    losses = []
    perceptual = None
    output.mkdir(parents=True, exist_ok=True)
    if not args.eval_only:
        with (args.dota / "files.jsonl").open() as records:
            excluded = {json.loads(row)["image_sha256"] for row in records}
        records = output / "training.jsonl"
        info["training_sha256"] = inventory(
            args.training, "train_sequenced", None if args.resume else records, excluded
        )
        if args.resume and sha256(records) != info["training_sha256"]:
            raise ValueError("Restoration training data changed since the saved epoch")
        for term in config["train"]["criterion"]["sub_terms"].values():
            loss = SeqLossWrapper(**term["criterion"]["params"]).eval().to(args.device)
            losses.append((term["factor"], loss))
            if isinstance(loss.loss, LPIPSLoss):
                perceptual = loss.loss
    if perceptual is None:
        perceptual = LPIPSLoss().eval().to(args.device)
    if not args.eval_only:
        fit(args, config, model, validation, losses, perceptual, info)
        weights = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
        load_weights(model, weights, encoder_only=False)
    metrics = evaluate(model, validation, args.device, perceptual)
    report = dict(info, **metrics, best_epoch=weights.get("epoch"), eval_only=args.eval_only,
                  best_sha256=sha256(args.weights if args.eval_only else output / "best.pt"))
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", choices=sorted(RECIPES), required=True)
    parser.add_argument("--weights", type=Path, required=True,
                        help="Trusted FOOL encoder, or full restorer for fine-tuning and evaluation")
    parser.add_argument("--dota", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--training", type=Path, nargs="+", default=[])
    mode.add_argument("--eval-only", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=7072004)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.eval_only and args.resume:
        parser.error("--resume requires --training")
    args.dota, args.weights, args.output = (
        p.expanduser().resolve() for p in (args.dota, args.weights, args.output)
    )
    args.training = [root.expanduser().resolve() for root in args.training]
    try:
        run(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
