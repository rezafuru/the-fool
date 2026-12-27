"""Bind FOOL or SVBI to prepared images and a matching DOTA detector."""

import argparse
import hashlib
import json
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from PIL import Image

from experiments import verified_digest
from preprocess.prepare_dota import CATEGORIES_DOTA_2, check_data, sha256
from preprocess.recipes import ABLATIONS, FIVE_FRAME, RATE_DATASETS, RECIPES, SVBI, TEMPLATES
from torchdistill.common.yaml_util import load_yaml_file


def recipe(name):
    if name not in RECIPES:
        raise ValueError(f"Unknown recipe: {name}")
    if name in SVBI:
        return load_yaml_file(TEMPLATES.parent / "baselines/svbi" / f"{name}.yaml")
    if name in ABLATIONS:
        return load_yaml_file(ABLATIONS[name])
    if name == "restore-encoder":
        # Reconstruct a 512 px replacement matching the SwinIR feature extractor.
        config = load_yaml_file(TEMPLATES / "FOOL-XL.yaml")
        model = config["model"]
        model.update(lmbda=0.072, primary=64, tertiary=180)
        params = model["student"]["params"]["compression_module_config"]["params"]
        params.pop("small_ds")
        params.pop("latent_channels")
        params["gaussian_params_channels"] = 64
        analysis = params["analysis_config"]["params"]
        synthesis = params["synthesis_config"]["params"]
        analysis.pop("ptemp_w")
        synthesis.pop("ptemp_w")
        analysis["block_channels"] = [64, 96, 96]
        synthesis["channels"] = [96, 96, 180, 180, 192]
        return set_schedule(config, name, 15)
    if name not in FIVE_FRAME:
        return load_yaml_file(TEMPLATES / f"{name}.yaml")
    width, hyper, epochs = FIVE_FRAME[name]
    config = load_yaml_file(TEMPLATES / "FOOL-M.yaml")
    model = config["model"]
    model.update(lmbda=0.156, primary=width, secondary=width, channels_hypernetwork=hyper)
    student = model["student"]
    params = student["params"]["compression_module_config"]["params"]
    params.update(latent_channels=width, gaussian_params_channels=width,
                  entropy_bottleneck_channels=hyper)
    params["attention_config"]["attention_block_config"]["params"]["N"] = width
    params["hyper_network_config"]["params"].update(eb_channels=hyper, gc_channels=width)
    params["analysis_config"]["params"].update(
        ptemp_w=5, block_channels=[width] * 3, target_channels=width
    )
    params["synthesis_config"]["params"].update(
        ptemp_w=5, channels=[width, width, 128, 128, 192]
    )
    return set_schedule(config, name, epochs)


def set_schedule(config, name, epochs):
    model = config["model"]
    model["student"]["experiment"] = name
    train = config["train"]
    train.update(num_epochs=epochs, epoch_to_update=epochs)
    for term in ("bitrate_y", "bitrate_z"):
        train["criterion"]["sub_terms"][term]["factor"] = model["lmbda"]
    return config


def frame_paths(folder, split):
    """Follow the same per-root order as the image and sequence loaders."""
    if split == "train":
        paths = sorted(folder.iterdir())
        if not paths or any(not p.is_file() or p.suffix != ".png" for p in paths):
            raise ValueError(f"Expected a flat folder of PNG training tiles in {folder}")
        yield from paths
        return
    groups = sorted(d for d in folder.rglob("*/*") if d.is_dir())
    if not groups:
        raise ValueError(f"No {split} groups under {folder}")
    for group in groups:
        frames = sorted(group.iterdir())
        if len(frames) != 5 or any(not f.is_file() or f.suffix != ".png" for f in frames):
            raise ValueError(f"Expected five PNG frames in {group}")
        yield from frames


def frame_records(root, split):
    digest = verified_digest(root, split)
    if digest:
        records = root / "files.jsonl"
        if sha256(records) != digest:
            raise ValueError(f"Changed inventory in {root}")
        with records.open() as stream:
            for row in map(json.loads, stream):
                yield row["path"], row["sha256"]
        return
    for frame in frame_paths(root / "images" / split, split):
        with Image.open(frame) as image:
            if image.size != (512, 512) or image.mode != "RGB" or image.format != "PNG":
                raise ValueError(f"Expected a 512 × 512 RGB PNG tile at {frame}")
        yield frame.relative_to(root).as_posix(), sha256(frame)


def inventory(roots, split, path=None, excluded=()):
    """Hash the ordered training or validation frames across the selected sources."""
    digest = hashlib.sha256()
    with path.open("wb") if path else nullcontext() as records:
        for i, root in enumerate(roots):
            for frame, checksum in frame_records(root, split):
                if checksum in excluded:
                    raise ValueError(f"Prediction image reused for compression training: {root / frame}")
                row = {"root": i, "path": frame, "sha256": checksum}
                line = (json.dumps(row) + "\n").encode()
                digest.update(line)
                if records is not None:
                    records.write(line)
    return digest.hexdigest()


def training_inventory(roots, dest, excluded, flat=False):
    split = "train" if flat else "train_sequenced"
    return inventory(roots, split, dest / "training.jsonl", excluded)


def flat_recipe(config):
    return config["datasets"]["sequenced"]["type"] == "MultiImageFolderNoLabel"


def dota_root(config):
    root = Path(config["datasets"]["dota"]["splits"]["val"]["params"]["root"])
    return root.parent if flat_recipe(config) else root


def rate_datasets(config):
    """Extra validation images in the public ablations have no associated detector."""
    return {key: config["datasets"][name] for key, name in RATE_DATASETS.items()
            if name in config["datasets"]}


def bind(config, output, weights, roots, groups, smoke, extra_roots=None):
    flat = flat_recipe(config)
    extra_roots = extra_roots or {}
    extras = rate_datasets(config)
    if extras.keys() != extra_roots.keys():
        flags = ", ".join(f"--{name}" for name in extras) or "none"
        raise ValueError(f"Expected extra validation roots for this recipe: {flags}")
    model = config["model"]
    model["teacher"]["params"]["name"] = str(weights)
    model["student"]["params"]["backbone_module_config"]["params"]["name"] = str(weights)
    config["checkpoint_path"] = model["student"]["ckpt"] = str(output / "fool.pt")
    config["save_latest"] = True
    training = config["datasets"]["sequenced"]["splits"]["train"]
    training["params"]["roots"] = [str(root / "images" if flat else root) for root in roots]
    training["dataset_id"] = config["train"]["train_data_loader"]["dataset_id"] = "auxiliary/train"
    config["datasets"]["sequenced"]["name"] = "auxiliary"
    dota = config["datasets"]["dota"]
    dota["dota_root"] = dota["splits"]["val"]["params"]["root"] = str(groups / "images" if flat else groups)
    validation = str(groups / "data.yaml")
    # Keep DOTA's data.yaml key for the paired report. Use dataset names for the other rates.
    loader_ids = {validation: dota["splits"]["val"]["dataset_id"]}
    for key, dataset in extras.items():
        split = dataset["splits"]["val"]
        dataset["dota_root"] = split["params"]["root"] = str(extra_roots[key])
        loader_ids[key] = split["dataset_id"]
    # Release test sections list only DOTA. Retain the extra validation loaders for coded rates.
    loaders = {}
    for phase, key in (("train", "val_data_loaders"), ("test", "test_data_loaders")):
        options = config[phase]
        loaders.update((loader["dataset_id"], loader) for loader in options[key].values())
        options[key] = {name: loaders[ident].copy() for name, ident in loader_ids.items()}
        for metric in options["eval_metrics"]:
            if metric["name"] == "map":
                metric["params"]["eval_args"]["ultralytics_default_overrides"].update(
                    data=validation, rect=False, batch=1 if flat else 5, workers=0, plots=False,
                    project=str(output / "evaluation"),
                )
        if smoke:
            for loader in options[key].values():
                loader.update(num_workers=0, batch_size=1)
    if smoke:
        config["train"].update(num_epochs=1, epoch_to_update=1)
        config["train"]["train_data_loader"].update(num_workers=0, batch_size=1)
    config["wandb"]["remote"].update(enabled=False, run_name=output.name)


def check_detector_run(weights, manifest, smoke):
    """Weights copied out of a training run may have no provenance."""
    report = weights.parent / "run.json"
    if weights.parent.parts[-2:] == ("train", "weights"):
        report = weights.parent.parent.parent / "run.json"
    if not report.is_file():
        return "external"
    run = json.loads(report.read_text())
    if not smoke and run["smoke"]:
        raise ValueError("A smoke checkpoint cannot be used for a full run")
    if run["best_sha256"] != sha256(weights):
        raise ValueError("Detector differs from best.pt in run.json")
    if manifest.get("validation_only"):
        return "grouped" if "flat_sha256" in run["data"] else "flat"
    trained_on = run["data"]["files_sha256"]
    if trained_on == manifest.get("flat_sha256", manifest["files_sha256"]):
        return "flat"
    if trained_on == manifest["files_sha256"]:
        return "grouped"
    raise ValueError("Detector was trained on different DOTA data")


def verify_validation(config, root):
    flat = flat_recipe(config)
    data = str(root / "data.yaml")
    loader_ids = {}
    for key, dataset in {data: config["datasets"]["dota"], **rate_datasets(config)}.items():
        split = dataset["splits"]["val"]
        params = split["params"]
        loader_ids[key] = split["dataset_id"]
        if flat:
            if (dataset["type"] != "ImageFolderNoLabel" or params["split"] != "val"
                    or Path(params["root"]) != root / "images"):
                raise ValueError("Expected flat DOTA validation images for SVBI")
        elif (dataset["type"] != "VideoFolder" or params["split"] != "val_sequenced"
                or params["max_frames"] != 5 or params.get("rnd_interval") or params.get("rnd_temp_order")
                or (Path(params["root"]) / "val_sequenced.list").exists()):
            raise ValueError("Expected five-frame validation folders without a list override")
    expected = dict(data=data, batch=1 if flat else 5, rect=False, imgsz=512, iou=0.65)
    for phase, key in (("train", "val_data_loaders"), ("test", "test_data_loaders")):
        options = config[phase]
        loaders = options[key]
        metrics = [m for m in options["eval_metrics"] if m["name"] == "map"]
        if ({k: v["dataset_id"] for k, v in loaders.items()} != loader_ids
                or any(loader["random_sample"] for loader in loaders.values()) or len(metrics) != 1):
            raise ValueError(f"Unexpected {phase} validation loader")
        overrides = metrics[0]["params"]["eval_args"]["ultralytics_default_overrides"]
        if any(overrides.get(k) != v for k, v in expected.items()) or overrides.get("split", "val") != "val":
            raise ValueError(f"Use the matching DOTA validation settings for {phase} mAP")


def verify_inputs(config, test_only):
    """Check prepared assets when reusing a generated configuration."""
    info = config["reproduction"]
    model = config["model"]
    teacher = model["teacher"]["params"]["name"]
    tail = model["student"]["params"]["backbone_module_config"]["params"]["name"]
    if teacher != tail or sha256(Path(teacher)) != info["detector_sha256"]:
        raise ValueError("Detector changed since configuration. Check teacher and backbone weights.")
    if "codec_sha256" in info and sha256(Path(config["checkpoint_path"])) != info["codec_sha256"]:
        raise ValueError("Evaluation checkpoint changed since configuration")
    root = dota_root(config)
    verify_validation(config, root)
    manifest = check_data(root, info["smoke"], validation_only=test_only)
    if manifest["files_sha256"] != info["dota_sha256"]:
        raise ValueError("DOTA data changed since configuration")
    extras = rate_datasets(config)
    if extras.keys() != info.get("validation_sha256", {}).keys():
        raise ValueError("Validation datasets changed since configuration")
    for key, dataset in extras.items():
        directory = Path(dataset["splits"]["val"]["params"]["root"])
        if inventory([directory], "val_sequenced") != info["validation_sha256"][key]:
            raise ValueError(f"{key} validation data changed since configuration")
    if not test_only:
        if "training_sha256" not in info:
            raise ValueError("Evaluation-only configuration. Use --test_only.")
        params = config["datasets"]["sequenced"]["splits"]["train"]["params"]
        roots = [Path(r) for r in params["roots"]]
        if flat_recipe(config):
            if any(r.name != "images" for r in roots):
                raise ValueError("Expected flat auxiliary images for SVBI")
            roots = [r.parent for r in roots]
        if inventory(roots, params["split"]) != info["training_sha256"]:
            raise ValueError("Auxiliary data changed since configuration")


def prepare(args):
    from ultralytics import YOLO

    groups, weights, output = (p.expanduser().resolve() for p in (args.dota, args.weights, args.output))
    roots = [r.expanduser().resolve() for r in args.training]
    extras = {key: path.expanduser().resolve() for key in RATE_DATASETS
              if (path := getattr(args, key, None)) is not None}
    if output.exists() or any(output.is_relative_to(r) for r in [groups, *roots, *extras.values()]):
        raise ValueError("Choose a new output directory outside the datasets")
    if len(set(roots)) != len(roots):
        raise ValueError("Duplicate training root")
    if len({groups, *extras.values()}) != 1 + len(extras):
        raise ValueError("Use a separate validation root per dataset")
    config = recipe(args.recipe)
    bind(config, output, weights, roots, groups, args.smoke, extras)
    verify_validation(config, groups)
    if not weights.is_file() or weights.suffix != ".pt":
        raise ValueError("Provide the trained YOLOv8m .pt file")
    manifest = json.loads((groups / "manifest.json").read_text())
    flat = flat_recipe(config)
    if flat and "flat_sha256" in manifest:
        raise ValueError("SVBI requires the flat output of preprocess.prepare_dota")
    if not flat and (manifest.get("group_size") != 5 or "flat_sha256" not in manifest):
        raise ValueError("Expected the five-tile output of preprocess.group_dota")
    if manifest.get("validation_only") and not args.checkpoint:
        raise ValueError("Validation-only DOTA requires --checkpoint")
    if not args.smoke and not manifest["complete"]:
        raise ValueError("Incomplete DOTA counts. Use --smoke for a subset.")
    if sha256(groups / "files.jsonl") != manifest["files_sha256"]:
        raise ValueError("DOTA inventory changed")
    source = check_detector_run(weights, manifest, args.smoke)
    detector = YOLO(str(weights), task="detect")
    if detector.names != dict(enumerate(CATEGORIES_DOTA_2)) or detector.model.model[3].conv.out_channels != 192:
        raise ValueError("Expected YOLOv8m with the FOOL DOTA class order and 192 split channels")
    config["reproduction"] = {
        "recipe": args.recipe, "smoke": args.smoke, "padding_seed": manifest.get("padding_seed"),
        "detector_sha256": sha256(weights), "detector_data": source,
        "dota_sha256": manifest["files_sha256"],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        if extras:
            config["reproduction"]["validation_sha256"] = {
                key: inventory([root], "val_sequenced", dest / f"{key}.jsonl")
                for key, root in extras.items()
            }
        if args.checkpoint:
            checkpoint = args.checkpoint.expanduser().resolve()
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            config["checkpoint_path"] = config["model"]["student"]["ckpt"] = str(checkpoint)
            config["reproduction"]["codec_sha256"] = sha256(checkpoint)
        else:
            with (groups / "files.jsonl").open() as records:
                excluded = {json.loads(row)["image_sha256"] for row in records}
            for key in extras:
                with (dest / f"{key}.jsonl").open() as records:
                    excluded.update(json.loads(row)["sha256"] for row in records)
            config["reproduction"]["training_sha256"] = training_inventory(roots, dest, excluded, flat)
        (dest / "fool.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        dest.rename(output)
    print(output / "fool.yaml")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--training", type=Path, nargs="+", default=[], help="Auxiliary roots, flat for SVBI")
    mode.add_argument("--checkpoint", type=Path, help="Codec weights for evaluation only")
    parser.add_argument("--dota", type=Path, required=True, help="Flat DOTA for SVBI, grouped for FOOL")
    parser.add_argument("--xview", type=Path, help="Grouped xView validation root for FOOL ablations")
    parser.add_argument("--spacenet3", type=Path, help="Grouped SpaceNet-3 validation root when required")
    parser.add_argument("--weights", type=Path, required=True, help="Trusted DOTA YOLOv8m checkpoint")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recipe", choices=RECIPES, default="FOOL-M")
    parser.add_argument("--smoke", action="store_true", help="Allow subsets and set one epoch, batch one")
    args = parser.parse_args()
    try:
        prepare(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
