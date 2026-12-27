"""Shared release selection, paths and local environments for the two commands."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

from preprocess.recipes import ABLATIONS, FIVE_FRAME, RECIPES, SVBI

REPO = Path(__file__).resolve().parent
AUXILIARY = ("floodnet", "airbus_aircraft_detection", "DLR_AerialCrowdDataset",
             "hrplanesv2_train", "oil_tanks", "rare_planes", "spacenet-6", "spacenet-7", "spacenet-8")
BASE = "base-charbonnier"
FINETUNES = ("lpips+0.25_edge", "lpips+1.0_edge", "lpips+charbonnier", "lpips+l1", "lpips_only")
RESTORATION = (BASE, "lightweight-charbonnier+lpips", "lightweight-charbonnier",
               "lightweight-l1", *FINETUNES)
SUITES = {
    "smoke": ("FOOL-M",),
    "detector": ("detector",),
    "dota": ("FOOL-M",),
    "all": (*(name for name in RECIPES if name not in FIVE_FRAME and name != "restore-encoder"),
            *RESTORATION),
}


def rates(name):
    if name not in ABLATIONS:
        return ()
    if name.startswith("fool_m-") or name == "fool_xl-0.160":
        return ("xview", "spacenet3")
    return ("xview",)


def select(suite, only=None, evaluate=False):
    jobs = []
    for name in ((only,) if only else SUITES[suite]):
        if not evaluate and name in RESTORATION:
            jobs.append("restore-encoder")
            if name in FINETUNES:
                jobs.append(BASE)
        jobs.append(name)
    if any(n in RECIPES for n in jobs):
        jobs.insert(0, "detector")
    return tuple(dict.fromkeys(jobs))


def arguments(description, *, training=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--suite", choices=SUITES, default="smoke")
    parser.add_argument("--root", type=Path, default=Path("work"))
    parser.add_argument("--only", choices=("detector", *RECIPES, *RESTORATION))
    parser.add_argument("--eval-only", action="store_true", help="Use an existing set of weights.")
    parser.add_argument("--dry-run", action="store_true", help="List jobs and inputs without writing files.")
    parser.add_argument("--detector", type=Path, help="Reuse a trusted DOTA YOLOv8m checkpoint.")
    parser.add_argument("--weights", type=Path, help="Folder containing weights.json for evaluation.")
    if training:
        parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda:0")
        parser.add_argument("--batch", type=int, help="YOLO training batch size")
    else:
        parser.add_argument("--aux", type=Path, help="Use this independent RGB corpus for codec training.")
    args = parser.parse_args()
    os.environ.pop("FOOL_VERIFIED_INPUTS", None)
    args.root = args.root.expanduser().resolve()
    args.smoke = args.suite == "smoke"
    if args.weights and not args.eval_only:
        parser.error("--weights requires --eval-only")
    if getattr(args, "aux", None) and (args.smoke or args.eval_only or args.only == "detector"
                                      or args.suite == "detector"):
        parser.error("--aux is for codec training with --suite dota or --suite all")
    if args.detector:
        args.detector = args.detector.expanduser().resolve()
    args.jobs = select(args.suite, args.only, args.eval_only)
    suite_results = args.root / "results" / args.suite
    args.results = suite_results / args.only if args.only else suite_results
    local = args.results / "weights"
    if args.eval_only and not (local / "weights.json").is_file():
        local = suite_results / "weights"
    args.weights = (args.weights or local).expanduser().resolve()
    args.data = args.root / "prepared" / ("smoke" if args.smoke else "full")
    args.assets = args.root / "assets"
    suffix = "-eval" if args.eval_only else ""
    selection = args.suite + ("-" + args.only if args.only else "")
    args.plan = args.data / f"{selection}{suffix}.json"
    if training and not args.plan.is_file():
        candidates = [args.data / f"{args.suite}{suffix}.json"]
        if args.eval_only:
            candidates.extend((args.data / f"{selection}.json", args.data / f"{args.suite}.json"))
        args.plan = next((p for p in candidates if p.exists()), args.plan)
    os.environ.update(TORCH_HOME=str(args.assets), YOLO_CONFIG_DIR=str(args.root / "ultralytics"),
                      MPLCONFIGDIR=str(args.root / "matplotlib"), WANDB_MODE="disabled",
                      NO_ALBUMENTATIONS_UPDATE="1", YOLO_OFFLINE="true",
                      PYTORCH_ENABLE_MPS_FALLBACK="1", PYTHONNOUSERSITE="1")
    return args


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def verified_digest(root, split):
    """Only subprocesses of a verified suite can reuse its ordered file inventories."""
    entries = json.loads(os.environ.get("FOOL_VERIFIED_INPUTS", "{}"))
    return entries.get(str(root), {}).get(split)


def check_detector(path, smoke):
    """Keep local test detectors out of research runs, including exported copies."""
    bundle = path.parent / "weights.json"
    report = path.parent / "run.json"
    if path.parent.parts[-2:] == ("train", "weights"):
        report = path.parents[2] / "run.json"
    if report.is_file():
        info = read(report)
        expected = info["best_sha256"]
    elif bundle.is_file():
        info = read(bundle)["detector"]
        expected = info["sha256"]
    else:
        return
    if expected != sha(path) or (info["smoke"] and not smoke):
        raise ValueError(f"Changed detector or smoke weights in a full run: {path}")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def identity(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def interpreter(args, kind, install=False):
    requirements = [REPO / "requirements-detector.txt"]
    if kind == "codec":
        requirements.append(REPO / "requirements.txt")
    env = args.root / "envs" / (kind + "-" + identity(*map(sha, requirements))[:10])
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not ((env / ".ready").exists() and python.is_file()):
        if not install:
            raise ValueError(f"Run prepare.py --suite {args.suite} first")
        subprocess.run(["uv", "venv", "--quiet", "--python", "3.11", "--allow-existing", env], check=True)
        subprocess.run(["uv", "pip", "install", "--quiet", "--python", python,
                        *(arg for file in requirements for arg in ("-r", file))], check=True)
        (env / ".ready").touch()
    return python
