# /// script
# requires-python = ">=3.11"
# ///
"""Train the selected experiments, or evaluate saved checkpoints on prepared data."""

import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from experiments import (BASE, FINETUNES, RECIPES, REPO, RESTORATION, SVBI, arguments, check_detector,
                         identity, interpreter, rates, read, sha, write)

SEED = "7072004"
COLUMNS = ("mAP50", "mAP50_95", "raw_mAP50", "compressed_mAP50", "raw_mAP50_95",
           "compressed_mAP50_95", "predictive_loss_pp", "coded_bpp", "xview_bpp",
           "spacenet3_bpp", "psnr", "ms_ssim_db", "lpips")


def inputs(name, evaluate):
    if name == "detector":
        return ["flat"]
    flat = name in SVBI
    keys = ["flat" if flat else "grouped", *rates(name)]
    if not evaluate:
        keys.append("images" if flat else "sequences")
    return keys


def weights(args):
    files = {}
    if args.detector:
        check_detector(args.detector, args.smoke)
        files["detector"] = args.detector
    if not args.eval_only or set(args.jobs) == set(files):
        return files
    bundle = read(args.weights / "weights.json")
    for name in args.jobs:
        if name in files:
            continue
        entry = bundle.get(name)
        if not entry or entry["smoke"] != args.smoke:
            raise ValueError(f"No matching {name} weights in {args.weights}")
        path = args.weights / entry["file"]
        if path.parent != args.weights or sha(path) != entry["sha256"]:
            raise ValueError(f"Check the {name} checkpoint in {args.weights}")
        if name in RECIPES and entry.get("detector_sha256") != sha(files["detector"]):
            raise ValueError(f"{name} requires its matching detector")
        files[name] = path
    return files


def export(args, name, path, digest, metrics):
    args.weights.mkdir(parents=True, exist_ok=True)
    index = args.weights / "weights.json"
    records = read(index) if index.exists() else {}
    target = args.weights / f"{name}-{digest[:12]}.pt"
    if not target.exists() or sha(target) != digest:
        tmp = target.with_suffix(".tmp")
        shutil.copyfile(path, tmp)
        tmp.replace(target)
    if name == "detector":
        records = {k: v for k, v in records.items() if v.get("detector_sha256", digest) == digest}
    entry = {"file": target.name, "sha256": digest, "smoke": args.smoke}
    if "detector_sha256" in metrics:
        entry["detector_sha256"] = metrics["detector_sha256"]
    records[name] = entry
    write(index, records)


def execute(log, *command):
    with log.open("a") as out:
        result = subprocess.run(command, cwd=REPO, stdout=out, stderr=subprocess.STDOUT)
    if result.returncode:
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 1200))
            reason = stream.read().decode(errors="replace").strip()
        raise RuntimeError(f"{reason}\nSee {log}")


def run_job(args, name, data, files, out):
    smoke = ["--smoke"] if args.smoke else []
    device = ["--device", args.device]
    if name == "detector":
        best = files.get(name, out / "train/weights/best.pt")
        execute(out.with_suffix(".log"), interpreter(args, "detector"), "-m", "train.train_dota",
                "--data", data["flat"], "--weights", files.get(name, args.assets / "yolov8m.pt"),
                "--output", out, "--batch", str(args.batch), *device, *smoke,
                *(["--evaluate"] if name in files else []), *(["--resume"] if out.exists() else []))
        return best, read(out / "run.json")

    python = interpreter(args, "codec")
    mode = "images" if name in SVBI else "sequences"
    dota = data["flat" if name in SVBI else "grouped"]
    training = [] if args.eval_only else ["--training", *data[mode]]
    common = ["--recipe", name, "--dota", dota, "--output", out, *smoke]
    run = ["--seed", SEED, *device]
    log = out.with_suffix(".log")
    resume = ["--resume"] if (out / "latest.pt").is_file() else []
    if name in RESTORATION:
        source = name if args.eval_only else BASE if name in FINETUNES else "restore-encoder"
        execute(log, python, "-m", "train.restore", *common, "--weights", files[source],
                *run, *(["--eval-only"] if args.eval_only else training + resume))
        return files[name] if args.eval_only else out / "best.pt", read(out / "metrics.json")

    config = out / "fool.yaml"
    if not config.exists():
        extra = [arg for key in rates(name) for arg in ("--" + key, data[key])]
        execute(log, python, "-m", "preprocess.prepare_fool", *common, *extra,
                "--weights", files["detector"],
                *(["--checkpoint", files[name]] if args.eval_only else training))
    command = [python, "train_main.py", "--config", config, "--log_path", out / "logs", *run]
    if not args.eval_only:
        execute(log, *command, *resume)
    execute(log, *command, "--test_only")
    return files[name] if args.eval_only else out / "fool.pt", read(out / "metrics.json")


def verify(args, products):
    from preprocess.prepare_dota import check_data
    keys = {key for job in args.jobs for key in inputs(job, args.eval_only)}
    if keys - products.keys():
        raise ValueError(f"Prepare the missing inputs: {', '.join(sorted(keys - products.keys()))}")
    paths = {}
    checked = {}
    for key in sorted(keys):
        if key in ("flat", "grouped"):
            root = args.data / products[key]["path"]
            actual = check_data(root, args.smoke, validation_only=args.eval_only)
            if actual["files_sha256"] != products[key]["sha256"]:
                raise ValueError(f"Prepared data changed in {root}")
            paths[key] = root
            checked[str(root)] = {"dota": actual["files_sha256"]}
        else:
            from preprocess.prepare_fool import inventory
            items = products[key] if isinstance(products[key], list) else [products[key]]
            split = {"images": "train", "sequences": "train_sequenced"}.get(key, "val_sequenced")
            paths[key] = []
            for item in items:
                root = args.data / item["path"]
                if inventory([root], split) != item["sha256"]:
                    raise ValueError(f"Prepared data changed in {root}")
                paths[key].append(root)
                checked[str(root)] = {split: item["sha256"]}
            if key not in ("images", "sequences"):
                paths[key], = paths[key]
    # Check every tile once per invocation, even when running all the release recipes.
    os.environ["FOOL_VERIFIED_INPUTS"] = json.dumps(checked)
    return paths


def run(args):
    if args.batch is None:
        args.batch = 8 if args.smoke else 16
    if args.batch < 1:
        raise ValueError("--batch must be positive")
    if args.dry_run:
        print("Evaluate" if args.eval_only else "Train and evaluate", ", ".join(args.jobs))
        print("Inputs:", args.plan, "" if args.plan.exists() else "(run prepare.py first)")
        print("Weights:", args.weights)
        return
    if not args.plan.exists():
        raise ValueError(f"Run prepare.py --suite {args.suite} first")
    python = interpreter(args, "detector" if args.jobs == ("detector",) else "codec")
    if Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), str(REPO / "run_experiments.py"), *sys.argv[1:]])

    import torch

    if args.device == "auto":
        args.device = "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Checking inputs for {len(args.jobs)} jobs on {args.device}", flush=True)
    files = weights(args)
    products = read(args.plan)
    data = verify(args, products)
    code = [sha(f) for d in ("train", "model", "preprocess", "misc", "loaders", "config/release")
            for f in sorted((REPO / d).rglob("*")) if f.suffix in (".yaml", ".py")]
    code.extend(sha(REPO / f) for f in ("train_main.py", "experiments.py", "run_experiments.py",
                                       "requirements-detector.txt", "requirements.txt"))
    args.results.mkdir(parents=True, exist_ok=True)
    summary = args.results / ("evaluation.csv" if args.eval_only else "summary.csv")
    rows = []
    for name in args.jobs:
        relevant = {k: products[k] for k in inputs(name, args.eval_only)}
        parent = (name if args.eval_only or name == "detector" else
                  BASE if name in FINETUNES else "restore-encoder" if name in RESTORATION else "detector")
        upstream = files.get(parent, args.assets / "yolov8m.pt")
        key = identity(code, name, args.smoke, args.eval_only, args.device, args.batch, SEED,
                       relevant, sha(upstream), sha(files["detector"]) if name in RECIPES else "")
        out = args.root / "runs" / name / key[:16]
        out.parent.mkdir(parents=True, exist_ok=True)
        done = out / "finished.json"
        if done.exists():
            record = read(done)
            checkpoint = files.get(name, out / record["checkpoint"])
            if sha(checkpoint) != record["sha256"] or key != record["key"]:
                raise ValueError(f"Changed checkpoint in {out}")
            print(f"{name}: reused", flush=True)
        else:
            print(f"{name}: {out.with_suffix('.log')}", flush=True)
            checkpoint, metrics = run_job(args, name, data, files, out)
            record = {"key": key, "sha256": sha(checkpoint), "metrics": metrics,
                      "checkpoint": str(checkpoint.relative_to(out)) if name not in files else ""}
            write(done, record)
        files[name] = checkpoint
        metrics = record["metrics"]
        if not args.eval_only:
            export(args, name, checkpoint, record["sha256"], metrics)
        rows.append({"recipe": name, "sha256": record["sha256"], "run": key[:16],
                     **{k: metrics[k] for k in COLUMNS if k in metrics}})
        tmp = summary.with_suffix(".tmp")
        with tmp.open("w", newline="") as stream:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(summary)
    print(summary)


if __name__ == "__main__":
    try:
        run(arguments(__doc__, training=True))
    except (ValueError, RuntimeError, OSError) as error:
        sys.exit(str(error))
