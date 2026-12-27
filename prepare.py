# /// script
# requires-python = ">=3.11"
# ///
"""Download inputs and build reusable tiles for the selected FOOL experiments."""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from experiments import (AUXILIARY, REPO, RESTORATION, SVBI, arguments, check_detector,
                         interpreter, rates, sha, write)

ASSETS = {
    "yolov8m.pt": (
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt",
        "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5"),
    "hub/checkpoints/keynet_pytorch.pth": (
        "https://raw.githubusercontent.com/axelBarroso/Key.Net-Pytorch/main/model/weights/keynet_pytorch.pth",
        "59d3a46d57b439513acf531877fdfaa95eb550ccd10ec462e23d7c1f7a86d52a"),
    "hub/checkpoints/vgg16-397923af.pth": (
        "https://download.pytorch.org/models/vgg16-397923af.pth",
        "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0"),
    "sn7.tar.gz": (
        "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN7_buildings/tarballs/SN7_buildings_train_sample.tar.gz",
        "3445a135708af0fa7eed8d2e8e857892486fd468b2234390309a49bd0a1978e0"),
}


def download(assets, name):
    url, digest = ASSETS[name]
    target = assets / name
    if not target.is_file():
        print(f"Downloading {name}", flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            part = Path(tmp) / target.name
            with urlopen(url, timeout=120) as response, part.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if sha(part) != digest:
                raise ValueError(f"Checksum mismatch for {name}")
            part.replace(target)
    elif sha(target) != digest:
        raise ValueError(f"Checksum mismatch for {target}")
    return target


def sample_scenes(args, dest):
    if args.smoke:
        if not (dest / "aux").exists():
            subprocess.run([sys.executable, REPO / "tests/make_fixture.py", dest], check=True)
        return dest / "aux"
    from PIL import Image

    if not dest.exists():
        archive = download(args.assets, "sn7.tar.gz")
        with tarfile.open(archive) as source, TemporaryDirectory(dir=dest.parent) as tmp:
            for member in source:
                name = Path(member.name)
                if member.isfile() and name.parent.name == "images_masked" and name.suffix == ".tif":
                    with Image.open(source.extractfile(member)) as image:
                        image.convert("RGB").save(Path(tmp) / (name.stem + ".png"))
            if not any(Path(tmp).glob("*.png")):
                raise ValueError("Missing SpaceNet-7 training sample")
            Path(tmp).rename(dest)
    return dest


def check_sources(source, flat):
    """Reject stale tiles when someone corrects a scene or label in place."""
    with (flat / "files.jsonl").open() as records:
        for row in map(json.loads, records):
            if row["kind"] != "source":
                continue
            for key in ("image", "label"):
                path = source / row[key]
                if not path.is_file() or sha(path) != row[key + "_sha256"]:
                    raise ValueError(f"Changed DOTA source {path}. Use a new --root to rebuild.")


def dota(args, raw, grouped):
    from preprocess.DOTA.fetch import SAMPLE, fetch
    from preprocess.prepare_dota import check_data, prepare

    only_val = args.eval_only and not (args.data / "flat").exists()
    source = raw / ("smoke-dota" if args.smoke else "dota")
    if only_val and not source.exists():
        source = source.with_name(source.name + "-val")
    folder = args.data / "val" if only_val else args.data
    flat = folder / "flat"
    if flat.exists():
        if source.exists():
            check_sources(source, flat)
    else:
        if not source.exists():
            print(f"Downloading DOTA-v2.0 to {source}", flush=True)
            fetch(source, sample=args.smoke, validation_only=only_val)
        with warnings.catch_warnings():
            if args.smoke:
                for split, expected in SAMPLE.items():
                    if only_val and split != "val":
                        continue
                    if {p.stem for p in (source / "images" / split).glob("*.png")} != expected:
                        raise ValueError(f"Unexpected smoke scenes in {source / 'images' / split}")
                warnings.filterwarnings("ignore", "Incomplete DOTA-v2.0 splits")
            prepare(source, flat, validation_only=only_val)
    products = {"flat": flat}
    if grouped:
        from preprocess.group_dota import prepare as group

        groups = folder / "grouped"
        if not groups.exists():
            group(flat, groups, 42, independent_splits=True)
        products["grouped"] = groups
    output = {}
    for key, path in products.items():
        manifest = check_data(path, args.smoke, validation_only=args.eval_only)
        if key == "grouped" and (manifest["flat_sha256"] != output["flat"]["sha256"]
                                 or not manifest.get("independent_splits")):
            raise ValueError(f"Stale DOTA groups in {path}")
        counts = ", ".join(f"{k} {v['tiles']}" for k, v in manifest["splits"].items())
        print(f"DOTA {key}: {counts}", flush=True)
        output[key] = {"path": str(path.relative_to(args.data)), "sha256": manifest["files_sha256"]}
    return output


def prepare(args):
    jobs = set(args.jobs)
    codecs = jobs - {"detector"}
    grouped = bool(codecs - set(SVBI))
    baseline = bool(codecs.intersection(SVBI))
    raw = args.root / "raw"
    extra = sorted({key for job in jobs for key in rates(job)})
    sources = {}
    if codecs and not args.eval_only and not args.smoke:
        if args.aux:
            sources = {"custom": args.aux.expanduser().resolve()}
        elif args.suite == "all":
            sources = {key: raw / "aux" / key for key in AUXILIARY if grouped or key != "floodnet"}
    required = [*sources.values(), *(raw / name for name in extra)]
    if args.detector:
        required.append(args.detector)
    if args.eval_only and (codecs or not args.detector):
        required.append(args.weights / "weights.json")
    missing = [path for path in required if not path.exists()]
    if args.dry_run:
        print("Jobs:", ", ".join(args.jobs))
        print("DOTA:", "validation" if args.eval_only else "train + validation",
              "flat + groups" if grouped else "flat")
        print("Destination:", args.data)
        for path in required:
            print("Missing" if not path.exists() else "Found", path)
        return
    if missing:
        raise ValueError("Missing inputs:\n" + "\n".join(map(str, missing)))
    if args.detector:
        check_detector(args.detector, args.smoke)
    kind = "codec" if codecs else "detector"
    if "detector" in jobs and codecs:
        interpreter(args, "detector", install=True)
    python = interpreter(args, kind, install=True)
    if Path(sys.prefix) != python.parent.parent:
        os.execv(python, [str(python), str(REPO / "prepare.py"), *sys.argv[1:]])

    raw.mkdir(parents=True, exist_ok=True)
    args.data.mkdir(parents=True, exist_ok=True)
    if "detector" in jobs and not (args.detector or args.eval_only):
        download(args.assets, "yolov8m.pt")
    if grouped:
        download(args.assets, "hub/checkpoints/keynet_pytorch.pth")
    if jobs.intersection(RESTORATION):
        download(args.assets, "hub/checkpoints/vgg16-397923af.pth")
    products = dota(args, raw, grouped)
    if codecs:
        from preprocess.sources import build

        if not args.eval_only and not sources:
            kind = "fixture" if args.smoke else "sn7-sample"
            sources[kind] = sample_scenes(args, raw / kind)
        for mode, needed in (("sequences", grouped), ("images", baseline)):
            if sources and needed:
                products[mode] = [build(path, args.data, mode) for key, path in sources.items()
                                  if mode != "images" or key != "floodnet"]
        for name in extra:
            products[name] = build(raw / name, args.data, "validation")
    write(args.plan, products)
    print(f"Prepared {args.plan}")


if __name__ == "__main__":
    try:
        prepare(arguments(__doc__))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
