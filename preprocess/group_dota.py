"""Write the five-tile version of both DOTA splits once, separately from the flat tiles."""

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import yaml
from PIL import Image

from preprocess.prepare_dota import _record, check_data, sha256
from preprocess.video.create_detection_sequence_from_tiling import augment


def group_split(flat, dest, split, counts, records):
    scenes = defaultdict(list)
    for path in (flat / "images" / split).glob("*.png"):
        scene, index = path.stem.rsplit("_", 1)
        scenes[scene].append((int(index), path))
    counts.update(groups=0, augmented=0)
    for scene, pairs in sorted(scenes.items()):
        tiles = [path for _, path in sorted(pairs)]
        for start in range(0, len(tiles), 5):
            # Both loaders sort paths as strings. Give them the same numeric order.
            group = Path(split + "_sequenced") / scene / f"group{start // 5:05}"
            images, labels = dest / "images" / group, dest / "labels" / group
            images.mkdir(parents=True)
            labels.mkdir(parents=True)
            counts["groups"] += 1
            for offset in range(5):
                index = start + offset
                tile = tiles[min(index, len(tiles) - 1)]
                image, label = images / f"{offset}.png", labels / f"{offset}.txt"
                shutil.copyfile(flat / "labels" / split / f"{tile.stem}.txt", label)
                instances = len(label.read_text().splitlines())
                padded = index >= len(tiles)
                if padded:
                    with Image.open(tile) as src:
                        augment(src).save(image)
                    counts["augmented"] += 1
                    counts["tiles"] += 1
                    counts["tile_instances"] += instances
                    counts["background_tiles"] += int(instances == 0)
                else:
                    shutil.copyfile(tile, image)
                _record(records, "tile", split, dest, image, label, instances,
                        tile=tile.name, augmented=padded)


def prepare(flat, output, seed, independent_splits=False):
    flat, output = flat.expanduser().resolve(), output.expanduser().resolve()
    if output.exists() or output.is_relative_to(flat):
        raise ValueError("Choose a new directory outside the flat dataset")
    manifest = check_data(flat, smoke=True, validation_only=True)
    if "flat_sha256" in manifest:
        raise ValueError("Grouping requires the original flat dataset")
    manifest.update(flat_sha256=manifest["files_sha256"], padding_seed=seed, group_size=5,
                    independent_splits=independent_splits)
    data = yaml.safe_load((flat / "data.yaml").read_text())
    data.update(path=str(output), train="images/train_sequenced", val="images/val_sequenced")
    random.seed(seed)
    np.random.seed(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        with (dest / "files.jsonl").open("w") as records:
            with (flat / "files.jsonl").open() as source:
                for line in source:
                    if json.loads(line)["kind"] == "source":
                        records.write(line)
            for split in manifest["splits"]:
                # The public workflow must reproduce validation without any training images.
                if independent_splits and split == "val":
                    random.seed(seed)
                    np.random.seed(seed)
                group_split(flat, dest, split, manifest["splits"][split], records)
        manifest["files_sha256"] = sha256(dest / "files.jsonl")
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (dest / "data.yaml").write_text(yaml.safe_dump(data))
        dest.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dota", type=Path, required=True, help="Flat output of prepare_dota")
    parser.add_argument("--output", type=Path, required=True, help="New directory for both splits")
    parser.add_argument("--seed", type=int, default=42, help="Seed for remainder colors")
    args = parser.parse_args()
    try:
        print(json.dumps(prepare(args.dota, args.output, args.seed), indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
