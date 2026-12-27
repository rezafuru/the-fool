"""Prepare the flat 512 px DOTA-v2.0 train and validation sets for FOOL."""

import argparse
import hashlib
import json
import math
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import yaml
from tqdm import tqdm

from experiments import verified_digest
from .DOTA.qiyang.dota_utils import CATEGORIES_DOTA_2, dots4ToRecC
from .create_tiled_filtered import count_intensity_pixels, pad_image, split_boxes, split_image


TILE_SIZE = 512
MIN_NONZERO = 256 * 256
MIN_OVERLAP = 0.2
METADATA_KEYS = {"imagesource", "gsd", "acquisition dates"}
# Source images and instances before conversion, https://captain-whu.github.io/DOTA/
EXPECTED = {"train": (1830, 268627), "val": (593, 81048)}
# Sorted scene IDs from the pinned mirror's v2.0 samples.csv, joined by LF.
SPLIT_SHA256 = {
    "train": "2f70a4d0eb20c32e13be5f620ac4622540f6229f4bd0297423e048b6d98d0ac0",
    "val": "f1d3f7afcc69c1463d6429d0ef29faf9eedf5c8ebb59e33f05b233c9144cde16",
}
DATA_YAML = (
    Path(__file__).resolve().parents[1]
    / "external/ultralytics_yolo/cfg/datasets/dota-v2.0-tiled_filtered.yaml"
)


def _index(directory, suffix):
    files = {}
    for path in sorted(directory.iterdir()):
        if path.name.startswith("."):
            continue
        if not path.is_file() or path.suffix.lower() != suffix:
            raise ValueError(f"Expected a flat directory of {suffix} files, found {path}")
        if path.stem in files:
            raise ValueError(f"Duplicate stem {path.stem} in {directory}")
        files[path.stem] = path
    return files


def _pairs(source, split):
    images = _index(source / "images" / split, ".png")
    labels = _index(source / "labels_orig" / split, ".txt")
    if images.keys() != labels.keys():
        missing = sorted(images.keys() ^ labels.keys())
        raise ValueError(f"Unpaired images or annotations in {split}, e.g. {missing[:5]}")
    if not images:
        raise ValueError(f"No images in {source / 'images' / split}")
    return {stem: (image, labels[stem]) for stem, image in images.items()}


def _read_boxes(path, width, height):
    boxes = []
    raw = 0
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        key, colon, _ = line.partition(":")
        if not line or (colon and key.strip(" '").lower() in METADATA_KEYS):
            continue
        fields = line.split()
        location = f"{path}:{number}"
        if len(fields) not in (9, 10) or (
            len(fields) == 10 and fields[9] not in ("0", "1", "2")
        ):
            raise ValueError(
                f"{location} expected eight coordinates, class and optional difficulty"
            )
        if fields[8] not in CATEGORIES_DOTA_2:
            raise ValueError(f"{location} unknown DOTA-v2.0 class {fields[8]!r}")
        try:
            xy = [float(x) for x in fields[:8]]
        except ValueError as exc:
            raise ValueError(f"{location} invalid coordinates") from exc
        if not all(map(math.isfinite, xy)):
            raise ValueError(f"{location} nonfinite coordinates")
        raw += 1
        # Match DOTA2YOLO.dota2darknet, including difficult objects and its strict bounds.
        box = dots4ToRecC(list(zip(xy[::2], xy[1::2])), width, height)
        if all(0 < value < 1 for value in box):
            boxes.append([float(CATEGORIES_DOTA_2.index(fields[8])), *box])
    return raw, boxes


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_data(root, smoke, validation_only=False):
    """Check the exact files YOLO will see, including any extra augmented tiles."""
    manifest = json.loads((root / "manifest.json").read_text())
    splits = ("val",) if manifest.get("validation_only") else tuple(EXPECTED)
    if "train" not in splits and not validation_only:
        raise ValueError("This DOTA dataset contains only validation images")
    if not smoke and not manifest["complete"]:
        raise ValueError("Incomplete DOTA-v2.0 counts. Use --smoke for a one-epoch test.")
    suffix = "_sequenced" if "flat_sha256" in manifest else ""
    expected = {"path": str(root), "names": dict(enumerate(CATEGORIES_DOTA_2))}
    for split, totals in EXPECTED.items():
        expected[split] = f"images/{split}{suffix}"
        if split not in splits:
            continue
        counts = manifest["splits"][split]
        if not smoke and ((counts["images"], counts["raw_instances"]) != totals
                          or manifest["split_sha256"][split] != SPLIT_SHA256[split]):
            raise ValueError(f"Unexpected {split} counts. Rebuild the dataset.")
        if not counts["tile_instances"]:
            raise ValueError(f"No labeled tiles in {split}")
    if yaml.safe_load((root / "data.yaml").read_text()) != expected:
        raise ValueError("Check data.yaml paths, splits and class order against prepare_dota.")

    records = root / "files.jsonl"
    if sha256(records) != manifest["files_sha256"]:
        raise ValueError("files.jsonl differs from the preparation manifest")
    if verified_digest(root, "dota") == manifest["files_sha256"]:
        return manifest
    remaining = {
        file.relative_to(root).as_posix()
        for split in splits for kind in ("images", "labels")
        for file in (root / kind / (split + suffix)).rglob("*")
        if file.is_file() and not (kind == "labels" and file.suffix == ".cache")
    }
    with records.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row["kind"] == "tile":
                for key in ("image", "label"):
                    file = row[key]
                    if file not in remaining or sha256(root / file) != row[key + "_sha256"]:
                        raise ValueError(f"Missing, duplicate or changed tile file: {file}")
                    remaining.remove(file)
    if remaining:
        raise ValueError(f"Unexpected file in prepared data: {min(remaining)}")
    return manifest


def _record(stream, kind, split, root, image, label, instances, **metadata):
    row = {
        "kind": kind, "split": split, "instances": instances, **metadata,
        "image": image.relative_to(root).as_posix(), "image_sha256": sha256(image),
        "label": label.relative_to(root).as_posix(), "label_sha256": sha256(label),
    }
    stream.write(json.dumps(row) + "\n")
    return row["image_sha256"]


def _prepare_split(source, dest, split, pairs, records, seen):
    images = dest / "images" / split
    labels = dest / "labels" / split
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    counts = dict(images=len(pairs), raw_instances=0, boxes=0, tiles=0,
                  background_tiles=0, tile_instances=0, filtered_tiles=0)
    for stem, (image_path, label_path) in tqdm(pairs.items(), desc=split, disable=None):
        with image_path.open("rb") as stream:
            if stream.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Cannot decode {image_path} as PNG")
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Cannot decode {image_path}")
        height, width = image.shape[:2]
        raw, boxes = _read_boxes(label_path, width, height)
        digest = _record(records, "source", split, source, image_path, label_path, raw)
        if digest in seen and seen[digest].parent.name != split:
            raise ValueError(f"Same image in both splits: {seen[digest]} and {image_path}")
        seen[digest] = image_path
        counts["raw_instances"] += raw
        counts["boxes"] += len(boxes)
        tiles = split_image(pad_image(image, TILE_SIZE), TILE_SIZE)
        groups = split_boxes(boxes, TILE_SIZE, len(tiles), width, height, MIN_OVERLAP)
        for index, (tile, group) in enumerate(zip(tiles, groups)):
            if not group and count_intensity_pixels(tile)[1] < MIN_NONZERO:
                counts["filtered_tiles"] += 1
                continue
            png = images / f"{stem}_{index}.png"
            txt = labels / f"{stem}_{index}.txt"
            if not cv2.imwrite(str(png), tile):
                raise OSError(f"Cannot write {png}")
            txt.write_text(
                "".join(" ".join(map(str, box)) + "\n" for box in group), newline="\n"
            )
            _record(records, "tile", split, dest, png, txt, len(group))
            counts["tiles"] += 1
            counts["background_tiles"] += int(not group)
            counts["tile_instances"] += len(group)
    if not counts["tiles"]:
        raise ValueError(f"No tiles retained for {split}")
    return counts


def prepare(source, output, validation_only=False):
    """Build a new dataset without modifying source files or reusing stale tiles."""
    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory, {output} already exists")
    if source in output.parents:
        raise ValueError("Output must be outside the source directory")
    config = yaml.safe_load(DATA_YAML.read_text())
    if config["names"] != dict(enumerate(CATEGORIES_DOTA_2)):
        raise ValueError(f"Class order in {DATA_YAML} differs from DOTA2YOLO")
    config["path"] = str(output)
    splits = ("val",) if validation_only else tuple(EXPECTED)
    pairs = {split: _pairs(source, split) for split in splits}
    shared = pairs.get("train", {}).keys() & pairs["val"].keys()
    if shared:
        raise ValueError(f"Image IDs in both splits, e.g. {sorted(shared)[:5]}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        seen = {}
        files = dest / "files.jsonl"
        with files.open("w", encoding="utf-8", newline="\n") as records:
            counts = {
                split: _prepare_split(source, dest, split, items, records, seen)
                for split, items in pairs.items()
            }
        membership = {
            split: hashlib.sha256("\n".join(sorted(items)).encode()).hexdigest()
            for split, items in pairs.items()
        }
        complete = all(
            membership[split] == SPLIT_SHA256[split]
            and (counts[split]["images"], counts[split]["raw_instances"]) == EXPECTED[split]
            for split in splits
        )
        if not complete:
            warnings.warn(
                f"Incomplete DOTA-v2.0 splits. Check scene IDs and (images, raw instances) {EXPECTED}"
            )
        manifest = {
            "validation_only": validation_only,
            "complete": complete, "splits": counts, "split_sha256": membership,
            "files_sha256": sha256(files),
            "tile_size": TILE_SIZE, "min_nonzero_pixels": MIN_NONZERO,
            "min_overlap_exclusive": MIN_OVERLAP, "opencv": cv2.__version__,
        }
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (dest / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        dest.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, help="Contains images/ and labels_orig/ with train/ and val/"
    )
    parser.add_argument("--output", required=True, help="New directory for detector tiles")
    args = parser.parse_args()
    try:
        manifest = prepare(args.source, args.output)
    except (ValueError, OSError, cv2.error) as error:
        parser.error(str(error))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
