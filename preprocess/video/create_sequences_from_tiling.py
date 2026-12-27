import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def count_intensity_pixels(image: np.ndarray) -> tuple[int, int]:
    zero_pixels = np.sum((image == 0).all(axis=2))
    non_zero_pixels = image.shape[0] * image.shape[1] - zero_pixels
    return zero_pixels, non_zero_pixels


def pad_image(img, tile_size):
    h, w = img.shape[:2]
    pad_h = (tile_size - (h % tile_size)) % tile_size
    pad_w = (tile_size - (w % tile_size)) % tile_size
    return cv2.copyMakeBorder(img, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT)


def rotate_image(image, angle):
    h, w = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1)
    rotated = cv2.warpAffine(image, M, (w, h))
    return rotated


def write_tile(path, tile):
    if not cv2.imwrite(str(path), tile):
        raise OSError(f"Could not write {path}")


def tile_image(
    image_path,
    tile_size,
    output_dir,
    group_size,
    threshold_zero_pixels,
    aug_for_remainders,
    img_prefix="",
    rng=None,
    image=None,
):
    if rng is None:
        rng = random.Random(42)
    img = image if image is not None else cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit RGB image at {image_path}")
    img = pad_image(img, tile_size)
    img_name = Path(image_path).stem
    scene = img_prefix + img_name
    if Path(scene).name != scene or scene == ".." or scene.splitlines() != [scene]:
        raise ValueError(f"Invalid scene name {scene!r}")
    h, w, _ = img.shape
    tile_count = 0
    groups = []
    remainder_groups = []
    last_tile = None
    digits = len(str(group_size - 1))
    for i in range(0, h, tile_size):
        for j in range(0, w, tile_size):
            tile = img[i : i + tile_size, j : j + tile_size]
            if threshold_zero_pixels is not None:
                zero_count, _ = count_intensity_pixels(tile)
                if zero_count > threshold_zero_pixels:
                    continue
            if tile_count == 0:
                group_count = len(groups)
                groups.append(f"{scene}/group{group_count}")
                group_dir = Path(output_dir) / groups[-1]
                group_dir.mkdir(parents=True)
            write_tile(group_dir / f"{img_name}_{tile_count:0{digits}d}.png", tile)
            tile_count = (tile_count + 1) % group_size
            last_tile = tile

    if tile_count:
        remainder_groups.append(groups[-1])
        if aug_for_remainders:
            for idx in range(tile_count, group_size):
                rotated_tile = rotate_image(last_tile, rng.randint(15, 270))
                name = f"{img_name}_g{group_count}_{idx:0{digits}d}.png"
                write_tile(group_dir / name, rotated_tile)
    return groups, remainder_groups


def main(
    input_root,
    tile_size,
    group_size,
    output_root,
    threshold_zero_pixels,
    aug_for_remainders,
    img_prefix="",
    seed=42,
):
    if tile_size <= 0 or group_size <= 0:
        raise ValueError("tile_size and group_size must be positive")
    if threshold_zero_pixels is not None and threshold_zero_pixels < 0:
        raise ValueError("threshold_zero_pixels must be nonnegative")
    input_root, output_root = Path(input_root).resolve(), Path(output_root).resolve()
    if output_root.is_relative_to(input_root):
        raise ValueError("Output must be outside the source directory")
    if output_root.exists() and (not output_root.is_dir() or any(output_root.iterdir())):
        raise FileExistsError(f"Use an empty output directory instead of {output_root}")
    sources = []
    stems = set()
    for path in sorted(input_root.iterdir()):
        if path.name == ".DS_Store" or path.name.startswith("._"):
            continue
        if not path.is_file():
            raise ValueError(f"Expected a flat folder of images, found {path}")
        if path.stem.casefold() in stems:
            raise ValueError(f"Duplicate image stem {path.stem!r} in {input_root}")
        stems.add(path.stem.casefold())
        sources.append(path)

    rng = random.Random(seed)
    train_list = []
    remainder_groups = []
    output_root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_root.parent) as temp:
        staging = Path(temp)
        for img_path in sources:
            groups, remainders = tile_image(
                img_path,
                tile_size,
                staging / "images/train_sequenced",
                group_size,
                threshold_zero_pixels,
                aug_for_remainders,
                img_prefix,
                rng,
            )
            train_list.extend(groups)
            remainder_groups.extend(remainders)
        if not train_list:
            raise ValueError(f"No tiles retained from {input_root}")
        if remainder_groups and not aug_for_remainders:
            raise ValueError("Incomplete sequences require remainder augmentation")
        (staging / "train.list").write_text("\n".join(train_list) + "\n", encoding="utf-8")
        (staging / "val.list").touch()
        summary = {
            "seed": seed, "tile_size": tile_size, "group_size": group_size,
            "max_black_pixels": threshold_zero_pixels, "scenes": len(sources),
            "groups": len(train_list), "groups_with_rotations": remainder_groups,
            "opencv": cv2.__version__,
        }
        (staging / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n")
        staging.rename(output_root)
    print(f"Scenes {len(sources)}, groups {len(train_list)}, groups with rotations {len(remainder_groups)}")


def cli():
    dataset_root = Path.home() / "resources/datasets"
    parser = argparse.ArgumentParser(
        description="Create grouped training tiles from a flat folder of 8-bit RGB scenes."
    )
    parser.add_argument("--dataset", required=True, help="Scene folder under --input_root")
    parser.add_argument("--img_prefix", default="")
    parser.add_argument("--inplace", action="store_true", help="Legacy flag, has no effect")
    parser.add_argument("--group_size", type=int, required=True)
    parser.add_argument("--tile_size", type=int, required=True)
    parser.add_argument(
        "--threshold_zero_dim", type=int, metavar="N",
        help="Keep tiles with at most N² all-black pixels, including padding",
    )
    parser.add_argument("--input_root", type=Path, default=dataset_root)
    parser.add_argument("--output_root", type=Path, default=dataset_root)
    parser.add_argument("--seed", type=int, default=42, help="Seed for remainder rotations")
    args = parser.parse_args()
    if Path(args.dataset).is_absolute() or ".." in Path(args.dataset).parts:
        parser.error("--dataset must be relative to --input_root")
    if args.threshold_zero_dim is not None and args.threshold_zero_dim < 0:
        parser.error("--threshold_zero_dim must be nonnegative")
    size = args.tile_size
    dataset_name = f"{args.dataset}_tiled_filtered_{size}x{size}"
    destination = args.output_root.expanduser() / dataset_name
    try:
        main(
            args.input_root.expanduser() / args.dataset,
            size,
            args.group_size,
            destination,
            args.threshold_zero_dim ** 2 if args.threshold_zero_dim is not None else None,
            aug_for_remainders=True,
            img_prefix=args.img_prefix,
            seed=args.seed,
        )
    except (OSError, ValueError, cv2.error) as error:
        parser.error(str(error))
    print(f"Output directory: {destination}")


if __name__ == "__main__":
    cli()
