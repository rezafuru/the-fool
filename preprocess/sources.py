"""Convert independent scenes to the layouts used by the released loaders."""

import random
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from experiments import identity, read, sha, write
from preprocess.create_tiled_filtered import count_intensity_pixels, pad_image, split_image
from preprocess.prepare_fool import inventory
from preprocess.video.create_detection_sequence_from_tiling import augment
from preprocess.video.create_sequences_from_tiling import tile_image, write_tile


def scenes(source, validation):
    files = sorted(p for p in source.rglob("*") if not p.name.startswith(".")
                   and p.suffix.lower() in {".png", ".tif", ".tiff", ".jpg", ".jpeg"})
    if not files:
        raise ValueError(f"No images in {source}")
    if len({p.stem.casefold() for p in files}) != len(files):
        raise ValueError(f"Image names must be unique within {source}")
    if validation:
        ids = source / "val.txt"
        if ids.is_file():
            selected = set(ids.read_text().splitlines())
            files = [p for p in files if p.stem in selected]
            if not files or len(files) != len(selected):
                raise ValueError(f"Invalid scene IDs in {ids}")
        else:
            random.Random(42).shuffle(files)
            files = sorted(files[:max(1, len(files) // 10)])
    return files


def rgb(path):
    if path.suffix.lower() in {".tif", ".tiff"}:
        import tifffile

        try:
            with Image.open(path) as src:
                if src.mode in ("RGB", "RGBA"):
                    return cv2.cvtColor(np.array(src.convert("RGB")), cv2.COLOR_RGB2BGR)
        except Image.UnidentifiedImageError:
            pass  # Pillow cannot decode eight-band PS-MS rasters.
        image = tifffile.imread(path)
        if image.ndim == 3 and image.shape[0] in (3, 4, 8):
            image = image.transpose(1, 2, 0)
        if image.ndim == 3 and image.shape[2] == 8:
            image = image[:, :, [4, 2, 1]]
            lo, hi = np.percentile(image, (2, 98), axis=(0, 1))
            image = np.clip((image - lo) * 255 / np.maximum(hi - lo, 1), 0, 255).astype("uint8")
        if image.dtype == np.uint8 and image.ndim == 3 and image.shape[2] in (3, 4):
            return cv2.cvtColor(image[:, :, :3], cv2.COLOR_RGB2BGR)
    else:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is not None and image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8:
            return image
    raise ValueError(f"Expected RGB8 or an eight-band SpaceNet TIFF at {path}")


def rate_or_flat(image, folder, name, validation):
    kept = 0
    for i, tile in enumerate(split_image(pad_image(image, 512), 512)):
        if count_intensity_pixels(tile)[1] < 256 ** 2:
            continue
        if validation:
            group = folder / name / f"group{kept // 5:05}"
            group.mkdir(parents=True, exist_ok=True)
            out = group / f"{kept % 5}.png"
        else:
            out = folder / f"{name}_{i}.png"
        write_tile(out, tile)
        kept += 1
    if validation and kept % 5:
        with Image.open(out) as last:
            for n in range(kept % 5, 5):
                augment(last).save(group / f"{n}.png")


def build(source, root, mode):
    validation = mode == "validation"
    split = {"validation": "val_sequenced", "sequences": "train_sequenced", "images": "train"}[mode]
    files = scenes(source, validation)
    inputs = {str(f.relative_to(source)): sha(f) for f in files}
    key = identity(mode, inputs, 42, sha(Path(__file__)))
    target = root / mode / f"{source.name}-{key[:12]}"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=target.parent) as tmp:
            dest = Path(tmp) / "product"
            folder = dest / "images" / split
            folder.mkdir(parents=True)
            rng = random.Random(42)
            random.seed(42)
            np.random.seed(42)
            for path in files:
                image = rgb(path)
                if mode == "sequences":
                    tile_image(path, 512, folder, 5, 256 ** 2, True, rng=rng, image=image)
                else:
                    rate_or_flat(image, folder, path.stem, validation)
            digest = inventory([dest], split, dest / "files.jsonl")
            write(dest / "manifest.json", {"inputs": inputs, "split": split, "seed": 42,
                                           "files_sha256": digest})
            dest.rename(target)
    else:
        digest = read(target / "manifest.json")["files_sha256"]
        if inventory([target], split) != digest:
            raise ValueError(f"Changed prepared files in {target}")
    print(f"{mode}: {source.name}, {len(files)} scenes", flush=True)
    return {"path": str(target.relative_to(root)), "sha256": digest}
