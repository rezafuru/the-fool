"""Fetch DOTA-v2.0 train and validation files for academic use from a pinned mirror."""

import argparse
import hashlib
import re
import shutil
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
from urllib.request import Request, urlopen


MIRROR = "https://huggingface.co/datasets/isaaccorley/dota/resolve/672e63236622f7da6ee37fca44c50ac368b77cab/"
# SHA-256 of each complete archive. Version 2 adds images and replaces all labels.
ARCHIVES = {
    "v1.0_images": {
        "train": "2fd69eeb9ba0c775db007c7fe11d7708fb905a67ca3a663874147434db68e7ac",
        "val": "f7ab9c570b3aba66d07d6ec91801f76c840fde2ffc12b4f8efa02c90aeb32c83",
    },
    "v2.0_images": {
        "train": "ceccafe50e4e49c5f1ad6b0bce917e356c4df29321fd79037c77912bad594989",
        "val": "76005d65bc1d0e8ee2dd4b4c2922b47fddc73d07dd93a87eb5f022d22727a0fd",
    },
    "v2.0_annotations": {
        "train": "f142824f6eafef3b1922f7ff1583375e4d59d2a841d4670c312be854652631a6",
        "val": "66cde2e76f131a55243904884b68ef450a73b1404668001df92bc94dde4a2e25",
    },
}
SAMPLE = {"train": {"P0000", "P0001"}, "val": {"P0003", "P0004", "P0007"}}
PREFIX_BYTES = 32 * 1024 * 1024
PREFIX_SHA256 = {
    "train": "8e686c5f59944ccb0fa1d236e8338a15923226dc46b4d422e8391341a47a8fd5",
    "val": "2466cd00486ca8d78fb1ebb6f75bf08f79716f257c1da8b9b0a4b8da50d4915b",
}


def download(name, stream, expected, partial):
    headers = {"Range": f"bytes=0-{PREFIX_BYTES - 1}"} if partial else {}
    digest = hashlib.sha256()
    print(f"Fetching {name}" + (" (first 32 MiB)" if partial else ""), flush=True)
    with urlopen(Request(MIRROR + name, headers=headers), timeout=120) as response:
        if partial and response.status != 206:
            raise ValueError(f"Mirror ignored range request for {name}")
        while chunk := response.read(1024 * 1024):
            if partial and stream.tell() + len(chunk) > PREFIX_BYTES:
                raise ValueError(f"Oversized response for {name}")
            digest.update(chunk)
            stream.write(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {name}")
    stream.seek(0)


def unpack(stream, directory, split, images, selected):
    path = r"images/(P[0-9]+)\.png" if images else r"annotations/version2\.0/(P[0-9]+)\.txt"
    found = set()
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            match = re.fullmatch(f"{split}/{path}", member.name)
            if not member.isfile() or not match:
                continue
            scene = match.group(1)
            if selected and scene not in selected:
                continue
            with (directory / Path(member.name).name).open("xb") as target:
                shutil.copyfileobj(archive.extractfile(member), target)
            found.add(scene)
            # The next image may extend beyond the downloaded prefix.
            if found == selected:
                break
    if selected and selected != found:
        raise ValueError(f"Missing sample files in {split}: {sorted(selected - found)}")


def fetch(output, sample, validation_only=False):
    output = output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new directory, {output} already exists")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp)
        for split, count in (("train", 1830), ("val", 593)):
            if validation_only and split != "val":
                continue
            selected = SAMPLE[split] if sample else None
            for kind, checksums in ARCHIVES.items():
                if sample and kind == "v2.0_images":
                    continue
                images = kind.endswith("_images")
                directory = root / ("images" if images else "labels_orig") / split
                directory.mkdir(parents=True, exist_ok=True)
                partial = sample and images
                expected = PREFIX_SHA256[split] if partial else checksums[split]
                with TemporaryFile(dir=root) as stream:
                    download(f"dota{kind}_{split}.tar.gz", stream, expected, partial)
                    unpack(stream, directory, split, images, selected)
            ids = {file.stem for file in (root / "images" / split).iterdir()}
            labels = {file.stem for file in (root / "labels_orig" / split).iterdir()}
            if ids != labels or len(ids) != (len(selected) if sample else count):
                raise ValueError(f"Unexpected image or label membership in {split}")
        root.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New raw dataset directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sample", action="store_true", help="Five scenes, 73 MB download")
    mode.add_argument("--full", action="store_true", help="2,423 scenes, 22.5 GB download plus extraction space")
    try:
        args = parser.parse_args()
        fetch(args.output, args.sample)
    except (OSError, ValueError, tarfile.TarError) as error:
        parser.error(str(error))
