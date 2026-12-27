"""Write small artificial inputs for exercising each stage without licensed data."""

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def make_fixture(root):
    root.mkdir(parents=True)
    for split, count in (("train", 4), ("val", 2)):
        images = root / "raw/images" / split
        labels = root / "raw/labels_orig" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for i in range(count):
            scene = f"{split}{i}"
            image = Image.new("RGB", (850, 512), (20 + 15 * i, 50, 90 if split == "train" else 60))
            draw = ImageDraw.Draw(image)
            boxes = []
            for x, name in [(64, "plane"), (570, "ship")]:
                y = 110 + 35 * i
                draw.rectangle((x, y, x + 120, y + 75), fill="white")
                boxes.append(f"{x} {y} {x+120} {y} {x+120} {y+75} {x} {y+75} {name} 0")
            image.save(images / f"{scene}.png")
            (labels / f"{scene}.txt").write_text("\n".join(boxes) + "\n")

    # Unlabeled codec training scene, disjoint from both detector splits.
    scenes = root / "aux"
    scenes.mkdir()
    image = Image.new("RGB", (1024, 1024), (42, 91, 73))
    draw = ImageDraw.Draw(image)
    for x in range(0, 1024, 64):
        draw.line((x, 0, 1023 - x, 1023), fill=(191, 125, 87), width=12)
    image.save(scenes / "scene.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    make_fixture(parser.parse_args().output)
