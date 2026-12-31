"""Convert the Kaggle Hard Hat dataset (Pascal VOC XML) to YOLO format."""
import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

# The dataset calls a bare head "head". "person" boxes are sparse, so we skip them.
CLASSES = {"helmet": 0, "head": 1}


def to_yolo(xml_path):
    root = ET.parse(xml_path).getroot()
    width = float(root.find("size/width").text)
    height = float(root.find("size/height").text)
    lines = []
    for obj in root.findall("object"):
        name = obj.find("name").text
        if name not in CLASSES:
            continue
        x1, y1, x2, y2 = (float(obj.find(f"bndbox/{k}").text)
                          for k in ("xmin", "ymin", "xmax", "ymax"))
        lines.append(f"{CLASSES[name]} {(x1 + x2) / 2 / width:.6f} "
                     f"{(y1 + y2) / 2 / height:.6f} "
                     f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
    return "\n".join(lines)


def main(raw, out):
    images = sorted((raw / "images").glob("*.png"))
    if not images:
        raise SystemExit(f"No PNG images found in {raw / 'images'}")
    random.Random(42).shuffle(images)
    n = len(images)
    splits = {"train": images[:int(0.8 * n)],
              "val": images[int(0.8 * n):int(0.9 * n)],
              "test": images[int(0.9 * n):]}

    for split, files in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img in files:
            shutil.copy(img, out / "images" / split / img.name)
            label = to_yolo(raw / "annotations" / f"{img.stem}.xml")
            (out / "labels" / split / f"{img.stem}.txt").write_text(label)
        print(split, len(files))

    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\n"
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: helmet\n  1: no-helmet\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    main(args.raw, args.out)
