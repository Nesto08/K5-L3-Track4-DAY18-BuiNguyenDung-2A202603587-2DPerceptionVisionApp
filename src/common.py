from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"
MODELS = ROOT / "models"
DOCS = ROOT / "docs"

NAMES = ["car", "person", "bicycle"]
SPLITS = ["train", "val", "test"]
TARGETS = {"train": 175, "val": 40, "test": 35}

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}


def get_images(split):
    folder = DATASET / "images" / split

    return sorted(
        p for p in folder.iterdir()
        if p.suffix.lower() in IMAGE_EXTENSIONS
    )


def label_path(image, split):
    return DATASET / "labels" / split / (image.stem + ".txt")


def configure_dataset():
    config = {
        "path": DATASET.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(NAMES),
        "names": dict(enumerate(NAMES)),
    }

    path = DATASET / "data.yaml"

    path.write_text(
        yaml.safe_dump(config, sort_keys=False),
        encoding="utf-8"
    )

    return path


def read_labels(path):
    rows = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        values = line.split()

        if len(values) != 5:
            raise ValueError(f"Invalid label: {path}")

        cls = int(values[0])
        x, y, w, h = map(float, values[1:])

        if cls not in range(len(NAMES)):
            raise ValueError(f"Invalid class: {path}")

        if not (
            0 < w <= 1 and 0 < h <= 1
            and 0 <= x <= 1 and 0 <= y <= 1
        ):
            raise ValueError(f"Invalid coordinates: {path}")

        eps = 0.00001

        if (
            x - w / 2 < -eps
            or y - h / 2 < -eps
            or x + w / 2 > 1 + eps
            or y + h / 2 > 1 + eps
        ):
            raise ValueError(f"Box outside image: {path}")

        rows.append((cls, x, y, w, h))

    return rows