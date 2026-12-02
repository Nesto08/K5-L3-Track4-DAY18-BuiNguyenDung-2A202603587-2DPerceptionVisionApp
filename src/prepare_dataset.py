
import csv
import random
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(r"C:\dataset")
OUTPUT = ROOT / "dataset"

SEED = 42
rng = random.Random(SEED)

# So luong anh cua tung tap
TARGETS = {
    "train": 175,
    "val": 40,
    "test": 35,
}

# Tim cac thu muc camera image_02
drives = {}

for camera in sorted(SOURCE.rglob("image_02")):
    data_dir = camera / "data"

    if not data_dir.is_dir():
        continue

    images = sorted(
        p for p in data_dir.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )

    if images:
        drives[camera.parent.name] = images

print(f"Total drives: {len(drives)}")
print(f"Total images: {sum(map(len, drives.values()))}")

# Chia theo drive de tranh data leakage
drive_names = sorted(drives)
rng.shuffle(drive_names)

assert len(drive_names) >= 26

splits = {
    "train": drive_names[:18],
    "val": drive_names[18:22],
    "test": drive_names[22:],
}

manifest = []

for split, names in splits.items():
    target = TARGETS[split]
    destination = OUTPUT / "images" / split
    destination.mkdir(parents=True, exist_ok=True)

    # Khong ghi de dataset da tao
    if any(destination.iterdir()):
        raise RuntimeError(
            f"Directory is not empty: {destination}"
        )

    selected = []

    # Phan bo anh tuong doi deu giua cac drive
    base, remainder = divmod(target, len(names))

    for i, drive in enumerate(names):
        quota = base + int(i < remainder)
        frames = drives[drive]

        if len(frames) < quota:
            raise RuntimeError(f"Not enough frames: {drive}")

        # Lay frame cach deu, tranh anh lien tiep
        indices = [
            int((j + 0.5) * len(frames) / quota)
            for j in range(quota)
        ]

        for index in indices:
            selected.append((drive, frames[index]))

    assert len(selected) == target

    for drive, source in selected:
        filename = f"{drive}_{source.name}"
        output_path = destination / filename

        shutil.copy2(source, output_path)

        manifest.append({
            "split": split,
            "drive": drive,
            "filename": filename,
            "source": str(source.relative_to(SOURCE)),
        })

    print(f"\n{split.upper()}: {len(selected)} images")

    for name in names:
        print(f"  - {name}")

# Luu nguon goc tung anh
with (OUTPUT / "manifest.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=["split", "drive", "filename", "source"]
    )
    writer.writeheader()
    writer.writerows(manifest)

assert len(manifest) == 250

print("\nDataset preparation completed.")
print(f"Total selected images: {len(manifest)}")
