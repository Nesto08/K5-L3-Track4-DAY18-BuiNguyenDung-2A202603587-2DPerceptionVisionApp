from collections import Counter

import torch
from ultralytics import YOLO

from common import (
    ROOT, NAMES, SPLITS, get_images, label_path
)

CLASS_MAP = {2: 0, 0: 1, 1: 2}

device = 0 if torch.cuda.is_available() else "cpu"
model = YOLO(str(ROOT / "yolo26n.pt"))

for split in SPLITS:
    images = get_images(split)
    counts = Counter()
    empty = 0

    for image in images:
        output = label_path(image, split)
        output.parent.mkdir(parents=True, exist_ok=True)

        # Preserve labels that already exist.
        if output.exists():
            continue

        result = model.predict(
            source=str(image),
            classes=list(CLASS_MAP),
            conf=0.20,
            imgsz=640,
            device=device,
            verbose=False,
        )[0]

        lines = []

        for box in result.boxes:
            cls = CLASS_MAP[int(box.cls.item())]
            x, y, w, h = box.xywhn[0].tolist()

            lines.append(
                f"{cls} {x:.6f} {y:.6f} "
                f"{w:.6f} {h:.6f}"
            )

            counts[cls] += 1

        output.write_text(
            "\n".join(lines),
            encoding="utf-8"
        )

        if not lines:
            empty += 1

    print(f"\n===== {split.upper()} =====")
    print(f"Images: {len(images)}")
    print(f"New empty labels: {empty}")

    for cls, name in enumerate(NAMES):
        print(f"{name}: {counts[cls]} new objects")

print("\nAuto-labeling finished.")
print("All labels are provisional until manually reviewed.")