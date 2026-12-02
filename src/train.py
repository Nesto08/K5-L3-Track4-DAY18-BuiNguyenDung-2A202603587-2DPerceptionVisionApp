import sys
import shutil
import subprocess
import torch

from ultralytics import YOLO

from common import (
    ROOT, MODELS, DOCS, configure_dataset
)

subprocess.run(
    [sys.executable, str(ROOT / "src/check_dataset.py")],
    check=True
)

if not torch.cuda.is_available():
    raise RuntimeError("CUDA unavailable")

MODELS.mkdir(exist_ok=True)
DOCS.mkdir(exist_ok=True)

model = YOLO(str(ROOT / "yolo26n.pt"))

model.train(
    data=str(configure_dataset()),
    epochs=30,
    imgsz=640,
    batch=8,
    device=0,
    workers=0,
    patience=10,
    seed=42,
    deterministic=True,
    project=str(ROOT / "runs"),
    name="trafficvision",
    exist_ok=False,
    plots=True,
)

run_dir = model.trainer.save_dir
best = run_dir / "weights" / "best.pt"

if not best.exists():
    raise RuntimeError("Training did not produce best.pt")

shutil.copy2(best, MODELS / "final.pt")

shutil.copy2(
    run_dir / "results.csv",
    DOCS / "train-log.csv"
)

shutil.copy2(
    run_dir / "args.yaml",
    DOCS / "train-config.yaml"
)

for name in [
    "results.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
]:
    source = run_dir / name

    if source.exists():
        shutil.copy2(source, DOCS / name)

print("Training completed.")
print("Final model:", MODELS / "final.pt")
print("Training log:", DOCS / "train-log.csv")