import csv
import json
import time
from collections import Counter

import cv2
import torch
from ultralytics import YOLO

from common import (
    ROOT, MODELS, DOCS, NAMES,
    get_images, label_path,
    read_labels, configure_dataset
)

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO(str(MODELS / "final.pt"))
baseline = YOLO(str(ROOT / "yolo26n.pt"))

COCO_MAP = {2: 0, 0: 1, 1: 2}

DOCS.mkdir(exist_ok=True)
(DOCS / "errors").mkdir(exist_ok=True)


def evaluate_count(detector, split, confidence, pretrained=False):
    images = get_images(split)
    rows = []
    errors = []
    durations = []

    for image in images:
        gt = Counter(
            cls for cls, *_ in
            read_labels(label_path(image, split))
        )

        start = time.perf_counter()

        result = detector.predict(
            source=str(image),
            conf=confidence,
            imgsz=640,
            device=device,
            classes=list(COCO_MAP) if pretrained else None,
            verbose=False,
        )[0]

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        durations.append(
            (time.perf_counter() - start) * 1000
        )

        pred = Counter()

        for box in result.boxes:
            cls = int(box.cls.item())

            if pretrained:
                cls = COCO_MAP[cls]

            pred[cls] += 1

        error = sum(
            abs(gt[i] - pred[i])
            for i in range(len(NAMES))
        )

        row = {
            "image": image.name,
            "total_absolute_error": error,
        }

        for i, name in enumerate(NAMES):
            row[f"gt_{name}"] = gt[i]
            row[f"pred_{name}"] = pred[i]

        rows.append(row)

        if error > 0:
            errors.append((error, image, row))

    metrics = {
        "images": len(images),
        "count_mae": sum(
            r["total_absolute_error"] for r in rows
        ) / len(images),
        "exact_count_accuracy": sum(
            r["total_absolute_error"] == 0
            for r in rows
        ) / len(images),
        "mean_latency_ms": sum(durations) / len(durations),
    }

    for name in NAMES:
        metrics[f"mae_{name}"] = sum(
            abs(r[f"gt_{name}"] - r[f"pred_{name}"])
            for r in rows
        ) / len(images)

    return metrics, rows, errors


# Choose confidence on validation only.
thresholds = [0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
search = []

for threshold in thresholds:
    metrics, _, _ = evaluate_count(
        model, "val", threshold
    )

    search.append({
        "confidence": threshold,
        "count_mae": metrics["count_mae"],
    })

    print("Validation:", search[-1])

best = min(search, key=lambda row: row["count_mae"])
confidence = best["confidence"]

(MODELS / "conf.txt").write_text(
    str(confidence), encoding="utf-8"
)

(DOCS / "validation-thresholds.json").write_text(
    json.dumps(search, indent=2),
    encoding="utf-8"
)

# Choose baseline threshold on validation as well.
baseline_search = []

for threshold in thresholds:
    metrics, _, _ = evaluate_count(
        baseline, "val", threshold, pretrained=True
    )

    baseline_search.append({
        "confidence": threshold,
        "count_mae": metrics["count_mae"],
    })

baseline_conf = min(
    baseline_search, key=lambda row: row["count_mae"]
)["confidence"]

(DOCS / "baseline-validation.json").write_text(
    json.dumps(baseline_search, indent=2),
    encoding="utf-8"
)

# Evaluate the frozen model on the test split.
detection = model.val(
    data=str(configure_dataset()),
    split="test",
    imgsz=640,
    batch=8,
    device=device,
    workers=0,
    conf=0.001,
    plots=True,
    project=str(ROOT / "runs"),
    name="test_evaluation",
)

count_metrics, rows, errors = evaluate_count(
    model, "test", confidence
)

baseline_metrics, _, _ = evaluate_count(
    baseline, "test", baseline_conf, pretrained=True
)

report = {
    "confidence_selected_on_val": confidence,
    "baseline_confidence_selected_on_val": baseline_conf,
    "mAP50": float(detection.box.map50),
    "mAP50_95": float(detection.box.map),
    "precision": float(detection.box.mp),
    "recall": float(detection.box.mr),
    "fine_tuned": count_metrics,
    "baseline": baseline_metrics,
}

text = json.dumps(report, indent=2)

(DOCS / "test-metrics.txt").write_text(
    text, encoding="utf-8"
)

with (DOCS / "test-predictions.csv").open(
    "w", newline="", encoding="utf-8"
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(rows[0])
    )
    writer.writeheader()
    writer.writerows(rows)

# Save real counting failure examples.
selected_errors = sorted(
    errors, key=lambda item: item[0], reverse=True
)[:5]

error_report = []

for i, (error, image, row) in enumerate(
    selected_errors, start=1
):
    result = model.predict(
        str(image),
        conf=confidence,
        device=device,
        imgsz=640,
        verbose=False
    )[0]

    filename = f"error_{i}.jpg"

    cv2.imwrite(
        str(DOCS / "errors" / filename),
        result.plot()
    )

    error_report.append({
        "evidence": filename,
        "source": image.name,
        **row,
    })

(DOCS / "errors" / "cases.json").write_text(
    json.dumps(error_report, indent=2),
    encoding="utf-8"
)

print("\n===== TEST RESULTS =====")
print(text)
print("Real counting failure cases:", len(error_report))
print("Inspect the saved images to identify error causes.")