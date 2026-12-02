import csv
import json
import hashlib
from collections import Counter, defaultdict

from common import (
    DATASET, NAMES, SPLITS, TARGETS,
    get_images, label_path, read_labels,
    configure_dataset
)

manifest_path = DATASET / "manifest.csv"

with manifest_path.open(
    encoding="utf-8-sig", newline=""
) as f:
    manifest = list(csv.DictReader(f))

assert len(manifest) == 250, "Invalid manifest size"

drive_splits = defaultdict(set)

for row in manifest:
    drive_splits[row["drive"]].add(row["split"])

assert all(
    len(splits) == 1
    for splits in drive_splits.values()
), "Drive overlap detected"

review_file = DATASET / "reviewed.json"

reviewed = (
    json.loads(review_file.read_text(encoding="utf-8"))
    if review_file.exists() else {}
)

seen_hashes = {}
summary = {}
missing_reviews = []

for split in SPLITS:
    images = get_images(split)

    assert len(images) == TARGETS[split], (
        f"Incorrect image count: {split}"
    )

    expected = {
        row["filename"]
        for row in manifest
        if row["split"] == split
    }

    assert {p.name for p in images} == expected

    counts = Counter()
    empty = 0
    review_count = 0

    for image in images:
        digest = hashlib.sha256(
            image.read_bytes()
        ).hexdigest()

        if digest in seen_hashes:
            assert seen_hashes[digest] == split, (
                f"Duplicate image across splits: {image}"
            )

        seen_hashes[digest] = split

        path = label_path(image, split)

        assert path.exists(), f"Missing label: {path}"

        rows = read_labels(path)

        if not rows:
            empty += 1

        for cls, *_ in rows:
            counts[NAMES[cls]] += 1

        key = f"{split}/{image.name}"

        if reviewed.get(key) is True:
            review_count += 1
        else:
            missing_reviews.append(key)

    summary[split] = {
        "images": len(images),
        "empty_labels": empty,
        "reviewed": review_count,
        "objects": {
            name: counts[name] for name in NAMES
        },
    }

    print(split, summary[split])

    for name in NAMES:
        if counts[name] == 0:
            print(f"WARNING: {split} has no {name}")

configure_dataset()

(DATASET / "summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("PASS: image counts, labels and drive separation")
print("Unreviewed images:", len(missing_reviews))

if missing_reviews:
    raise SystemExit(
        "Manual review incomplete. "
        "Finish review_labels.py before training."
    )

print("PASS: all 250 images marked manually reviewed")