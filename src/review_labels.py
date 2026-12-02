import json
import cv2

from common import (
    DATASET, NAMES, SPLITS,
    get_images, label_path, read_labels
)

REVIEW_FILE = DATASET / "reviewed.json"

reviewed = (
    json.loads(REVIEW_FILE.read_text(encoding="utf-8"))
    if REVIEW_FILE.exists() else {}
)

COLORS = [
    (0, 255, 0),
    (255, 180, 0),
    (0, 150, 255),
]

WINDOW = "TrafficVision Label Review"

print("""
CONTROLS
--------
1 / 2 / 3 : Select car / person / bicycle
Left drag : Draw a new bounding box
Right click: Remove box under cursor
Z         : Remove last box
C         : Clear all boxes
H         : Hide/show boxes
S         : Save and mark reviewed, next image
N         : Skip without marking reviewed
P         : Previous image
Q / ESC   : Quit
""")

for split in SPLITS:
    print(f"{split}: {len(get_images(split))} images")

split = input("Choose split [train/val/test]: ").strip()

if split not in SPLITS:
    raise ValueError("Invalid split")

images = get_images(split)

if not images:
    raise RuntimeError("No images")

pending = [
    i for i, image in enumerate(images)
    if f"{split}/{image.name}" not in reviewed
]

index = pending[0] if pending else 0

cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

while 0 <= index < len(images):
    image_path = images[index]
    path = label_path(image_path, split)
    key_name = f"{split}/{image_path.name}"

    original = cv2.imread(str(image_path))

    if original is None:
        raise RuntimeError(f"Cannot read {image_path}")

    height, width = original.shape[:2]

    scale = min(1400 / width, 720 / height, 1.5)
    display = cv2.resize(
        original, None, fx=scale, fy=scale
    )

    dh, dw = display.shape[:2]

    boxes = []

    if path.exists():
        for cls, x, y, w, h in read_labels(path):
            boxes.append([
                cls,
                int((x - w / 2) * dw),
                int((y - h / 2) * dh),
                int((x + w / 2) * dw),
                int((y + h / 2) * dh),
            ])

    state = {
        "cls": 0,
        "start": None,
        "end": None,
        "visible": True,
    }

    def mouse(event, x, y, flags, param):
        x = max(0, min(x, dw - 1))
        y = max(0, min(y, dh - 1))

        if event == cv2.EVENT_LBUTTONDOWN:
            state["start"] = (x, y)
            state["end"] = (x, y)

        elif event == cv2.EVENT_MOUSEMOVE:
            if state["start"] is not None:
                state["end"] = (x, y)

        elif event == cv2.EVENT_LBUTTONUP:
            if state["start"] is not None:
                sx, sy = state["start"]
                x1, x2 = sorted([sx, x])
                y1, y2 = sorted([sy, y])

                if x2 > x1 and y2 > y1:
                    boxes.append([
                        state["cls"], x1, y1, x2, y2
                    ])

            state["start"] = None
            state["end"] = None

        elif event == cv2.EVENT_RBUTTONDOWN:
            for i in range(len(boxes) - 1, -1, -1):
                _, x1, y1, x2, y2 = boxes[i]

                if x1 <= x <= x2 and y1 <= y <= y2:
                    boxes.pop(i)
                    break

    cv2.setMouseCallback(WINDOW, mouse)

    while True:
        canvas = display.copy()

        if state["visible"]:
            for cls, x1, y1, x2, y2 in boxes:
                color = COLORS[cls]

                cv2.rectangle(
                    canvas, (x1, y1), (x2, y2),
                    color, 2
                )

                cv2.putText(
                    canvas, NAMES[cls],
                    (x1, max(12, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, color, 1
                )

        if state["start"] and state["end"]:
            cv2.rectangle(
                canvas,
                state["start"],
                state["end"],
                COLORS[state["cls"]],
                2
            )

        canvas = cv2.copyMakeBorder(
            canvas, 36, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(30, 30, 30)
        )[36:]

        status = (
            f"{split} {index + 1}/{len(images)} | "
            f"{NAMES[state['cls']]} | "
            f"boxes: {len(boxes)}"
        )

        cv2.putText(
            canvas, status, (8, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5, (255, 255, 255), 1
        )

        cv2.imshow(WINDOW, canvas)
        k = cv2.waitKey(20) & 0xFF

        if k in (ord("1"), ord("2"), ord("3")):
            state["cls"] = k - ord("1")

        elif k == ord("z") and boxes:
            boxes.pop()

        elif k == ord("c"):
            boxes.clear()

        elif k == ord("h"):
            state["visible"] = not state["visible"]

        elif k == ord("s"):
            lines = []

            for cls, x1, y1, x2, y2 in boxes:
                x = (x1 + x2) / (2 * dw)
                y = (y1 + y2) / (2 * dh)
                w = (x2 - x1) / dw
                h = (y2 - y1) / dh

                lines.append(
                    f"{cls} {x:.6f} {y:.6f} "
                    f"{w:.6f} {h:.6f}"
                )

            path.write_text(
                "\n".join(lines), encoding="utf-8"
            )

            reviewed[key_name] = True

            REVIEW_FILE.write_text(
                json.dumps(reviewed, indent=2),
                encoding="utf-8"
            )

            print(f"Reviewed: {key_name}")
            index += 1
            break

        elif k == ord("n"):
            index += 1
            break

        elif k == ord("p"):
            index = max(0, index - 1)
            break

        elif k in (ord("q"), 27):
            cv2.destroyAllWindows()
            raise SystemExit(0)

cv2.destroyAllWindows()
print("Review session finished.")