
from pathlib import Path
from collections import Counter

BASE = Path(r"C:\Users\asus\Downloads\THZ_Project\THZ_YOLO")
IMAGE_DIR = BASE / "images"
LABEL_DIR = BASE / "labels"

groups = {}

for image in IMAGE_DIR.iterdir():
    if image.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    group_id = image.stem.split("_")[-1]
    label = LABEL_DIR / (image.stem + ".txt")

    groups.setdefault(group_id, {"images": 0, "annotated": 0, "classes": Counter()})
    groups[group_id]["images"] += 1

    if label.exists():
        with open(label, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        if lines:
            groups[group_id]["annotated"] += 1

            for line in lines:
                class_id = int(line.split()[0])
                groups[group_id]["classes"][class_id] += 1

annotated_groups = [
    g for g in groups.values() if sum(g["classes"].values()) > 0
]

print("Total groups:", len(groups))
print("Groups containing objects:", len(annotated_groups))
print("Groups with no objects:", len(groups) - len(annotated_groups))

print("\nAnnotated image counts across groups:")
print(Counter(g["annotated"] for g in groups.values()))

print("\nObject instances across all groups:")
total = Counter()
for g in groups.values():
    total.update(g["classes"])

for class_id, count in sorted(total.items()):
    print(f"Class {class_id}: {count}")

