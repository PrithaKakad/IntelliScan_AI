
from pathlib import Path
from collections import Counter

BASE = Path(r"D:\THZ_Project\THZ_Project\THZ_SPLIT")
SPLITS = ["train", "val", "test"]

all_groups = {}
total_images = 0
total_objects = 0

for split in SPLITS:
    image_dir = BASE / "images" / split
    label_dir = BASE / "labels" / split

    images = [
        p for p in image_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    labels = list(label_dir.glob("*.txt"))
    image_stems = {p.stem for p in images}
    label_stems = {p.stem for p in labels}

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(image_stems - label_stems))
    print("Orphan labels:", len(label_stems - image_stems))

    counts = Counter()
    groups = set()

    for image in images:
        gid = image.stem.split("_")[-1]
        groups.add(gid)

        if gid in all_groups:
            print("GROUP LEAKAGE:", gid, all_groups[gid], split)
        else:
            all_groups[gid] = split

        label = label_dir / (image.stem + ".txt")

        if label.exists():
            with open(label, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        counts[int(parts[0])] += 1

    print("Unique groups:", len(groups))
    print("Object instances:", sum(counts.values()))
    print("Class counts:", dict(sorted(counts.items())))

    total_images += len(images)
    total_objects += sum(counts.values())

print("\n========== OVERALL ==========")
print("Total images:", total_images)
print("Total object instances:", total_objects)
print("Total unique groups:", len(all_groups))

