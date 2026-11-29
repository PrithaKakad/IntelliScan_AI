
import random
import shutil
from pathlib import Path
from collections import Counter, defaultdict

BASE = Path(r"C:\Users\asus\Downloads\THZ_Project")
SOURCE = BASE / "THZ_YOLO"
OUTPUT = BASE / "THZ_SPLIT"

IMAGE_DIR = SOURCE / "images"
LABEL_DIR = SOURCE / "labels"

RATIOS = {"train": 0.70, "val": 0.20, "test": 0.10}
CLASSES = {
    0: "CK", 1: "CL", 2: "CP", 3: "GA", 4: "KC",
    5: "KK", 6: "LW", 7: "MD", 8: "SS",
    9: "UNKNOWN", 10: "WB"
}

random.seed(42)

# Remove only the previous generated split.
if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

# ------------------------------------------------
# 1. Collect images into timestamp groups
# ------------------------------------------------
groups = defaultdict(list)

for image in IMAGE_DIR.iterdir():
    if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    label = LABEL_DIR / (image.stem + ".txt")

    if not label.exists():
        raise FileNotFoundError(f"Missing label: {label}")

    group_id = image.stem.split("_")[-1]
    groups[group_id].append((image, label))

# Count object instances and annotated images per group.
group_classes = {}
annotated_groups = []
empty_groups = []

for group_id, files in groups.items():
    class_counts = Counter()
    annotated_images = 0

    for _, label in files:
        with open(label, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        if lines:
            annotated_images += 1

        for line in lines:
            class_id = int(line.split()[0])
            class_counts[class_id] += 1

    group_classes[group_id] = {
        "classes": class_counts,
        "annotated_images": annotated_images
    }

    if class_counts:
        annotated_groups.append(group_id)
    else:
        empty_groups.append(group_id)

# ------------------------------------------------
# 2. Calculate targets for annotated groups
# ------------------------------------------------
total_class_counts = Counter()
for gid in annotated_groups:
    total_class_counts.update(group_classes[gid]["classes"])

class_group_frequency = Counter()
for gid in annotated_groups:
    for class_id in group_classes[gid]["classes"]:
        class_group_frequency[class_id] += 1

total_annotated_images = sum(
    group_classes[g]["annotated_images"] for g in annotated_groups
)

target_classes = {
    split: {
        c: total_class_counts[c] * ratio
        for c in CLASSES
    }
    for split, ratio in RATIOS.items()
}

target_annotated_images = {
    split: total_annotated_images * ratio
    for split, ratio in RATIOS.items()
}

assigned_classes = {
    split: Counter() for split in RATIOS
}

assigned_annotated_images = Counter()
split_groups = {split: [] for split in RATIOS}

# ------------------------------------------------
# 3. Distribute annotated groups first
#    Rare classes receive priority.
# ------------------------------------------------
remaining = set(annotated_groups)

while remaining:

    # Find the rarest class among remaining groups.
    remaining_frequency = Counter()

    for gid in remaining:
        for c in group_classes[gid]["classes"]:
            remaining_frequency[c] += 1

    rare_class = min(
        remaining_frequency,
        key=lambda c: (remaining_frequency[c], c)
    )

    # Choose a group containing that rare class.
    candidates = [
        gid for gid in remaining
        if rare_class in group_classes[gid]["classes"]
    ]

    random.shuffle(candidates)

    # Prefer groups containing more underrepresented classes.
    gid = max(
        candidates,
        key=lambda g: sum(
            1 / class_group_frequency[c]
            for c in group_classes[g]["classes"]
        )
    )

    counts = group_classes[gid]["classes"]
    image_count = group_classes[gid]["annotated_images"]

    # Choose the split with the greatest normalized class need.
    scores = {}

    for split in RATIOS:
        class_score = sum(
            counts[c] *
            max(0, target_classes[split][c] -
                assigned_classes[split][c]) /
            max(total_class_counts[c], 1)
            for c in counts
        )

        image_score = (
            max(0, target_annotated_images[split] -
                assigned_annotated_images[split]) /
            max(total_annotated_images, 1)
        )

        scores[split] = class_score + 0.25 * image_score

    best_score = max(scores.values())
    best_splits = [
        s for s in RATIOS if abs(scores[s] - best_score) < 1e-12
    ]

    chosen = random.choice(best_splits)

    split_groups[chosen].append(gid)
    assigned_classes[chosen].update(counts)
    assigned_annotated_images[chosen] += image_count

    remaining.remove(gid)

# ------------------------------------------------
# 4. Distribute empty groups to reach image targets
# ------------------------------------------------
total_images = sum(len(v) for v in groups.values())

target_images = {
    split: total_images * ratio
    for split, ratio in RATIOS.items()
}

current_images = {
    split: sum(len(groups[g]) for g in split_groups[split])
    for split in RATIOS
}

random.shuffle(empty_groups)

for gid in empty_groups:
    chosen = max(
        RATIOS,
        key=lambda s: target_images[s] - current_images[s]
    )

    split_groups[chosen].append(gid)
    current_images[chosen] += len(groups[gid])

# ------------------------------------------------
# 5. Copy files
# ------------------------------------------------
for split in RATIOS:
    image_out = OUTPUT / "images" / split
    label_out = OUTPUT / "labels" / split

    image_out.mkdir(parents=True, exist_ok=True)
    label_out.mkdir(parents=True, exist_ok=True)

    for gid in split_groups[split]:
        for image, label in groups[gid]:
            shutil.copy2(image, image_out / image.name)
            shutil.copy2(label, label_out / label.name)

# ------------------------------------------------
# 6. Verify and print report
# ------------------------------------------------
print("\n========== FINAL SPLIT REPORT ==========")

for split in RATIOS:
    counts = Counter()
    image_count = len(list((OUTPUT / "images" / split).iterdir()))
    label_files = list((OUTPUT / "labels" / split).glob("*.txt"))
    nonempty = 0

    for label in label_files:
        with open(label, "r") as f:
            lines = [line.strip() for line in f if line.strip()]

        if lines:
            nonempty += 1

        for line in lines:
            counts[int(line.split()[0])] += 1

    print(f"\n{split.upper()}")
    print("Images:", image_count)
    print("Groups:", len(split_groups[split]))
    print("Non-empty labels:", nonempty)
    print("Objects per class:")

    for c, name in CLASSES.items():
        print(f"  {name}: {counts[c]}")

# Verify that no timestamp group crosses splits.
group_assignment = {}

for split in RATIOS:
    for gid in split_groups[split]:
        group_assignment[gid] = split

assert len(group_assignment) == len(groups)

print("\nAll groups assigned exactly once.")
print("Output:", OUTPUT)
print("Splitting completed.")
