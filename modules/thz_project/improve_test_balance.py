
from pathlib import Path
from collections import Counter, defaultdict
import shutil
import math

BASE = Path(r"C:\Users\asus\Downloads\THZ_Project\THZ_SPLIT")

CLASSES = {
    0: "CK", 1: "CL", 2: "CP", 3: "GA", 4: "KC",
    5: "KK", 6: "LW", 7: "MD", 8: "SS",
    9: "UNKNOWN", 10: "WB"
}

TARGET = 5
MIN_TRAIN_RETAIN = 0.80

def collect_groups(split):
    image_dir = BASE / "images" / split
    label_dir = BASE / "labels" / split
    groups = defaultdict(list)

    for image in image_dir.iterdir():
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        gid = image.stem.split("_")[-1]
        label = label_dir / (image.stem + ".txt")
        groups[gid].append((image, label))

    return groups

def count_group_objects(groups):
    result = {}

    for gid, files in groups.items():
        counts = Counter()

        for _, label in files:
            with open(label, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        counts[int(parts[0])] += 1

        result[gid] = counts

    return result

train = collect_groups("train")
test = collect_groups("test")

train_counts_by_group = count_group_objects(train)
test_counts_by_group = count_group_objects(test)

train_total = Counter()
test_total = Counter()

for counts in train_counts_by_group.values():
    train_total.update(counts)

for counts in test_counts_by_group.values():
    test_total.update(counts)

initial_train = train_total.copy()

# Only classes currently below the target need adjustment.
while any(test_total[c] < TARGET for c in CLASSES):

    deficits = {
        c: max(0, TARGET - test_total[c])
        for c in CLASSES
    }

    candidates = []

    for gid, counts in train_counts_by_group.items():

        useful = sum(
            min(counts[c], deficits[c])
            for c in CLASSES
        )

        if useful == 0:
            continue

        # Preserve at least 80% of each class's original
        # training instances.
        safe = True

        for c in CLASSES:
            remaining = train_total[c] - counts[c]

            minimum = math.ceil(
                initial_train[c] * MIN_TRAIN_RETAIN
            )

            if remaining < minimum:
                safe = False
                break

        if not safe:
            continue

        image_count = len(train[gid])

        score = useful / image_count
        candidates.append((score, gid))

    if not candidates:
        print("\nCould not safely reach five test instances")
        print("Current test counts:")
        for c, name in CLASSES.items():
            print(name, test_total[c])
        break

    candidates.sort(reverse=True)
    _, gid = candidates[0]

    print("Moving group:", gid)

    for image, label in train[gid]:
        shutil.move(
            str(image),
            str(BASE / "images" / "test" / image.name)
        )
        shutil.move(
            str(label),
            str(BASE / "labels" / "test" / label.name)
        )

    counts = train_counts_by_group[gid]

    train_total.subtract(counts)
    test_total.update(counts)

    del train_counts_by_group[gid]
    del train[gid]

# Final report
print("\n========== FINAL CLASS COUNTS ==========")

for c, name in CLASSES.items():
    print(
        f"{name:10s} | "
        f"TRAIN: {train_total[c]:3d} | "
        f"TEST: {test_total[c]:3d}"
    )

print("\nTRAIN images:", sum(len(v) for v in train.values()))
print("TEST images:", sum(
    len(v) for v in collect_groups("test").values()
))
print("\nAdjustment completed.")
