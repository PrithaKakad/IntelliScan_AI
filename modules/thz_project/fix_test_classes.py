
from pathlib import Path
from collections import Counter, defaultdict
import shutil

BASE = Path(r"C:\Users\asus\Downloads\THZ_Project\THZ_SPLIT")

CLASSES = {
    0: "CK", 1: "CL", 2: "CP", 3: "GA", 4: "KC",
    5: "KK", 6: "LW", 7: "MD", 8: "SS",
    9: "UNKNOWN", 10: "WB"
}

def collect_groups(split):
    image_dir = BASE / "images" / split
    label_dir = BASE / "labels" / split

    groups = defaultdict(list)

    for image in image_dir.iterdir():
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        group_id = image.stem.split("_")[-1]
        label = label_dir / (image.stem + ".txt")

        groups[group_id].append((image, label))

    return groups

def get_counts(groups):
    total = Counter()
    group_counts = {}

    for gid, files in groups.items():
        counts = Counter()

        for _, label in files:
            with open(label, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if parts:
                        counts[int(parts[0])] += 1

        group_counts[gid] = counts
        total.update(counts)

    return total, group_counts

train_groups = collect_groups("train")
test_groups = collect_groups("test")

train_counts, train_group_counts = get_counts(train_groups)
test_counts, _ = get_counts(test_groups)

missing = {
    c for c in CLASSES
    if test_counts[c] == 0
}

print("Classes missing from TEST:",
      [CLASSES[c] for c in sorted(missing)])

moved_groups = []

while missing:
    candidates = []

    for gid, counts in train_group_counts.items():

        coverage = missing.intersection(counts.keys())

        if not coverage:
            continue

        # Do not remove the last training example of any class.
        safe = all(
            train_counts[c] - counts[c] > 0
            for c in counts
        )

        if not safe:
            continue

        image_count = len(train_groups[gid])

        candidates.append(
            (len(coverage), image_count, gid, coverage)
        )

    if not candidates:
        raise RuntimeError(
            "Could not safely move a group for missing classes: "
            + str([CLASSES[c] for c in missing])
        )

    # Prefer covering the most missing classes with the fewest images.
    candidates.sort(key=lambda x: (-x[0], x[1]))
    _, _, gid, coverage = candidates[0]

    print(
        "Moving group:", gid,
        "| Classes:", [CLASSES[c] for c in sorted(coverage)]
    )

    for image, label in train_groups[gid]:
        destination_image = BASE / "images" / "test" / image.name
        destination_label = BASE / "labels" / "test" / label.name

        shutil.move(str(image), str(destination_image))
        shutil.move(str(label), str(destination_label))

    counts = train_group_counts[gid]
    train_counts.subtract(counts)
    test_counts.update(counts)

    moved_groups.append(gid)
    missing = {
        c for c in CLASSES if test_counts[c] == 0
    }

    del train_group_counts[gid]

print("\nMoved groups:", moved_groups)

# Final report
for split in ["train", "val", "test"]:
    groups = collect_groups(split)
    counts, _ = get_counts(groups)

    image_count = sum(len(files) for files in groups.values())

    print(f"\n{split.upper()}")
    print("Images:", image_count)
    print("Groups:", len(groups))

    for c, name in CLASSES.items():
        print(f"{name}: {counts[c]}")

print("\nTEST class coverage repaired.")
