from pathlib import Path
from collections import defaultdict

BASE = Path(r"D:\THZ_Project\THZ_Project\THZ_SPLIT")
group_splits = defaultdict(set)
group_images = defaultdict(int)

for split in ["train", "val", "test"]:
    image_dir = BASE / "images" / split

    for image in image_dir.iterdir():
        if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        group_id = image.stem.split("_")[-1]
        group_splits[group_id].add(split)
        group_images[group_id] += 1

leakages = {
    gid: splits
    for gid, splits in group_splits.items()
    if len(splits) > 1
}

print("\n========== CORRECTED GROUP LEAKAGE REPORT ==========")
print("Total unique groups:", len(group_splits))
print("Groups appearing in multiple splits:", len(leakages))

if leakages:
    print("\nCross-split groups:")
    for gid, splits in sorted(leakages.items()):
        print(gid, "->", ", ".join(sorted(splits)))
else:
    print("\nSUCCESS: No cross-split group leakage detected.")

print("\nGroups with multiple images:", sum(
    1 for count in group_images.values() if count > 1
))
