
from pathlib import Path
from collections import Counter

image_folder = Path(r"C:\Users\asus\Downloads\THZ_Project\THZ_YOLO\images")

images = sorted(
    p for p in image_folder.iterdir()
    if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
)

print("Total images:", len(images))
print("\nFirst 20 filenames:")

for image in images[:20]:
    print(image.stem)

# Check the last filename component (appears to be a timestamp)
groups = Counter(image.stem.split("_")[-1] for image in images)

print("\nUnique last-component groups:", len(groups))
print("Groups containing multiple images:", sum(n > 1 for n in groups.values()))
print("Largest group size:", max(groups.values(), default=0))

print("\nExample repeated groups:")
for group, count in groups.most_common(10):
    if count > 1:
        print(group, ":", count, "images")

