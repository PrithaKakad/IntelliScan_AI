
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter

# Dataset location
DATASET_PATH = Path(
    r"C:\Users\asus\Downloads\THZ_Project\THZ_dataset_det_VOC"
)

IMAGE_FOLDER = DATASET_PATH / "JPEGImages"
ANNOTATION_FOLDER = DATASET_PATH / "Annotations"

# Supported image formats
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

print("=" * 55)
print("       THz DATASET INSPECTION REPORT")
print("=" * 55)

# Check folders
if not IMAGE_FOLDER.exists():
    print("ERROR: JPEGImages folder not found!")
    raise SystemExit

if not ANNOTATION_FOLDER.exists():
    print("ERROR: Annotations folder not found!")
    raise SystemExit

# Read image and XML filenames
images = {
    file.stem: file
    for file in IMAGE_FOLDER.iterdir()
    if file.is_file() and file.suffix.lower() in IMAGE_EXTENSIONS
}

xml_files = {
    file.stem: file
    for file in ANNOTATION_FOLDER.glob("*.xml")
}

# Match images and annotations by filename
image_names = set(images.keys())
xml_names = set(xml_files.keys())

matched = image_names & xml_names
missing_xml = image_names - xml_names
missing_images = xml_names - image_names

print("\n1. FILE COUNTS")
print("-" * 40)
print("Total images:", len(images))
print("Total XML files:", len(xml_files))
print("Matching pairs:", len(matched))
print("Images without XML:", len(missing_xml))
print("XML without image:", len(missing_images))

# Count object categories
class_counts = Counter()
invalid_xml = []

print("\n2. READING XML ANNOTATIONS")
print("-" * 40)

for name in sorted(matched):
    xml_path = xml_files[name]

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()

        for obj in root.findall("object"):
            class_name = obj.findtext("name", default="UNKNOWN")
            class_counts[class_name.strip()] += 1

    except ET.ParseError:
        invalid_xml.append(xml_path.name)

print("\n3. OBJECT CATEGORY COUNTS")
print("-" * 40)

for class_name, count in sorted(class_counts.items()):
    print(f"{class_name:15s}: {count}")

print("\nTotal annotated objects:", sum(class_counts.values()))

# Report missing files
print("\n4. MISSING FILES")
print("-" * 40)

if missing_xml:
    print("Images without XML (first 20):")
    for name in sorted(missing_xml)[:20]:
        print(name + images[name].suffix)
else:
    print("All images have matching XML files.")

if missing_images:
    print("\nXML without images (first 20):")
    for name in sorted(missing_images)[:20]:
        print(name + ".xml")
else:
    print("All XML files have matching images.")

# Report invalid XML
print("\n5. INVALID XML FILES")
print("-" * 40)

if invalid_xml:
    for name in invalid_xml:
        print(name)
else:
    print("No XML parsing errors found.")

print("\n" + "=" * 55)
print("INSPECTION COMPLETED")
print("=" * 55)


print("\n6. SAMPLE UNKNOWN AND HUMAN ANNOTATIONS")
print("-" * 45)

shown = {"UNKNOWN": 0, "HUMAN": 0}

for name in sorted(matched):
    root = ET.parse(xml_files[name]).getroot()

    for obj in root.findall("object"):
        class_name = obj.findtext("name", default="UNKNOWN").strip()

        if class_name in shown and shown[class_name] < 3:
            print(f"\nClass: {class_name}")
            print(f"Image: {name}")
            print("Bounding box:")

            box = obj.find("bndbox")
            if box is not None:
                for coordinate in ["xmin", "ymin", "xmax", "ymax"]:
                    print(f"  {coordinate}: {box.findtext(coordinate)}")

            shown[class_name] += 1

    if all(count >= 3 for count in shown.values()):
        break