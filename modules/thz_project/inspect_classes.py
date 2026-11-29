from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter

base = Path(".")
xml_dir = base / "THZ_dataset_det_VOC" / "Annotations"

class_counts = Counter()
bad_xml = 0

for xml_file in xml_dir.glob("*.xml"):
    try:
        root = ET.parse(xml_file).getroot()
        for obj in root.findall("object"):
            name = obj.findtext("name", default="").strip()
            class_counts[name] += 1
    except Exception:
        bad_xml += 1

print("\n========== ORIGINAL XML CLASS COUNTS ==========")
for name, count in sorted(class_counts.items()):
    print(f"{name}: {count}")
print("Unreadable XML files:", bad_xml)

print("\n========== YOLO SPLIT SUMMARY ==========")

for split in ["train", "val", "test"]:
    image_dir = base / "THZ_SPLIT" / "images" / split
    label_dir = base / "THZ_SPLIT" / "labels" / split

    images = list(image_dir.glob("*")) if image_dir.exists() else []
    labels = list(label_dir.glob("*.txt")) if label_dir.exists() else []

    image_stems = {p.stem for p in images if p.is_file()}
    label_stems = {p.stem for p in labels}

    empty_labels = 0
    ids = Counter()
    invalid_lines = 0

    for label in labels:
        content = label.read_text(encoding="utf-8").strip()
        if not content:
            empty_labels += 1
            continue

        for line in content.splitlines():
            parts = line.split()
            try:
                if len(parts) != 5:
                    raise ValueError()
                class_id = int(parts[0])
                coords = [float(x) for x in parts[1:]]
                if class_id < 0 or class_id > 10:
                    raise ValueError()
                if not all(0 <= x <= 1 for x in coords):
                    raise ValueError()
                ids[class_id] += 1
            except Exception:
                invalid_lines += 1

    print(f"\n{split.upper()}")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Images without labels:", len(image_stems - label_stems))
    print("Labels without images:", len(label_stems - image_stems))
    print("Empty labels:", empty_labels)
    print("Invalid annotation lines:", invalid_lines)
    print("Class IDs:", dict(sorted(ids.items())))

print("\nInspection complete.")
