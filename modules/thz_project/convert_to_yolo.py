
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import Counter
from PIL import Image
import shutil

# Dataset paths
PROJECT_PATH = Path(r"C:\Users\asus\Downloads\THZ_Project")
DATASET_PATH = PROJECT_PATH / "THZ_dataset_det_VOC"

IMAGE_FOLDER = DATASET_PATH / "JPEGImages"
ANNOTATION_FOLDER = DATASET_PATH / "Annotations"

# Output paths
OUTPUT_PATH = PROJECT_PATH / "THZ_YOLO"
OUTPUT_IMAGES = OUTPUT_PATH / "images"
OUTPUT_LABELS = OUTPUT_PATH / "labels"

# YOLO class mapping
CLASS_MAP = {
    "CK": 0,
    "CL": 1,
    "CP": 2,
    "GA": 3,
    "KC": 4,
    "KK": 5,
    "LW": 6,
    "MD": 7,
    "SS": 8,
    "UNKNOWN": 9,
    "WB": 10
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

OUTPUT_IMAGES.mkdir(parents=True, exist_ok=True)
OUTPUT_LABELS.mkdir(parents=True, exist_ok=True)

class_counts = Counter()
skipped_images = []
converted_images = 0
ignored_human = 0
invalid_objects = 0
recovered_xml_dimensions = 0
corrected_coordinates = 0

image_files = [
    f for f in IMAGE_FOLDER.iterdir()
    if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
]

print("Starting corrected VOC to YOLO conversion...")
print("Total images:", len(image_files))

for image_path in image_files:

    xml_path = ANNOTATION_FOLDER / (image_path.stem + ".xml")

    if not xml_path.exists():
        skipped_images.append(image_path.name)
        continue

    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        skipped_images.append(image_path.name)
        continue

    # Always read actual dimensions from the image
    try:
        with Image.open(image_path) as img:
            image_width, image_height = img.size
    except Exception:
        skipped_images.append(image_path.name)
        continue

    if image_width <= 0 or image_height <= 0:
        skipped_images.append(image_path.name)
        continue

    xml_width = int(root.findtext("size/width", default="0"))
    xml_height = int(root.findtext("size/height", default="0"))

    if xml_width == 0 or xml_height == 0:
        recovered_xml_dimensions += 1

    yolo_lines = []

    for obj in root.findall("object"):

        class_name = obj.findtext("name", default="").strip()

        # Ignore person/body annotation
        if class_name == "HUMAN":
            ignored_human += 1
            continue

        if class_name not in CLASS_MAP:
            invalid_objects += 1
            continue

        box = obj.find("bndbox")

        if box is None:
            invalid_objects += 1
            continue

        try:
            xmin = float(box.findtext("xmin"))
            ymin = float(box.findtext("ymin"))
            xmax = float(box.findtext("xmax"))
            ymax = float(box.findtext("ymax"))
        except (TypeError, ValueError):
            invalid_objects += 1
            continue

        # Correct only coordinates exceeding boundaries by at most 1 pixel
        if (
            xmin < -1 or ymin < -1 or
            xmax > image_width + 1 or
            ymax > image_height + 1
        ):
            invalid_objects += 1
            continue

        old_box = (xmin, ymin, xmax, ymax)

        xmin = max(0, min(xmin, image_width))
        ymin = max(0, min(ymin, image_height))
        xmax = max(0, min(xmax, image_width))
        ymax = max(0, min(ymax, image_height))

        if old_box != (xmin, ymin, xmax, ymax):
            corrected_coordinates += 1

        # Validate bounding box
        if not (xmin < xmax and ymin < ymax):
            invalid_objects += 1
            continue

        # Convert Pascal VOC coordinates to YOLO format
        x_center = ((xmin + xmax) / 2) / image_width
        y_center = ((ymin + ymax) / 2) / image_height
        box_width = (xmax - xmin) / image_width
        box_height = (ymax - ymin) / image_height

        class_id = CLASS_MAP[class_name]

        yolo_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

        class_counts[class_name] += 1

    # Copy image
    shutil.copy2(
        image_path,
        OUTPUT_IMAGES / image_path.name
    )

    # Save YOLO annotation
    label_path = OUTPUT_LABELS / (image_path.stem + ".txt")

    with open(label_path, "w", encoding="utf-8") as file:
        file.write("\n".join(yolo_lines))

    converted_images += 1

# Final report
print("\n" + "=" * 55)
print("CORRECTED YOLO CONVERSION REPORT")
print("=" * 55)

print("Images converted:", converted_images)
print("Images skipped:", len(skipped_images))
print("Zero-dimension XML files recovered:", recovered_xml_dimensions)
print("HUMAN annotations ignored:", ignored_human)
print("Boundary coordinates corrected:", corrected_coordinates)
print("Invalid objects:", invalid_objects)

print("\nObject counts:")

for class_name, class_id in sorted(
    CLASS_MAP.items(), key=lambda item: item[1]
):
    print(f"{class_name:10s}: {class_counts[class_name]}")

print("\nTotal converted objects:", sum(class_counts.values()))
print("Output folder:", OUTPUT_PATH)

if skipped_images:
    print("\nSkipped images:")
    for name in skipped_images:
        print(name)

print("\nConversion completed.")
