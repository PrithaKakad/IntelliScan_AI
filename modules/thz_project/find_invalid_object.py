
import xml.etree.ElementTree as ET
from pathlib import Path
from PIL import Image

PROJECT = Path(r"C:\Users\asus\Downloads\THZ_Project")
DATASET = PROJECT / "THZ_dataset_det_VOC"

IMAGE_FOLDER = DATASET / "JPEGImages"
XML_FOLDER = DATASET / "Annotations"

print("SEARCHING FOR INVALID OBJECT ANNOTATIONS")
print("=" * 55)

invalid_count = 0

for image_path in IMAGE_FOLDER.iterdir():

    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    xml_path = XML_FOLDER / (image_path.stem + ".xml")

    if not xml_path.exists():
        continue

    with Image.open(image_path) as img:
        width, height = img.size

    root = ET.parse(xml_path).getroot()

    for obj in root.findall("object"):

        class_name = obj.findtext("name", default="").strip()

        if class_name == "HUMAN":
            continue

        box = obj.find("bndbox")

        if box is None:
            print("\nInvalid object: Missing bounding box")
            print("Image:", image_path.name)
            print("Class:", class_name)
            invalid_count += 1
            continue

        try:
            xmin = float(box.findtext("xmin"))
            ymin = float(box.findtext("ymin"))
            xmax = float(box.findtext("xmax"))
            ymax = float(box.findtext("ymax"))

            valid = (
                0 <= xmin < xmax <= width and
                0 <= ymin < ymax <= height
            )

        except (TypeError, ValueError):
            valid = False

        if not valid:
            print("\nInvalid object found!")
            print("Image:", image_path.name)
            print("Class:", class_name)
            print("Image dimensions:", width, "x", height)
            for coordinate in ["xmin", "ymin", "xmax", "ymax"]:
                print(coordinate, "=", box.findtext(coordinate))
            invalid_count += 1

print("\n" + "=" * 55)
print("Total invalid objects:", invalid_count)

