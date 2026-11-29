from pathlib import Path
import yaml


# Location of our YOLO dataset configuration
yaml_path = Path("dataset/mobile_detection.yolov8/data.yaml")


# Read the YAML file
with open(yaml_path, "r") as file:
    data = yaml.safe_load(file)


print("Dataset configuration:")
print(data)

print("\nClasses:")
print(data["names"])

print("\nNumber of classes:")
print(data["nc"])


# Check the important folders
dataset_root = yaml_path.parent

train_path = (dataset_root / data["train"]).resolve()
val_path = (dataset_root / data["val"]).resolve()
test_path = (dataset_root / data["test"]).resolve()

print("\nDataset paths:")
print("Train:", train_path)
print("Validation:", val_path)
print("Test:", test_path)

print("\nPath check:")
print("Train exists:", train_path.exists())
print("Validation exists:", val_path.exists())
print("Test exists:", test_path.exists())