
from pathlib import Path
import json
import csv
import traceback

import torch
from ultralytics import YOLO


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

EVALUATION_DIR = ROOT / "outputs" / "evaluation"
EVALUATION_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = 0 if torch.cuda.is_available() else "cpu"

IMAGE_SIZE = 640

# Low confidence allows the validation process to build
# precision-recall curves across a wide range of thresholds.
VALIDATION_CONFIDENCE = 0.001

VALIDATION_IOU = 0.60


MODELS = [
    {
        "name": "Visible Mobile",
        "weights": ROOT / "models" / "major_project" / "best_model.pt",
        "data": ROOT / "configs" / "major_visible.yaml",
    },
    {
        "name": "Concealed Mobile",
        "weights": ROOT / "models" / "major_project" / "concealed_best_gpu.pt",
        "data": ROOT / "configs" / "major_concealed.yaml",
    },
    {
        "name": "THz Object Detection",
        "weights": ROOT / "models" / "thz_project" / "thz_best.pt",
        "data": ROOT / "configs" / "thz_data.yaml",
    },
]


# ============================================================
# HELPERS
# ============================================================

def safe_float(value):
    try:
        return round(float(value), 6)
    except (TypeError, ValueError):
        return None


def get_class_name(names, class_id):
    if isinstance(names, dict):
        return str(names.get(class_id, class_id))

    if isinstance(names, list) and class_id < len(names):
        return str(names[class_id])

    return str(class_id)


def evaluate_model(model_info):
    name = model_info["name"]
    weights = model_info["weights"]
    data = model_info["data"]

    print("\n" + "=" * 65)
    print(f"EVALUATING: {name}")
    print("=" * 65)

    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")

    if not data.exists():
        raise FileNotFoundError(f"Dataset configuration not found: {data}")

    print(f"Weights: {weights}")
    print(f"Dataset: {data}")
    print(f"Device: {DEVICE}")

    model = YOLO(str(weights))

    results = model.val(
        data=str(data),
        split="test",
        imgsz=IMAGE_SIZE,
        conf=VALIDATION_CONFIDENCE,
        iou=VALIDATION_IOU,
        device=DEVICE,
        plots=True,
        verbose=True,
        project=str(EVALUATION_DIR),
        name=name.lower().replace(" ", "_").replace("-", "_"),
        exist_ok=True,
    )

    box = results.box

    summary = {
        "Model": name,
        "Precision": safe_float(box.mp),
        "Recall": safe_float(box.mr),
        "mAP50": safe_float(box.map50),
        "mAP50_95": safe_float(box.map),
        "Test Images": int(getattr(results, "seen", 0)),
        "Device": str(DEVICE),
        "Confidence Threshold": VALIDATION_CONFIDENCE,
        "IoU Threshold": VALIDATION_IOU,
        "Evaluation Directory": str(results.save_dir),
    }

    print("\nOVERALL RESULTS")

    for metric, value in summary.items():
        print(f"{metric}: {value}")

    # --------------------------------------------------------
    # PER-CLASS METRICS
    # --------------------------------------------------------

    class_results = []

    names = model.names
    class_indices = getattr(box, "ap_class_index", [])

    precision_values = getattr(box, "p", [])
    recall_values = getattr(box, "r", [])
    ap_values = getattr(box, "all_ap", [])

    for position, class_id in enumerate(class_indices):
        class_id = int(class_id)

        precision = (
            precision_values[position]
            if position < len(precision_values)
            else None
        )

        recall = (
            recall_values[position]
            if position < len(recall_values)
            else None
        )

        ap50 = None
        ap50_95 = None

        if len(ap_values) > position:
            ap_row = ap_values[position]

            if len(ap_row) > 0:
                ap50 = safe_float(ap_row[0])
                ap50_95 = safe_float(sum(ap_row) / len(ap_row))

        class_results.append({
            "Model": name,
            "Class ID": class_id,
            "Class Name": get_class_name(names, class_id),
            "Precision": safe_float(precision),
            "Recall": safe_float(recall),
            "mAP50": ap50,
            "mAP50_95": ap50_95,
        })

    print("\nPER-CLASS RESULTS")

    if class_results:
        for item in class_results:
            print(
                f'{item["Class Name"]}: '
                f'Precision={item["Precision"]}, '
                f'Recall={item["Recall"]}, '
                f'mAP50={item["mAP50"]}, '
                f'mAP50-95={item["mAP50_95"]}'
            )
    else:
        print("No per-class metric records were returned.")

    return summary, class_results


# ============================================================
# MAIN EVALUATION
# ============================================================

def main():
    print("=" * 65)
    print("INTELLISCAN AI - MODEL PERFORMANCE EVALUATION")
    print("=" * 65)

    print(f"PyTorch CUDA available: {torch.cuda.is_available()}")
    print(f"Evaluation device: {DEVICE}")

    overall_results = []
    all_class_results = []
    failed_models = []

    for model_info in MODELS:
        try:
            summary, class_results = evaluate_model(model_info)

            overall_results.append(summary)
            all_class_results.extend(class_results)

        except Exception as error:
            failed_models.append({
                "Model": model_info["name"],
                "Error": f"{type(error).__name__}: {error}",
            })

            print(f"\nERROR evaluating {model_info['name']}:")
            print(traceback.format_exc())

    # --------------------------------------------------------
    # SAVE OVERALL RESULTS
    # --------------------------------------------------------

    summary_path = EVALUATION_DIR / "overall_metrics.csv"

    if overall_results:
        with open(
            summary_path,
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=overall_results[0].keys(),
            )
            writer.writeheader()
            writer.writerows(overall_results)

    # --------------------------------------------------------
    # SAVE PER-CLASS RESULTS
    # --------------------------------------------------------

    class_path = EVALUATION_DIR / "class_metrics.csv"

    if all_class_results:
        with open(
            class_path,
            "w",
            newline="",
            encoding="utf-8-sig",
        ) as file:
            writer = csv.DictWriter(
                file,
                fieldnames=all_class_results[0].keys(),
            )
            writer.writeheader()
            writer.writerows(all_class_results)

    # --------------------------------------------------------
    # SAVE JSON REPORT
    # --------------------------------------------------------

    report = {
        "project": "IntelliScan AI",
        "evaluation_split": "test",
        "image_size": IMAGE_SIZE,
        "validation_confidence": VALIDATION_CONFIDENCE,
        "validation_iou": VALIDATION_IOU,
        "device": str(DEVICE),
        "overall_results": overall_results,
        "class_results": all_class_results,
        "failed_models": failed_models,
    }

    json_path = EVALUATION_DIR / "evaluation_report.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)

    print(f"Successful models: {len(overall_results)}")
    print(f"Failed models: {len(failed_models)}")

    print(f"\nOverall metrics: {summary_path}")
    print(f"Per-class metrics: {class_path}")
    print(f"JSON report: {json_path}")

    print(f"\nEvaluation plots and results: {EVALUATION_DIR}")

    if failed_models:
        print("\nMODELS WITH ERRORS:")
        for item in failed_models:
            print(f'{item["Model"]}: {item["Error"]}')


if __name__ == "__main__":
    main()
