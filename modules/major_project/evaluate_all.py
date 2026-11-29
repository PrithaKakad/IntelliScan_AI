
from pathlib import Path
import csv
import matplotlib.pyplot as plt
from ultralytics import YOLO

ROOT = Path(r"C:\Users\hp\Downloads\MajorProject2")

EVALUATIONS = [
    {
        "category": "Visible",
        "model": ROOT / "runs/detect/train-3/weights/best.pt",
        "data": ROOT / "dataset/visible_phone.yolov8/data.yaml",
    },
    {
        "category": "Concealed",
        "model": ROOT / "runs/concealed_training_gpu/yolov8n_30ep/weights/best.pt",
        "data": ROOT / "dataset/concealed_phone.yolov8/data_gpu.yaml",
    },
]

def main():
    results = []

    for item in EVALUATIONS:
        category = item["category"]
        print(f"\nEvaluating {category} phone model...")

        if not item["model"].is_file():
            print(f"Model not found: {item['model']}")
            continue

        if not item["data"].is_file():
            print(f"Dataset YAML not found: {item['data']}")
            continue

        model = YOLO(str(item["model"]))

        metrics = model.val(
            data=str(item["data"]),
            device=0,
            workers=0,
            plots=True,
            project=str(ROOT / "evaluation_runs"),
            name=category.lower(),
            exist_ok=True,
        )

        p = float(metrics.box.mp)
        r = float(metrics.box.mr)
        f1 = 2 * p * r / (p + r) if p + r else 0.0

        row = {
            "Category": category,
            "Precision": p,
            "Recall": r,
            "F1-score": f1,
            "mAP@50": float(metrics.box.map50),
            "mAP@50-95": float(metrics.box.map),
        }
        results.append(row)

        for name, value in row.items():
            print(f"{name}: {value}" if isinstance(value, str)
                  else f"{name}: {value:.4f}")

    if not results:
        print("No results. Check the model and dataset paths.")
        return

    with (ROOT / "evaluation_results.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    graph_dir = ROOT / "evaluation_graphs"
    graph_dir.mkdir(exist_ok=True)

    metrics_to_plot = [
        "Precision", "Recall", "F1-score", "mAP@50", "mAP@50-95"
    ]

    # Create one comparison graph for each metric.
    for metric in metrics_to_plot:
        categories = [row["Category"] for row in results]
        values = [row[metric] for row in results]

        fig, ax = plt.subplots(figsize=(7, 4.5))
        bars = ax.bar(categories, values)
        ax.set_title(f"{metric}: Visible vs Concealed")
        ax.set_ylabel("Score (0 to 1)")
        ax.set_ylim(0, 1)
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()

        filename = metric.lower().replace("@", "_").replace("-", "_") + ".png"
        fig.savefig(graph_dir / filename, dpi=200)
        plt.close(fig)

    # Create a combined graph containing all five metrics.
    x = list(range(len(metrics_to_plot)))
    width = 0.8 / len(results)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i, row in enumerate(results):
        positions = [v - 0.4 + width / 2 + i * width for v in x]
        bars = ax.bar(
            positions,
            [row[m] for m in metrics_to_plot],
            width,
            label=row["Category"],
        )
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(metrics_to_plot, rotation=15, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score (0 to 1)")
    ax.set_title("Visible vs Concealed Phone Metrics")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(graph_dir / "all_metrics_comparison.png", dpi=200)
    plt.close(fig)

    print("\nEvaluation completed.")
    print(f"Metrics CSV: {ROOT / 'evaluation_results.csv'}")
    print(f"Graphs folder: {graph_dir}")
    print(f"YOLO validation plots: {ROOT / 'evaluation_runs'}")

if __name__ == "__main__":
    main()
