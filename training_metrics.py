import json
from pathlib import Path
from typing import Any, Dict, List, Optional


REPORT_PATH = Path(__file__).resolve().parent / "backend" / "custom_phi_model" / "training_report.json"


def load_report(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Training report not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def format_ratio(value: float, total: float) -> str:
    if total == 0:
        return "0.00%"
    return f"{value / total * 100:.2f}%"


def summarize_report(report: Dict[str, Any]) -> None:
    train = report.get("train_metrics", {})
    eval_ = report.get("eval_metrics", {})
    classification = report.get("classification_report", {})

    print("CUSTOM PHI MODEL TRAINING SUMMARY")
    print("================================")
    print(f"Base model        : {report.get('base_model', 'unknown')}")
    print(f"Epochs            : {report.get('epochs', 'unknown')}")
    print(f"Train sentences   : {report.get('train_sentences', 'unknown')}")
    print(f"Eval sentences    : {report.get('eval_sentences', 'unknown')}")
    print(f"Total labels      : {report.get('total_labels', 'unknown')}")
    print()

    print("TRAINING METRICS")
    print("----------------")
    print(f"Train loss        : {train.get('train_loss', 0):.4f}")
    print(f"Train runtime     : {train.get('train_runtime', 0):.2f}s")
    print(f"Samples / second  : {train.get('train_samples_per_second', 0):.2f}")
    print(f"Steps / second    : {train.get('train_steps_per_second', 0):.2f}")
    print(f"Final epoch       : {train.get('epoch', 0):.0f}")
    print()

    print("EVALUATION METRICS")
    print("------------------")
    print(f"Eval loss         : {eval_.get('eval_loss', 0):.4f}")
    print(f"Eval precision    : {eval_.get('eval_precision', 0):.4f}")
    print(f"Eval recall       : {eval_.get('eval_recall', 0):.4f}")
    print(f"Eval f1           : {eval_.get('eval_f1', 0):.4f}")
    print(f"Eval accuracy     : {eval_.get('eval_accuracy', 0):.4f}")
    print(f"Eval runtime      : {eval_.get('eval_runtime', 0):.2f}s")
    print(f"Eval samples/sec  : {eval_.get('eval_samples_per_second', 0):.2f}")
    print(f"Eval steps/sec    : {eval_.get('eval_steps_per_second', 0):.2f}")
    print()

    if classification:
        print("CLASSIFICATION REPORT")
        print("---------------------")
        summary = classification.get("weighted avg") or classification.get("macro avg")
        if summary:
            print(f"Weighted precision: {summary.get('precision', 0):.4f}")
            print(f"Weighted recall   : {summary.get('recall', 0):.4f}")
            print(f"Weighted f1       : {summary.get('f1-score', 0):.4f}")
            print(f"Support total     : {summary.get('support', 0):.0f}")
        else:
            print("No classification summary available.")
        print()

        print("Top label performance")
        print("---------------------")
        per_label = sorted(
            (
                (label, metrics)
                for label, metrics in classification.items()
                if isinstance(metrics, dict) and label not in {"macro avg", "weighted avg"}
            ),
            key=lambda item: float(item[1].get("f1-score", 0)),
            reverse=True,
        )

        best = per_label[:5]
        worst = [item for item in per_label if item[0] != "O"][-5:]

        if best:
            print("Best F1 labels")
            for label, metrics in best:
                print(
                    f"  {label:16} "
                    f"F1={metrics.get('f1-score', 0):.4f} "
                    f"P={metrics.get('precision', 0):.4f} "
                    f"R={metrics.get('recall', 0):.4f} "
                    f"S={metrics.get('support', 0):.0f}"
                )
            print()

        if worst:
            print("Lowest F1 labels")
            for label, metrics in worst:
                print(
                    f"  {label:16} "
                    f"F1={metrics.get('f1-score', 0):.4f} "
                    f"P={metrics.get('precision', 0):.4f} "
                    f"R={metrics.get('recall', 0):.4f} "
                    f"S={metrics.get('support', 0):.0f}"
                )
            print()

    print("SUMMARY")
    print("-------")
    print(f"Model directory    : {REPORT_PATH.parent}")


def main(report_path: Optional[Path] = None) -> None:
    path = report_path or REPORT_PATH
    report = load_report(path)
    summarize_report(report)


if __name__ == "__main__":
    main()
