import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mismatch_guard.mnist_data import load_mnist
from src.mismatch_guard.mnist_task_head import MNISTTaskHead


SEEDS = [12345, 54321, 98765]
DRIFT_STDS = [0.01, 0.025, 0.05, 0.1]
DRIFT_LEVELS = [0, 1, 2, 4, 8, 16]
BATCH_SIZE = 512


def evaluate_model(task_head, images, labels, reference_predictions=None):
    predictions = []

    with torch.no_grad():
        for start in range(0, len(images), BATCH_SIZE):
            batch = torch.from_numpy(
                images[start:start + BATCH_SIZE].astype(np.float32) / 255.0
            ).reshape(-1, 784)

            logits = task_head.model(batch)
            predictions.append(logits.argmax(dim=1).cpu().numpy())

    predictions = np.concatenate(predictions)

    result = {
        "accuracy": float(np.mean(predictions == labels)),
        "predictions": predictions,
    }

    if reference_predictions is not None:
        result["disagreement_rate"] = float(
            np.mean(predictions != reference_predictions)
        )

    return result


def main():
    _, _, test_images, test_labels = load_mnist()

    rows = []

    for seed in SEEDS:
        reference = MNISTTaskHead(seed=seed)
        reference_result = evaluate_model(
            reference,
            test_images,
            test_labels,
        )
        reference_predictions = reference_result["predictions"]

        for noise_std in DRIFT_STDS:
            receiver = MNISTTaskHead(seed=seed)
            current_step = 0

            for target_step in DRIFT_LEVELS:
                while current_step < target_step:
                    receiver.advance_drift(noise_std)
                    current_step += 1

                receiver_result = evaluate_model(
                    receiver,
                    test_images,
                    test_labels,
                    reference_predictions,
                )

                row = {
                    "seed": seed,
                    "drift_increment_std": noise_std,
                    "drift_steps": current_step,
                    "drift_magnitude": receiver.drift_magnitude,
                    "reference_accuracy": reference_result["accuracy"],
                    "receiver_accuracy": receiver_result["accuracy"],
                    "reference_receiver_disagreement": receiver_result["disagreement_rate"],
                    "test_samples": len(test_images),
                }

                rows.append(row)

                print(
                    f"Seed={seed} | "
                    f"Std={noise_std:.3f} | "
                    f"Steps={current_step:2d} | "
                    f"Magnitude={row['drift_magnitude']:.4f} | "
                    f"Accuracy={row['receiver_accuracy']:.4%} | "
                    f"Disagreement={row['reference_receiver_disagreement']:.4%}"
                )

    output_dir = ROOT / "results" / "mnist_stochastic_drift"
    output_dir.mkdir(parents=True, exist_ok=True)

    seed_path = output_dir / "mnist_drift_seed_results.csv"
    summary_path = output_dir / "mnist_drift_summary.csv"
    config_path = output_dir / "mnist_drift_config.json"

    with seed_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    grouped = {}

    for row in rows:
        key = (row["drift_increment_std"], row["drift_steps"])
        grouped.setdefault(key, []).append(row)

    summary_rows = []

    for (noise_std, steps), group in sorted(grouped.items()):
        summary = {
            "drift_increment_std": noise_std,
            "drift_steps": steps,
            "mean_drift_magnitude": float(np.mean([
                row["drift_magnitude"] for row in group
            ])),
            "std_drift_magnitude": float(np.std([
                row["drift_magnitude"] for row in group
            ], ddof=1)),
            "mean_receiver_accuracy": float(np.mean([
                row["receiver_accuracy"] for row in group
            ])),
            "std_receiver_accuracy": float(np.std([
                row["receiver_accuracy"] for row in group
            ], ddof=1)),
            "mean_disagreement": float(np.mean([
                row["reference_receiver_disagreement"] for row in group
            ])),
            "std_disagreement": float(np.std([
                row["reference_receiver_disagreement"] for row in group
            ], ddof=1)),
            "seeds": len(group),
            "test_samples_per_seed": len(test_images),
        }

        summary_rows.append(summary)

        print(
            f"SUMMARY | Std={noise_std:.3f} | Steps={steps:2d} | "
            f"Accuracy={summary['mean_receiver_accuracy']:.4%} "
            f"+/- {summary['std_receiver_accuracy']:.4%} | "
            f"Disagreement={summary['mean_disagreement']:.4%} "
            f"+/- {summary['std_disagreement']:.4%}"
        )

    with summary_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)

    config = {
        "experiment": "Multi-seed MNIST stochastic receiver drift calibration",
        "seeds": SEEDS,
        "drift_increment_stds": DRIFT_STDS,
        "drift_steps": DRIFT_LEVELS,
        "batch_size": BATCH_SIZE,
        "test_samples": len(test_images),
        "drift_model": "Independent Gaussian random-walk perturbations to final classifier layer weights and bias",
        "reference": "Unmodified classifier loaded from the same checkpoint",
        "comparison": "Receiver predictions compared against clean reference predictions",
        "channel": "Not included",
        "limitations": [
            "Synthetic parameter drift",
            "Three random seeds",
            "No wireless channel",
            "No CRC or attestation protocol",
        ],
    }

    config_path.write_text(json.dumps(config, indent=2))

    print(f"\nSeed results: {seed_path}")
    print(f"Summary: {summary_path}")
    print(f"Configuration: {config_path}")


if __name__ == "__main__":
    main()
