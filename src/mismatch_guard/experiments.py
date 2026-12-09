import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .semantic import SemanticEncoder, SemanticReceiver
from .drift import apply_decoder_drift
from .metrics import evaluate_detection


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def run_experiment():
    n_classes = 10
    trials = 500
    challenge_counts = [1, 2, 3, 5, 8, 10]
    drift_severities = [2, 4, 6, 8, 10]

    encoder = SemanticEncoder(n_classes)
    receiver = SemanticReceiver(n_classes)

    rows = []

    for challenge_count in challenge_counts:
        receiver.reset()

        false_alarm = evaluate_detection(
            encoder,
            receiver,
            challenge_count,
            trials=trials,
            seed=1000 + challenge_count
        )

        rows.append({
            "challenge_count": challenge_count,
            "drift_severity": 0,
            "detection_rate": 0.0,
            "false_alarm_rate": false_alarm["detection_rate"],
            "mean_mismatch_rate": 0.0,
            "trials": trials
        })

        for severity in drift_severities:
            receiver.reset()
            apply_decoder_drift(receiver, severity)

            metrics = evaluate_detection(
                encoder,
                receiver,
                challenge_count,
                trials=trials,
                seed=10000 + severity * 100 + challenge_count
            )

            rows.append({
                "challenge_count": challenge_count,
                "drift_severity": severity,
                "detection_rate": metrics["detection_rate"],
                "false_alarm_rate": false_alarm["detection_rate"],
                "mean_mismatch_rate": metrics["mean_mismatch_rate"],
                "trials": trials
            })

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(rows)
    output_csv = RESULTS / "decoder_attestation_baseline.csv"
    dataframe.to_csv(output_csv, index=False)

    plt.figure(figsize=(10, 6))

    for severity in drift_severities:
        subset = dataframe[dataframe["drift_severity"] == severity]
        plt.plot(
            subset["challenge_count"],
            subset["detection_rate"],
            marker="o",
            label=f"{severity} affected classes"
        )

    plt.xlabel("Number of diagnostic challenges")
    plt.ylabel("Detection probability")
    plt.title("Decoder Drift Detection vs Challenge Budget")
    plt.ylim(-0.05, 1.05)
    plt.xticks(challenge_counts)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    output_plot = FIGURES / "detection_vs_challenge_budget.png"
    plt.savefig(output_plot, dpi=200)
    plt.close()

    summary = {
        "experiment": "Silent Decoder Drift",
        "n_classes": n_classes,
        "trials_per_setting": trials,
        "channel": "error-free",
        "drift_model": "cyclic permutation of decoder labels",
        "attestation": "random unique class challenges",
        "mismatch_tolerance": 0,
        "csv": str(output_csv.relative_to(ROOT)),
        "plot": str(output_plot.relative_to(ROOT))
    }

    with open(RESULTS / "experiment_config.json", "w") as file:
        json.dump(summary, file, indent=2)

    print(dataframe.to_string(index=False))
    print(f"\nSaved results: {output_csv}")
    print(f"Saved plot: {output_plot}")


if __name__ == "__main__":
    run_experiment()
