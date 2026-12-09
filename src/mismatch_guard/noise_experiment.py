
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .semantic import SemanticEncoder, SemanticReceiver
from .drift import apply_decoder_drift
from .attestation import run_attestation
from .channel import SymbolSubstitutionChannel


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


def evaluate_scenario(
    error_probability,
    drift_severity,
    trials=500,
    challenge_count=5,
    messages_per_trial=200
):
    encoder = SemanticEncoder(10)
    receiver = SemanticReceiver(10)
    rng = np.random.default_rng(
        42000 + int(error_probability * 1000) + drift_severity
    )

    if drift_severity:
        apply_decoder_drift(receiver, drift_severity)

    task_errors = []
    attestation_detections = []
    channel_error_rates = []

    for trial in range(trials):
        channel = SymbolSubstitutionChannel(
            error_probability,
            seed=trial + drift_severity * 10000
        )

        labels = rng.integers(0, 10, size=messages_per_trial)
        transmitted = encoder.encode(labels)
        received, corrupted = channel.transmit(transmitted)
        decoded = receiver.decode(received)

        task_errors.append(np.mean(decoded != labels))
        channel_error_rates.append(np.mean(corrupted))

        attestation = run_attestation(
            encoder,
            receiver,
            challenge_count,
            rng=rng
        )

        attestation_detections.append(int(attestation.detected))

    return {
        "channel_error_probability": error_probability,
        "drift_severity": drift_severity,
        "task_error_rate": float(np.mean(task_errors)),
        "measured_channel_error_rate": float(np.mean(channel_error_rates)),
        "attestation_detection_rate": float(np.mean(attestation_detections)),
        "trials": trials,
        "challenge_count": challenge_count
    }


def run_experiment():
    channel_rates = [0.0, 0.01, 0.05, 0.10, 0.20]
    drift_levels = [0, 2, 4, 6, 8, 10]

    rows = []

    for drift in drift_levels:
        for channel_rate in channel_rates:
            result = evaluate_scenario(
                error_probability=channel_rate,
                drift_severity=drift
            )
            rows.append(result)

    dataframe = pd.DataFrame(rows)

    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    dataframe.to_csv(
        RESULTS / "channel_drift_experiment.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for drift in drift_levels:
        subset = dataframe[dataframe["drift_severity"] == drift]
        axes[0].plot(
            subset["channel_error_probability"],
            subset["task_error_rate"],
            marker="o",
            label=f"Drift severity {drift}"
        )

        axes[1].plot(
            subset["channel_error_probability"],
            subset["attestation_detection_rate"],
            marker="o",
            label=f"Drift severity {drift}"
        )

    axes[0].set_title("Application Task Error Rate")
    axes[0].set_xlabel("Channel Error Probability")
    axes[0].set_ylabel("Task Error Rate")

    axes[1].set_title("Protected Attestation Detection")
    axes[1].set_xlabel("Channel Error Probability")
    axes[1].set_ylabel("Detection Probability")
    axes[1].set_ylim(-0.05, 1.05)

    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()

    fig.tight_layout()
    fig.savefig(
        FIGURES / "channel_vs_decoder_drift.png",
        dpi=200
    )
    plt.close(fig)

    config = {
        "experiment": "Channel Corruption vs Decoder Drift",
        "n_classes": 10,
        "trials_per_setting": 500,
        "messages_per_trial": 200,
        "challenge_count": 5,
        "attestation_channel": "protected and error-free",
        "data_channel": "independent symbol substitution"
    }

    with open(RESULTS / "noise_experiment_config.json", "w") as file:
        json.dump(config, file, indent=2)

    print(dataframe.to_string(index=False))
    print("\nSaved results to results/channel_drift_experiment.csv")
    print("Saved plot to results/figures/channel_vs_decoder_drift.png")


if __name__ == "__main__":
    run_experiment()
