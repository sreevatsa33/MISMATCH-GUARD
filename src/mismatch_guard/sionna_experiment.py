
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sionna.phy.channel import AWGN


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

DEVICE = "cpu"
N_CLASSES = 10
BITS_PER_CLASS = 4
SNR_VALUES = [0, 2, 4, 6, 8, 10, 12]
DRIFT_LEVELS = [0, 2, 4, 6, 8, 10]
TRIALS = 200
MESSAGES_PER_TRIAL = 512
CHALLENGE_COUNT = 5


def create_drift_mapping(severity):
    mapping = np.arange(N_CLASSES)

    if severity > 0:
        mapping[:severity] = np.roll(mapping[:severity], 1)

    return mapping


def encode_labels(labels):
    shifts = torch.arange(
        BITS_PER_CLASS - 1,
        -1,
        -1,
        device=labels.device
    )

    bits = (labels[:, None] >> shifts) & 1
    return bits.float()


def decode_bits(bits):
    shifts = torch.arange(
        BITS_PER_CLASS - 1,
        -1,
        -1,
        device=bits.device
    )

    return (bits.long() * (2 ** shifts)).sum(dim=1)


def evaluate_configuration(snr_db, drift_severity, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    total_messages = TRIALS * MESSAGES_PER_TRIAL

    labels = torch.randint(
        0,
        N_CLASSES,
        (total_messages,),
        device=DEVICE
    )

    transmitted_bits = encode_labels(labels)
    symbols = (1.0 - 2.0 * transmitted_bits).to(torch.complex64)

    noise_variance = 10 ** (-snr_db / 10)

    channel = AWGN(device=DEVICE)
    received = channel(symbols, noise_variance)

    recovered_bits = (received.real < 0).long()
    decoded_labels = decode_bits(recovered_bits)

    mapping = torch.tensor(
        create_drift_mapping(drift_severity),
        dtype=torch.long,
        device=DEVICE
    )

    predictions = torch.full_like(decoded_labels, -1)
    valid = decoded_labels < N_CLASSES
    predictions[valid] = mapping[decoded_labels[valid]]

    bit_error_rate = (
        recovered_bits != transmitted_bits.long()
    ).float().mean().item()

    symbol_error_rate = (
        decoded_labels != labels
    ).float().mean().item()

    semantic_error_rate = (
        predictions != labels
    ).float().mean().item()

    detection_results = []

    for _ in range(TRIALS):
        challenges = rng.choice(
            N_CLASSES,
            size=CHALLENGE_COUNT,
            replace=False
        )

        responses = mapping.cpu().numpy()[challenges]
        detection_results.append(
            int(np.any(responses != challenges))
        )

    return {
        "snr_db": snr_db,
        "drift_severity": drift_severity,
        "bit_error_rate": bit_error_rate,
        "symbol_error_rate": symbol_error_rate,
        "semantic_error_rate": semantic_error_rate,
        "attestation_detection_rate": float(
            np.mean(detection_results)
        ),
        "trials": TRIALS,
        "messages_per_trial": MESSAGES_PER_TRIAL,
        "challenge_count": CHALLENGE_COUNT
    }


def run_experiment():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    rows = []

    for drift in DRIFT_LEVELS:
        for snr in SNR_VALUES:
            seed = 42000 + drift * 100 + snr

            result = evaluate_configuration(
                snr_db=snr,
                drift_severity=drift,
                seed=seed
            )

            rows.append(result)
            print(result)

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS / "sionna_awgn_semantic_results.csv",
        index=False
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for drift in DRIFT_LEVELS:
        subset = df[df["drift_severity"] == drift]

        axes[0].plot(
            subset["snr_db"],
            subset["semantic_error_rate"],
            marker="o",
            label=f"Drift {drift}"
        )

        axes[1].plot(
            subset["snr_db"],
            subset["bit_error_rate"],
            marker="o",
            label=f"Drift {drift}"
        )

    axes[0].set_title("Semantic Task Error vs SNR")
    axes[0].set_xlabel("Eb/N0 (dB)")
    axes[0].set_ylabel("Semantic Error Rate")

    axes[1].set_title("BPSK Bit Error Rate vs SNR")
    axes[1].set_xlabel("Eb/N0 (dB)")
    axes[1].set_ylabel("Bit Error Rate")

    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES / "sionna_awgn_semantic_performance.png",
        dpi=200
    )

    plt.close(fig)

    config = {
        "framework": "NVIDIA Sionna",
        "sionna_version": "2.2.1",
        "channel": "AWGN",
        "modulation": "BPSK",
        "semantic_classes": N_CLASSES,
        "bits_per_class": BITS_PER_CLASS,
        "snr_db": SNR_VALUES,
        "drift_levels": DRIFT_LEVELS,
        "trials": TRIALS,
        "messages_per_trial": MESSAGES_PER_TRIAL,
        "attestation_channel": "Idealized protected control channel",
        "execution_device": DEVICE
    }

    with open(
        RESULTS / "sionna_awgn_config.json",
        "w"
    ) as file:
        json.dump(config, file, indent=2)

    print("\n--- SIONNA EXPERIMENT SUMMARY ---")
    print(df.to_string(index=False))
    print("\nSaved CSV and figures.")


if __name__ == "__main__":
    run_experiment()
