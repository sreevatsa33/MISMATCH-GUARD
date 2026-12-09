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
OUTPUT = ROOT / "results" / "adaptive_attestation"
FIGURES = OUTPUT / "figures"

N_CLASSES = 10
BITS_PER_CLASS = 4
CHALLENGE_BUDGET = 5
TRIALS = 10000
SEEDS = [12345, 54321, 98765]
SNR_VALUES = [0, 2, 4, 6, 8, 10, 12]
DRIFT_LEVELS = [0, 2, 4, 6, 8, 10]
STRATEGIES = ["uncoded", "fixed_repetition_3", "channel_adaptive"]


def drift_mapping(severity):
    mapping = np.arange(N_CLASSES)

    if severity:
        mapping[:severity] = np.roll(mapping[:severity], 1)

    return mapping


def repetition_policy(snr_db):
    if snr_db <= 2:
        return 5
    if snr_db <= 8:
        return 3
    return 1


def transmit_labels(labels, snr_db, seed, repetitions):
    torch.manual_seed(seed)

    labels = np.asarray(labels, dtype=np.int64)
    shifts = np.arange(BITS_PER_CLASS - 1, -1, -1)

    bits = ((labels[:, None] >> shifts) & 1).astype(np.float32)
    repeated_bits = np.repeat(bits[:, None, :], repetitions, axis=1)

    symbols = (1.0 - 2.0 * repeated_bits).astype(np.complex64)
    x = torch.tensor(symbols, dtype=torch.complex64)

    awgn = AWGN(device="cpu")
    received = awgn(x, 10 ** (-snr_db / 10))

    decoded_bits = (received.real < 0).long()
    voted_bits = (decoded_bits.sum(dim=1) > repetitions // 2).long()
    voted_bits = voted_bits.cpu().numpy()

    return (voted_bits * (2 ** shifts)).sum(axis=1)


def wilson_interval(successes, total, z=1.96):
    if total == 0:
        return 0.0, 0.0

    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator

    margin = (
        z * np.sqrt(
            p * (1 - p) / total
            + z * z / (4 * total * total)
        ) / denominator
    )

    return max(0.0, centre - margin), min(1.0, centre + margin)


def run_condition(snr_db, drift, seed, strategy):
    rng = np.random.default_rng(seed)

    challenges = np.concatenate([
        rng.choice(N_CLASSES, size=CHALLENGE_BUDGET, replace=False)
        for _ in range(TRIALS)
    ])

    if strategy == "uncoded":
        repetitions = 1
    elif strategy == "fixed_repetition_3":
        repetitions = 3
    elif strategy == "channel_adaptive":
        repetitions = repetition_policy(snr_db)
    else:
        raise ValueError("Unknown strategy")

    received_challenges = transmit_labels(
        challenges,
        snr_db,
        seed + 1,
        repetitions
    )

    mapping = drift_mapping(drift)

    responses = np.full(len(challenges), 15, dtype=np.int64)
    valid = received_challenges < N_CLASSES
    responses[valid] = mapping[received_challenges[valid]]

    received_responses = transmit_labels(
        responses,
        snr_db,
        seed + 2,
        repetitions
    )

    mismatches = received_responses != challenges

    trial_alarms = mismatches.reshape(
        TRIALS,
        CHALLENGE_BUDGET
    ).any(axis=1)

    alarm_count = int(trial_alarms.sum())
    low, high = wilson_interval(alarm_count, TRIALS)

    return {
        "strategy": strategy,
        "control_snr_db": snr_db,
        "drift_severity": drift,
        "seed": seed,
        "repetitions_per_label": repetitions,
        "trials": TRIALS,
        "challenge_budget": CHALLENGE_BUDGET,
        "alarm_rate": alarm_count / TRIALS,
        "alarm_ci_low": low,
        "alarm_ci_high": high,
        "false_positive_rate": alarm_count / TRIALS if drift == 0 else np.nan,
        "detection_rate": alarm_count / TRIALS if drift > 0 else np.nan,
        "control_label_transmissions_per_trial": 2 * CHALLENGE_BUDGET * repetitions,
        "control_bpsk_symbols_per_trial": 2 * CHALLENGE_BUDGET * BITS_PER_CLASS * repetitions
    }


def make_summary(raw):
    rows = []

    grouping = ["strategy", "control_snr_db", "drift_severity"]

    for keys, group in raw.groupby(grouping):
        strategy, snr, drift = keys
        alarms = int(round(group["alarm_rate"].sum() * TRIALS))
        total = len(group) * TRIALS

        low, high = wilson_interval(alarms, total)

        rows.append({
            "strategy": strategy,
            "control_snr_db": snr,
            "drift_severity": drift,
            "trials": total,
            "alarm_rate": alarms / total,
            "ci_low": low,
            "ci_high": high,
            "false_positive_rate": alarms / total if drift == 0 else np.nan,
            "detection_rate": alarms / total if drift > 0 else np.nan,
            "repetitions_per_label": int(group["repetitions_per_label"].iloc[0]),
            "control_label_transmissions_per_trial": int(
                group["control_label_transmissions_per_trial"].iloc[0]
            ),
            "control_bpsk_symbols_per_trial": int(
                group["control_bpsk_symbols_per_trial"].iloc[0]
            )
        })

    return pd.DataFrame(rows)


def plot_detection(summary):
    subset = summary[summary["drift_severity"] == 2]

    fig, ax = plt.subplots(figsize=(10, 6))

    for strategy in STRATEGIES:
        data = subset[subset["strategy"] == strategy].sort_values("control_snr_db")
        ax.plot(
            data["control_snr_db"],
            data["detection_rate"],
            marker="o",
            label=strategy
        )

    ax.set_title("Attestation Detection: Drift Severity 2")
    ax.set_xlabel("Control-channel SNR (dB)")
    ax.set_ylabel("Detection rate")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "adaptive_detection.png", dpi=180)
    plt.close(fig)


def plot_false_positives(summary):
    subset = summary[summary["drift_severity"] == 0]

    fig, ax = plt.subplots(figsize=(10, 6))

    for strategy in STRATEGIES:
        data = subset[subset["strategy"] == strategy].sort_values("control_snr_db")
        ax.plot(
            data["control_snr_db"],
            data["false_positive_rate"],
            marker="o",
            label=strategy
        )

    ax.set_title("Healthy Receiver False-Positive Rate")
    ax.set_xlabel("Control-channel SNR (dB)")
    ax.set_ylabel("False-positive rate")
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "adaptive_false_positives.png", dpi=180)
    plt.close(fig)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    rows = []
    total = len(SNR_VALUES) * len(DRIFT_LEVELS) * len(SEEDS) * len(STRATEGIES)
    completed = 0

    for snr in SNR_VALUES:
        for drift in DRIFT_LEVELS:
            for seed in SEEDS:
                for strategy in STRATEGIES:
                    completed += 1
                    print(
                        f"[{completed}/{total}] "
                        f"SNR={snr} dB, drift={drift}, "
                        f"seed={seed}, strategy={strategy}",
                        flush=True
                    )

                    rows.append(
                        run_condition(snr, drift, seed, strategy)
                    )

    raw = pd.DataFrame(rows)
    summary = make_summary(raw)

    raw.to_csv(OUTPUT / "adaptive_attestation_seed_results.csv", index=False)
    summary.to_csv(OUTPUT / "adaptive_attestation_summary.csv", index=False)

    plot_detection(summary)
    plot_false_positives(summary)

    config = {
        "experiment": "MISMATCH//GUARD channel-adaptive attestation",
        "snr_values_db": SNR_VALUES,
        "drift_levels": DRIFT_LEVELS,
        "seeds": SEEDS,
        "trials_per_seed_condition": TRIALS,
        "challenge_budget": CHALLENGE_BUDGET,
        "strategies": STRATEGIES,
        "adaptive_repetition_policy": {
            "snr_le_2_db": 5,
            "snr_4_to_8_db": 3,
            "snr_ge_10_db": 1
        },
        "channel": "Sionna AWGN",
        "channel_quality_input": "Known simulated SNR (oracle)",
        "limitations": [
            "No learned semantic encoder or decoder",
            "No imperfect SNR estimation in this experiment",
            "No retransmission protocol or MAC scheduling",
            "Repetition coding is a simplified reliability mechanism",
            "Latency is represented by transmitted-symbol overhead, not measured wall-clock delay",
            "Results do not establish performance in a deployed 6G network"
        ]
    }

    with open(OUTPUT / "adaptive_attestation_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print("\nExperiment completed.")
    print("Results:", OUTPUT)
    print("\nDetection at drift severity 2:")
    print(
        summary[summary["drift_severity"] == 2][
            [
                "strategy",
                "control_snr_db",
                "detection_rate",
                "ci_low",
                "ci_high",
                "control_bpsk_symbols_per_trial"
            ]
        ].to_string(index=False)
    )

    print("\nHealthy receiver false-positive rates:")
    print(
        summary[summary["drift_severity"] == 0][
            [
                "strategy",
                "control_snr_db",
                "false_positive_rate",
                "ci_low",
                "ci_high",
                "control_bpsk_symbols_per_trial"
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
