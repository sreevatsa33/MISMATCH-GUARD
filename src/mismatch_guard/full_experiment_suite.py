
import hashlib
import hmac
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sionna.phy.channel import AWGN, RayleighBlockFading


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

DEVICE = "cpu"
N_CLASSES = 10
BITS_PER_CLASS = 4

SNR_VALUES = [0, 2, 4, 6, 8, 10, 12]
DRIFT_LEVELS = [0, 2, 4, 6, 8, 10]
CHALLENGE_BUDGETS = [1, 2, 3, 5, 8, 10]

FRAMES = 80
FRAME_SIZE = 128
ATTESTATION_TRIALS = 500
CHALLENGES_PER_TRIAL = 5

SEED = 20261209


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)

def encode_labels(labels):
    labels = labels.reshape(-1).long()
    shifts = torch.arange(
        BITS_PER_CLASS - 1,
        -1,
        -1,
        device=labels.device
    )
    return ((labels[:, None] >> shifts) & 1).float()


def decode_bits(bits):
    bits = bits.reshape(-1, BITS_PER_CLASS).long()

    shifts = torch.arange(
        BITS_PER_CLASS - 1,
        -1,
        -1,
        device=bits.device
    )

    weights = 2 ** shifts

    return torch.sum(
        bits * weights[None, :],
        dim=1
    )



def modulate(labels):
    bits = encode_labels(labels)
    return (1.0 - 2.0 * bits).to(torch.complex64)


def demodulate(received):
    received = received.reshape(-1, BITS_PER_CLASS)
    bits = (received.real < 0).long()
    labels = decode_bits(bits)

    return labels, bits

def drift_mapping(severity):
    mapping = np.arange(N_CLASSES)

    if severity > 0:
        mapping[:severity] = np.roll(
            mapping[:severity],
            1
        )

    return mapping


def apply_drift(labels, severity):
    mapping = torch.tensor(
        drift_mapping(severity),
        dtype=torch.long,
        device=DEVICE
    )

    output = torch.full_like(labels, -1)
    valid = labels < N_CLASSES
    output[valid] = mapping[labels[valid]]

    return output


def get_rayleigh_coefficients(frames, seed):
    torch.manual_seed(seed)

    fading = RayleighBlockFading(
        num_rx=1,
        num_rx_ant=1,
        num_tx=1,
        num_tx_ant=1,
        device=DEVICE
    )

    coefficients, delays = fading(
        frames,
        1,
        1e6
    )

    return coefficients.reshape(frames, -1)[:, 0]


def wilson_interval(successes, total, z=1.96):
    if total == 0:
        return 0.0, 0.0

    p = successes / total
    denominator = 1 + z * z / total

    centre = (
        p + z * z / (2 * total)
    ) / denominator

    margin = (
        z
        * np.sqrt(
            p * (1 - p) / total
            + z * z / (4 * total * total)
        )
        / denominator
    )

    return (
        max(0.0, centre - margin),
        min(1.0, centre + margin)
    )


def run_link_experiment(channel_name, snr_db, drift, seed):
    set_seed(seed)

    total = FRAMES * FRAME_SIZE

    labels = torch.randint(
        0,
        N_CLASSES,
        (total,),
        device=DEVICE
    )

    transmitted = modulate(labels)
    noise_variance = 10 ** (-snr_db / 10)
    awgn = AWGN(device=DEVICE)

    if channel_name == "AWGN":
        received = awgn(
            transmitted,
            noise_variance
        )

        equalized = received

    elif channel_name == "Rayleigh":
        frame_h = get_rayleigh_coefficients(
            FRAMES,
            seed + 1
        )

        h = frame_h.repeat_interleave(FRAME_SIZE)

        faded = h[:, None] * transmitted

        received = awgn(
            faded,
            noise_variance
        )

        equalized = received / h[:, None]

    else:
        raise ValueError("Unknown channel")

    decoded, recovered_bits = demodulate(equalized)
    original_bits = encode_labels(labels).long()

    predictions = apply_drift(
        decoded,
        drift
    )

    bit_errors = (
        recovered_bits != original_bits
    ).sum().item()

    symbol_errors = (
        decoded != labels
    ).sum().item()

    semantic_errors = (
        predictions != labels
    ).sum().item()

    return {
        "channel": channel_name,
        "snr_db": snr_db,
        "drift_severity": drift,
        "bit_error_rate": bit_errors / (total * BITS_PER_CLASS),
        "symbol_error_rate": symbol_errors / total,
        "semantic_error_rate": semantic_errors / total,
        "application_messages": total
    }


def run_rayleigh_estimation_experiment(snr_db, seed):
    set_seed(seed)

    total = FRAMES * FRAME_SIZE

    labels = torch.randint(
        0,
        N_CLASSES,
        (total,),
        device=DEVICE
    )

    transmitted = modulate(labels)
    noise_variance = 10 ** (-snr_db / 10)

    frame_h = get_rayleigh_coefficients(
        FRAMES,
        seed + 1
    )

    h = frame_h.repeat_interleave(FRAME_SIZE)

    awgn = AWGN(device=DEVICE)

    received = awgn(
        h[:, None] * transmitted,
        noise_variance
    )

    perfect_equalized = received / h[:, None]

    pilot = torch.ones(
        FRAMES,
        dtype=torch.complex64,
        device=DEVICE
    )

    received_pilot = awgn(
        frame_h * pilot,
        noise_variance
    )

    estimated_h = received_pilot / pilot
    estimated_h = estimated_h.repeat_interleave(FRAME_SIZE)

    estimated_equalized = (
        received / estimated_h[:, None]
    )

    perfect_decoded, perfect_bits = demodulate(
        perfect_equalized
    )

    estimated_decoded, estimated_bits = demodulate(
        estimated_equalized
    )

    original_bits = encode_labels(labels).long()

    return {
        "snr_db": snr_db,
        "perfect_csi_ber": (
            perfect_bits != original_bits
        ).float().mean().item(),
        "estimated_csi_ber": (
            estimated_bits != original_bits
        ).float().mean().item(),
        "perfect_csi_symbol_error": (
            perfect_decoded != labels
        ).float().mean().item(),
        "estimated_csi_symbol_error": (
            estimated_decoded != labels
        ).float().mean().item(),
        "pilot_symbols_per_frame": 1,
        "frames": FRAMES,
        "application_messages": total
    }


def transmit_control_labels(labels, snr_db, seed):
    torch.manual_seed(seed)

    labels = np.asarray(
        labels,
        dtype=np.int64
    )

    shifts = np.arange(
        BITS_PER_CLASS - 1,
        -1,
        -1
    )

    bits = (
        (labels[:, None] >> shifts) & 1
    ).astype(np.float32)

    symbols = (
        1.0 - 2.0 * bits
    ).astype(np.complex64)

    x = torch.tensor(
        symbols,
        dtype=torch.complex64
    )

    awgn = AWGN(device=DEVICE)

    received = awgn(
        x,
        10 ** (-snr_db / 10)
    )

    decoded_bits = (
        received.real < 0
    ).long().cpu().numpy()

    decoded = (
        decoded_bits * (2 ** shifts)
    ).sum(axis=1)

    return decoded


def run_control_attestation(snr_db, drift, seed):
    rng = np.random.default_rng(seed)

    total_probes = (
        ATTESTATION_TRIALS
        * CHALLENGES_PER_TRIAL
    )

    mapping = drift_mapping(drift)

    challenges = rng.integers(
        0,
        N_CLASSES,
        size=total_probes
    )

    received_challenges = transmit_control_labels(
        challenges,
        snr_db,
        seed + 1
    )

    responses = np.full(
        total_probes,
        15,
        dtype=np.int64
    )

    valid = received_challenges < N_CLASSES

    responses[valid] = mapping[
        received_challenges[valid]
    ]

    received_responses = transmit_control_labels(
        responses,
        snr_db,
        seed + 2
    )

    mismatches = (
        received_responses != challenges
    )

    detections = 0
    false_alarms = 0

    for trial in range(ATTESTATION_TRIALS):
        start = trial * CHALLENGES_PER_TRIAL
        end = start + CHALLENGES_PER_TRIAL

        trial_mismatch = np.any(
            mismatches[start:end]
        )

        if drift == 0:
            false_alarms += int(trial_mismatch)
        else:
            detections += int(trial_mismatch)

    if drift == 0:
        successes = false_alarms
        low, high = wilson_interval(
            successes,
            ATTESTATION_TRIALS
        )
    else:
        successes = detections
        low, high = wilson_interval(
            successes,
            ATTESTATION_TRIALS
        )

    return {
        "control_snr_db": snr_db,
        "drift_severity": drift,
        "detection_rate": detections / ATTESTATION_TRIALS,
        "false_positive_rate": false_alarms / ATTESTATION_TRIALS,
        "rate_ci_low": low,
        "rate_ci_high": high,
        "attestation_trials": ATTESTATION_TRIALS,
        "challenges_per_trial": CHALLENGES_PER_TRIAL
    }


def run_challenge_budget_experiment():
    rng = np.random.default_rng(SEED + 100)
    rows = []

    for drift in DRIFT_LEVELS:
        mapping = drift_mapping(drift)

        for budget in CHALLENGE_BUDGETS:
            detections = 0

            for _ in range(ATTESTATION_TRIALS):
                challenges = rng.choice(
                    N_CLASSES,
                    size=budget,
                    replace=False
                )

                responses = mapping[challenges]

                detections += int(
                    np.any(responses != challenges)
                )

            low, high = wilson_interval(
                detections,
                ATTESTATION_TRIALS
            )

            rows.append({
                "drift_severity": drift,
                "challenge_budget": budget,
                "detection_rate": detections / ATTESTATION_TRIALS,
                "ci_low": low,
                "ci_high": high,
                "attestation_trials": ATTESTATION_TRIALS
            })

    return pd.DataFrame(rows)


def run_sequential_attestation():
    rng = np.random.default_rng(SEED + 200)
    rows = []

    for drift in DRIFT_LEVELS:
        mapping = drift_mapping(drift)

        detected = 0
        total_probes = 0

        for _ in range(ATTESTATION_TRIALS):
            challenges = rng.permutation(N_CLASSES)

            found = False
            probes_used = 0

            for challenge in challenges:
                probes_used += 1

                if mapping[challenge] != challenge:
                    found = True
                    break

            detected += int(found)
            total_probes += probes_used

        low, high = wilson_interval(
            detected,
            ATTESTATION_TRIALS
        )

        rows.append({
            "drift_severity": drift,
            "detection_rate": detected / ATTESTATION_TRIALS,
            "detection_ci_low": low,
            "detection_ci_high": high,
            "mean_probes_used": total_probes / ATTESTATION_TRIALS,
            "maximum_probe_budget": N_CLASSES,
            "attestation_trials": ATTESTATION_TRIALS
        })

    return pd.DataFrame(rows)


def run_authentication_tests():
    key = b"mismatch-guard-local-test-key"
    nonce = b"experiment-nonce-0001"
    response = b"semantic-response-04"

    message = nonce + response

    tag = hmac.new(
        key,
        message,
        hashlib.sha256
    ).digest()

    valid_message_accepted = hmac.compare_digest(
        tag,
        hmac.new(
            key,
            message,
            hashlib.sha256
        ).digest()
    )

    altered_message = nonce + b"semantic-response-05"

    altered_message_rejected = not hmac.compare_digest(
        tag,
        hmac.new(
            key,
            altered_message,
            hashlib.sha256
        ).digest()
    )

    seen_nonces = set()

    first_nonce_accepted = nonce not in seen_nonces
    seen_nonces.add(nonce)

    replay_rejected = nonce in seen_nonces

    return {
        "valid_message_accepted": valid_message_accepted,
        "modified_message_rejected": altered_message_rejected,
        "first_nonce_accepted": first_nonce_accepted,
        "replayed_nonce_rejected": replay_rejected,
        "algorithm": "HMAC-SHA256",
        "note": "Local integrity and nonce-state test; not a wireless security evaluation"
    }


def save_plot(df, x, y, group, title, filename, ylabel):
    fig, ax = plt.subplots(figsize=(10, 6))

    for value in sorted(df[group].unique()):
        subset = df[df[group] == value]

        ax.plot(
            subset[x],
            subset[y],
            marker="o",
            label=str(value)
        )

    ax.set_title(title)
    ax.set_xlabel(x)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(title=group)

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        dpi=180
    )

    plt.close(fig)


def main():
    RESULTS.mkdir(
        parents=True,
        exist_ok=True
    )

    FIGURES.mkdir(
        parents=True,
        exist_ok=True
    )

    set_seed(SEED)

    print("Starting MISMATCH//GUARD experimental suite")
    print("Device:", DEVICE)
    print("Frames:", FRAMES)
    print("Frame size:", FRAME_SIZE)

    link_rows = []

    for channel in ["AWGN", "Rayleigh"]:
        for drift in DRIFT_LEVELS:
            for snr in SNR_VALUES:
                print(
                    f"Link experiment: {channel}, "
                    f"SNR={snr}, drift={drift}"
                )

                link_rows.append(
                    run_link_experiment(
                        channel,
                        snr,
                        drift,
                        SEED + drift * 100 + snr
                    )
                )

    link_df = pd.DataFrame(link_rows)

    link_df.to_csv(
        RESULTS / "suite_link_performance.csv",
        index=False
    )

    estimation_rows = []

    for snr in SNR_VALUES:
        print(
            f"Rayleigh CSI estimation: SNR={snr}"
        )

        estimation_rows.append(
            run_rayleigh_estimation_experiment(
                snr,
                SEED + 10000 + snr
            )
        )

    estimation_df = pd.DataFrame(
        estimation_rows
    )

    estimation_df.to_csv(
        RESULTS / "suite_rayleigh_channel_estimation.csv",
        index=False
    )

    control_rows = []

    for drift in DRIFT_LEVELS:
        for snr in SNR_VALUES:
            print(
                f"Control attestation: "
                f"SNR={snr}, drift={drift}"
            )

            control_rows.append(
                run_control_attestation(
                    snr,
                    drift,
                    SEED + 20000 + drift * 100 + snr
                )
            )

    control_df = pd.DataFrame(
        control_rows
    )

    control_df.to_csv(
        RESULTS / "suite_control_attestation.csv",
        index=False
    )

    budget_df = run_challenge_budget_experiment()

    budget_df.to_csv(
        RESULTS / "suite_challenge_budget.csv",
        index=False
    )

    sequential_df = run_sequential_attestation()

    sequential_df.to_csv(
        RESULTS / "suite_sequential_attestation.csv",
        index=False
    )

    authentication = run_authentication_tests()

    with open(
        RESULTS / "suite_authentication_tests.json",
        "w"
    ) as file:
        json.dump(
            authentication,
            file,
            indent=2
        )

    save_plot(
        link_df[link_df["channel"] == "AWGN"],
        "snr_db",
        "bit_error_rate",
        "drift_severity",
        "AWGN Bit Error Rate",
        "suite_awgn_ber.png",
        "BER"
    )

    save_plot(
        link_df[link_df["channel"] == "Rayleigh"],
        "snr_db",
        "semantic_error_rate",
        "drift_severity",
        "Rayleigh Semantic Error Rate",
        "suite_rayleigh_semantic_error.png",
        "Semantic error rate"
    )

    save_plot(
        control_df,
        "control_snr_db",
        "detection_rate",
        "drift_severity",
        "Control Channel Attestation Detection",
        "suite_control_detection.png",
        "Detection rate"
    )

    save_plot(
        budget_df[budget_df["drift_severity"] > 0],
        "challenge_budget",
        "detection_rate",
        "drift_severity",
        "Detection vs Challenge Budget",
        "suite_challenge_budget.png",
        "Detection rate"
    )

    config = {
        "suite": "MISMATCH-GUARD v0.2",
        "seed": SEED,
        "device": DEVICE,
        "torch_version": torch.__version__,
        "classes": N_CLASSES,
        "bits_per_class": BITS_PER_CLASS,
        "snr_values_db": SNR_VALUES,
        "drift_levels": DRIFT_LEVELS,
        "frames": FRAMES,
        "frame_size": FRAME_SIZE,
        "application_messages_per_link_configuration": FRAMES * FRAME_SIZE,
        "attestation_trials": ATTESTATION_TRIALS,
        "challenges_per_trial": CHALLENGES_PER_TRIAL,
        "rayleigh_model": "Sionna RayleighBlockFading",
        "rayleigh_coherence": "One flat-fading coefficient per frame",
        "rayleigh_csi": "Perfect CSI and one noisy pilot per frame",
        "control_channel": "AWGN round-trip without coding or retransmission",
        "authentication": "Standalone HMAC-SHA256 and nonce-state test",
        "limitations": [
            "Four-bit BPSK class representation",
            "No learned semantic encoder or decoder",
            "No OFDM implementation",
            "No 3GPP TR 38.901 channel implementation",
            "No cryptographic key exchange",
            "No secure hardware trust anchor"
        ]
    }

    with open(
        RESULTS / "suite_config.json",
        "w"
    ) as file:
        json.dump(
            config,
            file,
            indent=2
        )

    print("\n========== LINK PERFORMANCE ==========")
    print(link_df.to_string(index=False))

    print("\n========== RAYLEIGH CSI ESTIMATION ==========")
    print(estimation_df.to_string(index=False))

    print("\n========== CONTROL ATTESTATION ==========")
    print(control_df.to_string(index=False))

    print("\n========== CHALLENGE BUDGET ==========")
    print(budget_df.to_string(index=False))

    print("\n========== SEQUENTIAL ATTESTATION ==========")
    print(sequential_df.to_string(index=False))

    print("\n========== AUTHENTICATION ==========")
    print(json.dumps(authentication, indent=2))

    print("\nAll experiments completed.")
    print("Results directory:", RESULTS)
    print("Figures directory:", FIGURES)


if __name__ == "__main__":
    main()
