
import json
import pathlib
import numpy as np
import pandas as pd
import torch
from sionna.phy.channel import AWGN

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results" / "pilot_adaptive_attestation"
DEVICE = "cpu"
N_CLASSES = 10
BITS_PER_CLASS = 4
CHALLENGE_COUNT = 5
TRIALS = 10000
PILOT_COUNT = 64
SNR_VALUES = [0, 2, 4, 6, 8, 10, 12]
DRIFT_LEVELS = [0, 2]
SEEDS = [12345, 54321, 98765]
STRATEGIES = ["uncoded", "fixed_repetition_3", "oracle_adaptive", "pilot_estimated_adaptive"]
CHANNEL = AWGN(device=DEVICE)

def drift_mapping(severity):
    mapping = np.arange(16, dtype=np.int64)
    mapping[:severity] = np.roll(mapping[:severity], 1)
    return mapping

def repetition_policy(snr_db):
    if snr_db <= 2:
        return 5
    if snr_db <= 8:
        return 3
    return 1

def estimate_snr_from_pilots(snr_db, seed):
    torch.manual_seed(seed)
    noise_variance = torch.tensor(10 ** (-snr_db / 10), dtype=torch.float32)
    pilots = torch.ones((TRIALS, PILOT_COUNT), dtype=torch.float32)
    received = CHANNEL(pilots, noise_variance)
    residual_power = (received - pilots).abs().square().mean(dim=1)
    estimated_snr = 10 * torch.log10(1.0 / residual_power.clamp_min(1e-12))
    return estimated_snr.cpu().numpy()

def encode_labels(labels, repetitions):
    labels = np.asarray(labels, dtype=np.int64)
    shifts = np.arange(BITS_PER_CLASS - 1, -1, -1)
    bits = ((labels[..., None] >> shifts) & 1).astype(np.float32)
    repeated = np.repeat(bits, repetitions, axis=-1)
    return torch.from_numpy(1.0 - 2.0 * repeated).to(torch.float32)

def transmit_group(labels, repetitions, snr_db, seed):
    if len(labels) == 0:
        return np.empty((0, CHALLENGE_COUNT), dtype=np.int64)
    torch.manual_seed(seed)
    noise_variance = torch.tensor(10 ** (-snr_db / 10), dtype=torch.float32)
    symbols = encode_labels(labels, repetitions)
    received = CHANNEL(symbols, noise_variance)
    decoded_bits = (received.real < 0).to(torch.int64)
    decoded_bits = decoded_bits.reshape(
        len(labels),
        CHALLENGE_COUNT,
        BITS_PER_CLASS,
        repetitions
    )
    voted_bits = (decoded_bits.sum(dim=-1) > repetitions // 2).to(torch.int64)
    weights = torch.tensor([8, 4, 2, 1], dtype=torch.int64)
    decoded_labels = (voted_bits * weights).sum(dim=-1)
    return decoded_labels.cpu().numpy()

def transmit_batch(labels, repetitions, snr_db, seed):
    labels = np.asarray(labels, dtype=np.int64)
    if np.isscalar(repetitions):
        repetitions = np.full(len(labels), int(repetitions), dtype=np.int64)
    else:
        repetitions = np.asarray(repetitions, dtype=np.int64)
    output = np.empty_like(labels)
    for repetition in np.unique(repetitions):
        indices = np.flatnonzero(repetitions == repetition)
        output[indices] = transmit_group(
            labels[indices],
            int(repetition),
            snr_db,
            seed + int(repetition)
        )
    return output

def wilson_interval(successes, total, z=1.96):
    if total == 0:
        return 0.0, 0.0
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * np.sqrt((p * (1 - p) / total) + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)

def run_strategy(strategy, challenges, repetitions, snr_db, severity, seed):
    transmitted_challenges = transmit_batch(
        challenges,
        repetitions,
        snr_db,
        seed + 1000
    )
    mapping = drift_mapping(severity)
    receiver_labels = np.where(
        transmitted_challenges < N_CLASSES,
        mapping[np.minimum(transmitted_challenges, 15)],
        15
    )
    responses = transmit_batch(
        receiver_labels,
        repetitions,
        snr_db,
        seed + 2000
    )
    alarms = np.any(responses != challenges, axis=1)
    return int(alarms.sum()), len(alarms)

def strategy_repetitions(strategy, snr_db, estimated_snr):
    if strategy == "uncoded":
        return np.ones(TRIALS, dtype=np.int64)
    if strategy == "fixed_repetition_3":
        return np.full(TRIALS, 3, dtype=np.int64)
    if strategy == "oracle_adaptive":
        return np.full(TRIALS, repetition_policy(snr_db), dtype=np.int64)
    if strategy == "pilot_estimated_adaptive":
        return np.array(
            [repetition_policy(value) for value in estimated_snr],
            dtype=np.int64
        )
    raise ValueError(f"Unknown strategy: {strategy}")

def run_experiment():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "figures").mkdir(parents=True, exist_ok=True)
    rows = []
    for snr_index, snr_db in enumerate(SNR_VALUES):
        for seed_index, seed in enumerate(SEEDS):
            rng = np.random.default_rng(seed + snr_index * 100000)  
            challenges = np.argsort(
                rng.random((TRIALS, N_CLASSES)),
                axis=1
            )[:, :CHALLENGE_COUNT]
            estimated_snr = estimate_snr_from_pilots(
                snr_db,
                seed + 50000 + snr_index
            )
            for strategy_index, strategy in enumerate(STRATEGIES):
                repetitions = strategy_repetitions(
                    strategy,
                    snr_db,
                    estimated_snr
                )
                mean_repetitions = float(np.mean(repetitions))
                pilot_symbols = PILOT_COUNT if strategy == "pilot_estimated_adaptive" else 0
                data_symbols = 2 * CHALLENGE_COUNT * BITS_PER_CLASS * mean_repetitions
                total_symbols = data_symbols + pilot_symbols
                for severity in DRIFT_LEVELS:
                    alarms, total = run_strategy(
                        strategy,
                        challenges,
                        repetitions,
                        snr_db,
                        severity,
                        seed + strategy_index * 1000000 + severity * 10000
                    )
                    lower, upper = wilson_interval(alarms, total)
                    rows.append({
                        "seed": seed,
                        "snr_db": snr_db,
                        "drift_severity": severity,
                        "strategy": strategy,
                        "alarms": alarms,
                        "trials": total,
                        "rate": alarms / total,
                        "ci_low": lower,
                        "ci_high": upper,
                        "mean_repetitions": mean_repetitions,
                        "pilot_symbols_per_trial": pilot_symbols,
                        "data_symbols_per_trial": data_symbols,
                        "total_symbols_per_trial": total_symbols,
                        "mean_estimated_snr_db": float(np.mean(estimated_snr)) if strategy == "pilot_estimated_adaptive" else None,
                        "estimated_snr_std_db": float(np.std(estimated_snr)) if strategy == "pilot_estimated_adaptive" else None
                    })
                    print(
                        f"SNR={snr_db:2d} dB | seed={seed} | "
                        f"strategy={strategy} | drift={severity} | "
                        f"rate={alarms / total:.4f} | "
                        f"symbols/trial={total_symbols:.1f}"
                    )
    seed_results = pd.DataFrame(rows)
    seed_results.to_csv(
        OUTPUT / "pilot_adaptive_seed_results.csv",
        index=False
    )
    summary_rows = []
    grouped = seed_results.groupby(
        ["snr_db", "drift_severity", "strategy"],
        dropna=False
    )
    for (snr_db, severity, strategy), group in grouped:
        successes = int(group["alarms"].sum())
        total = int(group["trials"].sum())
        lower, upper = wilson_interval(successes, total)
        summary_rows.append({
            "snr_db": snr_db,
            "drift_severity": severity,
            "strategy": strategy,
            "alarms": successes,
            "trials": total,
            "rate": successes / total,
            "ci_low": lower,
            "ci_high": upper,
            "mean_repetitions": group["mean_repetitions"].mean(),
            "pilot_symbols_per_trial": group["pilot_symbols_per_trial"].mean(),
            "data_symbols_per_trial": group["data_symbols_per_trial"].mean(),
            "total_symbols_per_trial": group["total_symbols_per_trial"].mean(),
            "mean_estimated_snr_db": group["mean_estimated_snr_db"].mean(),
            "estimated_snr_std_db": group["estimated_snr_std_db"].mean()
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUTPUT / "pilot_adaptive_summary.csv",
        index=False
    )
    config = {
        "experiment": "Pilot-estimated channel-adaptive semantic attestation",
        "classes": N_CLASSES,
        "bits_per_class": BITS_PER_CLASS,
        "challenges_per_trial": CHALLENGE_COUNT,
        "trials_per_seed_condition": TRIALS,
        "pilot_symbols_per_trial": PILOT_COUNT,
        "snr_values_db": SNR_VALUES,
        "drift_levels": DRIFT_LEVELS,
        "seeds": SEEDS,
        "strategies": STRATEGIES,
        "repetition_policy": {
            "snr_le_2_db": 5,
            "snr_le_8_db": 3,
            "snr_gt_8_db": 1
        },
        "pilot_estimator": "Mean squared residual power from known unit BPSK pilots; estimated SNR = 10*log10(1/residual_power)",
        "channel": "Sionna AWGN, real BPSK, unit symbol energy",
        "assumptions": [
            "The pilot and both attestation directions experience the same stationary AWGN SNR.",
            "The receiver knows the transmitted pilot symbols.",
            "The pilot-estimated strategy pays 64 pilot symbols per trial.",
            "The oracle strategy is an upper-bound reference and assumes exact SNR knowledge.",
            "The repetition thresholds are heuristic and are not optimized."
        ]
    }
    with open(OUTPUT / "pilot_adaptive_config.json", "w") as file:
        json.dump(config, file, indent=2)
    print("\nExperiment complete.")
    print(f"Results saved to: {OUTPUT}")

if __name__ == "__main__":
    run_experiment()
