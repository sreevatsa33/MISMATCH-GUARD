import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.mismatch_guard.crc_metrics import run_crc_grid


def main():
    output_dir = ROOT / "results" / "crc_channel_attribution"
    output_dir.mkdir(parents=True, exist_ok=True)

    bit_error_probabilities = [0.0, 0.001, 0.005, 0.01, 0.02, 0.05]
    drift_levels = [0, 2, 4, 6, 8, 10]
    seeds = [12345, 54321, 98765]
    trials = 1000
    challenge_count = 5
    max_retries = 2

    rows = []

    for seed in seeds:
        print(f"Running seed {seed}", flush=True)
        results = run_crc_grid(
            bit_error_probabilities=bit_error_probabilities,
            drift_levels=drift_levels,
            trials=trials,
            seed=seed,
            challenge_count=challenge_count,
            max_retries=max_retries,
        )
        for result in results:
            result["seed"] = seed
            rows.append(result)

    csv_path = output_dir / "crc_attribution_seed_results.csv"

    with csv_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    config = {
        "bit_error_probabilities": bit_error_probabilities,
        "drift_levels": drift_levels,
        "seeds": seeds,
        "trials_per_condition_seed": trials,
        "challenge_count": challenge_count,
        "max_retries": max_retries,
        "crc": "CRC-16/CCITT-FALSE",
        "channel": "Binary symmetric bit-flip channel",
        "feedback_assumption": "Ideal error-free one-bit ACK/NACK per frame attempt",
        "probe_representation": "10-dimensional one-hot semantic feature vector",
        "reference_label": "Held by transmitter and not transmitted in challenge payload",
    }

    config_path = output_dir / "crc_attribution_config.json"
    config_path.write_text(json.dumps(config, indent=2))

    print(f"Saved {csv_path}")
    print(f"Saved {config_path}")
    print(f"Completed {len(rows)} configurations")


if __name__ == "__main__":
    main()
