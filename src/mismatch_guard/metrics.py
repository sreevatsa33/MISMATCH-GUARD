import numpy as np
from .attestation import run_attestation


def evaluate_detection(
    encoder,
    receiver,
    challenge_count,
    trials=500,
    seed=42,
    mismatch_tolerance=0
):
    rng = np.random.default_rng(seed)
    detections = 0
    total_mismatches = 0

    for _ in range(trials):
        result = run_attestation(
            encoder,
            receiver,
            challenge_count,
            rng,
            mismatch_tolerance
        )
        detections += int(result.detected)
        total_mismatches += result.mismatch_count

    return {
        "detection_rate": detections / trials,
        "mean_mismatch_rate": total_mismatches / (trials * challenge_count)
    }
