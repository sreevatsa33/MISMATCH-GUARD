from dataclasses import dataclass
import numpy as np


@dataclass
class AttestationResult:
    challenge_labels: np.ndarray
    expected_responses: np.ndarray
    observed_responses: np.ndarray
    mismatch_count: int
    mismatch_rate: float
    detected: bool


def run_attestation(
    encoder,
    receiver,
    challenge_count,
    rng=None,
    mismatch_tolerance=0
):
    if challenge_count < 1 or challenge_count > encoder.n_classes:
        raise ValueError("Invalid challenge count")

    if encoder.n_classes != receiver.n_classes:
        raise ValueError("Encoder and receiver class counts differ")

    if rng is None:
        rng = np.random.default_rng()

    challenges = rng.choice(
        encoder.n_classes,
        size=challenge_count,
        replace=False
    )

    representations = encoder.encode(challenges)
    observed = receiver.decode(representations)
    expected = challenges.copy()

    mismatches = int(np.count_nonzero(expected != observed))
    mismatch_rate = mismatches / challenge_count

    return AttestationResult(
        challenge_labels=challenges,
        expected_responses=expected,
        observed_responses=observed,
        mismatch_count=mismatches,
        mismatch_rate=float(mismatch_rate),
        detected=mismatches > mismatch_tolerance
    )
