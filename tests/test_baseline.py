import numpy as np

from src.mismatch_guard.semantic import SemanticEncoder, SemanticReceiver
from src.mismatch_guard.drift import apply_decoder_drift
from src.mismatch_guard.attestation import run_attestation


def test_aligned_receiver_decodes_correctly():
    encoder = SemanticEncoder(10)
    receiver = SemanticReceiver(10)
    labels = np.arange(10)

    decoded = receiver.decode(encoder.encode(labels))

    assert np.array_equal(decoded, labels)


def test_drift_changes_receiver_interpretation():
    encoder = SemanticEncoder(10)
    receiver = SemanticReceiver(10)

    apply_decoder_drift(receiver, 4)

    decoded = receiver.decode(encoder.encode(np.arange(10)))

    assert not np.array_equal(decoded[:4], np.arange(4))
    assert np.array_equal(decoded[4:], np.arange(4, 10))


def test_full_challenge_detects_decoder_drift():
    encoder = SemanticEncoder(10)
    receiver = SemanticReceiver(10)

    apply_decoder_drift(receiver, 4)

    result = run_attestation(
        encoder,
        receiver,
        challenge_count=10,
        rng=np.random.default_rng(42)
    )

    assert result.detected
    assert result.mismatch_count == 4


def test_aligned_receiver_passes_attestation():
    encoder = SemanticEncoder(10)
    receiver = SemanticReceiver(10)

    result = run_attestation(
        encoder,
        receiver,
        challenge_count=10,
        rng=np.random.default_rng(42)
    )

    assert not result.detected
    assert result.mismatch_count == 0
