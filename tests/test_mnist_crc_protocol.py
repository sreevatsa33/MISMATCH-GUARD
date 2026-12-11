import numpy as np

from src.mismatch_guard.bit_channel import BinarySymmetricChannel
from src.mismatch_guard.mnist_data import load_mnist
from src.mismatch_guard.mnist_task_head import MNISTTaskHead
from src.mismatch_guard.mnist_probe import MNISTProbeBank
from src.mismatch_guard.mnist_crc_protocol import run_mnist_crc_attestation
from src.mismatch_guard.frame import CHALLENGE_FRAME, decode_frame, encode_frame


class AlwaysBadCRCChannel:
    def transmit(self, packet):
        return packet[:-2] + b"\x00\x00", 1


def create_probe_bank():
    _, _, images, labels = load_mnist()
    reference = MNISTTaskHead()
    return images[:100], labels[:100], reference


def test_mnist_probe_contains_image_not_reference_label():
    images, labels, reference = create_probe_bank()
    probes = MNISTProbeBank(images, labels, reference)

    packet = encode_frame(CHALLENGE_FRAME, probes.get_probe(0))
    frame = decode_frame(packet)

    assert frame is not None
    assert len(frame.payload) == 784
    assert frame.payload == images[0].tobytes()
    assert bytes([probes.expected_prediction(0)]) not in (
        frame.payload,
    )


def test_mnist_probe_decodes_original_image():
    images, labels, reference = create_probe_bank()
    probes = MNISTProbeBank(images, labels, reference)

    decoded = probes.decode_features(probes.get_probe(0))

    assert np.array_equal(decoded, images[0])


def test_clean_mnist_receiver_passes_attestation():
    images, labels, reference = create_probe_bank()
    probes = MNISTProbeBank(images, labels, reference)
    receiver = MNISTTaskHead()

    result = run_mnist_crc_attestation(
        probes,
        receiver,
        BinarySymmetricChannel(0.0, seed=42),
        challenge_count=10,
        rng=np.random.default_rng(42),
    )

    assert not result.detected
    assert not result.outage
    assert result.completed_probes == 10
    assert result.mismatch_count == 0
    assert result.ground_truth_correct == result.reference_ground_truth_correct


def test_crc_failure_causes_outage_not_decoder_alarm():
    images, labels, reference = create_probe_bank()
    probes = MNISTProbeBank(images, labels, reference)
    receiver = MNISTTaskHead()

    result = run_mnist_crc_attestation(
        probes,
        receiver,
        AlwaysBadCRCChannel(),
        challenge_count=1,
        max_retries=1,
        rng=np.random.default_rng(42),
    )

    assert result.outage
    assert not result.detected
    assert result.crc_failures == 2
    assert result.completed_probes == 0


def test_mnist_protocol_accounts_for_payload_and_feedback():
    images, labels, reference = create_probe_bank()
    probes = MNISTProbeBank(images, labels, reference)
    receiver = MNISTTaskHead()

    result = run_mnist_crc_attestation(
        probes,
        receiver,
        BinarySymmetricChannel(0.0, seed=42),
        challenge_count=2,
        rng=np.random.default_rng(42),
    )

    assert result.data_bits == 2 * (787 + 4) * 8
    assert result.feedback_bits == 4
    assert result.total_bits == result.data_bits + result.feedback_bits


def test_probe_bank_rejects_invalid_payload():
    images, labels, reference = create_probe_bank()
    probes = MNISTProbeBank(images, labels, reference)

    try:
        probes.decode_features(b"\x00" * 100)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid payload was accepted")
