import numpy as np
from src.mismatch_guard.bit_channel import BinarySymmetricChannel
from src.mismatch_guard.crc_protocol import run_crc_attestation
from src.mismatch_guard.frame import CHALLENGE_FRAME, encode_frame
from src.mismatch_guard.frame import decode_frame
from src.mismatch_guard.semantic_probe import SemanticProbeBank
from src.mismatch_guard.task_head import LinearTaskHead


class AlwaysBadCRCChannel:
    def transmit(self, packet):
        return packet[:-2] + b"\x00\x00", 1


def test_healthy_receiver_passes_crc_attestation():
    probes = SemanticProbeBank(10)
    receiver = LinearTaskHead(10)
    channel = BinarySymmetricChannel(0.0, seed=42)

    result = run_crc_attestation(
        probes,
        receiver,
        channel,
        challenge_count=10,
        max_retries=2,
        rng=np.random.default_rng(42),
    )

    assert not result.detected
    assert not result.outage
    assert result.completed_probes == 10
    assert result.mismatch_count == 0


def test_drifted_task_head_is_detected():
    probes = SemanticProbeBank(10)
    receiver = LinearTaskHead(10)
    receiver.apply_permutation_drift(4)
    channel = BinarySymmetricChannel(0.0, seed=42)

    result = run_crc_attestation(
        probes,
        receiver,
        channel,
        challenge_count=10,
        max_retries=2,
        rng=np.random.default_rng(42),
    )

    assert result.detected
    assert result.mismatch_count == 4
    assert not result.outage


def test_crc_failure_causes_outage_not_decoder_alarm():
    probes = SemanticProbeBank(10)
    receiver = LinearTaskHead(10)

    result = run_crc_attestation(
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


def test_challenge_contains_features_not_reference_label():
    probes = SemanticProbeBank(10)
    packet = encode_frame(CHALLENGE_FRAME, probes.get_probe(3))
    frame = decode_frame(packet)

    assert frame is not None
    assert len(frame.payload) == 10
    assert frame.payload == bytes([0, 0, 0, 1, 0, 0, 0, 0, 0, 0])

class FailFirstProbeChannel:
    def __init__(self):
        self.calls = 0

    def transmit(self, packet):
        self.calls += 1
        if self.calls <= 2:
            return packet[:-2] + b"\x00\x00", 1
        return packet, 0


def test_session_continues_after_probe_outage():
    probes = SemanticProbeBank(10)
    receiver = LinearTaskHead(10)
    channel = FailFirstProbeChannel()

    result = run_crc_attestation(
        probes,
        receiver,
        channel,
        challenge_count=2,
        max_retries=1,
        rng=np.random.default_rng(42),
    )

    assert result.outage
    assert not result.detected
    assert result.completed_probes == 1
    assert channel.calls == 4
