from dataclasses import dataclass
import numpy as np
from .frame import (
    CHALLENGE_FRAME,
    RESPONSE_FRAME,
    encode_frame,
    decode_frame,
)
from .semantic_probe import SemanticProbeBank


@dataclass
class CRCProtocolResult:
    probe_count: int
    completed_probes: int
    mismatch_count: int
    detected: bool
    outage: bool
    crc_failures: int
    protocol_rejections: int
    retransmissions: int
    bit_flips: int
    data_bits: int
    feedback_bits: int

    @property
    def total_bits(self):
        return self.data_bits + self.feedback_bits


def _transmit_with_retries(
    packet,
    expected_type,
    expected_payload_length,
    channel,
    max_retries,
):
    attempts = 0
    crc_failures = 0
    protocol_rejections = 0
    bit_flips = 0
    data_bits = 0
    feedback_bits = 0

    for _ in range(max_retries + 1):
        attempts += 1
        received, flips = channel.transmit(packet)
        bit_flips += flips
        data_bits += len(packet) * 8
        feedback_bits += 1

        frame = decode_frame(received)

        if frame is None:
            crc_failures += 1
            continue

        if frame.frame_type != expected_type:
            protocol_rejections += 1
            continue

        if len(frame.payload) != expected_payload_length:
            protocol_rejections += 1
            continue

        return (
            frame.payload,
            attempts,
            crc_failures,
            protocol_rejections,
            bit_flips,
            data_bits,
            feedback_bits,
            False,
        )

    return (
        None,
        attempts,
        crc_failures,
        protocol_rejections,
        bit_flips,
        data_bits,
        feedback_bits,
        True,
    )


def run_crc_attestation(
    probe_bank: SemanticProbeBank,
    receiver,
    channel,
    challenge_count=5,
    max_retries=2,
    rng=None,
):
    if not 1 <= challenge_count <= probe_bank.n_classes:
        raise ValueError("Invalid challenge count")
    if max_retries < 0:
        raise ValueError("max_retries cannot be negative")
    if receiver.n_classes != probe_bank.n_classes:
        raise ValueError("Probe bank and receiver class counts differ")

    if rng is None:
        rng = np.random.default_rng()

    selected = rng.choice(
        probe_bank.n_classes,
        size=challenge_count,
        replace=False,
    )

    completed_probes = 0
    mismatch_count = 0
    crc_failures = 0
    protocol_rejections = 0
    retransmissions = 0
    bit_flips = 0
    data_bits = 0
    feedback_bits = 0
    outage = False

    for class_id in selected:
        challenge_packet = encode_frame(
            CHALLENGE_FRAME,
            probe_bank.get_probe(int(class_id)),
        )

        (
            challenge_payload,
            attempts,
            crc_errors,
            rejected,
            flips,
            sent_bits,
            feedback,
            failed,
        ) = _transmit_with_retries(
            challenge_packet,
            CHALLENGE_FRAME,
            probe_bank.n_classes,
            channel,
            max_retries,
        )

        retransmissions += attempts - 1
        crc_failures += crc_errors
        protocol_rejections += rejected
        bit_flips += flips
        data_bits += sent_bits
        feedback_bits += feedback

        if failed:
            outage = True
            continue

        features = probe_bank.decode_features(challenge_payload)
        predicted_label = receiver.predict(features)

        response_packet = encode_frame(
            RESPONSE_FRAME,
            bytes([predicted_label]),
        )

        (
            response_payload,
            attempts,
            crc_errors,
            rejected,
            flips,
            sent_bits,
            feedback,
            failed,
        ) = _transmit_with_retries(
            response_packet,
            RESPONSE_FRAME,
            1,
            channel,
            max_retries,
        )

        retransmissions += attempts - 1
        crc_failures += crc_errors
        protocol_rejections += rejected
        bit_flips += flips
        data_bits += sent_bits
        feedback_bits += feedback

        if failed:
            outage = True
            continue

        completed_probes += 1
        observed_label = response_payload[0]

        if observed_label != int(class_id):
            mismatch_count += 1

    return CRCProtocolResult(
        probe_count=challenge_count,
        completed_probes=completed_probes,
        mismatch_count=mismatch_count,
        detected=mismatch_count > 0,
        outage=outage,
        crc_failures=crc_failures,
        protocol_rejections=protocol_rejections,
        retransmissions=retransmissions,
        bit_flips=bit_flips,
        data_bits=data_bits,
        feedback_bits=feedback_bits,
    )
