from dataclasses import dataclass

import numpy as np

from .crc_protocol import _transmit_with_retries
from .frame import (
    CHALLENGE_FRAME,
    RESPONSE_FRAME,
    encode_frame,
)


@dataclass
class MNISTCRCProtocolResult:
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
    ground_truth_correct: int
    reference_ground_truth_correct: int

    @property
    def total_bits(self):
        return self.data_bits + self.feedback_bits

    @property
    def detection_rate(self):
        if self.completed_probes == 0:
            return None
        return self.mismatch_count / self.completed_probes

    @property
    def receiver_accuracy(self):
        if self.completed_probes == 0:
            return None
        return self.ground_truth_correct / self.completed_probes

    @property
    def reference_accuracy(self):
        if self.completed_probes == 0:
            return None
        return self.reference_ground_truth_correct / self.completed_probes


def run_mnist_crc_attestation(
    probe_bank,
    receiver,
    channel,
    challenge_count=5,
    max_retries=2,
    rng=None,
):
    if not 1 <= challenge_count <= probe_bank.n_probes:
        raise ValueError("Invalid challenge count")

    if max_retries < 0:
        raise ValueError("max_retries cannot be negative")

    if receiver.n_classes != probe_bank.n_classes:
        raise ValueError("Probe bank and receiver class counts differ")

    if rng is None:
        rng = np.random.default_rng()

    selected = rng.choice(
        probe_bank.n_probes,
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
    ground_truth_correct = 0
    reference_ground_truth_correct = 0
    outage = False

    for sample_index in selected:
        sample_index = int(sample_index)

        challenge_packet = encode_frame(
            CHALLENGE_FRAME,
            probe_bank.get_probe(sample_index),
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
            784,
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

        image = probe_bank.decode_features(challenge_payload)
        predicted_label = int(receiver.predict(image))

        if not 0 <= predicted_label <= 9:
            raise ValueError("Receiver returned an invalid class prediction")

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
        expected_label = probe_bank.expected_prediction(sample_index)
        true_label = probe_bank.ground_truth(sample_index)

        if observed_label != expected_label:
            mismatch_count += 1

        if observed_label == true_label:
            ground_truth_correct += 1

        if expected_label == true_label:
            reference_ground_truth_correct += 1

    return MNISTCRCProtocolResult(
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
        ground_truth_correct=ground_truth_correct,
        reference_ground_truth_correct=reference_ground_truth_correct,
    )
