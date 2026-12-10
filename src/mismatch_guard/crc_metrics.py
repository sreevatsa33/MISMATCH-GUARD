import numpy as np
from .bit_channel import BinarySymmetricChannel
from .crc_protocol import run_crc_attestation
from .semantic_probe import SemanticProbeBank
from .task_head import LinearTaskHead


def run_crc_condition(
    bit_error_probability,
    drift_severity,
    trials=1000,
    seed=42,
    n_classes=10,
    challenge_count=5,
    max_retries=2,
):
    if trials < 1:
        raise ValueError("trials must be positive")

    rng = np.random.default_rng(seed)
    probe_bank = SemanticProbeBank(n_classes)

    detections = 0
    non_outage_detections = 0
    non_outage_trials = 0
    false_alarms = 0
    healthy_non_outage_trials = 0
    outages = 0
    retransmissions = 0
    crc_failures = 0
    protocol_rejections = 0
    total_bits = 0
    completed_probes = 0
    bit_flips = 0

    for _ in range(trials):
        receiver = LinearTaskHead(n_classes)
        receiver.apply_permutation_drift(drift_severity)

        channel_seed = int(rng.integers(0, 2**32 - 1))
        channel = BinarySymmetricChannel(
            bit_error_probability,
            channel_seed,
        )

        result = run_crc_attestation(
            probe_bank,
            receiver,
            channel,
            challenge_count,
            max_retries,
            rng,
        )

        detections += int(result.detected)
        outages += int(result.outage)
        retransmissions += result.retransmissions
        crc_failures += result.crc_failures
        protocol_rejections += result.protocol_rejections
        total_bits += result.total_bits
        completed_probes += result.completed_probes
        bit_flips += result.bit_flips

        if not result.outage:
            non_outage_trials += 1
            non_outage_detections += int(result.detected)

        if drift_severity == 0 and not result.outage:
            healthy_non_outage_trials += 1
            false_alarms += int(result.detected)

    detection_rate_non_outage = (
        non_outage_detections / non_outage_trials
        if non_outage_trials else None
    )

    false_alarm_rate_non_outage = (
        false_alarms / healthy_non_outage_trials
        if healthy_non_outage_trials else None
    )

    return {
        "bit_error_probability": bit_error_probability,
        "drift_severity": drift_severity,
        "trials": trials,
        "detection_rate_all_trials": detections / trials if drift_severity else None,
        "detection_rate_non_outage": detection_rate_non_outage if drift_severity else None,
        "false_alarm_rate_non_outage": false_alarm_rate_non_outage if drift_severity == 0 else None,
        "false_alarm_rate_all_trials": detections / trials if drift_severity == 0 else None,
        "outage_rate": outages / trials,
        "mean_retransmissions": retransmissions / trials,
        "mean_crc_failures": crc_failures / trials,
        "mean_protocol_rejections": protocol_rejections / trials,
        "mean_bit_flips": bit_flips / trials,
        "mean_completed_probes": completed_probes / trials,
        "mean_total_bits": total_bits / trials,
        "non_outage_trials": non_outage_trials,
        "healthy_non_outage_trials": healthy_non_outage_trials,
    }


def run_crc_grid(
    bit_error_probabilities,
    drift_levels,
    trials=1000,
    seed=42,
    challenge_count=5,
    max_retries=2,
):
    results = []

    for bit_error_probability in bit_error_probabilities:
        for drift_severity in drift_levels:
            results.append(
                run_crc_condition(
                    bit_error_probability=bit_error_probability,
                    drift_severity=drift_severity,
                    trials=trials,
                    seed=seed,
                    challenge_count=challenge_count,
                    max_retries=max_retries,
                )
            )

    return results
