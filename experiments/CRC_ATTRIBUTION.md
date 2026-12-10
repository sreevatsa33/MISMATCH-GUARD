# CRC-Protected Semantic Attestation

## Objective

This experiment investigates whether receiver-side semantic decoder mismatches can be distinguished from transmission errors using CRC-protected challenge and response frames.

It is an exploratory simulation, not a complete 6G implementation.

## Protocol

Each attestation probe follows this sequence:

1. The transmitter selects a semantic class and retains its reference label locally.
2. The transmitter sends the corresponding feature vector in a CRC-protected challenge frame.
3. The receiver validates the challenge CRC.
4. If accepted, the receiver processes the feature vector using its task head.
5. The receiver returns its predicted class in a CRC-protected response frame.
6. The transmitter validates the response CRC and compares the returned class against its locally retained reference.
7. CRC failures trigger retransmission, up to the configured retry limit.
8. A probe that exhausts its retry budget is recorded as an outage, not automatically as decoder drift.

The challenge payload contains a feature vector rather than the reference class label.

## Frame format

The frame consists of:

- One byte identifying the frame type.
- The payload.
- A two-byte CRC-16/CCITT-FALSE checksum.

CRC parameters:

- Polynomial: 0x1021
- Initial value: 0xFFFF
- Reflected input/output: false
- Final XOR: 0x0000

The implementation is validated against the standard check vector:

`CRC("123456789") = 0x29B1`

This framing is a simulation design and is not claimed to be a 3GPP frame format.

## Channel model

The physical channel is represented by a binary symmetric channel. Each transmitted bit is independently flipped with the configured bit-error probability.

The challenge and response use the same channel model.

The acknowledgement and negative-acknowledgement feedback path is assumed ideal and error-free. One feedback bit is counted for each transmission attempt.

This assumption isolates data-frame CRC and retransmission behaviour. It does not model feedback-channel errors, propagation delay, scheduling, fading, or a complete radio link.

## Receiver and drift model

The receiver uses a deterministic linear task head operating on synthetic one-hot feature vectors.

Decoder drift is introduced by permuting selected task-head outputs.

The experiment therefore exercises a task-head interface rather than transmitting the reference label as the challenge. However, it does not use a trained classifier, learned semantic encoder, MNIST, or CIFAR.

The drift model is deterministic and is not a model of gradual or stochastic neural-network drift.

## Threat model

The current experiment models accidental receiver-side semantic decoder faults and channel corruption.

CRC provides error detection, not cryptographic authentication. It does not protect against an active adversary capable of deliberately modifying frames and recomputing valid CRCs.

The experiment does not claim protection against malicious receivers, forged responses, replay, or impersonation. Those cases require cryptographic authentication and freshness mechanisms.

## Experiment configuration

- Classes: 10
- Feature vector: 10 bytes, one-hot
- Challenge probes per session: 5
- Challenge selection: without replacement
- Maximum retransmissions: 2 per frame
- CRC: CRC-16/CCITT-FALSE
- Channel: binary symmetric bit-flip channel
- Bit-error probabilities: 0, 0.001, 0.005, 0.01, 0.02, 0.05
- Drift severities: 0, 2, 4, 6, 8, 10
- Seeds: 12345, 54321, 98765
- Trials per condition and seed: 1000

## Metrics

### Detection rate across all sessions

Fraction of all sessions in which at least one completed probe identifies a semantic mismatch.

A session can be both detected and have an outage on another probe.

### Conditional detection rate

Fraction of non-outage sessions in which semantic drift is detected.

This is a secondary diagnostic metric and must always be reported alongside outage.

### False-alarm rate

Fraction of healthy-receiver sessions in which at least one completed probe reports a semantic mismatch.

CRC-undetected errors can cause false alarms.

### Outage rate

Fraction of sessions with at least one probe that exhausts its retry budget.

### Retransmissions

Mean number of retransmissions per session.

### Communication overhead

The implementation counts transmitted frame bits and one feedback bit per attempt.

The semantic payload baseline is 80 feature bits plus 8 response bits per completed probe. CRC, frame headers, feedback and retransmissions are counted beyond this payload baseline.

This is a protocol-level bit accounting exercise, not a radio-resource or spectral-efficiency measurement.

## Reproduction

From the repository root:

```bash
pytest -q
python experiments/run_crc_attribution.py
```

Results are written to:

- `results/crc_channel_attribution/crc_attribution_seed_results.csv`
- `results/crc_channel_attribution/crc_attribution_config.json`

## Limitations and next experiments

This experiment does not yet implement:

- A trained semantic encoder or classifier task head.
- Stochastic or gradual decoder drift.
- Estimated-SNR-based channel attribution.
- Sequential probability ratio testing.
- ROC evaluation at a preselected false-alarm rate.
- Detection delay or probes to detection.
- A realistic feedback channel.
- A Table 17 CoSMA DAI benchmark.
- A complete comparison of false repair, outage, latency and payload-relative radio overhead.

The next research steps are to replace the synthetic task head with a trained classifier, introduce gradual and stochastic drift, and evaluate repeated-probe discrimination at controlled false-alarm rates.

## Interpretation

The experiment tests whether CRC-protected retransmission can reduce the confusion between ordinary channel corruption and accepted semantic mismatches.

Results must be interpreted jointly with outage, because retransmission can preserve attribution reliability while making communication increasingly unsuccessful at higher bit-error probabilities.
