# MISMATCH//GUARD
### Receiver-Side Semantic Integrity Monitoring for AI-Native 6G Communications

**An exploratory research prototype investigating semantic decoder drift detection under wireless-channel impairments.**

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Simulation-Sionna-orange)](https://nvlabs.github.io/sionna/)
[![Research](https://img.shields.io/badge/Status-Exploratory%20Research-purple)]()

---

## 1. Research Motivation

Semantic communication systems aim to preserve task-relevant information rather than simply reconstruct transmitted bits. However, successful transmission does not necessarily guarantee that the receiver interprets the transmitted information correctly.

A receiver's semantic decoder may become inconsistent with the transmitter even when the communication channel is functioning correctly. This creates a diagnostic challenge: how can a receiver distinguish semantic decoder mismatch from ordinary wireless-channel errors?

MISMATCH//GUARD investigates the following research question:

> Can a receiver detect semantic decoder drift, distinguish it from channel-induced impairments, and perform lightweight semantic attestation with limited diagnostic communication overhead?

This work is motivated by the discussion of receiver-side decoder drift in:

**Ioannou et al. (2026).** *Machine-Learned Mismatch and Task Preservation Beliefs in CoSMA DAI for Common Knowledge Aware Semantic Alignment.* Network, 6(3), 80.

https://www.mdpi.com/2673-8732/6/3/80

The project explores an experimental direction related to receiver-side decoder attestation. It does not claim to reproduce or solve the complete CoSMA DAI framework.

## 2. What This Project Investigates

The prototype currently contains four experimental areas:

| Experiment | Purpose |
|---|---|
| Baseline semantic attestation | Evaluate detection of controlled decoder mismatch |
| Wireless-channel experiments | Study semantic errors under AWGN and Rayleigh fading |
| Channel-adaptive attestation | Compare uncoded, fixed-repetition and adaptive diagnostic transmission |
| Pilot-estimated adaptation | Investigate whether pilot-derived SNR estimates can guide diagnostic transmission |

### Experimental pipeline

```text
                 Transmitter
                      |
                Semantic labels
                      |
                BPSK encoding
                      |
              Wireless channel
                /           \
             AWGN         Rayleigh
                \           /
                 Receiver
                      |
              Semantic decoding
                      |
              Decoder drift model
                      |
              Challenge-response
                      |
             Attestation decision
                      |
          Detection / false-positive
             / overhead metrics
```

The implementation uses a controlled ten-class label space and a four-bit binary representation for each class.

## 3. Methodology

### 3.1 Semantic decoder drift

Decoder mismatch is represented through a controlled cyclic permutation of a subset of the ten semantic labels.

Drift severity ranges from 0 to 10:
- Severity 0 represents a healthy receiver.
- Higher severity represents an increasing number of remapped labels.
- This is a synthetic label-mapping mismatch, not neural-network parameter drift.

### 3.2 Challenge-response attestation

The receiver is evaluated using randomly selected, unique semantic challenges.

The expected and decoded responses are compared to determine whether a mismatch is detected.

The principal metrics are:
- Detection rate.
- False-positive rate.
- Wilson confidence intervals.
- Number of diagnostic symbols transmitted.

For ten classes, drift severity two, and five unique challenges, the ideal noiseless detection probability is:

\[
P(D)=1-\frac{\binom{8}{5}}{\binom{10}{5}}
\approx 77.78\%
\]

This provides a theoretical reference for the controlled challenge-sampling experiment.

### 3.3 Wireless-channel evaluation

The simulation includes:
- Sionna AWGN channel experiments.
- Sionna Rayleigh block-fading experiments.
- Perfect and pilot-estimated channel-state comparisons.
- BPSK modulation and hard decoding.

The Rayleigh experiment uses a flat block-fading model with one fading coefficient per frame.

### 3.4 Channel-adaptive attestation

Three diagnostic transmission strategies are compared:

1. **Uncoded:** One transmission per encoded bit.
2. **Fixed repetition:** Three repetitions per encoded bit.
3. **Oracle-guided adaptation:** Repetition count selected using the actual simulated SNR.

The current adaptive policy is:

| Simulated SNR | Repetitions |
|---|---:|
| ≤ 2 dB | 5 |
| > 2 and ≤ 8 dB | 3 |
| > 8 dB | 1 |

The oracle strategy is an experimental reference, not a deployable receiver policy, because it uses the actual simulated SNR.

### 3.5 Pilot-estimated adaptation

A separate experiment investigates whether the receiver can estimate SNR using known BPSK pilot symbols.

The current implementation:
- Uses 64 known pilot symbols per trial.
- Estimates noise power from pilot residuals.
- Converts the estimate into an SNR estimate.
- Selects the repetition policy using that estimate.
- Includes pilot symbols in diagnostic-overhead calculations.

The pilot experiment assumes a stationary AWGN channel shared by the pilot and diagnostic transmissions.

## 4. Preliminary Experimental Results

All results below are simulation findings, not measurements from a deployed wireless system.

### 4.1 Pilot-estimated SNR

Across three random seeds and 10,000 trials per seed:

| Actual SNR | Mean estimated SNR | Estimation SD |
|---:|---:|---:|
| 0 dB | 0.037 dB | 0.546 dB |
| 2 dB | 2.037 dB | 0.544 dB |
| 4 dB | 4.036 dB | 0.548 dB |
| 6 dB | 6.035 dB | 0.545 dB |
| 8 dB | 8.032 dB | 0.545 dB |
| 10 dB | 10.037 dB | 0.546 dB |
| 12 dB | 12.037 dB | 0.547 dB |

The estimator tracks the simulated AWGN SNR reasonably well in mean. However, estimation uncertainty around policy thresholds can change the selected repetition count.

### 4.2 Healthy receiver false-positive rates

The following values are pooled across three seeds, with 10,000 trials per seed.

| SNR | Uncoded | Fixed ×3 | Oracle adaptive | Pilot estimated |
|---:|---:|---:|---:|---:|
| 0 dB | 95.68% | 50.52% | 15.75% | 15.85% |
| 2 dB | 77.83% | 15.71% | 1.87% | 8.57% |
| 4 dB | 39.40% | 1.82% | 1.89% | 1.77% |
| 6 dB | 9.08% | 0.073% | 0.040% | 0.063% |
| 8 dB | 0.61% | 0 observed | 0.0067% | 0.433% |
| 10 dB | 0.010% | 0 observed | 0.020% | 0.0067% |
| 12 dB | 0 observed | 0 observed | 0 observed | 0 observed |

A zero observed false-positive rate does not establish a true zero probability.

### 4.3 Drift detection

For drift severity two:

| SNR | Uncoded | Fixed ×3 | Oracle adaptive | Pilot estimated |
|---:|---:|---:|---:|---:|
| 0 dB | 98.60% | 88.24% | 80.94% | 81.05% |
| 2 dB | 94.18% | 81.03% | 78.51% | 79.84% |
| 4 dB | 85.88% | 78.55% | 78.50% | 78.48% |
| 6 dB | 79.54% | 77.81% | 77.83% | 77.82% |
| 8 dB | 77.83% | 77.71% | 77.71% | 77.75% |
| 10 dB | 77.92% | 77.92% | 77.92% | 77.92% |
| 12 dB | 77.34% | 77.34% | 77.34% | 77.34% |

High detection rates at low SNR must be interpreted alongside false positives. Channel noise can cause healthy receivers to trigger alarms.

### 4.4 Diagnostic symbol overhead

At 12 dB, the average diagnostic symbol overhead per trial is:

| Strategy | Symbols per trial |
|---|---:|
| Uncoded | 40 |
| Fixed ×3 | 120 |
| Oracle adaptive | 40 |
| Pilot estimated | 104 |

Pilot-estimated adaptation reduces overhead relative to fixed repetition at this operating point, but it remains more expensive than oracle-guided adaptation because pilot symbols must also be transmitted.

### 4.5 Interpretation

The experiments demonstrate a measurable trade-off between diagnostic reliability, false alarms and communication overhead.

The pilot estimator performs reasonably under the assumed stationary AWGN model. However, its estimates can cross the hand-selected repetition-policy thresholds, particularly near 2 dB and 8 dB. This can increase false positives and diagnostic overhead.

The current results do **not** establish that pilot-estimated adaptation is superior to fixed repetition or oracle-guided adaptation. Improving the policy and evaluating it under more realistic channel conditions remain open research tasks.

## 5. Repository Structure

```text
MISMATCH-GUARD/
├── configs/
├── data/
├── notebooks/
├── paper/
│   └── experimental_run_001/
├── results/
│   ├── figures/
│   ├── adaptive_attestation/
│   └── pilot_adaptive_attestation/
├── src/
│   └── mismatch_guard/
│       ├── semantic.py
│       ├── drift.py
│       ├── attestation.py
│       ├── metrics.py
│       ├── experiments.py
│       ├── channel.py
│       ├── noise_experiment.py
│       ├── sionna_experiment.py
│       ├── full_experiment_suite.py
│       ├── adaptive_attestation.py
│       └── pilot_adaptive_attestation.py
├── tests/
│   └── test_baseline.py
├── requirements.txt
└── README.md
```

## 6. Installation

The experiments were developed on an Apple Silicon MacBook Air M4 using CPU execution.

Create and activate a virtual environment:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the packages listed in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

The channel experiments additionally require PyTorch and NVIDIA Sionna:

```bash
python -m pip install torch==2.15.0 sionna==2.2.1
```

The versions above reflect the development environment. Package availability and compatibility can vary by operating system and Python version.

Verify the installation:

```bash
python -c "import torch, sionna; print('PyTorch:', torch.__version__); print('Sionna:', sionna.__version__)"
```

## 7. Running the Experiments

Run commands from the repository root with the virtual environment activated.

### Full channel and baseline experiment suite

```bash
python -m src.mismatch_guard.full_experiment_suite
```

### Channel-adaptive attestation

```bash
python -m src.mismatch_guard.adaptive_attestation
```

### Pilot-estimated adaptive attestation

```bash
python -m src.mismatch_guard.pilot_adaptive_attestation
```

### Tests

```bash
pytest -q
```

The current baseline test suite has been validated with four passing tests.

Experimental scripts write their generated CSV, JSON and figure outputs into the corresponding `results/` directories. Running an experiment again may overwrite its previous outputs.

The checked-in result files provide the experimental snapshots used in this README.

## 8. Limitations

This repository is an exploratory simulation prototype. Its current limitations include:

- The semantic task is represented by a controlled ten-class label space, not a learned semantic encoder-decoder.
- Decoder drift is implemented as a synthetic cyclic label permutation.
- The diagnostic transmission uses BPSK and repetition coding rather than an optimized channel code.
- The adaptive policy uses manually selected SNR thresholds.
- Pilot-based estimation is evaluated under stationary AWGN assumptions.
- The Rayleigh experiment uses a simplified block-fading model.
- The experiments do not implement a complete OFDM-based 5G/6G physical layer.
- No real-time latency, energy consumption, hardware performance or over-the-air evaluation has been conducted.
- The local HMAC and nonce-state checks are software-level tests, not a complete wireless security evaluation.
- The sequential attestation experiment uses an idealized channel and should not be compared directly with noisy-channel results.

The work does not claim a complete 6G implementation, a standardized protocol, or integration with NVIDIA Aerial.

## 9. Future Research Directions

Potential next steps include:

1. Robust adaptive policies that account for SNR-estimation uncertainty.
2. Pilot-budget and threshold-sensitivity studies.
3. Evaluation under time-varying fading and imperfect channel estimation.
4. More realistic semantic encoder-decoder models.
5. Joint evaluation of channel impairment and semantic decoder mismatch.
6. Diagnostic latency and energy-cost measurements.
7. Evaluation with more realistic physical-layer configurations.

## 10. Reproducibility

The repository includes:
- Experimental configuration JSON files.
- Per-seed result CSV files.
- Aggregated summary CSV files.
- Generated figures.
- Baseline tests.

Random seeds used in the adaptive experiments are recorded in their configuration and result files.

For research comparisons, use the same challenge-sampling procedure and channel assumptions. In particular, distinguish ideal-channel, noisy-channel and oracle-guided experiments.

## 11. Acknowledgements

This exploration was motivated by research on semantic alignment and mismatch detection in CoSMA DAI.

The project uses [NVIDIA Sionna](https://nvlabs.github.io/sionna/) for physical-layer simulation.

The author is a member of the NVIDIA 6G Developer Program. This project is an independent research exploration and is not an official NVIDIA project or endorsement.

## 12. Author

**Sreevatsa Rajesh**  
Mathematics and Computing  
Manipal Institute of Technology

GitHub: https://github.com/sreevatsarajesh

---

*This repository is an ongoing exploratory research effort. Experimental findings are preliminary and should be interpreted within the stated simulation assumptions.*
