# MISMATCH//GUARD
### Receiver-Side Semantic Integrity Monitoring for AI-Native 6G Communications

An independent exploratory research project investigating semantic decoder drift detection, channel impairment attribution, and receiver-side semantic attestation.

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/)
[![Simulation](https://img.shields.io/badge/Simulation-Sionna-orange)](https://nvlabs.github.io/sionna/)
[![Research](https://img.shields.io/badge/Status-Exploratory%20Research-purple)](LICENSE)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

## Research motivation

A receiver can successfully receive transmitted information yet interpret it differently from the transmitter because its semantic task model or decoder has drifted. MISMATCH//GUARD investigates:

> Can a receiver detect semantic decoder drift, distinguish it from wireless-channel impairments, and perform lightweight semantic attestation with manageable communication overhead and delay?

This is an exploratory simulation project, not a complete 6G implementation or standardized protocol.

## Current research components

### Baseline semantic attestation
- Ten-class semantic identity codebook.
- Controlled cyclic label-mapping drift.
- Random unique challenge selection.
- Analytical and Monte Carlo detection-probability validation.

For ten classes, drift severity two, and five unique challenges:

\[
P(D)=1-\frac{\binom{8}{5}}{\binom{10}{5}}\approx77.78\%
\]

### Wireless-channel experiments
- Sionna AWGN experiments.
- Rayleigh block-fading experiments.
- BPSK transmission and hard decoding.
- Perfect and pilot-estimated channel-state comparisons.

### Adaptive attestation
- Uncoded and fixed-repetition transmission.
- SNR-dependent repetition policies.
- Pilot-based SNR estimation.
- Diagnostic communication-overhead measurements.

The current thresholds are manually selected. Oracle-guided adaptation is an experimental reference, not a deployable receiver policy.

### CRC-protected semantic attestation
- CRC-16/CCITT-FALSE protected challenge and response frames.
- Retransmission handling.
- CRC failure, protocol rejection, outage, and detection accounting.
- Communication-overhead measurements.

The channel-attribution experiment includes a binary symmetric channel. CRC provides error detection, not cryptographic authentication; it does not prevent an active adversary from forging responses.

### MNIST stochastic task-head drift
- Direct MNIST IDX loading.
- A trained 784-256-128-10 multilayer perceptron.
- Recorded reference-model test accuracy of 97.51%.
- Reproducible stochastic perturbations to the final classifier layer.
- Transmitter-held reference predictions.
- CRC-protected image challenges and receiver-prediction responses.
- Separation of CRC failures, protocol outages, and semantic mismatches.

The current MNIST challenge carries a raw 28×28 image, not a compressed semantic representation. This is a task-head experiment, not a complete learned semantic communication system.

## Experimental architecture

```text
                 Transmitter
                      |
             Reference task model
                      |
             Select semantic input
                      |
             CRC-protected challenge
                      |
                Communication
                      |
             Receiver task model
                      |
              Semantic prediction
                      |
             CRC-protected response
                      |
             Reference comparison
                      |
              Attestation decision
                      |
       Detection / outage / overhead metrics
```

Different experiments currently use different channel and protocol assumptions. This diagram describes the research direction, not a claim that every component has been integrated into one end-to-end system.

## Preliminary findings

Experiments investigate analytical versus Monte Carlo detection probability, semantic errors under simulated AWGN and Rayleigh fading, false-alarm/detection/overhead trade-offs, pilot-based SNR estimation, CRC-protected challenge-response attribution, and stochastic parameter drift in a trained MNIST task head.

All results are preliminary and must be interpreted within the assumptions of their individual experiments. Consult experiment documentation and result files for configurations, seeds, metrics, and limitations.

## Limitations

The project does not yet implement:
- A complete learned semantic encoder-decoder communication system.
- A complete OFDM-based 5G or 6G physical layer.
- A standardized 3GPP 6G protocol.
- Real-time radio hardware or over-the-air experiments.
- A fully integrated channel-aware semantic attestation system.
- A validated adversarial receiver security model.
- A deployment-ready drift detector.

The MNIST drift model uses controlled perturbations to the classifier's final layer. It is not claimed to represent every realistic form of decoder drift. CRC is not cryptographic authentication.

## Repository structure

```text
MISMATCH-GUARD/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   └── PULL_REQUEST_TEMPLATE.md
├── configs/
├── data/
├── experiments/
├── notebooks/
├── paper/
├── results/
├── src/
│   └── mismatch_guard/
├── tests/
├── CITATION.cff
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── README.md
├── ROADMAP.md
├── SECURITY.md
└── requirements.txt
```

Datasets, model checkpoints, and generated outputs may be excluded from version control. Follow each experiment's instructions for data preparation.

## Installation

The recorded development environment used Python 3.13.5, PyTorch 2.15.0, and Sionna 2.2.1.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify key packages:

```bash
python -c "import torch, sionna, numpy; print('PyTorch:', torch.__version__); print('Sionna:', sionna.__version__); print('NumPy:', numpy.__version__)"
```

Package compatibility and performance depend on operating system, Python version, and hardware.

## Tests

Run from the repository root:

```bash
pytest -q
```

## Running experiments

Examples of existing experiment modules:

```bash
python -m src.mismatch_guard.full_experiment_suite
python -m src.mismatch_guard.adaptive_attestation
python -m src.mismatch_guard.pilot_adaptive_attestation
```

For MNIST experiments, consult the relevant scripts in `experiments/` and prepare the dataset and reference checkpoint as documented. Check output paths before rerunning experiments because existing results may be overwritten.

## Contributing

Contributions are welcome from students, researchers, and engineers interested in semantic communications, AI-native networks, wireless channel modelling, machine learning for communications, statistical detection, and reproducible research.

Contributions need not be code. Literature reviews, theoretical analysis, experiment proposals, statistical validation, and documentation are valuable.

Start with [CONTRIBUTING.md](CONTRIBUTING.md), browse open issues, or open a research proposal.

## Research roadmap

See [ROADMAP.md](ROADMAP.md) for current open questions and potential contribution areas.

## Research background

This project is partly motivated by:

Ioannou et al. (2026), *Machine-Learned Mismatch and Task Preservation Beliefs in CoSMA DAI for Common Knowledge Aware Semantic Alignment*, Network, 6(3), 80.

https://www.mdpi.com/2673-8732/6/3/80

MISMATCH//GUARD explores an experimental direction related to receiver-side semantic attestation. It does not claim to reproduce or solve the complete CoSMA DAI framework.

## NVIDIA 6G Developer Program

The author participates in the NVIDIA 6G Developer Program. MISMATCH//GUARD is an independent research project. This does not imply NVIDIA sponsorship, endorsement, employment, collaboration, or official integration with NVIDIA products. NVIDIA Sionna is used as a simulation framework in selected experiments.

## Author

**Sreevatsa Rajesh**  
Mathematics and Computing, Manipal Institute of Technology

- GitHub: https://github.com/sreevatsa33
- LinkedIn: https://www.linkedin.com/in/sreevatsa-rajesh-9118bb340

## License

Software in this repository is licensed under the Apache License 2.0; see [LICENSE](LICENSE). This license does not automatically apply to external datasets, third-party dependencies, research papers, or other separately licensed materials.
