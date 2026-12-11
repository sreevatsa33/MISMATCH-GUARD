# Research Roadmap

This roadmap describes research directions, not guaranteed delivery dates. Priorities may change as results and collaborator feedback develop.

## Current foundations

- Controlled semantic mismatch and challenge-sampling baseline.
- AWGN and Rayleigh block-fading simulation experiments.
- Repetition-based and pilot-estimated adaptive attestation experiments.
- CRC-protected challenge-response protocol and channel attribution.
- MNIST task-head experiments with controlled stochastic classifier drift.

## Open research directions

### 1. Better drift models
Investigate gradual, structured, and data-dependent decoder drift beyond controlled cyclic permutations and final-layer parameter perturbations.

### 2. Channel-versus-decoder discrimination
Develop and evaluate methods that separate channel corruption from persistent semantic mismatch, including repeated probes and sequential tests.

### 3. Statistical evaluation
Report fixed-false-alarm operating points, ROC/PR analysis where appropriate, detection delay, probes-to-detection, outage, and uncertainty.

### 4. Channel realism
Investigate time-varying fading, imperfect channel estimation, and more realistic physical-layer assumptions. Clearly identify which models are simulated and which are standardized.

### 5. Diagnostic efficiency
Study the trade-off among reliability, diagnostic overhead, latency, and energy cost.

### 6. Learned semantic systems
Explore semantic encoders and decoders with task-relevant representations rather than treating raw image transmission as semantic compression.

### 7. Security model
Distinguish accidental decoder drift from active adversarial behaviour. Evaluate cryptographic authentication separately from CRC-based error detection.

## How to help

Open a research proposal issue describing the question, method, evaluation plan, and relevant literature. Contributions in theory, experiments, implementation, and documentation are welcome.
