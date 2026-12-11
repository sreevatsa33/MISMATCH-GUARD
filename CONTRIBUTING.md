# Contributing to MISMATCH//GUARD

Thank you for your interest in contributing. MISMATCH//GUARD is an exploratory research project on receiver-side semantic integrity monitoring for AI-native 6G communications.

We welcome contributions from students, researchers, engineers, and independent developers. Contributions may involve software, experiments, theoretical analysis, literature reviews, documentation, or research discussion.

## Areas for contribution

**Software**
- Semantic probe and task-head implementations.
- CRC-protected challenge-response protocols.
- Channel simulation and channel impairment attribution.
- Reproducible experiment pipelines and tests.

**Research**
- Realistic semantic decoder drift models.
- Statistical and sequential detection methods, including SPRT.
- False-alarm, detection-delay, outage, and overhead analysis.
- Channel models, imperfect channel estimation, and fading.
- Analytical derivations and validation against simulations.
- Learned semantic encoders and decoders.

**Documentation and literature**
- Related-work reviews and research-gap analysis.
- Clearer experiment documentation.
- Reproducibility improvements and tutorials.

## Before starting

For substantial work, open an issue first. Explain the problem, motivation, proposed method, expected evaluation, relevant literature, and known limitations. Check existing issues and pull requests to avoid duplicated effort. Small documentation corrections can be submitted directly.

## Development setup

```bash
git clone https://github.com/sreevatsa33/MISMATCH-GUARD.git
cd MISMATCH-GUARD
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
pytest -q
```

## Branches

Use a focused branch for each contribution:

```bash
git switch -c feature/short-description
git switch -c research/short-description
git switch -c docs/short-description
```

Do not commit directly to `main`. Keep unrelated changes out of the same pull request.

## Code expectations

- Follow the existing project structure and conventions.
- Keep changes modular and focused.
- Use descriptive names and validate inputs.
- Add or update tests for changed behaviour.
- Avoid unnecessary dependencies.
- Do not commit credentials, virtual environments, private data, or large generated artifacts.
- Document changes that affect experiment behaviour or output formats.

## Research reproducibility

Where applicable, document:
- Research question and hypothesis.
- Dataset, preprocessing, and model architecture.
- Drift model and parameters.
- Channel model and assumptions.
- Random seeds and trial counts.
- SNR/BER definitions and metrics.
- Confidence intervals or uncertainty estimates.
- Software/hardware environment.
- Limitations and failure cases.

Distinguish simulated assumptions from measured results. Do not describe an experiment as over-the-air, standardized, or deployment-ready unless it actually is. Do not claim statistical significance without an appropriate analysis.

## Pull requests

Before submitting, run:

```bash
pytest -q
python -m compileall -q src experiments tests
git diff --check
```

A pull request should state what changed, why it matters, how it was tested, what results were obtained, and what limitations remain. Include reproducible evidence for research claims.

## Research integrity and authorship

Cite external work and accurately describe your contribution. A code contribution alone does not automatically establish eligibility for academic co-authorship. Potential authorship on any future publication will be discussed separately and assessed according to actual scholarly contributions, intellectual involvement, writing, and applicable academic authorship standards. No publication, authorship, funding, or collaboration arrangement is guaranteed by contributing.

## Conduct and licensing

Participation is subject to the [Code of Conduct](CODE_OF_CONDUCT.md). By submitting a contribution, you agree that it is provided under the project's Apache License 2.0, subject to its terms. You retain copyright in your contribution while granting the permissions described by that license.

Thank you for helping improve MISMATCH//GUARD.
