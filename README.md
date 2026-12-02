# CADRE

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B?logo=latex&logoColor=white)](CADRE.pdf)
[![Status](https://img.shields.io/badge/status-preprint-lightgrey)](#)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Patient-Clustered Verification for Trustworthy Agentic Discovery in Longitudinal CT.**

CADRE (CT Automated Discovery with Rigorous Evaluation) is a **verification-first agentic
discovery framework** for nested medical-imaging data. A large language model proposes
human-readable per-lesion imaging hypotheses; each is compiled into schema-isolated,
sandboxed feature code; the hypothesis family is **locked** before any test; and candidates
are adjudicated under **patient-clustered** statistics whose null is *matched to the level at
which each hypothesis varies* (within-patient restricted permutation for lesion-varying
features; between-patient cluster permutation for patient-constant ones).

This repository holds the pipeline code and the compiled paper ([`CADRE.pdf`](CADRE.pdf));
the LaTeX source is not included.

## TL;DR

> CADRE pairs LLM-proposed, schema-isolated, sandboxed per-lesion hypotheses with
> estimand-matched patient-clustered verification. Findings come in tiers: **(confirmed)**
> patient-clustered inference prevents the false discoveries a naive lesion-exchangeable null
> would certify (free-null FPR 0.39 vs within-patient 0.02 in Table V simulation S1; four real
> embedding statistics rejected); **(internally supported)** organ site (within-patient
> *p* = 0.002) and strong patient clustering (*p* = 0.001) add signal beyond per-lesion size;
> **(exploratory)** a post-selection visceral×multifocality candidate (*p* = 0.0005 beyond
> size and organ) that needs external validation. The methodological message is the strongest
> contribution: trustworthy automated discovery on nested data requires estimand-matched
> verification.

## Key results

| Claim | Tier | Evidence |
|---|---|---|
| Patient-clustered inference prevents the false discoveries a naive null would certify | **confirmed** | Sim: free FPR **0.39** vs within **0.02**; four real embedding statistics rejected |
| Organ site + strong patient clustering add signal beyond per-lesion size | internally supported | organ within-patient **p = 0.002**; clustering **p = 0.001** (robust to patient-equal) |
| Aggregate patient-context (burden) increment | weighting-sensitive | lesion-weighted **+0.0505** (CI excl. 0); patient-equal **+0.0257** (CI incl. 0) |
| Frozen embeddings / fine-tuning do not beat simpler baselines | — | embedding fails encoder×rank correction; fine-tuning overfits (negative); radiomics matches |
| Visceral×multifocality interaction (llm_4) | exploratory | within-patient **p = 0.0005** beyond size+organ; post-selection, q = 0.10 |

## Repository layout

```
cadre/
  core/         data loading + schema isolation, AST-whitelist sandbox,
                cluster-valid validation (within/between permutation, BH-FDR,
                patient bootstrap), pluggable LLM backend, seed hypotheses
  discovery/    locked-family discovery run + LLM hypothesis generation
  experiments/  calibration, increment, residualization, cross-encoder,
                GLMM/GEE concordance, fate-threshold / acquisition-stratum robustness,
                estimand-matched power simulation (sim_estimand_power.py)
CADRE.pdf       the compiled paper (preprint)
```

## Setup

```bash
python -m venv .venv && . .venv/bin/activate      # or conda
pip install -r requirements.txt
```

LLM hypothesis **generation** uses a generic OpenAI-compatible endpoint, configured via
environment variables or a local, git-ignored `.env` at the repository root:

```
OPENAI_BASE_URL=https://your-openai-compatible-endpoint/v1
OPENAI_API_KEY=...
OPENAI_MODEL=...
```

## Reproducing

`cadre/` implements the core discovery and verification pipeline: schema-isolated generation
and sandboxing, the cluster-valid validation stack (within/between permutation, BH-FDR,
patient bootstrap), the increment / residualization / cross-encoder analyses, GLMM/GEE
concordance, and the standalone estimand-matched power simulation (`sim_estimand_power.py`).

**Scope of this public release:**
- Controlled-cohort data loaders (`src/data/dataset.py`), upstream classical radiomics
  extraction, end-to-end/nested fine-tuning scripts, and generated `results/` / `cache/`
  artifacts are **not** included in this public repository.
- Scripts that read cohort embeddings (`load_bl_only`) require an external cohort loader
  and cached embeddings (configurable via `CADRE_SRC_DIR`, `CADRE_CACHE_DIR`, and
  `CADRE_RESULTS_DIR`; see `cadre/_paths.py`).
- `cadre/experiments/sim_estimand_power.py` is self-contained and runs without external
  cohort data.
- `requirements.txt` pins tested compatible version ranges; exact bit-for-bit numerical
  reproducibility additionally requires matching Python, OS, and BLAS library versions.

Reproducing the published cohort numbers requires access to the CT cohort under its
source-cohort terms (see **Data**); the paper ([`CADRE.pdf`](CADRE.pdf)) reports the
locked-family results.

## Data

This work analyzes the longitudinal whole-body CT cohort of **Gatidis et al.**, *A
longitudinal whole-body CT dataset with manually annotated tumor lesions*, Scientific Data
(2026) — [doi:10.1038/s41597-026-07466-y](https://doi.org/10.1038/s41597-026-07466-y) — with
thanks to its authors. Access and use follow the source-cohort terms. No raw images,
per-lesion embeddings, or experiment artifacts are redistributed in this repository.

## Citation

```bibtex
@article{wang2026cadre,
  title   = {{CADRE}: Patient-Clustered Verification for Trustworthy Agentic Discovery in Longitudinal {CT}},
  author  = {Wang, Kailing},
  year    = {2026},
  note    = {Preprint}
}
```

## License

MIT — see [`LICENSE`](LICENSE).
