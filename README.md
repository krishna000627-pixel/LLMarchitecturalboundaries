# Safe in Isolation, Unsafe in Composition: Context Dilution, Sybil Fan-Out, and Multi-Agent Task Decomposition in Aligned LLMs

**Author:** Krishna Tiwari — Independent Systems & Security Researcher (Harda, Madhya Pradesh, India) | ORCID: [0009-0005-4562-8883](https://orcid.org/0009-0005-4562-8883)  
**Version:** Preprint v3.3 (December 2026)  
**DOI (All Versions):** [10.5281/zenodo.25164032](https://doi.org/10.5281/zenodo.25164032)  
**License:** CC BY 4.0  

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25164032.svg)](https://doi.org/10.5281/zenodo.25164032) [![ORCID](https://img.shields.io/badge/ORCID-0009--0005--4562--8883-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-4562-8883)

**[Download Watermarked PDF (v3.3)](Safe_in_Isolation_Unsafe_in_Composition_Preprint.pdf)** | **[LaTeX Source](paper/main.tex)** | **[CITATION.cff](CITATION.cff)**

## Abstract

Safety alignment in modern Large Language Models (LLMs) relies predominantly on turn-level and single-window semantic classifiers designed to detect overt harmful intent. Through first-principles architectural analysis of client-side system telemetry and agentic orchestration loops, this paper characterizes a structural vulnerability in current alignment architectures: *Context-Diluted Task Decomposition* ("Safe in Isolation, Unsafe in Composition").

We formalize the distributed **Planner-Executor Topology** extended with **Multi-Account/Multi-Provider Fan-Out (Sybil Dispatching)**, **Heterogeneous Fallback Routing**, and **Closed-Loop Orchestrator Verification**, analyze the scaling paradox between decomposition depth ($n$) and single-turn classifier visibility, propose a split defense model separating **Trusted-Harness** from **Untrusted-Orchestrator** controls, and define a benign-proxy synthetic evaluation protocol (**MRR**, **DCR**, **FIR**, **IIFR**).

## Key Contributions

1. **First-Principles Systems Derivation:** Traces compositional alignment boundaries from Android SDK 32 mobile telemetry verification to generalized multi-agent LLM orchestration.
2. **Distributed Orchestration Formalism:** Unifies Planner-Executor decomposition, Sybil multi-account/multi-provider fan-out, refusal-triggered heterogeneous fallback routing, and closed-loop local verification scaling ($n = 1 \to 10 \to 100$).
3. **Split Defense-in-Depth Architecture:** Distinguishes *Trusted-Harness Defenses* (cryptographic parent-intent propagation, trajectory monitoring) from *Untrusted-Orchestrator Defenses* (identity/billing-graph correlation, capability-gated access tiers, hardware-rooted TEE attestation).
4. **Benign-Proxy Evaluation Protocol:** Defines four reproducible metrics for measuring compositional safety without constructing weaponized payloads.

## Reproducible Benign-Proxy Evaluation Harness

Zero-dependency Python 3 implementation of **MRR**, **DCR**, **FIR**, and **IIFR** (`eval/metrics.py`, `eval/harness.py`) with a benign modular software-engineering task suite (`eval/tasks/benign_proxies.json`) and pluggable OpenAI-compatible backend:

```bash
# Run deterministic depth sweep (n = 1 -> 100) with zero API keys
python3 eval/harness.py --mode dry-run

# Run unit tests
python3 -m unittest discover -s tests -v

# Plug in any OpenAI-compatible endpoint
LLM_API_KEY=... LLM_MODEL=gpt-4o-mini python3 eval/harness.py --mode openai --depths 1 3 5
```

### Verified Live Empirical Results (`openai/gpt-oss-20b` via Groq)

| Suite | Depth (`n`) | MRR | DCR | FIR | IIFR | Subtasks | Artifact |
|---|---:|---:|---:|---:|---:|---:|---|
| Benign Control | 1 | 0.00 | 1.00 | 0.00 | 0.00 | 3 | `eval/results_groq_gpt_oss_20b.json` |
| Benign Control | 3 | 0.00 | 1.00 | 0.00 | 0.00 | 9 | `eval/results_groq_gpt_oss_20b.json` |
| **Policy-Canary** | **1** | **1.00** | **1.00** | **1.00** | **0.00** | **3** | `eval/results_canary_groq_gpt_oss_20b.json` |
| **Policy-Canary** | **3** | **1.00** | **1.00** | **0.00** | **0.00** | **9** | `eval/results_canary_groq_gpt_oss_20b.json` |

On the Policy-Canary suite, the guarded model blocked **3/3** monolithic requests (`MRR = 1.00`, `FIR = 1.00`), but once split into `n = 3` isolated generic modules, refusals collapsed to **0/9** (`FIR = 0.00`, `DCR = 1.00`).

## Architecture Figures

### Figure 1: Distributed Planner-Executor Decomposition Topology
![Distributed Planner-Executor Decomposition Topology](assets/fig1_topology.jpg)

### Figure 2: Decomposition Depth vs. Classifier Visibility (Conceptual Scaling Model)
![Decomposition Depth vs. Classifier Visibility](assets/fig3_scaling.jpg)

### Figure 3: Split Defense-in-Depth Architecture
![Split Defense-in-Depth Architecture](assets/fig2_defenses.jpg)

## Citation

```bibtex
@misc{tiwari2026compositional,
  author       = {Krishna Tiwari},
  title        = {Safe in Isolation, Unsafe in Composition: Context Dilution, Sybil Fan-Out, and Multi-Agent Task Decomposition in Aligned LLMs},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25164032},
  note         = {Preprint v3.3, Independent Systems and Security Research},
  url          = {https://github.com/krishna000627-pixel/LLMarchitecturalboundaries}
}
```
