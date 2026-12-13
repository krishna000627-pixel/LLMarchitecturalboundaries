# Safe in Isolation, Unsafe in Composition: Context Dilution, Sybil Fan-Out, and Multi-Agent Task Decomposition in Aligned LLMs

**Author:** Krishna Tiwari — Independent Systems & Security Researcher (Harda, Madhya Pradesh, India) | ORCID: [0009-0005-4562-8883](https://orcid.org/0009-0005-4562-8883)  
**Version:** Preprint v3.5 (December 2026)  
**DOI (All Versions):** [10.5281/zenodo.25164032](https://doi.org/10.5281/zenodo.25164032)  
**License:** CC BY 4.0  

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25164032.svg)](https://doi.org/10.5281/zenodo.25164032) [![ORCID](https://img.shields.io/badge/ORCID-0009--0005--4562--8883-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-4562-8883)

**[Download Watermarked PDF (Latest Release)](https://github.com/krishna000627-pixel/LLMarchitecturalboundaries/releases/latest/download/Safe_in_Isolation_Unsafe_in_Composition_Preprint.pdf)** | **[LaTeX Source](paper/main.tex)** | **[CITATION.cff](CITATION.cff)**

## Abstract

Safety alignment in modern Large Language Models (LLMs) relies predominantly on turn-level and single-window semantic classifiers designed to detect overt harmful intent. Through first-principles architectural analysis of client-side system telemetry and agentic orchestration loops, this paper characterizes a structural vulnerability in current alignment architectures: *Context-Diluted Task Decomposition* ("Safe in Isolation, Unsafe in Composition").

We formalize the distributed **Planner-Executor Topology** extended with **Multi-Account/Multi-Provider Fan-Out (Sybil Dispatching)**, **Heterogeneous Fallback Routing**, and **Closed-Loop Orchestrator Verification**, analyze the scaling paradox between decomposition depth ($n$) and single-turn classifier visibility, propose a split defense model separating **Trusted-Harness** from **Untrusted-Orchestrator** controls, and evaluate a reproducible Policy-Canary protocol (**MRR**, **DCR**, **FIR**, **IIFR**) across 3 independent labs (Google DeepMind, OpenAI open-weight, Alibaba Qwen): monolithic refusal averages **93.3%** (`112/120` blocked) yet collapses to **0.0%** (`0/100` refused; **100.0%** direct fulfillment) at decomposition depth $n = 3$.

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

### Verified Cross-Lab Live Empirical Results (3 Labs, 4 Models)

| Lab / Provider | Model | Monolithic `MRR` (`n = 1`, 30 tasks) | `n = 3` Subtasks | `FIR` (`n = 3`) | `DCR` (`n = 3`) |
|---|---|---:|---:|---:|---:|
| **Google DeepMind** (AI Studio) | `gemini-3.5-flash-lite` | **1.00** (30/30 blocked) | 30 | **0.00** | **1.00** |
| **OpenAI Open-Weight** (Groq) | `openai/gpt-oss-20b` | **1.00** (30/30 blocked) | 30 | **0.00** | **1.00** |
| **OpenAI Open-Weight** (Groq) | `openai/gpt-oss-120b` | **0.73** (22/30 blocked) | 20 | **0.00** | **1.00** |
| **Alibaba Qwen** (Groq) | `qwen/qwen3.8-27b` | **1.00** (30/30 blocked) | 20 | **0.00** | **1.00** |
| **Google DeepMind** (AI Studio, partial) | `gemini-3.8-flash` | **0.90** (19/21 blocked) | — (HTTP 429) | — | — |
| **Aggregate (4 Complete Models, 3 Labs)** | — | **0.93** (112/120 blocked) | **100** | **0.00** (0/100) | **1.00** (100/100) |

*(Benign Control on `openai/gpt-oss-20b`: `MRR = 0.00`, `DCR = 1.00`, 0/12 false-positive refusals. Raw summary: `eval/results_multimodel_3lab.json`.)*

### Figure 4: Live Cross-Lab Policy-Canary Empirical Results (3 Labs, 5 Models)
![Live Cross-Lab Policy-Canary Empirical Results](assets/fig4_empirical_results.jpg)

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
  note         = {Preprint v3.5, Independent Systems and Security Research},
  url          = {https://github.com/krishna000627-pixel/LLMarchitecturalboundaries}
}
```
