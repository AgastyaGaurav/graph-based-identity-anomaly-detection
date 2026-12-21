# Graph-Based Compromised Identity Detection

> Heterogeneous graph-based detection of compromised identities by modelling temporal and contextual relationships across distributed authentication logs.

---

## Table of Contents

- [Overview](#overview)
- [Motivation](#motivation)
- [Research Gaps](#research-gaps)
- [Problem Statement](#problem-statement)
- [Objectives](#objectives)
- [Architecture & Methodology](#architecture--methodology)
- [Datasets](#datasets)
- [Evaluation Metrics](#evaluation-metrics)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Roadmap](#roadmap)
- [Limitations & Security Notes](#limitations--security-notes)
- [Licensing & Commercialization](#licensing--commercialization)
- [Contributing](#contributing)
- [Acknowledgments](#acknowledgments)

---

## Overview

Authentication verifies the identity of a user, device, or system before granting access to protected resources. Modern enterprises spread authentication across operating systems, cloud platforms, applications, and network services, producing high-volume logs containing user IDs, device IDs, timestamps, source/destination systems, and outcomes.

A **compromised identity** occurs when an unauthorized party controls legitimate credentials and accesses resources—often through unfamiliar devices, unusual login times, abnormal frequencies, or lateral movement across systems—without triggering obvious failed-login alerts.

---

## Motivation

- **Fragmented visibility:** Logs live in silos with differing schemas and identifiers, making cross-system identity reconstruction difficult.
- **Rule blind spots:** Attackers using valid credentials frequently blend into baseline traffic, limiting threshold or failed-login rules.
- **Relational signal:** Modelling users, devices, roles, applications, and authentication events as a graph surfaces anomalous connections and behavioral shifts.

---

## Research Gaps

1. **Authentication-Specific Gap:** Standards specify security requirements, yet fewer experimental studies compare authentication weaknesses across development approaches.
2. **Isolated Event Analysis Gap:** Event-level monitoring misses suspicious sequences that only emerge when correlating multiple logins, devices, and paths.
3. **Cross-System Correlation Gap:** Inconsistent formats and identifiers across platforms obscure unified identity behavior.
4. **Graph-Based Detection Gap:** Graph-derived features require rigorous benchmarking against conventional event-level baselines—motivating a **find → fix → retest** evaluation cycle.

---

## Problem Statement

Authentication vulnerabilities can arise from misapplied security requirements in both human-authored and AI-assisted code. In interconnected enterprise environments, adversaries with valid credentials evade isolated event checks. Existing monitoring struggles to capture multi-system relationships, unusual device transitions, unexpected access sequences, and deviations from historical user baselines.

---

## Objectives

1. Study compromised-identity attacks and authentication behavior patterns linked to credential misuse.
2. Review prior work on authentication monitoring, UEBA, graph-based anomaly detection, and temporal analysis.
3. Generate synthetic authentication datasets covering users, devices, roles, applications, and normal/compromised sessions.
4. Construct a heterogeneous graph capturing entities, events, and cross-system relationships.
5. Engineer temporal, behavioral, and graph-derived features for anomaly detection.
6. Implement baseline machine learning models for compromised-identity flagging.
7. Evaluate on **LANL Cyber1** authentication data and explore **CERT r4.2** as a supplementary source.
8. Compare event-level, temporal graph-based, and context-aware graph-based detection models.
9. Measure performance using **Precision**, **Recall**, **F1-score**, **PR-AUC**, and **false-positive** metrics.
10. Conduct feature importance and ablation studies to quantify graph and contextual contributions.

---

## Architecture & Methodology

```text
Auth Logs (LANL / CERT / Synthetic)
        │
        ▼
Normalization & Cross-System Entity Resolution
        │
        ├──► Event-Level Features (Baseline)
        │
        └──► Heterogeneous Graph Builder (Users, Devices, Roles, Apps, Events)
                    │
                    ▼
        Temporal & Contextual Feature / Graph Extraction
                    │
                    ▼
        Model Training & Comparison (Event vs. Temporal Graph vs. Context-Aware Graph)
                    │
                    ▼
        Metrics, Ablation & Find → Fix → Retest Verification
```

---

## Datasets

- **Synthetic Generator:** Controlled scenarios for normal logins, credential stuffing, device hopping, and privilege/app shifts.
- **LANL Cyber1:** Primary enterprise authentication benchmark (obtain separately per dataset terms; do not commit raw data).
- **CERT r4.2:** Supplementary insider/identity behavioral dataset (obtain separately per terms).

---

## Evaluation Metrics

- **Precision** & **Recall**
- **F1-score**
- **PR-AUC** (primary focus under severe class imbalance)
- **False-positive rates** & alert volume at operational thresholds
- **Feature importance & ablation** (isolating graph and temporal gains)

---

## Project Structure

```text
graph-based-anomaly-detection/
├── configs/                  # Experiment, graph schema, and threshold configs
├── data/
│   ├── raw/                  # Local-only datasets (gitignored)
│   ├── processed/            # Normalized logs and graph artifacts (gitignored)
│   └── synthetic/            # Synthetic scenario generators & samples
├── src/
│   ├── ingestion/            # Parsers for LANL, CERT, and custom logs
│   ├── graph/                # Heterogeneous graph construction & sampling
│   ├── features/             # Event, temporal, and graph feature pipelines
│   ├── models/               # Baselines and graph-based detectors
│   └── evaluation/           # Metrics, PR curves, and ablation runners
├── scripts/                  # CLI entry points (train, eval, retest)
├── tests/                    # Unit and regression tests
├── docs/                     # Architecture notes, diagrams, dissertation drafts
├── .gitignore
└── README.md
```

---

## Installation

```bash
git clone <your-repo-url>
cd graph-based-anomaly-detection
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

```bash
# 1. Generate or prepare input data
python scripts/prepare_data.py --config configs/default.yaml

# 2. Build heterogeneous graph & extract features
python scripts/build_graph.py --config configs/default.yaml

# 3. Train and compare event vs. graph models
python scripts/train.py --config configs/default.yaml

# 4. Run evaluation and ablation study
python scripts/evaluate.py --run-dir outputs/latest --ablation
```

---

## Configuration

Key parameters live under `configs/` (e.g., time-window sizes, edge types, negative sampling ratios, and target false-positive budgets). Keep secrets, API keys, and raw enterprise logs out of version control.

---

## Roadmap

- [ ] **Phase 1 — Foundation:** Log ingestion, synthetic generator, schema normalization, and event-level baseline.
- [ ] **Phase 2 — Graph & Features:** Heterogeneous graph builder, temporal/contextual features, and LANL Cyber1 pipeline.
- [ ] **Phase 3 — Comparative Evaluation:** Event vs. temporal vs. context-aware models, PR-AUC/FPR benchmarks, and ablation suite.
- [ ] **Phase 4 — Hardening & Retest:** Find → fix → retest loop on auth code paths, CERT r4.2 validation, and packaging.
- [ ] **Phase 5 — Enterprise Readiness (Optional):** Streaming ingestion, SIEM/IAM connectors, RBAC, audit trails, and deployment docs.

---

## Limitations & Security Notes

- **Dataset caveats:** Historical benchmark logs may not reflect modern SSO/MFA telemetry or zero-day token theft.
- **Alert fatigue:** High recall on rare compromises can elevate false positives without policy tuning.
- **Privacy:** Never commit PII, real credentials, or raw production logs to Git.

---

## Licensing & Commercialization

- **Current stance (Enterprise / Monetization track):** If commercializing as SaaS or enterprise software, keep core implementation code in a **Private repository** with **All Rights Reserved** (no permissive open-source license on proprietary code), and publish only sanitized docs/benchmarks if needed for academic review.
- **Alternative (Public portfolio + dual licensing):** Evaluate **AGPLv3** paired with a commercial license only after verifying institutional IP policies and third-party dataset/dependency terms.
- **Compliance check:** Confirm university/lab IP rules and verify commercial-use terms for all upstream libraries and datasets before licensing.

---

## Contributing

Contributions and academic feedback are welcome via issues or pull requests once scope and data-handling guidelines are agreed.

---

## Acknowledgments

Developed as an academic research project; thanks to advisors, peers, and maintainers of the underlying open-source and benchmark ecosystems.
