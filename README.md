# When Does Channel History Matter? Adaptive Power Splitting for Outage-Constrained MIMO-WPT

Official simulation code and experimental results for our research on **energy-constrained Multi-User MIMO Wireless Power Transfer (WPT)** under **aging CSI** and **nonlinear energy harvesting**.

## Overview

In dynamic wireless environments, channel state information (CSI) quickly becomes outdated due to user and sensor mobility. Rather than proposing another black-box CSI predictor, this project investigates **when temporal CSI history actually pays off** for outage-constrained power splitting.

**Core Finding:** Across unseen random seeds (`10, 11, 12`), the marginal value of temporal CSI history scales **monotonically** with the strictness of the per-sensor energy requirement:
- At loose energy targets (**5 mW**), history provides minimal benefit (**+0.9%** sum-rate over no-history).
- At strict outage-constrained targets (**8 mW**), learning history-aware safety margins yields **+17.0%** higher sum-rate over no-history and **+34.3%** over Baseline A.

## Key Results (3-Seed Mean ± Std, 90% Target Met, `J = 4` Sensors)

| Required Power (`P_RF`) | Baseline A | No-History | With History | Gain (History vs. No-History) |
| :--- | :---: | :---: | :---: | :---: |
| **5 mW** | `6.14 ± 0.05` | `7.14 ± 0.03` | `7.21 ± 0.03` | **+0.06 (+0.9%)** |
| **6 mW** | `5.00 ± 0.04` | `5.95 ± 0.03` | `6.14 ± 0.02` | **+0.19 (+3.2%)** |
| **7 mW** | `3.99 ± 0.05` | `4.73 ± 0.05` | `5.11 ± 0.01` | **+0.39 (+8.2%)** |
| **8 mW** | `3.06 ± 0.05` | `3.51 ± 0.03` | `4.11 ± 0.02` | **+0.60 (+17.0%)** |

*(Sum-rate in bit/s/Hz averaged over seeds 10, 11, and 12.)*

![Sum-rate vs Required Power](fig_demand.png)

## System Setup
- **Base Station:** `N = 8` antennas
- **Receivers:** `K = 4` data users, `J = 4` energy-harvesting sensors
- **Channel & EH Model:** Aging CSI (temporal correlation), nonlinear energy harvesting
- **Reliability Constraint:** 80%–90% per-sensor energy target satisfaction

## Repository Structure
```text
├── notebooks/               # Colab/Jupyter notebooks for training & evaluation
├── fig_demand.png           # Main demand-scaling result figure
└── README.md
