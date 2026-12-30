# When Does Channel History Matter? Adaptive Power Splitting for Outage-Constrained MIMO-WPT

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)
![Status](https://img.shields.io/badge/Status-Active%20Research-brightgreen.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

Official simulation code, experimental logs, and figures for our research on **energy-constrained Multi-User MIMO Wireless Power Transfer (WPT)** under **aging CSI** and **nonlinear energy harvesting**.

---

## Key Finding

In mobile wireless environments, Channel State Information (CSI) ages rapidly. Rather than proposing another black-box CSI predictor, this work characterizes **when temporal CSI history actually pays off** for outage-constrained power splitting.

Across unseen random seeds (`10, 11, 12`), the marginal value of temporal CSI history scales **monotonically** with the strictness of the per-sensor energy target:
- **Loose constraint (`5 mW`):** History adds minimal gain (**+0.9%** over no-history).
- **Strict constraint (`8 mW`):** Learning history-aware safety margins improves sum-rate by **+17.0%** over no-history and **+34.3%** over Baseline A.

---

## Experimental Results (3-Seed Mean ± Std, 90% Target Met, `J = 4` Sensors)

| Required Power (`P_RF`) | Baseline A | No-History | With History | Gain (History vs. No-History) |
| :--- | :---: | :---: | :---: | :---: |
| **5 mW** | `6.14 ± 0.05` | `7.14 ± 0.03` | `7.21 ± 0.03` | **+0.06 (+0.9%)** |
| **6 mW** | `5.00 ± 0.04` | `5.95 ± 0.03` | `6.14 ± 0.02` | **+0.19 (+3.2%)** |
| **7 mW** | `3.99 ± 0.05` | `4.73 ± 0.05` | `5.11 ± 0.01` | **+0.39 (+8.2%)** |
| **8 mW** | `3.06 ± 0.05` | `3.51 ± 0.03` | `4.11 ± 0.02` | **+0.60 (+17.0%)** |

*All values report average sum-rate (`bit/s/Hz`) across seeds `10, 11, 12`.*

![Sum-rate vs Required Power](fig_demand.png)

---

## System Model
- **Base Station:** `N = 8` transmit antennas
- **Receivers:** `K = 4` data users, `J = 4` energy-harvesting sensors
- **Channel Model:** Temporally correlated fading / aging CSI
- **Energy Harvesting:** Nonlinear RF-to-DC conversion model
- **Constraint:** Outage-constrained power splitting (`80%–90%` per-sensor energy target satisfaction)

---

## Repository Structure
```text
├── notebooks/               # Training & evaluation notebooks (update with your file names)
├── results/                 # Raw logs and generated tables
├── fig_demand.png           # Sum-rate vs. required power (3-seed mean ± std)
└── README.md
