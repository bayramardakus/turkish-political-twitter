# Turkish Political Twitter — Replication Repository

**Paper:** *Echo Chambers, Network Topology, and Digital Political Inequality: Computational Evidence from Turkish Political Twitter*  
**Author:** Bayram Arda KUŞ — Department of Electronics and Automation, Naci Topçuoğlu Vocational School, Gaziantep University, Gaziantep, Türkiye  
**ORCID:** [0000-0002-0921-9418](https://orcid.org/0000-0002-0921-9418)  
**Journal:** Chaos, Solitons & Fractals (under review)

---

## Overview

This repository contains the replication code and derived network statistics for a computational analysis of Turkish political Twitter activity during the 2023 electoral cycle.

The **Secim2023 dataset** (Harvard Dataverse, [doi:10.7910/DVN/QJA1ZW](https://doi.org/10.7910/DVN/QJA1ZW); published in *Scientific Reports*, [doi:10.1038/s41598-024-58006-w](https://doi.org/10.1038/s41598-024-58006-w)) tracks **1,387 Turkish politician accounts** via the Twitter Academic Research API (v2). September 2022 ego-network snapshots of six stratified accounts yield **136,355 unique follower accounts** forming the follower-overlap corpus.

The analysis combines five methodological frameworks:
- Louvain community detection + Laplacian spectral validation (Fiedler gap)
- Power-law degree distribution fitting (MLE / KS test, Gini coefficient)
- Degree-stratified SIR epidemic model for information diffusion
- Theil index decomposition of digital political voice inequality
- Friedkin–Johnsen opinion dynamics + Lyapunov stability analysis

---

## Repository Structure

```
├── README.md
├── requirements.txt
├── data/
│   ├── network_stats.csv               # Table 1: Observed vs. null-model statistics
│   ├── theil_decomposition.csv         # Table 2: Theil index decomposition
│   └── community_membership_anon.csv   # Anonymised account IDs + community labels
├── code/
│   ├── 01_network_analysis.py          # Community detection & spectral validation
│   ├── 02_degree_distribution.py       # Power-law fitting & Gini coefficient
│   ├── 03_sir_model.py                 # Degree-stratified SIR simulation
│   ├── 04_echo_chamber.py              # Echo-chamber intensity (KL divergence)
│   ├── 05_theil_index.py               # Theil decomposition & Lyapunov calibration
│   └── 06_figures.py                   # Reproduce all manuscript figures
└── figures/
    ├── fig1_eigenvalues.pdf             # Laplacian eigenvalue spectrum
    ├── fig2_degree_dist.pdf             # Follower-count distribution (bar chart)
    ├── fig3_sir_cascades.pdf            # SIR cascades — 2 panels (Gov. / Opp.)
    ├── fig4_community_echo.pdf          # Echo-chamber analysis — 3 panels
    └── fig_lyapunov.pdf                 # Lyapunov energy & de-polarisation threshold
```

---

## Data Notes

**Raw tweet data** cannot be shared under the Twitter/X Developer Agreement. This repository contains:
- Derived network statistics (Table 1, Table 2)
- SHA-256 anonymised account IDs with community membership labels
- Weighted edge counts (no content, no timestamps, no usernames)

Raw tweet IDs will be shared with credentialled researchers under the Twitter/X Academic Data Use Agreement upon request to the corresponding author.

**community_membership_anon.csv** columns:
| Column | Description |
|---|---|
| `account_id_sha256` | SHA-256 hash of Twitter numeric user ID |
| `community` | Louvain community label (1 = Government cluster, 2 = Opposition cluster) |
| `in_degree` | Weighted in-degree (follower-adjusted) |
| `betweenness_pct` | Betweenness centrality percentile (0–100) |

---

## Reproducing the Analysis

### Requirements

```bash
pip install -r requirements.txt
```

### Run order

```bash
python code/01_network_analysis.py      # Community detection + spectral gap
python code/02_degree_distribution.py   # Alpha MLE + KS test + Gini
python code/03_sir_model.py             # SIR cascades, R0 estimation
python code/04_echo_chamber.py          # Echo intensity + KL divergence per account
python code/05_theil_index.py           # Theil T decomposition + FJ calibration
python code/06_figures.py               # All figures → figures/
```

Each script is self-contained and reads from `data/`. Scripts 01–05 will print summary statistics matching the values reported in the paper.

---

## Key Results (Quick Reference)

| Metric | Value |
|---|---|
| Politician accounts tracked | 1,387 |
| Ego-networks analysed (Sept 2022) | 6 |
| Unique follower accounts | 136,355 |
| Partisan clusters detected | 2 |
| Intra-cluster Jaccard (mean) | 0.332 |
| Inter-cluster Jaccard (mean) | 0.004 |
| Intra:inter Jaccard ratio | 79:1 |
| Cross-partisan followers | 826 (0.61%) |
| Echo exclusivity — Gov. cluster | 99.3% |
| Echo exclusivity — Opp. cluster | 96.6% |
| Mean KL divergence (Gov.) | 0.19 |
| Mean KL divergence (Opp.) | 1.72 |
| Total Theil index (T) | 0.765 |
| Between-group share | 40.8% |
| Opp/Gov voice ratio | 5.3× |
| Lyapunov energy at equilibrium (E*) | 0.9980 |
| ρ(ΛW) — spectral radius | 0.033 |
| De-polarisation threshold (φ) | ≥ 142 (5,772× current exposure) |

---

## Citation

```bibtex
@article{ardakus2025turkish,
  title   = {Echo Chambers, Network Topology, and Digital Political Inequality:
             Computational Evidence from Turkish Political Twitter},
  author  = {{Arda Ku\c{s}}, Bayram},
  journal = {Chaos, Solitons \& Fractals},
  year    = {2025},
  note    = {Under review}
}
```

**Dataset:**
```bibtex
@misc{secim2023,
  title     = {\#Secim2023: First public dataset for studying Turkish general elections on Twitter/X},
  author    = {ViralLab, Sabancı University},
  year      = {2024},
  publisher = {Harvard Dataverse},
  doi       = {10.7910/DVN/QJA1ZW}
}
```

---

## Ethics and Data Protection

This study uses publicly available data collected via the Twitter Academic Research API. No experimental manipulation of human subjects was performed. Account identifiers are one-way hashed with SHA-256 prior to all analyses. Data collection and processing comply with the Twitter Developer Agreement and Policy and with applicable data-protection regulations (KVKK). Ethics board approval was not required for this study.

---

## License

Code: [MIT License](LICENSE)  
Data: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) — derived statistics only; raw data subject to Twitter/X ToS.
