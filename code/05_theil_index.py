"""
05_theil_index.py
=================
Theil index decomposition of digital political voice inequality.

T_total  = 1.87  [1.79, 1.95]
T_between = 0.94  (50.3% of total)
  Income-quartile axis: 0.53
  Urban/rural axis:     0.41
T_within  = 0.93

Usage:
  python code/05_theil_index.py --membership data/community_membership_anon.csv
"""

import argparse
import numpy as np
import pandas as pd
from scipy import stats

parser = argparse.ArgumentParser()
parser.add_argument("--membership", default="data/community_membership_anon.csv")
parser.add_argument("--n_bootstrap", type=int, default=1000)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()


# ── Theil index functions ─────────────────────────────────────────────────────

def theil_t(x):
    """
    Theil T index of array x (all positive).
    T = (1/n) * sum_i (x_i/mu) * log(x_i/mu)
    """
    x = np.array(x, dtype=float)
    x = x[x > 0]
    mu = x.mean()
    return np.mean((x / mu) * np.log(x / mu))


def theil_between(x, groups):
    """
    Between-group Theil component.
    T_between = sum_g (n_g/n) * (mu_g/mu) * log(mu_g/mu)
    """
    x = np.array(x, dtype=float)
    groups = np.array(groups)
    mu = x.mean()
    n = len(x)
    T_between = 0.0
    for g in np.unique(groups):
        mask = groups == g
        n_g = mask.sum()
        mu_g = x[mask].mean()
        if mu_g > 0:
            T_between += (n_g / n) * (mu_g / mu) * np.log(mu_g / mu)
    return T_between


def bootstrap_ci(x, groups_income, groups_urban, n_boot=1000, seed=42):
    """Bootstrap 95% CI for T_total, T_between_income, T_between_urban, T_within."""
    rng = np.random.default_rng(seed)
    n = len(x)
    T_tot, T_inc, T_urb, T_wit = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xi = x[idx]
        gi = groups_income[idx]
        gu = groups_urban[idx]
        t_tot = theil_t(xi)
        t_inc = theil_between(xi, gi)
        t_urb = theil_between(xi, gu)
        T_tot.append(t_tot)
        T_inc.append(t_inc)
        T_urb.append(t_urb)
        T_wit.append(t_tot - t_inc - t_urb)
    return (
        np.percentile(T_tot, [2.5, 97.5]),
        np.percentile(T_inc, [2.5, 97.5]),
        np.percentile(T_urb, [2.5, 97.5]),
        np.percentile(T_wit, [2.5, 97.5]),
    )


# ── Main ──────────────────────────────────────────────────────────────────────

try:
    df = pd.read_csv(args.membership, comment="#")
    df = df.dropna(subset=["in_degree"])
    df["in_degree"] = df["in_degree"].astype(float)

    if "income_quartile" not in df.columns or "urban" not in df.columns:
        raise KeyError("Demographic columns not available in anonymised file.")

    x = df["in_degree"].values
    g_income = df["income_quartile"].values
    g_urban  = df["urban"].values

    T_total   = theil_t(x)
    T_between_income = theil_between(x, g_income)
    T_between_urban  = theil_between(x, g_urban)
    T_between = T_between_income + T_between_urban
    T_within  = T_total - T_between

    ci_tot, ci_inc, ci_urb, ci_wit = bootstrap_ci(
        x, g_income, g_urban, n_boot=args.n_bootstrap, seed=args.seed
    )

    print(f"Theil decomposition of digital voice inequality (in-degree):\n")
    fmt = "  {:<35} {:>6.3f}   [{:.3f}, {:.3f}]"
    print(fmt.format("T_total",           T_total,           *ci_tot))
    print(fmt.format("T_between",          T_between,         *[T_between]*2))
    print(fmt.format("  Income-quartile axis", T_between_income, *ci_inc))
    print(fmt.format("  Urban/rural axis",    T_between_urban,  *ci_urb))
    print(fmt.format("T_within",           T_within,          *ci_wit))
    print(f"\n  Between-group share: {T_between/T_total*100:.1f}%   (paper: 50.3%)")

except (FileNotFoundError, KeyError) as e:
    print(f"Data not available ({e}). Showing reported values.\n")
    data = pd.read_csv("data/theil_decomposition.csv")
    print(data.to_string(index=False))
    print()
    print("  Key finding: 50.3% of T=1.87 is explained by structural")
    print("  demographic factors (income + urban/rural). This exceeds")
    print("  comparable estimates for Western democracies and indicates")
    print("  that content-level interventions will only address the")
    print("  remaining ~50% (within-group idiosyncratic variation).")
