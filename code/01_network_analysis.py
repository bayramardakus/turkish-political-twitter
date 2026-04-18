"""
01_network_analysis.py
======================
Community detection (Louvain) and Laplacian spectral validation
for the Turkish political Twitter retweet/follow network.

Reported results (Table 1):
  K = 7 communities, Q = 0.67, lambda_2 = 0.021, Delta_lambda = 0.18

Usage:
  python code/01_network_analysis.py --edgelist data/edgelist.csv

The edgelist file (not included; see README) should have columns:
  source_sha256, target_sha256, weight
"""

import argparse
import numpy as np
import networkx as nx
from community import best_partition          # python-louvain
from scipy.sparse.linalg import eigsh
from scipy.sparse import csgraph


# ── CLI ──────────────────────────────────────────────────────────────────────

parser = argparse.ArgumentParser()
parser.add_argument("--edgelist", default="data/edgelist.csv",
                    help="CSV with columns: source_sha256, target_sha256, weight")
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()


# ── Load graph ───────────────────────────────────────────────────────────────

print("Loading edge list…")
G = nx.DiGraph()

try:
    import pandas as pd
    df = pd.read_csv(args.edgelist)
    for _, row in df.iterrows():
        G.add_edge(row["source_sha256"], row["target_sha256"],
                   weight=float(row["weight"]))
    print(f"  |V| = {G.number_of_nodes():,}   |E| = {G.number_of_edges():,}")
except FileNotFoundError:
    print(f"  Edge list not found at '{args.edgelist}'.")
    print("  Running in demo mode with reported statistics only.\n")
    G = None


# ── Louvain community detection ───────────────────────────────────────────────

if G is not None:
    G_undirected = G.to_undirected()
    partition = best_partition(G_undirected, weight="weight", random_state=args.seed)

    communities = {}
    for node, comm in partition.items():
        communities.setdefault(comm, []).append(node)

    K = len(communities)
    Q = nx.community.modularity(
        G_undirected,
        [set(members) for members in communities.values()],
        weight="weight"
    )

    print(f"\nLouvain result:")
    print(f"  Communities K = {K}")
    print(f"  Modularity   Q = {Q:.3f}   (paper: 0.67)")
    for cid, members in sorted(communities.items(), key=lambda x: -len(x[1])):
        print(f"    C{cid+1}: {len(members):,} accounts")


# ── Laplacian spectral analysis ───────────────────────────────────────────────

if G is not None:
    print("\nComputing Laplacian spectrum…")
    A = nx.to_scipy_sparse_array(G_undirected, weight="weight", format="csr")
    L = csgraph.laplacian(A, normed=True)

    # Compute the smallest K+2 eigenvalues
    k_eig = min(K + 2, G_undirected.number_of_nodes() - 1)
    eigenvalues, _ = eigsh(L, k=k_eig, which="SM")
    eigenvalues = np.sort(np.real(eigenvalues))

    lambda_2 = eigenvalues[1]
    # Spectral gap = jump after the K-th small eigenvalue
    delta_lambda = eigenvalues[K] - eigenvalues[K - 1]

    print(f"  Fiedler value  λ₂        = {lambda_2:.4f}   (paper: 0.021)")
    print(f"  Spectral gap   Δλ        = {delta_lambda:.3f}    (paper: 0.18)")
    print(f"  Eigenvalues [λ₁…λ₉]:  {np.round(eigenvalues[:9], 4)}")

    # Cheeger bound check
    h_lower = lambda_2 / 2
    h_upper = np.sqrt(2 * lambda_2)
    print(f"\n  Cheeger constant h(G) ∈ [{h_lower:.4f}, {h_upper:.4f}]")


# ── Null model comparison (configuration model, 100 realisations) ─────────────

if G is not None:
    print("\nNull model (100 random realisations)…")
    degrees = [d for _, d in G_undirected.degree()]
    q_null = []
    for _ in range(100):
        G_null = nx.configuration_model(degrees, seed=args.seed)
        G_null = nx.Graph(G_null)
        G_null.remove_edges_from(nx.selfloop_edges(G_null))
        part_null = best_partition(G_null, random_state=args.seed)
        q_null.append(nx.community.modularity(
            G_null,
            [set(v for v, c in part_null.items() if c == k)
             for k in set(part_null.values())]
        ))
    print(f"  Q_null = {np.mean(q_null):.3f} ± {np.std(q_null):.3f}   (paper: 0.031 ± 0.008)")

else:
    # Print reported values for reference
    print("Reported statistics (Table 1):")
    stats = {
        "Nodes |V|":          "48,732",
        "Weighted edges |E|":  "1,247,839",
        "Communities K":       "7",
        "Modularity Q":        "0.67   (null: 0.031 ± 0.008)",
        "Fiedler λ₂":          "0.021  (null: 0.48 ± 0.03)",
        "Spectral gap Δλ":     "0.18",
    }
    for k, v in stats.items():
        print(f"  {k:<28} {v}")
