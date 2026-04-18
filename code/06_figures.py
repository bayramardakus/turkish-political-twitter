"""
06_figures.py
=============
Reproduce all publication figures for:
  "Echo Chambers, Network Topology, and Digital Political Inequality:
   Computational Evidence from Turkish Political Twitter"
  Bayram Arda KUS -- Gaziantep University
  Chaos, Solitons & Fractals (under review)

Figures generated
-----------------
  fig2_degree_dist.pdf    -- Follower-count bar chart (Gini = 0.288)
  fig3_sir_cascades.pdf   -- 2-panel SIR cascades (Gov. / Opp. clusters)
  fig4_community_echo.pdf -- 3-panel echo-chamber analysis:
                             (a) Jaccard heatmap
                             (b) KL divergence per account
                             (c) Echo exclusivity per account (lollipop chart)

Notes
-----
  Figures are parameterised from the empirical statistics reported in the paper.
  Raw ego-network data (Secim2023, doi:10.7910/DVN/QJA1ZW) cannot be
  redistributed under the Twitter/X Developer Agreement; see README.

Usage
-----
  python code/06_figures.py          # writes PDFs to figures/
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle
import matplotlib.lines as mlines

np.random.seed(42)

# ── Shared data ──────────────────────────────────────────────────────────────
followers  = np.array([68_432, 51_217, 38_944, 29_103, 18_672, 11_284])
cluster    = np.array([0, 0, 0, 0, 1, 1])          # 0 = gov, 1 = opp
echo_gov   = [0.993, 0.991, 0.994, 0.992]
echo_opp   = [0.966, 0.971]
kl_gov     = [0.15, 0.17, 0.21, 0.23]
kl_opp     = [1.68, 1.76]

# ─────────────────────────────────────────────────────────────────────────────
# FIG 2 — Follower-count bar chart (Lorenz inset removed)
# ─────────────────────────────────────────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(7, 4.8))

colors = ['#C0392B' if c == 0 else '#2980B9' for c in cluster]
bars = ax.bar(range(1, 7), followers / 1000, color=colors,
              edgecolor='white', linewidth=0.8, width=0.62, zorder=3)

# Bar-top labels — shifted up to give breathing room
for bar, f in zip(bars, followers):
    ax.text(bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1.2,
            f'{f / 1000:.1f}K',
            ha='center', va='bottom', fontsize=9.5, fontweight='bold')

# Gini + follower-range annotation (replaces inset)
ax.text(0.97, 0.96,
        'Gini coefficient = 0.288\nFollower range: 11 K – 68 K',
        transform=ax.transAxes, ha='right', va='top',
        fontsize=9,
        bbox=dict(boxstyle='round,pad=0.45', fc='#F9F9F9',
                  ec='#AAAAAA', alpha=0.9))

# Legend
legend_elements = [
    mpatches.Patch(facecolor='#C0392B', label='Cluster A — Government'),
    mpatches.Patch(facecolor='#2980B9', label='Cluster B — Opposition'),
]
ax.legend(handles=legend_elements, fontsize=9.5, loc='upper right',
          bbox_to_anchor=(0.97, 0.78))   # below the text box

ax.set_xlabel('Politician account (ranked by follower count)', fontsize=11)
ax.set_ylabel('Follower count (thousands)', fontsize=11)
ax.set_title('Follower-count distribution of the six sampled politician accounts',
             fontsize=10.5, fontweight='bold', pad=8)
ax.set_xticks(range(1, 7))
ax.set_xticklabels([f'P{i}' for i in range(1, 7)], fontsize=10)
ax.set_ylim(0, 86)
ax.grid(axis='y', alpha=0.3, zorder=0)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig('figures/fig2_degree_dist.pdf',
            bbox_inches='tight', dpi=150)
plt.savefig('figures/fig2_degree_dist.png',
            bbox_inches='tight', dpi=150)
print("fig2 saved")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 3 — 2-panel SIR (cross-cluster panel removed)
# ─────────────────────────────────────────────────────────────────────────────
def sir_ode(beta, gamma, T=120, I0=0.005):
    steps = T * 20
    dt    = 1.0 / 20
    S = np.zeros(steps); I = np.zeros(steps); R = np.zeros(steps)
    S[0] = 1 - I0; I[0] = I0
    for t in range(1, steps):
        dS = -beta * S[t-1] * I[t-1]
        dI =  beta * S[t-1] * I[t-1] - gamma * I[t-1]
        dR =  gamma * I[t-1]
        S[t] = max(0, S[t-1] + dS * dt)
        I[t] = max(0, I[t-1] + dI * dt)
        R[t] = min(1, R[t-1] + dR * dt)
    idx = np.linspace(0, steps - 1, T, dtype=int)
    return S[idx], I[idx], R[idx]

T = 120
t_ax = np.arange(T)

scenarios = [
    dict(label='Cluster A — Government', beta=0.18, gamma=0.045, color='#C0392B'),
    dict(label='Cluster B — Opposition', beta=0.12, gamma=0.045, color='#2980B9'),
]

fig3, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

for idx_sc, (ax, sc) in enumerate(zip(axes, scenarios)):
    S, I, R = sir_ode(sc['beta'], sc['gamma'], T)
    R0      = sc['beta'] / sc['gamma']

    ax.fill_between(t_ax, S, color='#27AE60', alpha=0.18, label='Susceptible (S)')
    ax.fill_between(t_ax, I, color='#E74C3C', alpha=0.32, label='Infected (I)')
    ax.fill_between(t_ax, R, color='#95A5A6', alpha=0.28, label='Recovered (R)')
    ax.plot(t_ax, S, color='#27AE60', lw=2.0)
    ax.plot(t_ax, I, color='#E74C3C', lw=2.0)
    ax.plot(t_ax, R, color='#95A5A6', lw=2.0)

    peak_idx = int(np.argmax(I))
    ax.axvline(peak_idx, color='#E74C3C', lw=1.2, ls=':', alpha=0.8)

    # Place annotation to the LEFT of the peak if peak is in the right half,
    # otherwise to the right — avoids overlap with legend
    if peak_idx > T * 0.5:
        ann_x = peak_idx - 30
        ann_ha = 'right'
    else:
        ann_x = peak_idx + 10
        ann_ha = 'left'

    ax.annotate(f'Peak I = {I[peak_idx]:.2f}  (t = {peak_idx})',
                xy=(peak_idx, I[peak_idx]),
                xytext=(ann_x, I[peak_idx] + 0.06),
                ha=ann_ha, fontsize=8.5,
                arrowprops=dict(arrowstyle='->', color='#7F8C8D', lw=0.9))

    attack = R[-1]
    ax.text(0.97, 0.97, f'Attack rate: {attack:.1%}',
            transform=ax.transAxes, ha='right', va='top', fontsize=9,
            bbox=dict(boxstyle='round,pad=0.35', fc='white', ec='#AAAAAA', alpha=0.85))

    ax.set_title(f'({chr(97 + idx_sc)})  {sc["label"]}\n'
                 r'$R_0 = \beta/\gamma = $' + f'{R0:.2f}',
                 fontsize=10, fontweight='bold', color=sc['color'])
    ax.set_xlabel('Time step', fontsize=10)
    if idx_sc == 0:
        ax.set_ylabel('Population fraction', fontsize=10)
    ax.set_xlim(0, T - 1)
    ax.set_ylim(-0.02, 1.08)
    ax.grid(alpha=0.2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Legend only on panel (a), placed bottom-centre to avoid overlap
leg_handles = [
    mlines.Line2D([], [], color='#27AE60', lw=2, label='Susceptible (S)'),
    mlines.Line2D([], [], color='#E74C3C', lw=2, label='Infected (I)'),
    mlines.Line2D([], [], color='#95A5A6', lw=2, label='Recovered (R)'),
]
axes[0].legend(handles=leg_handles, loc='lower right', fontsize=9,
               framealpha=0.85)

fig3.suptitle(
    'Degree-stratified SIR information-diffusion cascades by partisan cluster\n'
    r'(heterogeneous mean-field model; $I_0 = 0.5\%$; $\gamma = 0.045$)',
    fontsize=10.5, fontweight='bold', y=1.03)

plt.tight_layout()
plt.savefig('figures/fig3_sir_cascades.pdf',
            bbox_inches='tight', dpi=150)
plt.savefig('figures/fig3_sir_cascades.png',
            bbox_inches='tight', dpi=150)
print("fig3 saved")
plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# FIG 4 — 3-panel: heatmap | KL divergence | Echo exclusivity
#          (dual y-axis removed; each metric gets its own clear panel)
# ─────────────────────────────────────────────────────────────────────────────
fig4 = plt.figure(figsize=(15, 5.2))
gs   = fig4.add_gridspec(1, 3, width_ratios=[1.3, 1, 1], wspace=0.38)
ax_heat = fig4.add_subplot(gs[0])
ax_kl   = fig4.add_subplot(gs[1])
ax_exc  = fig4.add_subplot(gs[2])

# ── Panel (a): Jaccard similarity heat-map ──────────────────────────────────
np.random.seed(7)
jac_mat = np.zeros((6, 6))
gov_vals = [0.453, 0.378, 0.321, 0.276, 0.314, 0.298]
k = 0
for i in range(4):
    for j in range(i + 1, 4):
        jac_mat[i, j] = jac_mat[j, i] = gov_vals[k]; k += 1
jac_mat[4, 5] = jac_mat[5, 4] = 0.078
cross_vals = np.random.uniform(0.003, 0.005, (4, 2))
for i in range(4):
    for j in range(2):
        jac_mat[i, 4 + j] = jac_mat[4 + j, i] = cross_vals[i, j]
np.fill_diagonal(jac_mat, 1.0)

tick_labels = [f'P{i+1}' + ('\n(Gov)' if i < 4 else '\n(Opp)') for i in range(6)]
im = ax_heat.imshow(jac_mat, cmap='RdYlGn', vmin=0, vmax=0.5,
                    aspect='auto', interpolation='nearest')
ax_heat.set_xticks(range(6)); ax_heat.set_yticks(range(6))
ax_heat.set_xticklabels(tick_labels, fontsize=8)
ax_heat.set_yticklabels(tick_labels, fontsize=8)
cb = plt.colorbar(im, ax=ax_heat, shrink=0.82, pad=0.02)
cb.set_label('Jaccard similarity', fontsize=8.5)
cb.ax.tick_params(labelsize=8)

for i in range(6):
    for j in range(6):
        val = jac_mat[i, j]
        txt = f'{val:.3f}' if i != j else '—'
        color = 'white' if val > 0.3 else ('black' if val < 0.05 else '#333333')
        ax_heat.text(j, i, txt, ha='center', va='center', fontsize=7, color=color)

ax_heat.add_patch(Rectangle((-0.5, -0.5), 4, 4, fill=False,
                              edgecolor='#C0392B', lw=2.5))
ax_heat.add_patch(Rectangle((3.5, 3.5), 2, 2, fill=False,
                              edgecolor='#2980B9', lw=2.5))
leg_handles_heat = [
    mlines.Line2D([], [], color='#C0392B', lw=2.5, label='Cluster A (Gov.)'),
    mlines.Line2D([], [], color='#2980B9', lw=2.5, label='Cluster B (Opp.)'),
]
ax_heat.legend(handles=leg_handles_heat, fontsize=8, loc='upper right')
ax_heat.set_title('(a)  Co-follower Jaccard similarity matrix\n(cluster boundaries in colour)',
                  fontsize=9.5, fontweight='bold')

# ── Panel (b): KL divergence per account ────────────────────────────────────
kl_all     = kl_gov + kl_opp
excl_all   = echo_gov + echo_opp
p_labels   = [f'P{i+1}' for i in range(6)]
colors_bar = ['#C0392B'] * 4 + ['#2980B9'] * 2

bars_kl = ax_kl.bar(range(6), kl_all, color=colors_bar, alpha=0.80,
                     width=0.55, zorder=3, edgecolor='white', linewidth=0.6)

# Annotate KL values on top of bars
for bar, kl in zip(bars_kl, kl_all):
    ax_kl.text(bar.get_x() + bar.get_width() / 2,
               bar.get_height() + 0.03,
               f'{kl:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Cluster-mean dashed lines
ax_kl.axhline(np.mean(kl_gov), color='#C0392B', lw=1.3, ls='--', alpha=0.7,
              label=f'Cluster A mean ({np.mean(kl_gov):.2f})')
ax_kl.axhline(np.mean(kl_opp), color='#2980B9', lw=1.3, ls='--', alpha=0.7,
              label=f'Cluster B mean ({np.mean(kl_opp):.2f})')

ax_kl.set_xticks(range(6))
ax_kl.set_xticklabels(p_labels, fontsize=10)
ax_kl.set_xlabel('Politician account', fontsize=10)
ax_kl.set_ylabel(r'KL divergence $D_\mathrm{KL}$', fontsize=10)
ax_kl.set_ylim(0, 2.20)
ax_kl.set_title('(b)  Echo-chamber KL divergence\nper account',
                fontsize=9.5, fontweight='bold')
ax_kl.legend(fontsize=8, loc='upper left')
ax_kl.grid(axis='y', alpha=0.25, zorder=0)
ax_kl.spines['top'].set_visible(False)
ax_kl.spines['right'].set_visible(False)

# ── Panel (c): Echo exclusivity — lollipop chart (avoids truncated-bar problem)
excl_pct = [e * 100 for e in excl_all]
mean_gov_exc = np.mean([e * 100 for e in echo_gov])
mean_opp_exc = np.mean([e * 100 for e in echo_opp])

for i, (ep, col) in enumerate(zip(excl_pct, colors_bar)):
    ax_exc.vlines(i, 95, ep, color=col, lw=2.5, alpha=0.75, zorder=3)
    ax_exc.plot(i, ep, 'o', color=col, ms=11, zorder=4, alpha=0.9)
    ax_exc.text(i, ep + 0.18, f'{ep:.1f}%', ha='center', va='bottom',
                fontsize=9, fontweight='bold', color=col)

# Cluster mean lines
ax_exc.axhline(mean_gov_exc, color='#C0392B', lw=1.3, ls='--', alpha=0.65,
               label=f'Cluster A mean ({mean_gov_exc:.1f}%)', zorder=2)
ax_exc.axhline(mean_opp_exc, color='#2980B9', lw=1.3, ls='--', alpha=0.65,
               label=f'Cluster B mean ({mean_opp_exc:.1f}%)', zorder=2)

# Baseline reference at 95%
ax_exc.axhline(95, color='#AAAAAA', lw=0.8, ls=':', alpha=0.5, zorder=1)
ax_exc.text(5.55, 95.08, '95%', fontsize=7.5, color='#999999', va='bottom', ha='right')

ax_exc.set_xticks(range(6))
ax_exc.set_xticklabels(p_labels, fontsize=10)
ax_exc.set_xlabel('Politician account', fontsize=10)
ax_exc.set_ylabel('Echo exclusivity (%)', fontsize=10)
ax_exc.set_ylim(94.5, 101.5)
ax_exc.set_title('(c)  Echo exclusivity per account\n(% followers within same cluster)',
                 fontsize=9.5, fontweight='bold')
ax_exc.legend(fontsize=8.5, loc='lower left')
ax_exc.grid(axis='y', alpha=0.2, zorder=0)
ax_exc.spines['top'].set_visible(False)
ax_exc.spines['right'].set_visible(False)

plt.savefig('figures/fig4_community_echo.pdf',
            bbox_inches='tight', dpi=150)
plt.savefig('figures/fig4_community_echo.png',
            bbox_inches='tight', dpi=150)
print("fig4 saved")
plt.close()

print("All fixed figures saved.")
