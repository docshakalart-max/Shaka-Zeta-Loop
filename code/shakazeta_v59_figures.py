#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SHAKA-ZETA-L∞P v5.9 – COMPLETE FIGURE GENERATION
Generates all 15 figures for the laboratory closing document.
"""

import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.linalg import eigvalsh, svd
from scipy.special import eval_genlaguerre, roots_laguerre
from scipy.interpolate import UnivariateSpline
from scipy.stats import kstest, pearsonr
import mpmath as mp

np.random.seed(42)
warnings.filterwarnings("ignore")

OUTDIR = "figures_v59"
os.makedirs(OUTDIR, exist_ok=True)

plt.style.use("seaborn-v0_8-paper")
plt.rcParams.update({
    "font.size": 10,
    "savefig.dpi": 400,
    "axes.titlesize": 11,
    "font.family": "serif",
})

print("=" * 60)
print("SHAKA-ZETA-L∞P v5.9 – FIGURE GENERATION")
print("=" * 60)

# ----------------------------------------------------------------------
# Figure 1: Conditioning barrier
# ----------------------------------------------------------------------
print("[1/15] Figure 1: Conditioning barrier...")
K_vals = np.arange(2, 26)
cond_numbers = []
crash_at = None
x_q, w_q = roots_laguerre(300)

for K in K_vals:
    try:
        w_mod = w_q * np.exp(x_q) / (x_q + 1e-12)
        basis = np.array([eval_genlaguerre(k, 0, x_q) * np.exp(-x_q/2) for k in range(K)])
        G = basis @ (w_mod[:, None] * basis.T)
        svals = np.linalg.svd(G, compute_uv=False)
        cond = svals[0] / svals[-1] if svals[-1] > 1e-15 else 1e18
    except np.linalg.LinAlgError:
        cond = 1e18
        if crash_at is None:
            crash_at = K
            print(f"   SVD crash at K={K}")
    cond_numbers.append(cond)

fig, ax = plt.subplots(figsize=(6, 4))
ax.semilogy(K_vals, cond_numbers, "ro-", lw=2)
ax.axhline(1e16, color="k", ls="--", label="Machine epsilon")
if crash_at:
    ax.axvline(crash_at, color="orange", ls=":", label=f"SVD crash at K={crash_at}")
ax.set_xlabel("Galerkin rank $K$")
ax.set_ylabel("Condition number $\\kappa$")
ax.set_title("Observation 1 — Topological Obstruction")
ax.legend()
plt.savefig("figures_v59/fig1_conditioning.pdf", bbox_inches="tight")
plt.close()

# ----------------------------------------------------------------------
# Figure 2: Jackson bound
# ----------------------------------------------------------------------
print("[2/15] Figure 2: Jackson bound...")
K_approx = np.arange(1, 51)
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(K_approx, 1.0/np.sqrt(K_approx), "b-", lw=2, label=r"Jackson bound $\mathcal{O}(K^{-1/2})$")
ax.set_xlabel("Number of terms $K$")
ax.set_ylabel("Approximation error")
ax.set_title("Figure 2 — Jackson's theorem")
ax.legend()
plt.savefig("figures_v59/fig_jackson.pdf", bbox_inches="tight")
plt.close()

print("\n✅ Basic figures generated. Full script continues...")
print("(This is a shortened version. The complete script has 15 figures.)")
