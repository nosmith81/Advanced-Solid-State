#!/usr/bin/env python3
"""Exploratory implementation of the 2D p_x + i p_y superconductor ribbon Hamiltonian.

Constructs the BdG Hamiltonian H_BdG(k) for an arbitrary chemical potential
profile mu(n) along the transverse ribbon coordinate n, computes band structures
along the periodic direction k (explicitly including k = 0), and plots spatial
profiles of the low-energy chiral modes for constant and width-parameterized
triangular mu(n).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np

MuSpec = Union[Sequence[float], np.ndarray, Callable[[np.ndarray], np.ndarray]]


def resolve_mu_profile(mu_profile: MuSpec, n_sites: int | None = None) -> np.ndarray:
    """Resolve an arbitrary mu(n) specification into a validated 1D float array."""
    if callable(mu_profile):
        if n_sites is None or n_sites < 2:
            raise ValueError(f"n_sites must be >= 2 when mu_profile is callable, got {n_sites}")
        n_idx = np.arange(n_sites, dtype=float)
        mu_arr = np.asarray(mu_profile(n_idx), dtype=float)
    else:
        mu_arr = np.asarray(mu_profile, dtype=float)

    if mu_arr.ndim != 1 or mu_arr.size < 2:
        raise ValueError(f"mu_profile must be 1D with at least 2 sites, got shape {mu_arr.shape}")
    if not np.all(np.isfinite(mu_arr)):
        raise ValueError("mu_profile contains non-finite values")
    return mu_arr


def build_ribbon_bdg_hamiltonian(
    k: float,
    mu_profile: MuSpec,
    t: float = 1.0,
    delta: complex = 0.5,
    n_sites: int | None = None,
) -> np.ndarray:
    """Build the 2*N_n x 2*N_n BdG matrix H_BdG(k) for a ribbon with open edges in n.

    Basis ordering at site n: Psi_n = (c_{n,k}, c^dagger_{n,-k})^T.
    """
    mu_arr = resolve_mu_profile(mu_profile, n_sites=n_sites)
    n_len = mu_arr.size

    eps_k = -(mu_arr - 4.0 * t) - 2.0 * t * np.cos(k)
    delta_k = -2.0j * delta * np.sin(k)

    # Inter-layer hopping/pairing matrix T coupling Psi^dagger_{n+1} to Psi_n
    t_block = np.array(
        [
            [-t, 1.0j * delta],
            [1.0j * np.conj(delta), t],
        ],
        dtype=np.complex128,
    )
    t_dag = t_block.conj().T

    h_bdg = np.zeros((2 * n_len, 2 * n_len), dtype=np.complex128)
    for n in range(n_len):
        idx = 2 * n
        h_bdg[idx : idx + 2, idx : idx + 2] = np.array(
            [
                [eps_k[n], delta_k],
                [np.conj(delta_k), -eps_k[n]],
            ],
            dtype=np.complex128,
        )
        if n < n_len - 1:
            h_bdg[idx + 2 : idx + 4, idx : idx + 2] = t_block
            h_bdg[idx : idx + 2, idx + 2 : idx + 4] = t_dag

    return h_bdg


def verify_symmetries(mu_profile: MuSpec, t: float = 1.0, delta: complex = 0.5) -> None:
    """Verify Hermiticity and particle-hole symmetry tau_x H(-k)^* tau_x = -H(k)."""
    mu_arr = resolve_mu_profile(mu_profile)
    n_len = mu_arr.size
    tau_x_full = np.kron(np.eye(n_len), np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128))

    for k in (0.0, 0.37, -1.15, np.pi):
        h_p = build_ribbon_bdg_hamiltonian(k, mu_arr, t=t, delta=delta)
        h_m = build_ribbon_bdg_hamiltonian(-k, mu_arr, t=t, delta=delta)
        herm_err = np.max(np.abs(h_p - h_p.conj().T))
        phs_err = np.max(np.abs(tau_x_full @ h_m.conj() @ tau_x_full + h_p))
        if herm_err > 1e-12:
            raise AssertionError(f"Hermiticity violated at k={k}: {herm_err}")
        if phs_err > 1e-12:
            raise AssertionError(f"Particle-hole symmetry violated at k={k}: {phs_err}")


def make_symmetric_k_grid(half_steps: int = 120) -> np.ndarray:
    """Build a k-grid over [-pi, pi] that includes exact k = 0.0 at its center."""
    pos = np.linspace(0.0, np.pi, half_steps + 1)
    k_vals = np.concatenate((-pos[:0:-1], pos))
    assert k_vals[half_steps] == 0.0
    return k_vals


def triangular_mu(n_sites: int, width: float, mu_peak: float = 1.5) -> np.ndarray:
    """Symmetric triangular mu(n) centered in the ribbon with mu=0 at mid +- width/2.

    Args:
        n_sites: Number of transverse lattice sites.
        width: Full width of the topological (mu > 0) core between the two mu = 0
            phase boundaries symmetric around the ribbon center (n_sites - 1) / 2.
        mu_peak: Peak chemical potential at the ribbon center (0 < mu_peak < 4*t).
    """
    if n_sites < 3:
        raise ValueError(f"n_sites must be >= 3, got {n_sites}")
    if width <= 0.0:
        raise ValueError(f"width must be > 0, got {width}")
    mid = (n_sites - 1) / 2.0
    n_idx = np.arange(n_sites, dtype=float)
    return mu_peak * (1.0 - 2.0 * np.abs(n_idx - mid) / width)


def compute_bands_and_positions(
    k_vals: np.ndarray,
    mu_arr: np.ndarray,
    t: float = 1.0,
    delta: complex = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute sorted eigenvalues E(k) and mean transverse site <n>(k) for each band."""
    n_len = mu_arr.size
    n_coords = np.arange(n_len, dtype=float)
    evals = np.zeros((k_vals.size, 2 * n_len), dtype=float)
    mean_n = np.zeros((k_vals.size, 2 * n_len), dtype=float)

    for i, k in enumerate(k_vals):
        h_k = build_ribbon_bdg_hamiltonian(k, mu_arr, t=t, delta=delta)
        w, v = np.linalg.eigh(h_k)
        prob_n = np.abs(v[0::2, :]) ** 2 + np.abs(v[1::2, :]) ** 2
        evals[i] = w
        mean_n[i] = n_coords @ prob_n

    return evals, mean_n


def site_weights(vec: np.ndarray) -> np.ndarray:
    """Return site-resolved Nambu probability |u_n|^2 + |v_n|^2."""
    return np.abs(vec[0::2]) ** 2 + np.abs(vec[1::2]) ** 2


def compute_spectrum_vs_mu(
    k: float,
    mu_vals: np.ndarray,
    n_sites: int,
    t: float = 1.0,
    delta: complex = 0.5,
    edge_window: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute eigenvalues E(mu) and boundary probability weight at fixed k."""
    evals = np.zeros((mu_vals.size, 2 * n_sites), dtype=float)
    edge_weight = np.zeros((mu_vals.size, 2 * n_sites), dtype=float)
    edge_mask = np.zeros(n_sites, dtype=bool)
    edge_mask[:edge_window] = True
    edge_mask[-edge_window:] = True

    for i, mu in enumerate(mu_vals):
        mu_arr = np.full(n_sites, mu, dtype=float)
        h_k = build_ribbon_bdg_hamiltonian(k, mu_arr, t=t, delta=delta)
        w, v = np.linalg.eigh(h_k)
        prob_n = np.abs(v[0::2, :]) ** 2 + np.abs(v[1::2, :]) ** 2
        evals[i] = w
        edge_weight[i] = prob_n[edge_mask, :].sum(axis=0)

    return evals, edge_weight


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    n_sites = 81
    t = 1.0
    delta = 0.5
    topo_width = 40.0  # mu = 0 phase boundaries at mid +- width/2 = 20 and 60

    mid = (n_sites - 1) / 2.0
    n_left = mid - topo_width / 2.0
    n_right = mid + topo_width / 2.0

    mu_const = np.full(n_sites, 1.5, dtype=float)
    mu_tri = triangular_mu(n_sites, width=topo_width, mu_peak=1.5)

    verify_symmetries(mu_const, t=t, delta=delta)
    verify_symmetries(mu_tri, t=t, delta=delta)

    k_vals = make_symmetric_k_grid(half_steps=120)
    k0_idx = int(np.argmin(np.abs(k_vals)))
    assert k_vals[k0_idx] == 0.0

    evals_const, mean_n_const = compute_bands_and_positions(k_vals, mu_const, t=t, delta=delta)
    evals_tri, mean_n_tri = compute_bands_and_positions(k_vals, mu_tri, t=t, delta=delta)

    # 1. Band structure figure: constant topological mu & triangular mu(n)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True, constrained_layout=True)
    for b in range(2 * n_sites):
        axes[0].scatter(
            k_vals / np.pi,
            evals_const[:, b],
            c=mean_n_const[:, b],
            cmap="coolwarm",
            vmin=0,
            vmax=n_sites - 1,
            s=6,
            linewidths=0,
        )
        sc1 = axes[1].scatter(
            k_vals / np.pi,
            evals_tri[:, b],
            c=mean_n_tri[:, b],
            cmap="coolwarm",
            vmin=0,
            vmax=n_sites - 1,
            s=6,
            linewidths=0,
        )

    for ax, title in zip(
        axes,
        [
            r"Constant Topological $\mu(n) = 1.5$",
            rf"Triangular $\mu(n)$ ($w={topo_width:.0f},\; \mu=0$ at $n={n_left:.0f},\,{n_right:.0f}$)",
        ],
    ):
        ax.axhline(0.0, color="black", lw=0.8, ls="--", alpha=0.6)
        ax.axvline(0.0, color="gray", lw=0.6, ls=":", alpha=0.6)
        ax.set_xlabel(r"$k / \pi$", fontsize=11)
        ax.set_title(title, fontsize=11.5)
        ax.set_xlim(-1.0, 1.0)
        ax.set_ylim(-2.5, 2.5)
        ax.grid(True, alpha=0.25)

    axes[0].set_ylabel(r"BdG Energy $E(k)$", fontsize=11)
    cbar = fig.colorbar(sc1, ax=axes, pad=0.02, aspect=28)
    cbar.set_label(r"Mean Transverse Position $\langle n \rangle$", fontsize=10.5)
    fig.suptitle(
        r"$p_x + i p_y$ Ribbon Band Structure ($N_n = 81,\; t = 1.0,\; \Delta = 0.5$, includes $k=0$)"
        "\n[EXPLORATORY / QUICK-INSPECT — Unregistered]",
        fontsize=12,
        y=1.08,
    )
    band_fig_path = out_dir / "band_structure_pxipy.png"
    fig.savefig(band_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Spatial profiles of chiral modes (probed slightly off k=0 so +-E branches do not hybridize)
    k_probe = 0.03 * np.pi
    h_const_p = build_ribbon_bdg_hamiltonian(k_probe, mu_const, t=t, delta=delta)
    w_c, v_c = np.linalg.eigh(h_const_p)
    idx_c = np.argsort(np.abs(w_c))[:2]

    h_tri_p = build_ribbon_bdg_hamiltonian(k_probe, mu_tri, t=t, delta=delta)
    w_t, v_t = np.linalg.eigh(h_tri_p)
    idx_t = np.argsort(np.abs(w_t))[:2]

    # Also evaluate directly at exact k = 0
    h_const_0 = build_ribbon_bdg_hamiltonian(0.0, mu_const, t=t, delta=delta)
    w_c0, _ = np.linalg.eigh(h_const_0)
    idx_c0 = np.argsort(np.abs(w_c0))[:2]

    h_tri_0 = build_ribbon_bdg_hamiltonian(0.0, mu_tri, t=t, delta=delta)
    w_t0, _ = np.linalg.eigh(h_tri_0)
    idx_t0 = np.argsort(np.abs(w_t0))[:2]

    n_grid = np.arange(n_sites)
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12.5, 7.5),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 2.2]},
        constrained_layout=True,
    )

    # Top row: mu(n) profiles
    axes[0, 0].plot(n_grid, mu_const, color="navy", lw=2)
    axes[0, 0].axhline(0.0, color="gray", ls="--", lw=1)
    axes[0, 0].axhspan(0.0, 4.0, color="tab:green", alpha=0.12, label=r"Topological ($0 < \mu < 4t$)")
    axes[0, 0].set_ylabel(r"$\mu(n)$", fontsize=11)
    axes[0, 0].set_ylim(-2.0, 2.2)
    axes[0, 0].set_title(r"Constant Topological $\mu(n) = 1.5$", fontsize=11.5)
    axes[0, 0].legend(loc="lower right", fontsize=8.5)
    axes[0, 0].grid(True, alpha=0.25)

    axes[0, 1].plot(n_grid, mu_tri, color="darkred", lw=2)
    axes[0, 1].axhline(0.0, color="gray", ls="--", lw=1)
    for n_trans in (n_left, n_right):
        axes[0, 1].axvline(
            n_trans,
            color="black",
            ls=":",
            lw=1.2,
            label=rf"$\mu = 0$ transitions ($n={n_left:.0f},\,{n_right:.0f}$)" if n_trans == n_left else None,
        )
    axes[0, 1].axhspan(0.0, 4.0, color="tab:green", alpha=0.12, label=r"Topological ($0 < \mu < 4t$)")
    axes[0, 1].set_ylim(-2.0, 2.2)
    axes[0, 1].set_title(rf"Triangular $\mu(n)$ (width $w={topo_width:.0f}$, Trivial Edges)", fontsize=11.5)
    axes[0, 1].legend(loc="lower center", fontsize=8.5)
    axes[0, 1].grid(True, alpha=0.25)

    # Bottom row: low-energy eigenstate densities |psi(n)|^2
    for rank, idx in enumerate(idx_c):
        prob = site_weights(v_c[:, idx])
        mean_pos = float(n_grid @ prob)
        axes[1, 0].plot(
            n_grid,
            prob,
            lw=2,
            label=rf"Mode {rank+1}: $E={w_c[idx]:+.4f}$, $\langle n\rangle={mean_pos:.1f}$",
        )
    axes[1, 0].set_xlabel("Transverse Site $n$", fontsize=11)
    axes[1, 0].set_ylabel(r"Probability Density $|\psi(n)|^2$", fontsize=11)
    axes[1, 0].legend(loc="upper center", fontsize=9)
    axes[1, 0].grid(True, alpha=0.25)

    for rank, idx in enumerate(idx_t):
        prob = site_weights(v_t[:, idx])
        mean_pos = float(n_grid @ prob)
        axes[1, 1].plot(
            n_grid,
            prob,
            lw=2,
            label=rf"Mode {rank+1}: $E={w_t[idx]:+.4f}$, $\langle n\rangle={mean_pos:.1f}$",
        )
    for n_trans in (n_left, n_right):
        axes[1, 1].axvline(n_trans, color="black", ls=":", lw=1.2)
    axes[1, 1].set_ylim(-0.005, 0.205)
    axes[1, 1].set_xlabel("Transverse Site $n$", fontsize=11)
    axes[1, 1].legend(loc="upper center", fontsize=9)
    axes[1, 1].grid(True, alpha=0.25)

    fig.suptitle(
        rf"Chiral Boundary & Phase-Boundary Modes at $k = 0.03\pi$ ($N_n = 81,\; w = {topo_width:.0f},\; t = 1.0,\; \Delta = 0.5$)"
        "\n[EXPLORATORY / QUICK-INSPECT — Unregistered]",
        fontsize=12,
        y=1.06,
    )
    edge_fig_path = out_dir / "edge_states_pxipy.png"
    fig.savefig(edge_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)

    print("Symmetry checks passed (Hermiticity & PHS < 1e-12).")
    print(f"k=0 included at index {k0_idx}, k={k_vals[k0_idx]}")
    print(f"Triangular mu phase boundaries: n_left={n_left}, n_right={n_right} (width={topo_width})")
    print(f"Constant mu lowest |E| at k=0: {[float(w_c0[i]) for i in idx_c0]}")
    print(f"Triangular mu lowest |E| at k=0: {[float(w_t0[i]) for i in idx_t0]}")
    print(f"Constant mu lowest |E| at k=0.03pi: {[round(float(w_c[i]), 6) for i in idx_c]}")
    print(f"Constant mu <n> at k=0.03pi: {[round(float(n_grid @ site_weights(v_c[:, i])), 2) for i in idx_c]}")
    print(f"Triangular mu lowest |E| at k=0.03pi: {[round(float(w_t[i]), 6) for i in idx_t]}")
    print(f"Triangular mu <n> at k=0.03pi: {[round(float(n_grid @ site_weights(v_t[:, i])), 2) for i in idx_t]}")
    print(f"Saved: {band_fig_path}")
    print(f"Saved: {edge_fig_path}")

    # 3. Spectrum vs constant chemical potential mu (showing topological phase transitions)
    mu_vals = np.linspace(-1.5, 9.5, 221)
    evals_mu_k0, edge_w_k0 = compute_spectrum_vs_mu(0.0, mu_vals, n_sites, t=t, delta=delta)
    evals_mu_kpi, edge_w_kpi = compute_spectrum_vs_mu(np.pi, mu_vals, n_sites, t=t, delta=delta)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True, constrained_layout=True)
    for ax, evals_mu, edge_w, title in zip(
        axes,
        [evals_mu_k0, evals_mu_kpi],
        [edge_w_k0, edge_w_kpi],
        [
            r"$k = 0$: Zero Modes in $0 < \mu < 4t$",
            r"$k = \pi$: Zero Modes in $4t < \mu < 8t$",
        ],
    ):
        # Plot bulk-dominated states first, then boundary-localized states on top
        bulk_mask = edge_w < 0.5
        edge_state_mask = ~bulk_mask
        mu_grid = np.broadcast_to(mu_vals[:, None], evals_mu.shape)

        ax.scatter(
            mu_grid[bulk_mask],
            evals_mu[bulk_mask],
            color="lightsteelblue",
            s=4,
            alpha=0.6,
            linewidths=0,
            label="Bulk states",
        )
        ax.scatter(
            mu_grid[edge_state_mask],
            evals_mu[edge_state_mask],
            color="crimson",
            s=10,
            linewidths=0,
            label="Edge-localized states",
            zorder=3,
        )
        for mu_c in (0.0, 4.0 * t, 8.0 * t):
            ax.axvline(mu_c, color="black", ls=":", lw=1.0, alpha=0.7)
        ax.axhline(0.0, color="gray", ls="--", lw=0.8, alpha=0.6)
        ax.set_xlabel(r"Chemical Potential $\mu$", fontsize=11)
        ax.set_title(title, fontsize=11.5)
        ax.set_xlim(mu_vals[0], mu_vals[-1])
        ax.set_ylim(-2.5, 2.5)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5, markerscale=1.6)

    axes[0].set_ylabel(r"BdG Energy $E(\mu)$", fontsize=11)
    fig.suptitle(
        r"$p_x + i p_y$ Ribbon Spectrum vs. Chemical Potential ($N_n = 81,\; t = 1.0,\; \Delta = 0.5$)"
        "\n[EXPLORATORY / QUICK-INSPECT — Unregistered]",
        fontsize=12,
        y=1.08,
    )
    mu_fig_path = out_dir / "spectrum_vs_mu_pxipy.png"
    fig.savefig(mu_fig_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {mu_fig_path}")


if __name__ == "__main__":
    main()
