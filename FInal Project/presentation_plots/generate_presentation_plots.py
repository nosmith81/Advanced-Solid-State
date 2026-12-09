#!/usr/bin/env python3
"""Generate official light-theme presentation figures for the 2D p_x + i p_y ribbon.

Uses a smooth adiabatic flat-top (tanh-plateau) chemical potential profile mu(n)
so the k_m = 0 gap closes cleanly at mu_0 = 0.0 while keeping both chiral edge
modes strictly inside the ribbon on the mu(n) = 0 phase boundaries.

See Main_Vault/Active/Inbox/PxiPy Degenerate k=0 Chiral Velocity Projection.md
for the derivation and citations of the k_m = 0 chiral velocity projection and
the adiabatic local bulk BdG spectrum.

Exports 19 standalone figures (each as 300-DPI PNG and SVG) organized under
presentation_plots/:
  - bandstructure_mu/
  - bandstructure_delta/
  - bandstructure_delta/trivial/
  - eigenspectrum/
  - transverse_modes/chiral_separated/
  - transverse_modes/bdg_density/
  - ribbon_schematic/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SCRIPT_DIR = Path(__file__).resolve().parent
EXPLORATORY_DIR = SCRIPT_DIR.parent / "exploratory"
sys.path.insert(0, str(EXPLORATORY_DIR))

from pxipy_ribbon import (  # noqa: E402
    build_ribbon_bdg_hamiltonian,
    make_symmetric_k_grid,
    site_weights,
    verify_symmetries,
)

# Unified presentation palette
BLUE = "#1D4ED8"        # Left phase boundary (n_L), negative velocity v_m < 0
RED = "#DC2626"         # Right phase boundary (n_R), positive velocity v_m > 0
BULK_GRAY = "#B8C0CC"   # Bulk bands
ZERO_BLACK = "#000000"  # E = 0 zero mode in k_m = 0 eigenspectrum
TOPO_TINT = "#2E7D32"   # Low-alpha shading for topological (mu > 0) regions
TRIVIAL_BG = "#F1F5F9"  # Soft tint for trivial regions in ribbon schematic

CHIRAL_CMAP = LinearSegmentedColormap.from_list("chiral_bwr", [BLUE, BULK_GRAY, RED])

N_SITES = 161
N_MID = (N_SITES - 1) / 2.0  # 80.0
R_PLATEAU = 40.0             # Half-width of smooth central plateau
XI_WALL = 10.0               # Smooth domain-wall transition width
DEPTH = 3.0                  # Center-to-edge drop: mu_edge = mu_0 - DEPTH
T_HOP = 1.0
DELTA_DEFAULT = 0.5


def configure_style() -> None:
    """Apply clean light presentation matplotlib defaults."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 12,
            "axes.titlesize": 14,
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "axes.linewidth": 1.1,
            "axes.edgecolor": "#1F2937",
            "text.color": "#111827",
            "axes.labelcolor": "#111827",
            "xtick.color": "#111827",
            "ytick.color": "#111827",
        }
    )


def smooth_plateau_mu(
    mu_0: float,
    n_coords: np.ndarray | None = None,
    n_sites: int = N_SITES,
    r_plateau: float = R_PLATEAU,
    xi_wall: float = XI_WALL,
    depth: float = DEPTH,
) -> np.ndarray:
    """Smooth C^inf adiabatic tanh-plateau potential centered at n_mid with peak mu_0."""
    mid = (n_sites - 1) / 2.0
    n_idx = np.arange(n_sites, dtype=float) if n_coords is None else np.asarray(n_coords, dtype=float)
    p = 0.5 * (
        np.tanh((n_idx - (mid - r_plateau)) / xi_wall)
        - np.tanh((n_idx - (mid + r_plateau)) / xi_wall)
    )
    p_mid = 0.5 * (np.tanh(r_plateau / xi_wall) - np.tanh(-r_plateau / xi_wall))
    return mu_0 - depth * (1.0 - p / p_mid)


def find_mu_zero_crossings(mu_arr: np.ndarray) -> list[float]:
    """Return linearly interpolated transverse coordinates n where mu(n) crosses 0."""
    crossings: list[float] = []
    for n in range(mu_arr.size - 1):
        y0, y1 = mu_arr[n], mu_arr[n + 1]
        if y0 == 0.0:
            crossings.append(float(n))
        elif y0 * y1 < 0.0:
            frac = -y0 / (y1 - y0)
            crossings.append(float(n + frac))
    if mu_arr[-1] == 0.0:
        crossings.append(float(mu_arr.size - 1))
    return crossings


def project_k0_chiral_modes(
    mu_arr: np.ndarray,
    t: float = T_HOP,
    delta: complex = DELTA_DEFAULT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project the lowest-2 |E| states at k_m = 0 onto chiral velocity v_m eigenstates.

    At k_m = 0, the two chiral modes are degenerate at E = 0; diagonalizing the
    projected velocity operator v_m(0) = dH/dk_m|_{k_m=0} separates them into
    pure left (v_m < 0, Blue) and right (v_m > 0, Red) modes.
    """
    h0 = build_ribbon_bdg_hamiltonian(0.0, mu_arr, t=t, delta=delta)
    w, v = np.linalg.eigh(h0)
    idx2 = np.argsort(np.abs(w))[:2]
    v2 = v[:, idx2]
    evals_2 = w[idx2]

    vm_block = np.array([[0.0, -2.0j * delta], [2.0j * np.conj(delta), 0.0]], dtype=np.complex128)
    vm_op = np.kron(np.eye(mu_arr.size), vm_block)
    vm_sub = v2.conj().T @ vm_op @ v2
    vw, vv = np.linalg.eigh(vm_sub)
    order = np.argsort(vw)  # [v_m < 0 (Blue), v_m > 0 (Red)]
    chiral_vecs = v2 @ vv[:, order]
    return evals_2, chiral_vecs, vw[order]


def project_k0_excited_domain_modes(
    mu_arr: np.ndarray,
    t: float = T_HOP,
    delta: complex = DELTA_DEFAULT,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Separate the first excited (j=1) degenerate +E_1 pair at k_m = 0 onto L/R walls.

    At k_m = 0, the j = 1 excited Jackiw-Rebbi domain-wall states form a 2-fold
    degenerate pair at +E_1 (one localized on n_L, one on n_R). Diagonalizing
    the projected transverse position operator n_hat inside this 2D subspace
    isolates the pure left-wall (Blue) and right-wall (Red) bound states.
    """
    h0 = build_ribbon_bdg_hamiltonian(0.0, mu_arr, t=t, delta=delta)
    w, v = np.linalg.eigh(h0)
    pos_idx = np.where(w > 1e-4)[0]
    pos_sorted = pos_idx[np.argsort(w[pos_idx])]
    exc_idx = pos_sorted[:2]
    e1 = float(np.mean(w[exc_idx]))
    v_exc = v[:, exc_idx]

    n_op = np.kron(np.diag(np.arange(mu_arr.size, dtype=float)), np.eye(2, dtype=np.complex128))
    n_sub = v_exc.conj().T @ n_op @ v_exc
    nw, nv = np.linalg.eigh(n_sub)
    order = np.argsort(nw)  # [n_L (Blue), n_R (Red)]
    exc_vecs = v_exc @ nv[:, order]
    return e1, exc_vecs, nw[order]


def compute_bands_with_chiral_k0(
    k_vals: np.ndarray,
    mu_arr: np.ndarray,
    t: float = T_HOP,
    delta: complex = DELTA_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute E(k_m) and mean n(k_m), projecting the k_m=0 subspace onto v_m."""
    n_len = mu_arr.size
    n_coords = np.arange(n_len, dtype=float)
    evals = np.zeros((k_vals.size, 2 * n_len), dtype=float)
    mean_n = np.zeros((k_vals.size, 2 * n_len), dtype=float)

    vm_block = np.array([[0.0, -2.0j * delta], [2.0j * np.conj(delta), 0.0]], dtype=np.complex128)
    vm_op = np.kron(np.eye(n_len), vm_block)

    for i, k_m in enumerate(k_vals):
        h_k = build_ribbon_bdg_hamiltonian(k_m, mu_arr, t=t, delta=delta)
        w, v = np.linalg.eigh(h_k)
        prob_n = np.abs(v[0::2, :]) ** 2 + np.abs(v[1::2, :]) ** 2
        evals[i] = w
        mean_n[i] = n_coords @ prob_n

        # At exact k_m = 0, resolve degenerate E = 0 subspace via velocity operator v_m(0)
        if np.isclose(k_m, 0.0) and abs(delta) > 0.0:
            idx2 = np.argsort(np.abs(w))[:2]
            v2 = v[:, idx2]
            vm_sub = v2.conj().T @ vm_op @ v2
            _, vv = np.linalg.eigh(vm_sub)
            chiral_vecs = v2 @ vv
            prob_2 = np.abs(chiral_vecs[0::2, :]) ** 2 + np.abs(chiral_vecs[1::2, :]) ** 2
            mean_n[i, idx2] = n_coords @ prob_2

    return evals, mean_n


def save_figure(fig: plt.Figure, out_stem: Path) -> None:
    """Save figure as both 300-DPI white-background PNG and SVG."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(f"{out_stem}.png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(Path(f"{out_stem}.svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _scatter_bandstructure(
    ax: plt.Axes,
    k_vals: np.ndarray,
    evals: np.ndarray,
    mean_n: np.ndarray,
    title: str,
    show_ylabel: bool = True,
):
    """Draw a single bandstructure scatter panel colored by transverse position n."""
    k_grid = np.broadcast_to((k_vals / np.pi)[:, None], evals.shape).ravel()
    e_flat = evals.ravel()
    n_flat = mean_n.ravel()

    # Sort ascending by distance from center so vivid Blue/Red edge modes render on top
    draw_order = np.argsort(np.abs(n_flat - N_MID))

    sc = ax.scatter(
        k_grid[draw_order],
        e_flat[draw_order],
        c=n_flat[draw_order],
        cmap=CHIRAL_CMAP,
        vmin=40.0,
        vmax=120.0,
        s=9,
        linewidths=0,
        rasterized=True,
    )
    ax.axhline(0.0, color="#374151", lw=0.9, ls="--", alpha=0.7)
    ax.axvline(0.0, color="#6B7280", lw=0.7, ls=":", alpha=0.6)
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel(r"$k_m / \pi$")
    if show_ylabel:
        ax.set_ylabel(r"Energy $E(k_m)$")
    ax.set_title(title, pad=10)
    ax.grid(True, alpha=0.22)
    return sc


def plot_bandstructure_single(
    k_vals: np.ndarray,
    evals: np.ndarray,
    mean_n: np.ndarray,
    title: str,
    out_stem: Path,
) -> None:
    """Plot a single standalone bandstructure colored by transverse position n."""
    fig, ax = plt.subplots(figsize=(6.2, 4.8), constrained_layout=True)
    sc = _scatter_bandstructure(ax, k_vals, evals, mean_n, title=title, show_ylabel=True)

    cbar = fig.colorbar(sc, ax=ax, pad=0.03, aspect=26)
    cbar.set_label(r"$n$")
    cbar.set_ticks([40, 60, 80, 100, 120])

    save_figure(fig, out_stem)


def add_panel_labels(axes, labels: tuple[str, ...] | list[str]) -> None:
    """Place bold parenthesized panel labels like (a), (b), ... inside top-left corners."""
    for ax, label in zip(axes, labels):
        ax.annotate(
            label,
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(6, -6),
            textcoords="offset points",
            ha="left",
            va="top",
            fontsize=12.5,
            fontweight="bold",
            bbox=dict(
                boxstyle="round,pad=0.18",
                facecolor="white",
                edgecolor="none",
                alpha=0.85,
            ),
            zorder=10,
        )


def plot_bandstructure_mu_combined(
    k_vals: np.ndarray,
    panels: list[tuple[np.ndarray, np.ndarray, str]],
    out_stem: Path,
) -> None:
    """Plot a 3-panel row of bandstructures in order of increasing chemical potential."""
    fig, axes = plt.subplots(1, len(panels), figsize=(15.5, 4.8), sharey=True, constrained_layout=True)
    if len(panels) == 1:
        axes = [axes]

    sc = None
    for idx, (ax, (evals, mean_n, title)) in enumerate(zip(axes, panels)):
        sc = _scatter_bandstructure(
            ax,
            k_vals,
            evals,
            mean_n,
            title=title,
            show_ylabel=(idx == 0),
        )
        ax.set_xticks([-1.0, -0.5, 0.0, 0.5, 1.0])

    add_panel_labels(axes, [f"({chr(ord('a') + i)})" for i in range(len(panels))])

    cbar = fig.colorbar(sc, ax=axes, pad=0.02, aspect=28)
    cbar.set_label(r"$n$")
    cbar.set_ticks([40, 60, 80, 100, 120])

    save_figure(fig, out_stem)


def compute_bulk_chern_number(
    mu: float,
    t: float = T_HOP,
    delta: float = DELTA_DEFAULT,
    nk: int = 64,
) -> float:
    """Compute the 2D periodic-bulk Chern/winding number N_w (Bernevig Eq. 16.48).

    Evaluates the skyrmion winding of d(k_m, k_n; mu) over [-pi, pi)^2 via exact
    spherical-triangle solid angles on unit vectors d_hat, returning NaN at exact
    bulk gap closings (|d| -> 0).
    """
    if nk < 8 or nk % 2 != 0:
        raise ValueError(f"nk must be an even integer >= 8, got {nk}")
    if delta <= 0.0:
        raise ValueError(f"delta must be > 0 for bulk Chern calculation, got {delta}")

    k = np.linspace(-np.pi, np.pi, nk, endpoint=False)
    km, kn = np.meshgrid(k, k, indexing="ij")

    dx = 2.0 * delta * np.sin(kn)
    dy = 2.0 * delta * np.sin(km)
    dz = 2.0 * t * (2.0 - np.cos(km) - np.cos(kn)) - mu

    d_vec = np.stack([dx, dy, dz], axis=-1)
    d_norm = np.linalg.norm(d_vec, axis=-1)
    if float(np.min(d_norm)) < 1e-12:
        return float("nan")

    u = d_vec / d_norm[..., None]
    a = u
    b = np.roll(u, -1, axis=0)
    c = np.roll(b, -1, axis=1)
    d_corner = np.roll(u, -1, axis=1)

    def _tri_solid_angle(u1: np.ndarray, u2: np.ndarray, u3: np.ndarray) -> np.ndarray:
        triple = np.sum(u1 * np.cross(u2, u3), axis=-1)
        denom = (
            1.0
            + np.sum(u1 * u2, axis=-1)
            + np.sum(u2 * u3, axis=-1)
            + np.sum(u3 * u1, axis=-1)
        )
        return 2.0 * np.arctan2(triple, denom)

    total_omega = np.sum(_tri_solid_angle(a, b, c) + _tri_solid_angle(a, c, d_corner))
    return float(total_omega / (4.0 * np.pi))


def verify_bulk_chern_number(t: float = T_HOP, delta: float = DELTA_DEFAULT) -> None:
    """Verify exact integer quantization, critical points, and quadrature agreement."""
    for mu_val, expected in ((-1.0, 0.0), (1.5, 1.0), (5.0, -1.0), (9.0, 0.0)):
        nw = compute_bulk_chern_number(mu_val, t=t, delta=delta)
        if abs(nw - expected) > 1e-12:
            raise AssertionError(f"Chern mismatch at mu={mu_val}: got {nw}, expected {expected}")

    for mu_crit in (0.0, 4.0 * t, 8.0 * t):
        nw_crit = compute_bulk_chern_number(mu_crit, t=t, delta=delta)
        if not np.isnan(nw_crit):
            raise AssertionError(f"Expected NaN at gap closing mu={mu_crit}, got {nw_crit}")

    # Direct quadrature of Bernevig Eq. (16.48): (1 / 4pi) int d^2k d . (d_km x d_kn) / |d|^3
    nk_quad = 128
    k = np.linspace(-np.pi, np.pi, nk_quad, endpoint=False)
    dk = 2.0 * np.pi / nk_quad
    km, kn = np.meshgrid(k, k, indexing="ij")

    d_km = np.stack([np.zeros_like(km), 2.0 * delta * np.cos(km), 2.0 * t * np.sin(km)], axis=-1)
    d_kn = np.stack([2.0 * delta * np.cos(kn), np.zeros_like(kn), 2.0 * t * np.sin(kn)], axis=-1)
    cross_deriv = np.cross(d_km, d_kn)

    for mu_val in (-1.0, 1.5, 5.0):
        d_vec = np.stack(
            [
                2.0 * delta * np.sin(kn),
                2.0 * delta * np.sin(km),
                2.0 * t * (2.0 - np.cos(km) - np.cos(kn)) - mu_val,
            ],
            axis=-1,
        )
        d_norm = np.linalg.norm(d_vec, axis=-1)
        integrand = np.sum(d_vec * cross_deriv, axis=-1) / (d_norm**3)
        nw_quad = float(np.sum(integrand) * (dk * dk) / (4.0 * np.pi))
        nw_disc = compute_bulk_chern_number(mu_val, t=t, delta=delta)
        if abs(nw_quad - nw_disc) > 1e-5:
            raise AssertionError(
                f"Quadrature check failed at mu={mu_val}: quad={nw_quad}, discrete={nw_disc}"
            )


def plot_eigenspectrum_vs_mu(out_stem: Path) -> None:
    """Plot 3x1 k_m=0 eigenspectrum near mu=0 with 2D bulk Chern N_w and Landau |Delta|."""
    mu_zoom = np.linspace(-0.25, 0.25, 201)
    evals_zoom = np.zeros((mu_zoom.size, 2 * N_SITES), dtype=float)
    for i, mu in enumerate(mu_zoom):
        mu_arr = np.full(N_SITES, mu, dtype=float)
        evals_zoom[i] = np.linalg.eigvalsh(build_ribbon_bdg_hamiltonian(0.0, mu_arr, t=T_HOP, delta=DELTA_DEFAULT))

    chern_zoom = np.array([compute_bulk_chern_number(float(mu)) for mu in mu_zoom])

    fig, (ax_zoom, ax_chern, ax_delta) = plt.subplots(
        3,
        1,
        figsize=(7.2, 6.8),
        sharex=True,
        gridspec_kw={"height_ratios": [3.2, 1.15, 0.95]},
        constrained_layout=True,
    )

    # Row 0: Zoomed individual BdG eigenstates near mu = 0 (open ribbon)
    for band_idx in range(2 * N_SITES):
        if np.min(np.abs(evals_zoom[:, band_idx])) > 0.28:
            continue
        ax_zoom.plot(mu_zoom, evals_zoom[:, band_idx], color="#64748B", lw=1.15, alpha=0.85, zorder=2)

    zoom_topo = mu_zoom >= 0.0 - 1e-9
    ax_zoom.plot(mu_zoom[zoom_topo], evals_zoom[zoom_topo, N_SITES], color=ZERO_BLACK, lw=2.4, zorder=4)
    ax_zoom.plot(mu_zoom[zoom_topo], evals_zoom[zoom_topo, N_SITES - 1], color=ZERO_BLACK, lw=2.4, zorder=4)

    ax_zoom.axvline(0.0, color="#6B7280", ls=":", lw=1.0, zorder=1)
    ax_zoom.set_ylim(-0.25, 0.25)
    ax_zoom.set_ylabel(r"Energy $E(\mu)$ at $k_m = 0$")
    ax_zoom.set_title(r"$k_m = 0$ Eigenspectrum Near $\mu = 0$ (Open Ribbon)", pad=10)
    ax_zoom.grid(True, alpha=0.22)
    ax_zoom.tick_params(labelbottom=False)

    # Row 1: 2D Bulk Chern Number N_w (2D PBC)
    ax_chern.axhline(0.0, color="#9CA3AF", ls="--", lw=0.8, zorder=1)
    ax_chern.axvline(0.0, color="#6B7280", ls=":", lw=1.0, zorder=1)
    ax_chern.plot(mu_zoom, chern_zoom, color=TOPO_TINT, lw=2.4, zorder=4)
    ax_chern.plot([0.0, 0.0], [0.0, 1.0], ls=":", color=TOPO_TINT, lw=1.2, zorder=3)
    ax_chern.set_ylim(-0.3, 1.35)
    ax_chern.set_yticks([0, 1])
    ax_chern.set_ylabel("Bulk Chern\n" + r"$N_w$ (2D PBC)")
    ax_chern.grid(True, alpha=0.22)
    ax_chern.tick_params(labelbottom=False)

    # Row 2: Landau Order Parameter |Delta|
    ax_delta.axvline(0.0, color="#6B7280", ls=":", lw=1.0, zorder=1)
    ax_delta.plot(mu_zoom, np.full_like(mu_zoom, abs(DELTA_DEFAULT)), color="#1F2937", lw=2.2, zorder=4)
    ax_delta.set_ylim(0.0, 1.0)
    ax_delta.set_yticks([0.0, 0.5, 1.0])
    ax_delta.set_xlim(-0.25, 0.25)
    ax_delta.set_xlabel(r"Chemical Potential $\mu$")
    ax_delta.set_ylabel("Landau Order\n" + r"Param. $|\Delta|$")
    ax_delta.grid(True, alpha=0.22)

    add_panel_labels((ax_zoom, ax_chern, ax_delta), ("(a)", "(b)", "(c)"))

    save_figure(fig, out_stem)


def plot_transverse_mode_single(
    mu_0: float,
    title: str,
    out_stem: Path,
    y_max: float = 0.24,
) -> None:
    """Plot smooth plateau mu(n) top strip synced with k_m=0 velocity-projected |psi(n)|^2."""
    n_grid = np.arange(N_SITES, dtype=float)
    mu_arr = smooth_plateau_mu(mu_0)
    _, chiral_vecs, vw = project_k0_chiral_modes(mu_arr)

    prob_blue = site_weights(chiral_vecs[:, 0])  # v_m < 0 -> Blue (left boundary)
    prob_red = site_weights(chiral_vecs[:, 1])   # v_m > 0 -> Red (right boundary)
    assert vw[0] < 0.0 and vw[1] > 0.0

    crossings = find_mu_zero_crossings(mu_arr) if mu_0 > 0.0 else []

    fig, (ax_mu, ax_psi) = plt.subplots(
        2,
        1,
        figsize=(6.4, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 2.3]},
        constrained_layout=True,
    )

    ax_mu.plot(n_grid, mu_arr, color="#1F2937", lw=2.0)
    ax_mu.axhline(0.0, color="#6B7280", ls="--", lw=1.0)
    ax_mu.fill_between(
        n_grid,
        0.0,
        mu_arr,
        where=(mu_arr > 0.0),
        interpolate=True,
        color=TOPO_TINT,
        alpha=0.18,
    )
    ax_mu.set_ylim(-4.2, 2.0)
    ax_mu.set_ylabel(r"$\mu(n)$")
    ax_mu.set_title(title, pad=8)
    ax_mu.grid(True, alpha=0.22)

    ax_psi.plot(n_grid, prob_blue, color=BLUE, lw=2.6, ls="-", label=r"$v_m < 0$")
    ax_psi.plot(n_grid, prob_red, color=RED, lw=2.4, ls="--", label=r"$v_m > 0$")

    for x_c in crossings:
        ax_mu.axvline(x_c, color="#374151", ls=":", lw=1.2)
        ax_psi.axvline(x_c, color="#374151", ls=":", lw=1.2)

    ax_psi.set_xlim(0, N_SITES - 1)
    ax_psi.set_ylim(-0.005, y_max)
    ax_psi.set_xlabel(r"Transverse Site $n$")
    ax_psi.set_ylabel(r"$|\psi(n)|^2$")
    ax_psi.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D1D5DB")
    ax_psi.grid(True, alpha=0.22)

    save_figure(fig, out_stem)


def plot_transverse_excited_modes(
    mu_0: float,
    out_stem: Path,
) -> tuple[float, np.ndarray]:
    """Plot j=1 excited domain-wall |psi(n)|^2 at k_m=0 with j=0 reference curves."""
    n_grid = np.arange(N_SITES, dtype=float)
    mu_arr = smooth_plateau_mu(mu_0)
    e1, exc_vecs, mean_pos = project_k0_excited_domain_modes(mu_arr)
    _, chiral_vecs, _ = project_k0_chiral_modes(mu_arr)

    prob_blue = site_weights(exc_vecs[:, 0])
    prob_red = site_weights(exc_vecs[:, 1])
    ref_blue = site_weights(chiral_vecs[:, 0])
    ref_red = site_weights(chiral_vecs[:, 1])

    y_max = max(
        float(np.max(prob_blue)),
        float(np.max(prob_red)),
        float(np.max(ref_blue)),
        float(np.max(ref_red)),
    ) * 1.18
    crossings = find_mu_zero_crossings(mu_arr)

    fig, (ax_mu, ax_psi) = plt.subplots(
        2,
        1,
        figsize=(6.4, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 2.3]},
        constrained_layout=True,
    )

    ax_mu.plot(n_grid, mu_arr, color="#1F2937", lw=2.0)
    ax_mu.axhline(0.0, color="#6B7280", ls="--", lw=1.0)
    ax_mu.fill_between(
        n_grid,
        0.0,
        mu_arr,
        where=(mu_arr > 0.0),
        interpolate=True,
        color=TOPO_TINT,
        alpha=0.18,
    )
    ax_mu.set_ylim(-4.2, 2.0)
    ax_mu.set_ylabel(r"$\mu(n)$")
    ax_mu.set_title(rf"$\mu_0 = {mu_0:.1f}$ (Excited Domain-Wall Modes, $E_1 \approx {e1:.2f}$)", pad=8)
    ax_mu.grid(True, alpha=0.22)

    ax_psi.plot(n_grid, ref_blue, color="#6B7280", lw=1.3, ls=":", alpha=0.55, label=r"$j=0$ reference")
    ax_psi.plot(n_grid, ref_red, color="#6B7280", lw=1.3, ls=":", alpha=0.55)
    ax_psi.plot(n_grid, prob_blue, color=BLUE, lw=2.6, ls="-", label=r"$n_L$ wall ($j=1$)")
    ax_psi.plot(n_grid, prob_red, color=RED, lw=2.4, ls="--", label=r"$n_R$ wall ($j=1$)")

    for x_c in crossings:
        ax_mu.axvline(x_c, color="#374151", ls=":", lw=1.2)
        ax_psi.axvline(x_c, color="#374151", ls=":", lw=1.2)

    ax_psi.set_xlim(0, N_SITES - 1)
    ax_psi.set_ylim(-0.005, y_max)
    ax_psi.set_xlabel(r"Transverse Site $n$")
    ax_psi.set_ylabel(r"$|\psi(n)|^2$")
    ax_psi.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D1D5DB")
    ax_psi.grid(True, alpha=0.22)

    save_figure(fig, out_stem)
    return e1


def plot_bdg_density_heatmap_k0(
    mu_0: float,
    out_stem: Path,
    sigma: float = 0.012,
) -> None:
    """Plot 2D heatmap of k_m=0 BdG spatial density vs. Energy E in [-2, 2] and site n."""
    from matplotlib.colors import PowerNorm

    n_grid = np.arange(N_SITES, dtype=float)
    mu_arr = smooth_plateau_mu(mu_0)
    h0 = build_ribbon_bdg_hamiltonian(0.0, mu_arr, t=T_HOP, delta=DELTA_DEFAULT)
    w, v = np.linalg.eigh(h0)

    in_win = (w >= -2.15) & (w <= 2.15)
    w_sub = w[in_win]
    prob = np.abs(v[0::2, in_win]) ** 2 + np.abs(v[1::2, in_win]) ** 2  # (N_SITES, M)

    e_grid = np.linspace(-2.0, 2.0, 601)
    kernel = np.exp(-0.5 * ((e_grid[:, None] - w_sub[None, :]) / sigma) ** 2)
    heatmap = kernel @ prob.T  # (n_E, N_SITES)

    crossings = find_mu_zero_crossings(mu_arr) if mu_0 > 0.0 else []

    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
    im = ax.imshow(
        heatmap,
        origin="lower",
        aspect="auto",
        extent=[-0.5, N_SITES - 0.5, e_grid[0], e_grid[-1]],
        cmap="Blues",
        norm=PowerNorm(gamma=0.5, vmin=0.0, vmax=float(np.max(heatmap))),
        interpolation="nearest",
    )
    ax.axhline(0.0, color="#6B7280", ls="--", lw=0.9, alpha=0.65)
    for x_c in crossings:
        ax.axvline(x_c, color="#374151", ls=":", lw=1.2, alpha=0.8)

    ax.set_xlim(0, N_SITES - 1)
    ax.set_ylim(-2.0, 2.0)
    ax.set_xlabel(r"Transverse Site $n$")
    ax.set_ylabel(r"Energy $E$ at $k_m = 0$")
    ax.set_title(rf"BdG Spatial Density Spectrum at $k_m = 0$ ($\mu_0 = {mu_0:.1f}$)", pad=10)

    cbar = fig.colorbar(im, ax=ax, pad=0.02, aspect=28)
    cbar.set_label(r"BdG Density $\sum_j |\psi_j(n)|^2$")

    save_figure(fig, out_stem), mean_pos


def raw_bdg_lowest_density(
    mu_arr: np.ndarray,
    t: float = T_HOP,
    delta: complex = DELTA_DEFAULT,
) -> np.ndarray:
    """Compute basis-invariant total BdG density |psi_1(n)|^2 + |psi_2(n)|^2 at k_m = 0."""
    h0 = build_ribbon_bdg_hamiltonian(0.0, mu_arr, t=t, delta=delta)
    w, v = np.linalg.eigh(h0)
    idx2 = np.argsort(np.abs(w))[:2]
    return site_weights(v[:, idx2[0]]) + site_weights(v[:, idx2[1]])


def raw_bdg_excited_density(
    mu_arr: np.ndarray,
    t: float = T_HOP,
    delta: complex = DELTA_DEFAULT,
) -> tuple[float, np.ndarray]:
    """Compute basis-invariant total BdG density of the +E_1 pair at k_m = 0."""
    h0 = build_ribbon_bdg_hamiltonian(0.0, mu_arr, t=t, delta=delta)
    w, v = np.linalg.eigh(h0)
    pos_idx = np.where(w > 1e-4)[0]
    exc_idx = pos_idx[np.argsort(w[pos_idx])[:2]]
    e1 = float(np.mean(w[exc_idx]))
    return e1, site_weights(v[:, exc_idx[0]]) + site_weights(v[:, exc_idx[1]])


def _draw_bdg_density_panel(
    ax_mu: plt.Axes,
    ax_psi: plt.Axes,
    mu_0: float,
    title: str,
    y_max: float,
    show_ylabel: bool = True,
) -> None:
    """Draw a synced mu(n) + k_m=0 total BdG density pair into (ax_mu, ax_psi)."""
    n_grid = np.arange(N_SITES, dtype=float)
    mu_arr = smooth_plateau_mu(mu_0)
    rho_bdg = raw_bdg_lowest_density(mu_arr)

    # Verify exact unitary invariance against the chiral-velocity-projected basis
    _, chiral_vecs, _ = project_k0_chiral_modes(mu_arr)
    rho_chiral = site_weights(chiral_vecs[:, 0]) + site_weights(chiral_vecs[:, 1])
    inv_err = float(np.max(np.abs(rho_bdg - rho_chiral)))
    assert inv_err < 1e-13, f"Unitary invariance check failed at mu_0={mu_0}: {inv_err}"

    crossings = find_mu_zero_crossings(mu_arr) if mu_0 > 0.0 else []

    ax_mu.plot(n_grid, mu_arr, color="#1F2937", lw=2.0)
    ax_mu.axhline(0.0, color="#6B7280", ls="--", lw=1.0)
    ax_mu.fill_between(
        n_grid,
        0.0,
        mu_arr,
        where=(mu_arr > 0.0),
        interpolate=True,
        color=TOPO_TINT,
        alpha=0.18,
    )
    ax_mu.set_ylim(-4.2, 2.0)
    if show_ylabel:
        ax_mu.set_ylabel(r"$\mu(n)$")
    ax_mu.set_title(title, pad=8)
    ax_mu.grid(True, alpha=0.22)

    ax_psi.plot(n_grid, rho_bdg, color="#111827", lw=2.4)
    ax_psi.fill_between(n_grid, 0.0, rho_bdg, color="#6B7280", alpha=0.18)

    for x_c in crossings:
        ax_mu.axvline(x_c, color="#374151", ls=":", lw=1.2)
        ax_psi.axvline(x_c, color="#374151", ls=":", lw=1.2)

    ax_psi.set_xlim(0, N_SITES - 1)
    ax_psi.set_ylim(-0.008, y_max)
    ax_psi.set_xlabel(r"Transverse Site $n$")
    if show_ylabel:
        ax_psi.set_ylabel(r"$|\psi_1(n)|^2 + |\psi_2(n)|^2$")
    ax_psi.grid(True, alpha=0.22)


def plot_transverse_bdg_density_single(
    mu_0: float,
    title: str,
    out_stem: Path,
    y_max: float = 0.45,
) -> None:
    """Plot raw basis-invariant k_m=0 total BdG density synced with mu(n)."""
    fig, (ax_mu, ax_psi) = plt.subplots(
        2,
        1,
        figsize=(6.4, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 2.3]},
        constrained_layout=True,
    )
    _draw_bdg_density_panel(ax_mu, ax_psi, mu_0=mu_0, title=title, y_max=y_max, show_ylabel=True)
    save_figure(fig, out_stem)


def plot_transverse_bdg_density_combined(
    cases: list[tuple[float, str]],
    out_stem: Path,
    y_max: float = 0.45,
) -> None:
    """Plot a 3-column row of synced mu(n) + BdG density panels ordered by increasing mu_0."""
    fig, axes = plt.subplots(
        2,
        len(cases),
        figsize=(16.0, 5.2),
        sharex="col",
        sharey="row",
        gridspec_kw={"height_ratios": [1.0, 2.3]},
        constrained_layout=True,
    )
    if len(cases) == 1:
        axes = axes[:, None]

    for idx, (mu_0, title) in enumerate(cases):
        _draw_bdg_density_panel(
            axes[0, idx],
            axes[1, idx],
            mu_0=mu_0,
            title=title,
            y_max=y_max,
            show_ylabel=(idx == 0),
        )
        axes[1, idx].set_xticks([0, 40, 80, 120, 160])

    save_figure(fig, out_stem)


def plot_transverse_bdg_density_excited(
    mu_0: float,
    out_stem: Path,
) -> float:
    """Plot raw basis-invariant +E_1 total BdG density at k_m=0 with j=0 reference."""
    n_grid = np.arange(N_SITES, dtype=float)
    mu_arr = smooth_plateau_mu(mu_0)
    e1, rho_exc = raw_bdg_excited_density(mu_arr)
    rho_j0 = raw_bdg_lowest_density(mu_arr)

    _, exc_vecs, _ = project_k0_excited_domain_modes(mu_arr)
    rho_exc_proj = site_weights(exc_vecs[:, 0]) + site_weights(exc_vecs[:, 1])
    inv_err = float(np.max(np.abs(rho_exc - rho_exc_proj)))
    assert inv_err < 1e-13, f"Excited unitary invariance failed: {inv_err}"

    y_max = max(float(np.max(rho_exc)), float(np.max(rho_j0))) * 1.18
    crossings = find_mu_zero_crossings(mu_arr)

    fig, (ax_mu, ax_psi) = plt.subplots(
        2,
        1,
        figsize=(6.4, 5.2),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 2.3]},
        constrained_layout=True,
    )

    ax_mu.plot(n_grid, mu_arr, color="#1F2937", lw=2.0)
    ax_mu.axhline(0.0, color="#6B7280", ls="--", lw=1.0)
    ax_mu.fill_between(
        n_grid,
        0.0,
        mu_arr,
        where=(mu_arr > 0.0),
        interpolate=True,
        color=TOPO_TINT,
        alpha=0.18,
    )
    ax_mu.set_ylim(-4.2, 2.0)
    ax_mu.set_ylabel(r"$\mu(n)$")
    ax_mu.set_title(rf"$\mu_0 = {mu_0:.1f}$ (Excited BdG Density, $E_1 \approx {e1:.2f}$)", pad=8)
    ax_mu.grid(True, alpha=0.22)

    ax_psi.plot(n_grid, rho_j0, color="#6B7280", lw=1.3, ls=":", alpha=0.65, label=r"$j=0$ BdG density")
    ax_psi.plot(n_grid, rho_exc, color="#111827", lw=2.4, label=r"$j=1$ BdG density")
    ax_psi.fill_between(n_grid, 0.0, rho_exc, color="#6B7280", alpha=0.18)

    for x_c in crossings:
        ax_mu.axvline(x_c, color="#374151", ls=":", lw=1.2)
        ax_psi.axvline(x_c, color="#374151", ls=":", lw=1.2)

    ax_psi.set_xlim(0, N_SITES - 1)
    ax_psi.set_ylim(-0.008, y_max)
    ax_psi.set_xlabel(r"Transverse Site $n$")
    ax_psi.set_ylabel(r"$|\psi_1(n)|^2 + |\psi_2(n)|^2$")
    ax_psi.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D1D5DB")
    ax_psi.grid(True, alpha=0.22)

    save_figure(fig, out_stem)
    return e1


def plot_bdg_density_heatmap_k0(
    mu_0: float,
    out_stem: Path,
    sigma: float = 0.012,
) -> None:
    """Plot 2D heatmap of k_m=0 BdG spatial density vs. Energy E in [-2, 2] and site n."""
    from matplotlib.colors import PowerNorm

    n_grid = np.arange(N_SITES, dtype=float)
    mu_arr = smooth_plateau_mu(mu_0)
    h0 = build_ribbon_bdg_hamiltonian(0.0, mu_arr, t=T_HOP, delta=DELTA_DEFAULT)
    w, v = np.linalg.eigh(h0)

    in_win = (w >= -2.15) & (w <= 2.15)
    w_sub = w[in_win]
    prob = np.abs(v[0::2, in_win]) ** 2 + np.abs(v[1::2, in_win]) ** 2  # (N_SITES, M)

    e_grid = np.linspace(-2.0, 2.0, 601)
    kernel = np.exp(-0.5 * ((e_grid[:, None] - w_sub[None, :]) / sigma) ** 2)
    heatmap = kernel @ prob.T  # (n_E, N_SITES)

    crossings = find_mu_zero_crossings(mu_arr) if mu_0 > 0.0 else []

    fig, ax = plt.subplots(figsize=(7.6, 5.2), constrained_layout=True)
    im = ax.imshow(
        heatmap,
        origin="lower",
        aspect="auto",
        extent=[-0.5, N_SITES - 0.5, e_grid[0], e_grid[-1]],
        cmap="Blues",
        norm=PowerNorm(gamma=0.5, vmin=0.0, vmax=float(np.max(heatmap))),
        interpolation="nearest",
    )
    ax.axhline(0.0, color="#6B7280", ls="--", lw=0.9, alpha=0.65)
    for x_c in crossings:
        ax.axvline(x_c, color="#374151", ls=":", lw=1.2, alpha=0.8)

    ax.set_xlim(0, N_SITES - 1)
    ax.set_ylim(-2.0, 2.0)
    ax.set_xlabel(r"Transverse Site $n$")
    ax.set_ylabel(r"Energy $E$ at $k_m = 0$")
    ax.set_title(rf"BdG Spatial Density Spectrum at $k_m = 0$ ($\mu_0 = {mu_0:.1f}$)", pad=10)

    cbar = fig.colorbar(im, ax=ax, pad=0.02, aspect=28)
    cbar.set_label(r"BdG Density $\sum_j |\psi_j(n)|^2$")

    save_figure(fig, out_stem)


def plot_ribbon_schematic(out_stem: Path) -> None:
    """Plot 2D ribbon schematic synced with transverse modes, mu(n), and local BdG spectrum."""
    n_grid = np.linspace(0.0, N_SITES - 1, 641)
    n_sites_grid = np.arange(N_SITES, dtype=float)
    mu_dense = smooth_plateau_mu(1.5, n_coords=n_grid)
    mu_sites = smooth_plateau_mu(1.5)
    n_left, n_right = find_mu_zero_crossings(mu_sites)

    _, chiral_vecs, vw = project_k0_chiral_modes(mu_sites)
    assert vw[0] < 0.0 and vw[1] > 0.0
    prob_blue = site_weights(chiral_vecs[:, 0])
    prob_red = site_weights(chiral_vecs[:, 1])
    max_prob = max(float(np.max(prob_blue)), float(np.max(prob_red)))

    # Local bulk BdG spectrum at k_m = 0 as a function of transverse position n
    kn_vals = np.linspace(0.0, np.pi, 65)
    xi_local = 2.0 * T_HOP * (1.0 - np.cos(kn_vals))[None, :] - mu_sites[:, None]
    pair_local = (2.0 * abs(DELTA_DEFAULT) * np.sin(kn_vals))[None, :]
    e_pos = np.sqrt(xi_local**2 + pair_local**2)
    n_bcast = np.broadcast_to(n_sites_grid[:, None], e_pos.shape)

    fig, (ax_rib, ax_psi, ax_mu, ax_spec) = plt.subplots(
        1,
        4,
        figsize=(12.2, 4.5),
        sharey=True,
        gridspec_kw={"width_ratios": [2.6, 1.15, 1.1, 1.45]},
        constrained_layout=True,
    )

    # Panel 1: Ribbon geometry (m periodic horizontal, n transverse vertical)
    ax_rib.axhspan(0.0, n_left, color=TRIVIAL_BG, alpha=1.0)
    ax_rib.axhspan(n_left, n_right, color=TOPO_TINT, alpha=0.14)
    ax_rib.axhspan(n_right, N_SITES - 1, color=TRIVIAL_BG, alpha=1.0)

    ax_rib.axhline(n_left, color=BLUE, lw=3.0, zorder=3)
    ax_rib.axhline(n_right, color=RED, lw=3.0, zorder=3)

    for m_pos in (0.25, 0.55, 0.85):
        ax_rib.annotate(
            "",
            xy=(m_pos - 0.14, n_left),
            xytext=(m_pos, n_left),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=BLUE, lw=2.4),
            zorder=4,
        )
    for m_pos in (0.15, 0.45, 0.75):
        ax_rib.annotate(
            "",
            xy=(m_pos + 0.14, n_right),
            xytext=(m_pos, n_right),
            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.5", color=RED, lw=2.4),
            zorder=4,
        )

    ax_rib.text(0.5, 20.0, r"Trivial ($\mu < 0$)", ha="center", va="center", fontsize=11, color="#4B5563")
    ax_rib.text(0.5, 80.0, r"Topological ($\mu > 0$)", ha="center", va="center", fontsize=11.5, color="#1B5E20")
    ax_rib.text(0.5, 140.0, r"Trivial ($\mu < 0$)", ha="center", va="center", fontsize=11, color="#4B5563")

    ax_rib.set_xlim(0.0, 1.0)
    ax_rib.set_ylim(0.0, N_SITES - 1)
    ax_rib.set_xticks([])
    ax_rib.set_xlabel(r"Periodic Direction $m$")
    ax_rib.set_ylabel(r"Transverse Site $n$")
    ax_rib.set_yticks([0, 40, 80, 120, 160])
    ax_rib.set_title("Ribbon Chiral Modes", pad=10)

    # Panel 2: Synced transverse mode probability density |psi(n)|^2 at k_m = 0
    ax_psi.plot(prob_blue, n_sites_grid, color=BLUE, lw=2.2)
    ax_psi.fill_betweenx(n_sites_grid, 0.0, prob_blue, color=BLUE, alpha=0.18)
    ax_psi.plot(prob_red, n_sites_grid, color=RED, lw=2.2)
    ax_psi.fill_betweenx(n_sites_grid, 0.0, prob_red, color=RED, alpha=0.18)
    ax_psi.axhline(n_left, color=BLUE, ls=":", lw=1.4)
    ax_psi.axhline(n_right, color=RED, ls=":", lw=1.4)
    ax_psi.set_xlim(0.0, max_prob * 1.15)
    ax_psi.set_xlabel(r"$|\psi(n)|^2$")
    ax_psi.set_title("Transverse BdG Density", pad=10)
    ax_psi.grid(True, alpha=0.22)

    # Panel 3: Synced smooth adiabatic mu(n) profile with trivial (<0) / topological (>0) half-planes
    ax_mu.axvspan(-1.8, 0.0, color=TRIVIAL_BG, alpha=1.0, zorder=0)
    ax_mu.axvspan(0.0, 1.8, color=TOPO_TINT, alpha=0.14, zorder=0)
    ax_mu.plot(mu_dense, n_grid, color="#1F2937", lw=2.0, zorder=3)
    ax_mu.axvline(0.0, color="#6B7280", ls="--", lw=1.0, zorder=2)
    ax_mu.axhline(n_left, color=BLUE, ls=":", lw=1.4, zorder=2)
    ax_mu.axhline(n_right, color=RED, ls=":", lw=1.4, zorder=2)
    ax_mu.set_xlim(-1.8, 1.8)
    ax_mu.set_xlabel(r"$\mu(n)$")
    ax_mu.set_title(r"$\mu(n)$ ($\mu_0 = 1.5$)", pad=10)
    ax_mu.grid(True, alpha=0.22)

    # Panel 4: Local bulk BdG eigenspectrum E_bulk(k_m=0, k_n; mu(n)) vs n
    ax_spec.scatter(
        e_pos.ravel(),
        n_bcast.ravel(),
        color=BULK_GRAY,
        s=3.5,
        alpha=0.75,
        linewidths=0,
        rasterized=True,
    )
    ax_spec.scatter(
        (-e_pos).ravel(),
        n_bcast.ravel(),
        color=BULK_GRAY,
        s=3.5,
        alpha=0.75,
        linewidths=0,
        rasterized=True,
    )
    ax_spec.axvline(0.0, color="#6B7280", ls="--", lw=1.0)
    ax_spec.axhline(n_left, color=BLUE, ls=":", lw=1.4)
    ax_spec.axhline(n_right, color=RED, ls=":", lw=1.4)
    ax_spec.scatter([0.0], [n_left], color=BLUE, s=45, zorder=5)
    ax_spec.scatter([0.0], [n_right], color=RED, s=45, zorder=5)
    ax_spec.set_xlim(-2.0, 2.0)
    ax_spec.set_xticks([-2, -1, 0, 1, 2])
    ax_spec.set_xlabel(r"Energy $E$")
    ax_spec.set_title(r"Local BdG Spectrum ($k_m=0$)", pad=10)
    ax_spec.grid(True, alpha=0.22)

    add_panel_labels((ax_rib, ax_psi, ax_mu, ax_spec), ("(a)", "(b)", "(c)", "(d)"))

    save_figure(fig, out_stem)


def plot_ribbon_model_diagram(out_stem: Path) -> None:
    """Plot 2-panel ribbon model diagram with black topological boundaries and mu(n)."""
    n_grid = np.linspace(0.0, N_SITES - 1, 641)
    mu_dense = smooth_plateau_mu(1.5, n_coords=n_grid)
    mu_sites = smooth_plateau_mu(1.5)
    n_left, n_right = find_mu_zero_crossings(mu_sites)

    fig, (ax_rib, ax_mu) = plt.subplots(
        1,
        2,
        figsize=(8.0, 4.4),
        sharey=True,
        gridspec_kw={"width_ratios": [3.0, 1.15]},
        constrained_layout=True,
    )

    # Panel 1: Ribbon geometry with black topological boundaries (no chiral arrows)
    ax_rib.axhspan(0.0, n_left, color=TRIVIAL_BG, alpha=1.0, zorder=0)
    ax_rib.axhspan(n_left, n_right, color=TOPO_TINT, alpha=0.14, zorder=0)
    ax_rib.axhspan(n_right, N_SITES - 1, color=TRIVIAL_BG, alpha=1.0, zorder=0)

    ax_rib.axhline(n_left, color=ZERO_BLACK, lw=2.4, zorder=3)
    ax_rib.axhline(n_right, color=ZERO_BLACK, lw=2.4, zorder=3)

    ax_rib.text(0.5, 20.0, r"Trivial ($\mu < 0$)", ha="center", va="center", fontsize=11, color="#4B5563")
    ax_rib.text(0.5, 80.0, r"Topological ($\mu > 0$)", ha="center", va="center", fontsize=11.5, color="#1B5E20")
    ax_rib.text(0.5, 140.0, r"Trivial ($\mu < 0$)", ha="center", va="center", fontsize=11, color="#4B5563")

    ax_rib.set_xlim(0.0, 1.0)
    ax_rib.set_ylim(0.0, N_SITES - 1)
    ax_rib.set_xticks([])
    ax_rib.set_xlabel(r"Periodic Direction $m$")
    ax_rib.set_ylabel(r"Transverse Site $n$")
    ax_rib.set_yticks([0, 40, 80, 120, 160])
    ax_rib.set_title("Ribbon Model", pad=10)

    # Panel 2: Synced smooth adiabatic mu(n) profile
    ax_mu.axvspan(-1.8, 0.0, color=TRIVIAL_BG, alpha=1.0, zorder=0)
    ax_mu.axvspan(0.0, 1.8, color=TOPO_TINT, alpha=0.14, zorder=0)
    ax_mu.plot(mu_dense, n_grid, color="#1F2937", lw=2.0, zorder=3)
    ax_mu.axvline(0.0, color="#6B7280", ls="--", lw=1.0, zorder=2)
    ax_mu.axhline(n_left, color=ZERO_BLACK, ls=":", lw=1.4, zorder=2)
    ax_mu.axhline(n_right, color=ZERO_BLACK, ls=":", lw=1.4, zorder=2)
    ax_mu.set_xlim(-1.8, 1.8)
    ax_mu.set_xlabel(r"$\mu(n)$")
    ax_mu.set_title(r"$\mu(n)$ ($\mu_0 = 1.5$)", pad=10)
    ax_mu.grid(True, alpha=0.22)

    save_figure(fig, out_stem)


def generate_bandstructure_mu_plots(k_vals: np.ndarray) -> None:
    """Generate standalone and combined 3-panel bandstructure_mu plots."""
    mu_cases = [
        (-1.0, r"$\mu_0 = -1.0$ (Trivial)", "bandstructure_mu_trivial"),
        (0.0, r"$\mu_0 = 0.0$ (Transition)", "bandstructure_mu_transition"),
        (1.5, r"$\mu_0 = 1.5$ (Topological)", "bandstructure_mu_topological"),
    ]
    combined_panels = []
    for mu_0, title, fname in mu_cases:
        mu_arr = smooth_plateau_mu(mu_0)
        evals, mean_n = compute_bands_with_chiral_k0(k_vals, mu_arr, t=T_HOP, delta=DELTA_DEFAULT)
        plot_bandstructure_single(
            k_vals,
            evals,
            mean_n,
            title=title,
            out_stem=SCRIPT_DIR / "bandstructure_mu" / fname,
        )
        combined_panels.append((evals, mean_n, title))
    plot_bandstructure_mu_combined(
        k_vals,
        combined_panels,
        out_stem=SCRIPT_DIR / "bandstructure_mu" / "bandstructure_mu_combined",
    )


def generate_bdg_density_mu_plots(bdg_dir: Path) -> None:
    """Generate standalone and combined 3-panel mu BdG density plots."""
    max_bdg = 0.0
    for mu_0 in (-1.0, 0.0, 1.5):
        rho = raw_bdg_lowest_density(smooth_plateau_mu(mu_0))
        max_bdg = max(max_bdg, float(np.max(rho)))
    y_max_bdg = max(0.24, round(max_bdg * 1.15, 3))

    bdg_cases = [
        (-1.0, r"$\mu_0 = -1.0$ (Trivial BdG Density)", "bdg_density_mu_trivial"),
        (0.0, r"$\mu_0 = 0.0$ (Transition BdG Density)", "bdg_density_mu_transition"),
        (1.5, r"$\mu_0 = 1.5$ (Topological BdG Density)", "bdg_density_mu_topological"),
    ]
    for mu_0, title, fname in bdg_cases:
        plot_transverse_bdg_density_single(
            mu_0=mu_0,
            title=title,
            out_stem=bdg_dir / fname,
            y_max=y_max_bdg,
        )
    plot_transverse_bdg_density_combined(
        cases=[(mu_0, title) for mu_0, title, _ in bdg_cases],
        out_stem=bdg_dir / "bdg_density_mu_combined",
        y_max=y_max_bdg,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only-transverse",
        action="store_true",
        help="Regenerate only the transverse_modes/ subfolders (chiral_separated & bdg_density).",
    )
    parser.add_argument(
        "--only-eigenspectrum",
        action="store_true",
        help="Regenerate only the eigenspectrum/eigenspectrum_vs_mu_k0 figure.",
    )
    parser.add_argument(
        "--only-bandstructure-mu",
        action="store_true",
        help="Regenerate only the bandstructure_mu figures (including combined 3-panel plot).",
    )
    parser.add_argument(
        "--only-bdg-density-mu",
        action="store_true",
        help="Regenerate only the three bdg_density mu figures and their combined 3-panel plot.",
    )
    parser.add_argument(
        "--only-ribbon-schematic",
        action="store_true",
        help="Regenerate only the ribbon_chiral_modes figure.",
    )
    args = parser.parse_args()

    configure_style()

    if args.only_eigenspectrum:
        verify_bulk_chern_number(t=T_HOP, delta=DELTA_DEFAULT)
        print("Bulk Chern number verification passed (exact quantization & Eq. 16.48 quadrature < 1e-5).")
        plot_eigenspectrum_vs_mu(
            out_stem=SCRIPT_DIR / "eigenspectrum" / "eigenspectrum_vs_mu_k0",
        )
        print(f"Updated eigenspectrum figure (PNG + SVG) generated under {SCRIPT_DIR / 'eigenspectrum'}")
        return

    k_vals = make_symmetric_k_grid(half_steps=120)
    k0_idx = int(np.argmin(np.abs(k_vals)))
    assert k_vals[k0_idx] == 0.0

    if args.only_bandstructure_mu:
        generate_bandstructure_mu_plots(k_vals)
        print(f"Updated bandstructure_mu figures (PNG + SVG) generated under {SCRIPT_DIR / 'bandstructure_mu'}")
        return

    if args.only_bdg_density_mu:
        bdg_dir = SCRIPT_DIR / "transverse_modes" / "bdg_density"
        generate_bdg_density_mu_plots(bdg_dir)
        print(f"Updated bdg_density mu figures (PNG + SVG) generated under {bdg_dir}")
        return

    if args.only_ribbon_schematic:
        out_stem = SCRIPT_DIR / "ribbon_schematic" / "ribbon_chiral_modes"
        plot_ribbon_schematic(out_stem)
        print(f"Updated ribbon_chiral_modes figure (PNG + SVG) generated under {out_stem.parent}")
        return

    # Verify adiabatic smoothness and exact k_m = 0 behavior at showcase values
    mu_15 = smooth_plateau_mu(1.5)
    max_slope = float(np.max(np.abs(np.diff(mu_15))))
    w0 = np.sort(np.abs(np.linalg.eigvalsh(build_ribbon_bdg_hamiltonian(0.0, smooth_plateau_mu(0.0), t=T_HOP, delta=DELTA_DEFAULT))))
    w15 = np.sort(np.abs(np.linalg.eigvalsh(build_ribbon_bdg_hamiltonian(0.0, mu_15, t=T_HOP, delta=DELTA_DEFAULT))))
    crossings_15 = find_mu_zero_crossings(mu_15)
    print(f"Smooth plateau: N={N_SITES}, max|dmu/dn|={max_slope:.4f}, mu=0 crossings at {crossings_15}")
    print(f"Gap at mu_0=0.0: E0={w0[0]:.5f}; at mu_0=1.5: E0={w15[0]:.2e}, E1={w15[2]:.4f}")

    for mu_0 in (-1.0, 0.0, 1.5):
        verify_symmetries(smooth_plateau_mu(mu_0), t=T_HOP, delta=DELTA_DEFAULT)
    print("Symmetry checks passed (Hermiticity & PHS < 1e-12).")

    if not args.only_transverse:
        # 1. Bandstructure vs mu_0 (trivial, transition at mu_0 = 0.0, topological)
        generate_bandstructure_mu_plots(k_vals)

        # 2a. Bandstructure vs Delta at topological mu_0 = 1.5
        for delta_val, fname in [
            (0.0, "bandstructure_delta_0.00"),
            (0.15, "bandstructure_delta_0.15"),
            (0.50, "bandstructure_delta_0.50"),
        ]:
            evals, mean_n = compute_bands_with_chiral_k0(k_vals, mu_15, t=T_HOP, delta=delta_val)
            plot_bandstructure_single(
                k_vals,
                evals,
                mean_n,
                title=rf"$\Delta = {delta_val:.2f}$ (Topological, $\mu_0 = 1.5$)",
                out_stem=SCRIPT_DIR / "bandstructure_delta" / fname,
            )

        # 2b. Bandstructure vs Delta at trivial mu_0 = -1.0
        mu_triv = smooth_plateau_mu(-1.0)
        for delta_val, fname in [
            (0.0, "bandstructure_delta_trivial_0.00"),
            (0.15, "bandstructure_delta_trivial_0.15"),
            (0.50, "bandstructure_delta_trivial_0.50"),
        ]:
            evals, mean_n = compute_bands_with_chiral_k0(k_vals, mu_triv, t=T_HOP, delta=delta_val)
            plot_bandstructure_single(
                k_vals,
                evals,
                mean_n,
                title=rf"$\Delta = {delta_val:.2f}$ (Trivial, $\mu_0 = -1.0$)",
                out_stem=SCRIPT_DIR / "bandstructure_delta" / "trivial" / fname,
            )

        # 3. k_m = 0 eigenspectrum vs mu_0
        verify_bulk_chern_number(t=T_HOP, delta=DELTA_DEFAULT)
        print("Bulk Chern number verification passed (exact quantization & Eq. 16.48 quadrature < 1e-5).")
        plot_eigenspectrum_vs_mu(
            out_stem=SCRIPT_DIR / "eigenspectrum" / "eigenspectrum_vs_mu_k0",
        )

    # 4a. Chiral-separated transverse modes at k_m = 0
    chiral_dir = SCRIPT_DIR / "transverse_modes" / "chiral_separated"
    max_prob = 0.0
    for mu_0 in (-1.0, 0.0, 1.5):
        _, cvecs, _ = project_k0_chiral_modes(smooth_plateau_mu(mu_0))
        max_prob = max(max_prob, float(np.max(site_weights(cvecs[:, 0]))), float(np.max(site_weights(cvecs[:, 1]))))
    y_max_shared = max(0.20, round(max_prob * 1.15, 3))

    for mu_0, title, fname in [
        (-1.0, r"$\mu_0 = -1.0$ (Trivial)", "transverse_mu_trivial"),
        (0.0, r"$\mu_0 = 0.0$ (Transition)", "transverse_mu_transition"),
        (1.5, r"$\mu_0 = 1.5$ (Topological)", "transverse_mu_topological"),
    ]:
        plot_transverse_mode_single(
            mu_0=mu_0,
            title=title,
            out_stem=chiral_dir / fname,
            y_max=y_max_shared,
        )

    e1_exc, pos_exc = plot_transverse_excited_modes(
        mu_0=1.5,
        out_stem=chiral_dir / "transverse_mu_topological_excited",
    )
    print(f"Excited j=1 domain-wall modes: E1={e1_exc:.6f}, <n>={pos_exc.tolist()}")

    # 4b. Basis-invariant total BdG density at k_m = 0
    bdg_dir = SCRIPT_DIR / "transverse_modes" / "bdg_density"
    generate_bdg_density_mu_plots(bdg_dir)

    e1_bdg = plot_transverse_bdg_density_excited(
        mu_0=1.5,
        out_stem=bdg_dir / "bdg_density_mu_topological_excited",
    )
    plot_bdg_density_heatmap_k0(
        mu_0=1.5,
        out_stem=bdg_dir / "bdg_density_heatmap_k0",
    )
    print(f"BdG density checks passed (unitary invariance < 1e-13); E1={e1_bdg:.6f}")

    if not args.only_transverse:
        # 5. Ribbon chiral schematic & ribbon model diagram
        plot_ribbon_schematic(SCRIPT_DIR / "ribbon_schematic" / "ribbon_chiral_modes")
        plot_ribbon_model_diagram(SCRIPT_DIR / "ribbon_schematic" / "ribbon_model_diagram")
        print(f"All 21 presentation figures (PNG + SVG) generated under {SCRIPT_DIR}")
    else:
        print(f"All 8 transverse_modes figures (PNG + SVG) generated under {SCRIPT_DIR / 'transverse_modes'}")


if __name__ == "__main__":
    main()
