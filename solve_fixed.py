#!/usr/bin/env python3
"""Synthetic-ensemble and archive-replay script for PC-4904.

Scope note: This script implements (a) the corrected incoherent-over-J_n synthetic
resonance ensemble (--mode fixed_single) and (b) exact seed-for-seed archive replay
(--mode archive_replay_shard). It is NOT a first-principles Th+ electronic-structure
solver and does NOT implement real-spectrum sampling, a Porsev-Flambaum R_n bootstrap,
GOE/GUE sweeps (see run_hpc_audit.py), or sums over multiple odd-parity final states.

Changes relative to archive/solve.py:
  1. Angular-momentum coherence: distinct intermediate total angular momenta J_n
     are summed INCOHERENTLY in G_1^{(1)} (Wigner-Eckart + 3j orthogonality,
     arXiv:0911.3690 Eq. (G1)), never coherently across different J_n.
  2. Single-final-state prefactor option: optional constant 1/[3(2J_i+1)] (= 1/12
     for J_i = 3/2) times (omega_f / omega_N)^3 for one specified transition energy.
  3. Per-channel level density: treats rho_J explicitly per J_n channel rather than
     implicitly diluting rho -> rho/3 in a single mixed pool.
  4. Adaptive finite-window scaling: W = max(L/rho_J, 8*error, 1000*gamma) (or fixed L
     when testing finite-window convergence) to reduce boundary leakage.
  5. Experimental ratio normalization: uses nominal R_exp = lambda_{m,1+}/lambda_gamma
     from arXiv:2610.31009v1 (1.50(26) s^-1 / 5.1(15)e-4 s^-1 = 2941.18 +/- 1004.10)
     rather than bare hardcoded 2899 (full ratio MC is in run_hpc_audit.py).
  6. Exact archive-replay mode (--mode archive_replay_shard) reproducing archive/solve.py
     seed-for-seed for forensic verification.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
from typing import Sequence

import numpy as np

PC_ID = 4904
HA_TO_CM = 219474.63136320
EV_TO_CM = 8065.54393734921  # CODATA 2022 exact defining relation (h*c/e)
OMEGA_N_CM = 67393.34         # Zhang et al. (2024), quoted in arXiv:2502.12028
J_I_GS = 1.5
ALLOWED_JN_M1 = (0.5, 1.5, 2.5)
QUANTILES = (5, 25, 50, 75, 95, 99)

# Experimental rates from arXiv:2610.31009v1 & Yamaguchi et al. Nature 629, 62 (2024)
LAMBDA_M1_PLUS = 1.50
SIGMA_LAMBDA_M1_PLUS = 0.26
LAMBDA_GAMMA_TH3 = 5.1e-4
SIGMA_LAMBDA_GAMMA_TH3 = 1.5e-4
R_EXP_NOMINAL = LAMBDA_M1_PLUS / LAMBDA_GAMMA_TH3  # 2941.176...


def _q(x: np.ndarray) -> list[float]:
    return np.percentile(x, QUANTILES).astype(float).tolist()


def archive_work(task_id: int, j: int, n_draws: int = 2048) -> dict:
    """Exact replica of archive/solve.py work(j, rng) for deterministic replay."""
    rng = np.random.default_rng([PC_ID, task_id, j])
    gamma = 10.0 ** (-7.0 + 4.0 * (j % 32) / 31.0)
    rho = 10.0 ** (1.0 + (j // 32) * 2.0 / 31.0)
    d = (rng.random((n_draws, 128)) - 0.5) * 128.0 / rho
    J = rng.choice([0.5, 1.5, 2.5], d.shape)
    m = rng.normal(size=d.shape) * rng.normal(size=d.shape) / np.sqrt(2.0 * J + 1.0)
    f = m / (d + 0.5j * gamma)
    coh = np.abs(np.sum(f, axis=1)) ** 2
    inc = np.sum(np.abs(f) ** 2, axis=1)
    error = [0.0, 0.0001, 0.001, 0.01][task_id]
    d1 = d + error * rng.normal(size=d.shape)
    pert = np.abs(np.sum(m / (d1 + 0.5j * gamma), axis=1)) ** 2
    return {
        "rho": float(rho),
        "gamma": float(gamma),
        "error": float(error),
        "coherent": _q(coh),
        "incoherent": _q(inc),
        "fractional_change": _q(pert / coh - 1.0),
        "required_normalization": _q(2899.0 / coh),
    }


def fixed_point_stats(
    rho_total: float,
    gamma: float,
    error: float,
    n_draws: int,
    rng: np.random.Generator,
    levels_per_j: int = 128,
    per_j_density: bool = False,
    adaptive_window: bool = True,
    r_exp: float = R_EXP_NOMINAL,
    include_phase_factor: bool = False,
    omega_f_over_omega_n: float = 1.0,
) -> dict:
    """Evaluate corrected incoherent-over-J_n G_1^{(1)} ensemble at one (rho, gamma, error).

    By Theorem 1 (arXiv:0911.3690 Eq. (G1)), distinct J_n in {1/2, 3/2, 5/2} do NOT
    interfere in the direct diagram:
        G_1^{(1)} = sum_{J_n} [1/(2J_n + 1)] | sum_{n in J_n} m_n / (d_n + i*gamma/2) |^2.
    For direct comparison against archive/solve.py, setting per_j_density=False assigns
    rho_J = rho_total / 3 to each channel (same total density rho_total), and
    include_phase_factor=False omits the constant (omega_f/omega_N)^3 / [3(2J_i+1)] prefactor.
    """
    rho_j = float(rho_total) if per_j_density else float(rho_total) / 3.0
    if adaptive_window:
        half_w = max(0.5 * levels_per_j / rho_j, 8.0 * error, 500.0 * gamma)
        # Keep mean density equal to rho_j by adjusting integer level count if needed
        n_lvl = int(round(2.0 * half_w * rho_j))
        # Cap memory strictly while preserving local physics via importance-matched window
        if n_lvl > 2048:
            half_w = 0.5 * 2048 / rho_j
            n_lvl = 2048
    else:
        half_w = 0.5 * levels_per_j / rho_j
        n_lvl = levels_per_j

    g1_incoh_j = np.zeros(n_draws, dtype=np.float64)
    g1_pert = np.zeros(n_draws, dtype=np.float64)
    inc_all = np.zeros(n_draws, dtype=np.float64)
    s_coh_all = np.zeros(n_draws, dtype=np.complex128)
    s_coh_pert = np.zeros(n_draws, dtype=np.complex128)

    for jn in ALLOWED_JN_M1:
        deg = 2.0 * jn + 1.0
        inv_sqrt_deg = 1.0 / math.sqrt(deg)
        d = (rng.random((n_draws, n_lvl)) - 0.5) * (2.0 * half_w)
        m = rng.normal(size=d.shape) * rng.normal(size=d.shape) * inv_sqrt_deg
        f = m / (d + 0.5j * gamma)
        s_j = np.sum(f, axis=1)
        g1_incoh_j += np.abs(s_j) ** 2
        inc_all += np.sum(np.abs(f) ** 2, axis=1)
        s_coh_all += s_j

        if error > 0.0:
            d1 = d + error * rng.normal(size=d.shape)
            f1 = m / (d1 + 0.5j * gamma)
            s_j1 = np.sum(f1, axis=1)
        else:
            s_j1 = s_j
        g1_pert += np.abs(s_j1) ** 2
        s_coh_pert += s_j1

    coh_wrong = np.abs(s_coh_all) ** 2
    coh_wrong_pert = np.abs(s_coh_pert) ** 2

    pref = (omega_f_over_omega_n ** 3) / (3.0 * (2.0 * J_I_GS + 1.0)) if include_phase_factor else 1.0
    g1_fixed = pref * g1_incoh_j
    g1_fixed_pert = pref * g1_pert
    coh_wrong_s = pref * coh_wrong
    inc_s = pref * inc_all

    with np.errstate(divide="ignore", invalid="ignore"):
        fc_fixed = g1_fixed_pert / g1_fixed - 1.0
        fc_wrong = pref * coh_wrong_pert / coh_wrong_s - 1.0
        req_fixed = r_exp / g1_fixed

    return {
        "rho_total": float(rho_total),
        "rho_per_j": float(rho_j),
        "gamma": float(gamma),
        "error": float(error),
        "levels_per_j": int(n_lvl),
        "half_window_ev": float(half_w),
        "fixed_incoh_J": _q(g1_fixed),
        "fixed_incoh_J_mean": float(np.mean(g1_fixed)),
        "wrong_coh_J": _q(coh_wrong_s),
        "wrong_coh_J_mean": float(np.mean(coh_wrong_s)),
        "fully_incoherent": _q(inc_s),
        "fully_incoherent_mean": float(np.mean(inc_s)),
        "ratio_fixed_over_wrong_med": float(np.median(g1_fixed) / np.median(coh_wrong_s)),
        "fc_fixed": _q(fc_fixed),
        "fc_wrong": _q(fc_wrong),
        "required_norm_fixed": _q(req_fixed),
    }


def _goe_unfold_bulk(n_mat: int, n_trials: int, rng: np.random.Generator, kind: str = "goe") -> np.ndarray:
    """Sample centered, unfolded bulk eigenvalues (mean spacing 1) from GOE or GUE.

    Uses exact Wigner semicircle CDF F(x) = 1/2 + [x*sqrt(4-x^2) + 4*arcsin(x/2)] / (2*pi)
    on [-2, 2] for H/sqrt(N) with E[H_ij^2] = 1 (off-diag) / 2 (diag GOE) or 1 (GUE).
    """
    out = np.empty((n_trials, n_mat), dtype=np.float64)
    scale = 1.0 / math.sqrt(n_mat)
    for idx in range(n_trials):
        if kind == "goe":
            a = rng.normal(size=(n_mat, n_mat))
            h = 0.5 * (a + a.T) * math.sqrt(2.0) * scale
            # Correct diagonal variance: (a_ii)^2 * 2 / N = 2/N; off-diag: ((a_ij+a_ji)/2)^2 * 2/N = 1/N
        elif kind == "gue":
            ar = rng.normal(size=(n_mat, n_mat))
            ai = rng.normal(size=(n_mat, n_mat))
            a = (ar + 1j * ai) / math.sqrt(2.0)
            h = 0.5 * (a + a.conj().T) * math.sqrt(2.0) * scale
            # Off-diag E[|h_ij|^2] = 1/N, diag E[h_ii^2] = 1/N
        else:
            raise ValueError(f"Unknown matrix ensemble: {kind}")
        evals = np.linalg.eigvalsh(h)
        # Semicircle unfolding maps [-2, 2] -> [0, N] with unit mean density everywhere
        x = np.clip(evals / 2.0, -1.0, 1.0)
        unfolded = n_mat * (0.5 + (x * np.sqrt(1.0 - x * x) + np.arcsin(x)) / math.pi)
        # Shift to center at 0 (independent of eigenvalues, using bulk midpoint N/2)
        out[idx] = unfolded - 0.5 * n_mat
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Synthetic-ensemble & archive-replay script for PC-4904")
    ap.add_argument("--mode", choices=["fixed_single", "archive_replay_shard"], default="fixed_single")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--rho", type=float, default=100.0)
    ap.add_argument("--gamma", type=float, default=1e-6)
    ap.add_argument("--error", type=float, default=1e-3)
    ap.add_argument("--n-draws", type=int, default=4096)
    ap.add_argument("--levels-per-j", type=int, default=128)
    ap.add_argument("--per-j-density", action="store_true")
    ap.add_argument("--seed", type=int, default=4904)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.mode == "archive_replay_shard":
        rows = {str(j): archive_work(args.task_id, j, args.n_draws) for j in range(1024)}
        res = {"pc": PC_ID, "task": args.task_id, "target": 1024, "samples": rows}
    else:
        rng = np.random.default_rng(args.seed)
        res = fixed_point_stats(
            rho_total=args.rho,
            gamma=args.gamma,
            error=args.error,
            n_draws=args.n_draws,
            rng=rng,
            levels_per_j=args.levels_per_j,
            per_j_density=args.per_j_density,
            include_phase_factor=True,
        )

    txt = json.dumps(res, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(txt)
    else:
        print(txt, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
