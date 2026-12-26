#!/usr/bin/env python3
"""Portable audit & Monte Carlo regeneration script for PC-4904 (data/hpc_audit.json.gz).

Reads directly from repository-bundled archive/results_0..3.json.gz and data/ (no
external paths required). Runs:
  Part A: Exact deterministic replay of ALL 4,096 archived rows across results_0..3.json.gz
  Part B: High-N / high-L convergence & validation of Theorem 2 analytic laws
  Part C: Repaired solver (incoherent-over-J_n G_1^{(1)}) sweep vs archive/solve.py
          (including extended gamma down to 1e-9 eV and theory error 0.37 eV = 3000 cm^-1)
  Part D: Random-matrix Poisson vs GOE vs GUE comparison validating Theorem 3
  Part E: 1,000,000-draw Shigekawa et al. (2026) R_exp ratio distribution (symmetrized
          and asymmetric Th3+ half-life propagation). Note: the earlier single-final-state
          (5f 7s^2, 4490 cm^-1) real-spectrum Th+ MC was withdrawn because published PF2010
          tables omit all other E1-allowed final odd-parity states (see proof.md).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent
ARCHIVE_DIR = ROOT / "archive"
DATA_DIR = ROOT / "data"
sys.path.insert(0, str(ROOT))

import solve_fixed as sf  # noqa: E402

N_PROCS = int(os.environ.get("PC4904_PROCS", "4"))
QUANTILES = (5, 25, 50, 75, 95, 99)


def _det_seed_u16(label: str) -> int:
    return int.from_bytes(hashlib.sha256(label.encode("utf-8")).digest()[:2], "big")


def _replay_one(args: tuple[int, int]) -> tuple[int, int, float, float]:
    t, j = args
    res = sf.archive_work(t, j, n_draws=2048)
    ref = _ARCHIVE_CACHE[t][str(j)]
    max_abs = 0.0
    max_rel = 0.0
    for k in ("rho", "gamma", "error"):
        a, b = float(res[k]), float(ref[k])
        max_abs = max(max_abs, abs(a - b))
        if abs(b) > 0:
            max_rel = max(max_rel, abs(a - b) / abs(b))
    for k in ("coherent", "incoherent", "fractional_change", "required_normalization"):
        ra = np.asarray(res[k], dtype=float)
        rb = np.asarray(ref[k], dtype=float)
        da = np.abs(ra - rb)
        max_abs = max(max_abs, float(np.max(da)))
        denom = np.maximum(np.abs(rb), 1e-15)
        max_rel = max(max_rel, float(np.max(da / denom)))
    return t, j, max_abs, max_rel


_ARCHIVE_CACHE: dict[int, dict] = {}


def part_a_archive_replay() -> dict:
    t0 = time.time()
    for t in range(4):
        raw = gzip.decompress((ARCHIVE_DIR / f"results_{t}.json.gz").read_bytes())
        _ARCHIVE_CACHE[t] = json.loads(raw)["samples"]
    tasks = [(t, j) for t in range(4) for j in range(1024)]
    with mp.get_context("fork").Pool(N_PROCS) as pool:
        out = pool.map(_replay_one, tasks, chunksize=32)
    max_abs = max(x[2] for x in out)
    max_rel = max(x[3] for x in out)
    exact_rows = sum(1 for x in out if x[3] == 0.0)
    near_exact = sum(1 for x in out if x[3] < 1e-12)
    j_ref = 7
    coh_p50_by_task = [float(_ARCHIVE_CACHE[t][str(j_ref)]["coherent"][2]) for t in range(4)]
    coh_p99_by_task = [float(_ARCHIVE_CACHE[t][str(j_ref)]["coherent"][5]) for t in range(4)]
    iso_med_ratios = []
    iso_inc_ratios = []
    ovl_fc_p95 = []
    ovl_fc_p99 = []
    for t in range(4):
        for v in _ARCHIVE_CACHE[t].values():
            if v["gamma"] * v["rho"] < 1e-4:
                iso_med_ratios.append(v["coherent"][2] / (v["rho"] ** 2))
                iso_inc_ratios.append(v["incoherent"][2] / (v["rho"] ** 2))
            if t == 3 and v["gamma"] * v["rho"] > 0.3:
                ovl_fc_p95.append(v["fractional_change"][4])
                ovl_fc_p99.append(v["fractional_change"][5])
    # Note: archive/solve.py computes percentiles of 2899/coh directly; indices 0..4 match 2899/coh[4..0]
    # up to linear-interpolation differences on even N=2048, and index 5 is 2899/p1(coh) (not 2899/p5).
    p5_vs_p95_errs = []
    for t in range(4):
        for v in _ARCHIVE_CACHE[t].values():
            c = v["coherent"]
            r = v["required_normalization"]
            for ic, ir in [(0, 4), (1, 3), (2, 2), (3, 1), (4, 0)]:
                p5_vs_p95_errs.append(abs(r[ir] - 2899.0 / c[ic]) / r[ir])
    leak_frac = 0.01 / (64.0 / 1000.0)
    p99_cvs = []
    for j in range(1024):
        v0 = _ARCHIVE_CACHE[0][str(j)]
        if v0["gamma"] * v0["rho"] < 1e-4:
            vals = np.array([_ARCHIVE_CACHE[t][str(j)]["coherent"][5] for t in range(4)], dtype=float)
            p99_cvs.append(float(np.std(vals, ddof=1) / np.mean(vals)))
    n_coh_med_gt_2899 = sum(
        1 for t in range(4) for v in _ARCHIVE_CACHE[t].values() if v["coherent"][2] > 2899.0
    )
    return {
        "rows_replayed": len(out),
        "exact_bit_identical_rows": exact_rows,
        "rows_rel_err_lt_1e12": near_exact,
        "max_abs_err": float(max_abs),
        "max_rel_err": float(max_rel),
        "elapsed_s": round(time.time() - t0, 2),
        "sample_j7_coh_p50_by_task": coh_p50_by_task,
        "sample_j7_coh_p99_by_task": coh_p99_by_task,
        "iso_coh_med_over_rho2_mean": float(np.mean(iso_med_ratios)),
        "iso_coh_med_over_rho2_std": float(np.std(iso_med_ratios, ddof=1)),
        "iso_inc_med_over_rho2_mean": float(np.mean(iso_inc_ratios)),
        "iso_inc_med_over_rho2_std": float(np.std(iso_inc_ratios, ddof=1)),
        "iso_coh_p99_cv_across_4_tasks_median": float(np.median(p99_cvs)),
        "iso_coh_p99_cv_across_4_tasks_p95": float(np.percentile(p99_cvs, 95)),
        "archive_ovl_task3_fc_p95_range": [float(min(ovl_fc_p95)), float(max(ovl_fc_p95))],
        "archive_ovl_task3_fc_p99_range": [float(min(ovl_fc_p99)), float(max(ovl_fc_p99))],
        "req_norm_vs_2899_over_coh_p5_p95_max_rel_err": float(max(p5_vs_p95_errs)),
        "window_boundary_ratio_err0p01_rho1000": float(leak_frac),
        "rows_with_coh_median_gt_2899": int(n_coh_med_gt_2899),
    }


def _sim_batch(args):
    seed, rho, gamma, error, n_draws, L = args
    rng = np.random.default_rng(seed)
    d = (rng.random((n_draws, L)) - 0.5) * L / rho
    J = rng.choice([0.5, 1.5, 2.5], d.shape)
    m = rng.normal(size=d.shape) * rng.normal(size=d.shape) / np.sqrt(2.0 * J + 1.0)
    f = m / (d + 0.5j * gamma)
    coh = np.abs(np.sum(f, axis=1)) ** 2
    inc = np.sum(np.abs(f) ** 2, axis=1)
    if error > 0:
        d1 = d + error * rng.normal(size=d.shape)
        pert = np.abs(np.sum(m / (d1 + 0.5j * gamma), axis=1)) ** 2
        fc = pert / coh - 1.0
    else:
        fc = np.zeros_like(coh)
    return coh, inc, fc


def part_b_convergence() -> dict:
    """Validate Theorem 2 exact laws across L in {128,512,2048} and N up to 65536."""
    t0 = time.time()
    out = {}
    L_study = {}
    for L in (128, 512, 2048):
        n_tot = 65536 if L <= 512 else 32768
        n_chunk = 2048
        tasks = [([49041, L, c], 10.0, 1e-7, 0.0, n_chunk, L) for c in range(n_tot // n_chunk)]
        with mp.get_context("fork").Pool(N_PROCS) as pool:
            res = pool.map(_sim_batch, tasks)
        coh = np.concatenate([r[0] for r in res])
        inc = np.concatenate([r[1] for r in res])
        L_study[f"L{L}"] = {
            "n_draws": int(len(coh)),
            "coh_over_rho2_q": np.percentile(coh / 100.0, QUANTILES).tolist(),
            "inc_over_rho2_q": np.percentile(inc / 100.0, QUANTILES).tolist(),
            "coh_mean": float(np.mean(coh)),
            "inc_mean": float(np.mean(inc)),
        }
    out["finite_L_isolated_rho10_g1e7"] = L_study

    regimes = [
        ("scrambling_rho1000_g1e7_e0p01", 1000.0, 1e-7, 0.01, 65536, 512),
        ("overlapping_rho1000_g1e3_e0p01", 1000.0, 1e-3, 0.01, 65536, 512),
        ("overlapping_deep_rho1000_g1e2_e0p05", 1000.0, 1e-2, 0.05, 32768, 1024),
        ("small_err_rho100_g1e7_e1e4", 100.0, 1e-7, 1e-4, 65536, 512),
        ("real_theory_err_rho87_g1e7_e0p37", 87.0, 1e-7, 0.37, 32768, 512),
    ]
    reg_out = {}
    for name, rho, gam, err, n_tot, L in regimes:
        n_chunk = 2048
        sid = _det_seed_u16(name)
        tasks = [([49042, sid, c], rho, gam, err, n_chunk, L) for c in range(n_tot // n_chunk)]
        with mp.get_context("fork").Pool(N_PROCS) as pool:
            res = pool.map(_sim_batch, tasks)
        coh = np.concatenate([r[0] for r in res])
        inc = np.concatenate([r[1] for r in res])
        fc = np.concatenate([r[2] for r in res])
        ex_mean = (11.0 * rho / (9.0 * gam)) * math.atan(L / (rho * gam))
        reg_out[name] = {
            "rho": rho, "gamma": gam, "error": err, "L": L, "n_draws": int(len(coh)),
            "exact_mean_formula": float(ex_mean),
            "coh_mean": float(np.mean(coh)),
            "inc_mean": float(np.mean(inc)),
            "coh_over_rho2_q": np.percentile(coh / rho ** 2, QUANTILES).tolist(),
            "fc_q": np.percentile(fc, QUANTILES).tolist(),
        }
    out["regime_checks"] = reg_out

    n_rep = 200
    p99_reps = []
    for r in range(n_rep):
        c_r, _, _ = _sim_batch(([49043, r], 10.0, 1e-7, 0.0, 2048, 128))
        p99_reps.append(float(np.percentile(c_r, 99)))
    p99_arr = np.array(p99_reps)
    out["mc_jitter_N2048_L128_rho10_g1e7"] = {
        "n_replicates": n_rep,
        "p99_mean": float(np.mean(p99_arr)),
        "p99_std": float(np.std(p99_arr, ddof=1)),
        "p99_rel_std": float(np.std(p99_arr, ddof=1) / np.mean(p99_arr)),
        "p99_min_max": [float(np.min(p99_arr)), float(np.max(p99_arr))],
    }
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def _fixed_sweep_one(args):
    rho, gamma, error, n_draws, seed, per_j = args
    rng = np.random.default_rng(seed)
    return sf.fixed_point_stats(
        rho_total=rho, gamma=gamma, error=error, n_draws=n_draws, rng=rng,
        levels_per_j=256, per_j_density=per_j, adaptive_window=True, include_phase_factor=False
    )


def part_c_fixed_comparison() -> dict:
    """Compare repaired incoherent-over-J_n G_1^{(1)} vs wrong coherent-over-J_n across physics regimes."""
    t0 = time.time()
    rhos = [10.0, 30.0, 87.0, 300.0, 1000.0]
    gammas = [1e-9, 1e-7, 1e-5, 1e-3]
    errors = [0.0, 1e-4, 1e-3, 1e-2, 0.37]
    jobs = []
    idx = 0
    for rho in rhos:
        for gam in gammas:
            for err in errors:
                jobs.append((rho, gam, err, 16384, [49044, idx], False))
                idx += 1
    with mp.get_context("fork").Pool(N_PROCS) as pool:
        rows = pool.map(_fixed_sweep_one, jobs, chunksize=4)

    rng = np.random.default_rng(49045)
    iso_check = sf.fixed_point_stats(
        rho_total=30.0, gamma=1e-9, error=0.0, n_draws=65536, rng=rng,
        levels_per_j=512, per_j_density=False, adaptive_window=False, include_phase_factor=False
    )
    iso_ratios = [r["ratio_fixed_over_wrong_med"] for r in rows if r["gamma"] * r["rho_total"] < 1e-4 and r["error"] == 0.0]
    ovl_ratios = [r["ratio_fixed_over_wrong_med"] for r in rows if r["gamma"] * r["rho_total"] >= 0.3 and r["error"] == 0.0]
    return {
        "n_grid_points": len(rows),
        "rhos": rhos,
        "gammas": gammas,
        "errors": errors,
        "iso_ratio_fixed_over_wrong_med_mean": float(np.mean(iso_ratios)),
        "ovl_ratio_fixed_over_wrong_med_mean": float(np.mean(ovl_ratios)),
        "high_prec_iso_L512_N65536": iso_check,
        "grid_rows": rows,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _rmt_chunk(args):
    kind, seed, n_trials, n_mat, gamma_over_sp = args
    rng = np.random.default_rng(seed)
    if kind == "poisson":
        d = (rng.random((n_trials, n_mat)) - 0.5) * n_mat
    else:
        d = sf._goe_unfold_bulk(n_mat, n_trials, rng, kind=kind)
    ad = np.sort(np.abs(d), axis=1)
    d1 = ad[:, 0]
    d2 = ad[:, 1]
    m = rng.normal(size=d.shape) * rng.normal(size=d.shape)
    f = m / (d + 0.5j * gamma_over_sp)
    coh = np.abs(np.sum(f, axis=1)) ** 2
    inc = np.sum(np.abs(f) ** 2, axis=1)
    sd = np.sort(d, axis=1)
    mid = n_mat // 2
    nn_s = sd[:, mid + 1] - sd[:, mid]
    return d1, d2, coh, inc, nn_s


def part_d_rmt_poisson_vs_goe() -> dict:
    """Test Theorem 3: Poisson vs GOE vs GUE for external nuclear energy omega_N."""
    t0 = time.time()
    n_mat = 128
    gamma_sp = 1e-4
    results = {}
    for kind, n_tot, chunk in [("poisson", 65536, 2048), ("goe", 32768, 512), ("gue", 16384, 256)]:
        sid = _det_seed_u16(kind)
        tasks = [(kind, [49046, sid, c], chunk, n_mat, gamma_sp) for c in range(n_tot // chunk)]
        with mp.get_context("fork").Pool(N_PROCS) as pool:
            res = pool.map(_rmt_chunk, tasks)
        d1 = np.concatenate([r[0] for r in res])
        d2 = np.concatenate([r[1] for r in res])
        coh = np.concatenate([r[2] for r in res])
        inc = np.concatenate([r[3] for r in res])
        nn_s = np.concatenate([r[4] for r in res])
        results[kind] = {
            "n_trials": int(len(d1)),
            "n_mat": n_mat,
            "gamma_rho": gamma_sp,
            "P_d1_lt_0p05": float(np.mean(d1 < 0.05)),
            "P_d1_lt_0p01": float(np.mean(d1 < 0.01)),
            "P_d1_d2_lt_0p05": float(np.mean((d1 < 0.05) & (d2 < 0.05))),
            "P_d1_d2_lt_0p02": float(np.mean((d1 < 0.02) & (d2 < 0.02))),
            "P_d1_d2_lt_0p10": float(np.mean((d1 < 0.10) & (d2 < 0.10))),
            "P_nn_s_lt_0p10": float(np.mean(nn_s < 0.10)),
            "coh_q": np.percentile(coh, QUANTILES).tolist(),
            "inc_q": np.percentile(inc, QUANTILES).tolist(),
            "coh_over_inc_q": np.percentile(coh / inc, QUANTILES).tolist(),
            "P_coh_gt_100": float(np.mean(coh > 100.0)),
            "P_inc_gt_100": float(np.mean(inc > 100.0)),
        }
    return {"ensembles": results, "elapsed_s": round(time.time() - t0, 2)}


def part_e_ratio_mc() -> dict:
    """1,000,000-draw ratio distribution MC for Shigekawa et al. (2026) R_exp."""
    t0 = time.time()
    rng_r = np.random.default_rng(49048)
    n_r = 1000000
    lam_1p = rng_r.normal(1.50, 0.26, size=n_r)
    lam_g_sym = rng_r.normal(5.1e-4, 1.5e-4, size=n_r)
    p_nonpos_sym = float(np.mean(lam_g_sym <= 0))
    R_sym = lam_1p[lam_g_sym > 0] / lam_g_sym[lam_g_sym > 0]
    z = rng_r.normal(size=n_r)
    t_th3 = np.where(z >= 0, 1400.0 + 600.0 * z, 1400.0 + 300.0 * z)
    mask_t = (t_th3 > 0) & (lam_1p > 0)
    lam_g_asym = math.log(2.0) / t_th3[mask_t]
    R_asym = lam_1p[mask_t] / lam_g_asym
    return {
        "withdrawn_note": (
            "Earlier single-final-state (5f 7s^2, 4490 cm^-1) real-spectrum Th+ MC was withdrawn; "
            "published PF2010 tables omit all other E1-allowed final odd-parity states (see proof.md)."
        ),
        "shigekawa2026_ratio_mc": {
            "n_draws": n_r,
            "sym_prob_lam_gamma_nonpos": p_nonpos_sym,
            "sym_R_q_16_50_84_5_95": np.percentile(R_sym, [15.865, 50.0, 84.135, 5.0, 95.0]).tolist(),
            "sym_R_mean_std": [float(np.mean(R_sym)), float(np.std(R_sym, ddof=1))],
            "asym_prob_2899_below": float(np.mean(R_asym < 2899.0)),
            "asym_R_q_16_50_84_5_95": np.percentile(R_asym, [15.865, 50.0, 84.135, 5.0, 95.0]).tolist(),
            "asym_T12_th3_lam_g_q_16_50_84": np.percentile(lam_g_asym, [15.865, 50.0, 84.135]).tolist(),
        },
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> int:
    t_start = time.time()
    print("Starting PC-4904 portable audit suite on", N_PROCS, "cores", flush=True)
    res_a = part_a_archive_replay()
    print("Part A done:", res_a["elapsed_s"], "s | max_rel_err=", res_a["max_rel_err"], "exact_rows=", res_a["exact_bit_identical_rows"], flush=True)
    res_b = part_b_convergence()
    print("Part B done:", res_b["elapsed_s"], "s | jitter_rel_std=", res_b["mc_jitter_N2048_L128_rho10_g1e7"]["p99_rel_std"], flush=True)
    res_c = part_c_fixed_comparison()
    print("Part C done:", res_c["elapsed_s"], "s | iso_ratio=", res_c["iso_ratio_fixed_over_wrong_med_mean"], flush=True)
    res_d = part_d_rmt_poisson_vs_goe()
    print("Part D done:", res_d["elapsed_s"], "s", flush=True)
    res_e = part_e_ratio_mc()
    print("Part E done:", res_e["elapsed_s"], "s", flush=True)

    payload = {
        "pc": 4904,
        "deterministic_seed_method": "sha256-u16 (PYTHONHASHSEED-independent)",
        "part_a_archive_replay": res_a,
        "part_b_convergence": res_b,
        "part_c_fixed_comparison": res_c,
        "part_d_rmt_poisson_vs_goe": res_d,
        "part_e_ratio_mc": res_e,
    }
    raw = (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode("utf-8")
    out = DATA_DIR / "hpc_audit.json.gz"
    out.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))
    print(f"Wrote {out} ({out.stat().st_size} bytes gz, {len(raw)} bytes raw) in {round(time.time() - t_start, 2)} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
