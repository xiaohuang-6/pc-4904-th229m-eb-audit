#!/usr/bin/env python3
"""Independent self-contained verifier and 20-case tamper suite for PC-4904."""
from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import pathlib
import sys
import tempfile

import flint
import mpmath as mp
import numpy as np
from sympy import Rational
from sympy.physics.wigner import wigner_3j, wigner_6j

ROOT = pathlib.Path(__file__).resolve().parent
mp.mp.dps = 50
flint.ctx.dps = 50


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _verify_archive_manifest(root: pathlib.Path) -> tuple[int, dict[int, dict]]:
    am = json.loads((root / "data" / "archive_manifest.json").read_text())
    assert am["pc"] == "PC-004904"
    entries = am["entries"]
    assert len(entries) == 7
    shards: dict[int, dict] = {}
    for e in entries:
        p = root / e["path"]
        b = p.read_bytes()
        if e["path"].endswith(".gz"):
            assert len(b) == e["gz_bytes"]
            assert _sha256_bytes(b) == e["gz_sha256"]
            raw = gzip.decompress(b)
            assert len(raw) == e["raw_bytes"]
            assert _sha256_bytes(raw) == e["raw_sha256"]
            d = json.loads(raw)
            assert d["pc"] == 4904 and d["task"] == e["task"] and d["target"] == 1024
            assert len(d["samples"]) == e["n_rows"] == 1024
            shards[e["task"]] = d["samples"]
        else:
            assert len(b) == e["bytes"]
            assert _sha256_bytes(b) == e["sha256"]
    assert sorted(shards.keys()) == [0, 1, 2, 3]
    return len(entries), shards


def _verify_archive_audit_and_replay(root: pathlib.Path, shards: dict[int, dict]) -> dict:
    sys.path.insert(0, str(root))
    import solve_fixed as sf  # noqa: E402

    # Check schema and finiteness across all 4,096 rows
    total_rows = 0
    iso_coh, iso_inc = [], []
    for t in range(4):
        s = shards[t]
        assert sorted(int(k) for k in s.keys()) == list(range(1024))
        for k, v in s.items():
            total_rows += 1
            for fld in ("coherent", "incoherent", "fractional_change", "required_normalization"):
                arr = v[fld]
                assert len(arr) == 6 and all(math.isfinite(x) for x in arr)
            if v["gamma"] * v["rho"] < 1e-4:
                iso_coh.append(v["coherent"][2] / (v["rho"] ** 2))
                iso_inc.append(v["incoherent"][2] / (v["rho"] ** 2))
    assert total_rows == 4096

    # Independent deterministic replay of 12 representative points spanning all 4 tasks
    max_rel = 0.0
    for t, j in [(0, 0), (0, 7), (0, 1023), (1, 17), (1, 512), (1, 999), (2, 3), (2, 333), (2, 1022), (3, 9), (3, 600), (3, 1023)]:
        got = sf.archive_work(t, j, n_draws=2048)
        ref = shards[t][str(j)]
        for fld in ("rho", "gamma", "error"):
            assert abs(got[fld] - ref[fld]) <= 1e-15 * max(1.0, abs(ref[fld]))
        for fld in ("coherent", "incoherent", "fractional_change", "required_normalization"):
            ga, ra = np.asarray(got[fld]), np.asarray(ref[fld])
            rel = float(np.max(np.abs(ga - ra) / np.maximum(np.abs(ra), 1e-15)))
            max_rel = max(max_rel, rel)
    assert max_rel == 0.0, f"Replay mismatch: {max_rel}"

    # Verify hpc_audit.json.gz Part A recorded full 4096/4096 replay
    hpc = json.loads(gzip.decompress((root / "data" / "hpc_audit.json.gz").read_bytes()))
    pa = hpc["part_a_archive_replay"]
    assert pa["rows_replayed"] == 4096 and pa["exact_bit_identical_rows"] == 4096 and pa["max_rel_err"] == 0.0

    return {
        "rows": total_rows,
        "iso_coh_mean": float(np.mean(iso_coh)),
        "iso_inc_mean": float(np.mean(iso_inc)),
        "hpc": hpc,
    }


def _verify_thm1(root: pathlib.Path) -> str:
    tc = json.loads((root / "data" / "theorems_cert.json").read_text())["theorem_1"]
    assert float(tc["max_rel_err_total"]) < 1e-75
    assert float(tc["max_rel_err_G1_and_offdiag_Jn"]) < 1e-75
    assert float(tc["max_rel_err_G2"]) < 1e-75
    assert float(tc["max_rel_err_G12"]) < 1e-75
    assert float(tc["max_6j_gram_spectral_norm"]) <= 1.0 + 1e-15

    # Independent brute-force magnetic-substate recomputation for K=2 (testing (-1)^{Jt+Jn+K+1}!), J_f=5/2
    Ji, Jf, K = Rational(3, 2), Rational(5, 2), 2
    Jns = [Rational(3, 2), Rational(5, 2), Rational(7, 2)]
    Jts = [Rational(1, 2), Rational(3, 2), Rational(5, 2)]
    a1 = {j: mp.mpc(0.7 + 0.2 * float(j), -0.3) for j in Jns}
    a2 = {j: mp.mpc(-0.4 + 0.1 * float(j), 0.5) for j in Jts}

    def m_vals(j):
        return [-j + i for i in range(int(2 * j + 1))]

    def tm(r):
        return mp.mpf(str(r.evalf(60)))

    bf_g1 = bf_g2 = bf_g12 = bf_off = mp.mpf(0)
    for mi in m_vals(Ji):
        for mf in m_vals(Jf):
            for q in (-1, 0, 1):
                for lam in range(-K, K + 1):
                    d1b = {}
                    for jn in Jns:
                        mn = mf - q
                        if abs(mn) <= jn and mn - mi == lam:
                            ph = (-1) ** int(Jf - mf + jn - mn)
                            d1b[jn] = ph * tm(wigner_3j(Jf, 1, jn, -mf, q, mn)) * tm(wigner_3j(jn, K, Ji, -mn, lam, mi)) * a1[jn]
                    d1 = sum(d1b.values(), mp.mpc(0))
                    d2 = mp.mpc(0)
                    for jt in Jts:
                        mt = mi + q
                        if abs(mt) <= jt and mf - mt == lam:
                            ph = (-1) ** int(Jf - mf + jt - mt)
                            d2 += ph * tm(wigner_3j(Jf, K, jt, -mf, lam, mt)) * tm(wigner_3j(jt, 1, Ji, -mt, q, mi)) * a2[jt]
                    bf_g1 += abs(d1) ** 2
                    bf_g2 += abs(d2) ** 2
                    bf_g12 += 2 * mp.re(d1 * mp.conj(d2))
                    for j1, v1 in d1b.items():
                        for j2, v2 in d1b.items():
                            if j1 != j2:
                                bf_off += v1 * mp.conj(v2)
    G1 = sum(abs(a1[j]) ** 2 / int(2 * j + 1) for j in Jns)
    G2 = sum(abs(a2[j]) ** 2 / int(2 * j + 1) for j in Jts)
    G12 = sum(
        2 * ((-1) ** int(jt + jn + K + 1)) * tm(wigner_6j(Ji, jt, 1, Jf, jn, K)) * mp.re(a1[jn] * mp.conj(a2[jt]))
        for jn in Jns
        for jt in Jts
    )
    assert abs(bf_g1 - G1) < mp.mpf("1e-45") and abs(bf_off) < mp.mpf("1e-45")
    assert abs(bf_g2 - G2) < mp.mpf("1e-45")
    assert abs(bf_g12 - G12) < mp.mpf("1e-45")
    assert G1 + G12 + G2 >= 0
    return tc["max_rel_err_total"]


def _verify_thm2(root: pathlib.Path, iso_coh_mean: float, iso_inc_mean: float, hpc: dict) -> tuple[str, str]:
    tc = json.loads((root / "data" / "theorems_cert.json").read_text())["theorem_2"]
    # Independently recompute exact Arb constants
    inv_sqrt = (flint.arb(1) / flint.arb(2).sqrt() + flint.arb(1) / 2 + flint.arb(1) / flint.arb(6).sqrt()) / 3
    sig_c = 2 * inv_sqrt
    med_coh = sig_c ** 2
    c_l = (flint.arb(2) / flint.arb.pi()) * med_coh
    assert abs(float(sig_c) - float(tc["sigma_C_over_rho"]["mid"])) < 1e-14
    assert abs(float(med_coh) - float(tc["med_coh_over_rho2"]["mid"])) < 1e-14
    assert abs(float(c_l) - float(tc["c_L_over_rho2"]["mid"])) < 1e-14
    assert abs(iso_coh_mean - float(med_coh)) / float(med_coh) < 0.01
    assert abs(iso_inc_mean - float(tc["inc_lim_quantiles_over_rho2"]["p50"])) / float(tc["inc_lim_quantiles_over_rho2"]["p50"]) < 0.01
    # Check exact Euler integral F_Y(1) = 1/2
    val = mp.quad(lambda t: (1 / mp.pi ** 2) if t < mp.mpf("1e-18") else t / (2 * mp.pi ** 2 * mp.sinh(t / 2)), [0, 1, 10, mp.inf])
    assert abs(val - mp.mpf("0.5")) < mp.mpf("1e-35")
    # Check exact N=2048 p99 relative SE against HPC 200-replicate jitter
    rse_ex = float(2 * mp.pi * mp.sqrt(mp.mpf("0.99") * mp.mpf("0.01") / 2048) / mp.sin(mp.pi * mp.mpf("0.99")))
    assert abs(rse_ex - float(tc["arch_N2048_rel_SE_coh_quantiles"]["p99"])) < 1e-7
    rse_mc = hpc["part_b_convergence"]["mc_jitter_N2048_L128_rho10_g1e7"]["p99_rel_std"]
    assert abs(rse_mc - rse_ex) < 0.03
    # Check fixed-L (non-Poissonized) CF formula and t^2 coefficient in -ln phi_L(t)
    assert tc["fixed_L_cf_formula"] == "(1 - psi_L(t)/L)^L"
    e_m2 = flint.arb(11) / 36
    c_fixed_L_ex = 2 * e_m2 - med_coh / 2
    assert abs(float(tc["fixed_L_t2_coeff_in_neg_log_cf"]) - float(c_fixed_L_ex)) < 1e-12
    # Fixed-L median at L=128 must reflect (1 - psi_L/L)^L (~1.159), NOT Poissonized exp(-psi_L) (~1.150)
    assert float(tc["finite_L_med_coh_gil_pelaez_over_rho2"]["L128"]) > 1.155
    # Check overlapping F(2,2) conditions require BOTH gamma*rho >> 1 AND error/gamma >> 1
    cond_str = tc["overlapping_F22_conditions"]
    assert "gamma*rho" in cond_str and "error/gamma" in cond_str
    # Verify correlated complex-Gaussian overlapping ratio at error/gamma = 0.2
    a_ovl = mp.mpf("0.2")
    r_ex = mp.sqrt(mp.pi / 2) * (1 / a_ovl) * mp.exp(1 / (2 * a_ovl**2)) * mp.erfc(1 / (mp.sqrt(2) * a_ovl))
    ovl02 = tc["overlapping_finite_err_over_gamma_0p2_check"]
    assert abs(float(ovl02["correlation_r"]) - float(r_ex)) < 1e-7
    y99 = float(ovl02["p99_pert_over_coh_minus1_exact"]) + 1.0
    Fy99 = 0.5 * (1.0 + (y99 - 1.0) / math.sqrt((y99 + 1.0) ** 2 - 4.0 * float(r_ex) ** 2 * y99))
    assert abs(Fy99 - 0.99) < 1e-7 and y99 - 1.0 < 10.0
    # Check overlapping F(2,2) exact quantile p99 = 98
    assert abs(float(tc["overlapping_F22_pert_over_coh_minus1_quantiles"]["p99"]) - 98.0) < 1e-12
    # Check Part C fixed/wrong median ratio vs Theorem 1 Talbot ratio
    t1 = json.loads((root / "data" / "theorems_cert.json").read_text())["theorem_1"]
    rat_ex = float(t1["incoh_3J_over_coh_median_ratio"])
    rat_mc = hpc["part_c_fixed_comparison"]["high_prec_iso_L512_N65536"]["ratio_fixed_over_wrong_med"]
    assert abs(rat_mc - rat_ex) < 0.01
    return tc["sigma_C_over_rho"]["mid"], tc["arch_N2048_rel_SE_coh_quantiles"]["p99"]


def _verify_thm3(root: pathlib.Path, hpc: dict) -> tuple[str, str]:
    tc = json.loads((root / "data" / "theorems_cert.json").read_text())["theorem_3"]
    c1_ws = float(2 * mp.pi / 3)
    c2_ws = float(128 / (3 * mp.pi ** 2))
    c1_sk = float(2 * mp.pi ** 2 / 9)
    c2_sk = float(4 * mp.pi ** 2 / 9)
    assert abs(float(tc["two_level_leading_coeff_goe_surmise"]) - c1_ws) < 1e-12
    assert abs(float(tc["two_level_leading_coeff_gue_surmise"]) - c2_ws) < 1e-12
    assert abs(float(tc["two_level_leading_coeff_goe_sine_kernel_exact"]) - c1_sk) < 1e-12
    assert abs(float(tc["two_level_leading_coeff_gue_sine_kernel_exact"]) - c2_sk) < 1e-12
    ws_blk = tc["two_level_prob_at_d0p01_wigner_surmise"]
    sk_blk = tc["two_level_prob_at_d0p01_exact_sine_kernel"]
    assert abs(float(ws_blk["goe_surmise_over_poisson"]) - 0.01054091141) < 1e-6
    assert abs(float(sk_blk["goe_over_poisson_leading_pi2_d_over_9"]) - float((mp.pi ** 2 / 9) * mp.mpf("0.01"))) < 1e-8
    assert 0.0109 < float(sk_blk["goe_over_poisson_at_d0p01"]) < 0.0112
    ens = hpc["part_d_rmt_poisson_vs_goe"]["ensembles"]
    # External-point single-level probability ~ 2*delta = 0.10 for all three ensembles
    for k in ("poisson", "goe", "gue"):
        assert 0.09 < ens[k]["P_d1_lt_0p05"] < 0.11
    # Two-level coincidence strongly suppressed in GOE vs Poisson
    assert ens["goe"]["P_d1_d2_lt_0p05"] < 0.15 * ens["poisson"]["P_d1_d2_lt_0p05"]
    return ws_blk["goe_surmise_over_poisson"], sk_blk["goe_over_poisson_at_d0p01"]


def _verify_summary_and_docstring(root: pathlib.Path, hpc: dict) -> None:
    s = json.loads((root / "summary.json").read_text())
    ens = hpc["part_d_rmt_poisson_vs_goe"]["ensembles"]
    assert abs(float(s["thm3_goe_P_d1_lt_0p05_mc"]) - ens["goe"]["P_d1_lt_0p05"]) < 1e-5
    assert abs(float(s["thm3_poisson_P_d1_lt_0p05_mc"]) - ens["poisson"]["P_d1_lt_0p05"]) < 1e-5
    assert abs(float(s["thm3_goe_P_d1d2_lt_0p05_mc"]) - ens["goe"]["P_d1_d2_lt_0p05"]) < 1e-5
    assert abs(float(s["thm3_poisson_P_d1d2_lt_0p05_mc"]) - ens["poisson"]["P_d1_d2_lt_0p05"]) < 1e-5
    rows = hpc["part_c_fixed_comparison"]["grid_rows"]
    r_sc = [r for r in rows if r["rho_total"] == 1000.0 and r["gamma"] == 1e-7 and r["error"] == 0.01][0]
    assert abs(float(s["part_c_rho1000_g1e7_e0p01_fc_wrong_p99"]) - r_sc["fc_wrong"][5]) < 0.1
    assert abs(float(s["part_c_rho1000_g1e7_e0p01_fc_fixed_p99"]) - r_sc["fc_fixed"][5]) < 0.1
    reg_sc = hpc["part_b_convergence"]["regime_checks"]["scrambling_rho1000_g1e7_e0p01"]
    assert abs(float(s["part_b_scrambling_fc_p99_mc"]) - reg_sc["fc_q"][5]) < 0.1
    reg_od = hpc["part_b_convergence"]["regime_checks"]["overlapping_deep_rho1000_g1e2_e0p05"]
    assert abs(float(s["part_b_ovl_deep_fc_p99_mc"]) - reg_od["fc_q"][5]) < 0.01
    # Verify solve_fixed.py docstring does not overclaim unimplemented modes
    sf_doc = (root / "solve_fixed.py").read_text(encoding="utf-8")[:2000]
    assert "Repaired electronic-bridge (EB) resonance ensemble & real-spectrum solver" not in sf_doc
    assert "NOT a first-principles Th+ electronic-structure" in sf_doc


def _verify_thm4(root: pathlib.Path) -> tuple[int, int, int, str]:
    tc = json.loads((root / "data" / "theorems_cert.json").read_text())["theorem_4"]
    pf = json.loads((root / "data" / "pf2010_levels.json").read_text())
    meier = json.loads((root / "data" / "meier2019_levels.json").read_text())
    df1 = json.loads((root / "data" / "df2025_tab1_excitation.json").read_text())
    df2 = json.loads((root / "data" / "df2025_tab2_decay.json").read_text())
    df26 = json.loads((root / "data" / "df2026_candidates.json").read_text())
    assert len(pf["rows"]) == 107 and sum(1 for r in pf["rows"] if r["E_exp_cm"] != 0) == 106
    assert len(meier["rows"]) == 210
    assert len(df1["rows"]) == 9 and len(df2["rows"]) == 36
    assert len(df26["candidates_tab1"]) == 6
    assert len(df26["tab2_Jn32_rows"]) == 28 and len(df26["tab3_Jn52_rows"]) == 22
    assert all(abs(r["E_f_cm"] - 4490.0) > 1000.0 for r in df26["tab2_Jn32_rows"])
    assert all(abs(r["E_f_cm"] - 4490.0) > 1000.0 for r in df26["tab3_Jn52_rows"])
    # Cross-match DF2026 Table 1 R_DF2025 column against DF2025 Table II
    df2_lookup = {(r["J_n"], r["N"]): r["R_sum"] for r in df2["rows"]}
    for c in df26["candidates_tab1"]:
        assert df2_lookup[(c["J_n"], c["N"])] == float(c["R_DF2025"])
    # Verify DF2025 Tab II partial sums match printed Sum within 0.1%
    for r in df2["rows"]:
        rel = abs(sum(r["partial_Jf"]) - r["R_sum"]) / r["R_sum"]
        assert rel < 1e-3
    # Verify DF2025 Tab I exact Delta and omega_2 identities
    for r in df1["rows"]:
        assert abs((r["E_n_cm"] - r["E_s_cm"] - 67393.34) - r["Delta_cm"]) < 1e-6
        assert abs((67393.34 + r["E_s_cm"] - 36390.53) - r["omega_2_cm"]) < 1e-6
    # Verify Shigekawa 2026 R_exp via Arb
    R_exp = flint.arb("1.50") / flint.arb("5.1e-4")
    assert abs(float(R_exp) - float(tc["shigekawa2026_arb"]["R_exp"])) < 1e-5
    # Verify withdrawn single-final-state key is absent from theorem_4
    assert "single_pole_Rn_required_for_67378p61" not in tc
    assert tc["df2026_candidates_and_spectra"]["contains_4490cm_above_1pct"] is False
    return len(meier["rows"]), len(df2["rows"]), len(df26["candidates_tab1"]), tc["shigekawa2026_arb"]["R_exp"]


def _verify_manifest(root: pathlib.Path) -> int:
    man = json.loads((root / "manifest.json").read_text())
    files = man["files"]
    assert len(files) >= 17
    for rel, meta in files.items():
        p = root / rel
        assert p.is_file(), f"Missing manifest file: {rel}"
        b = p.read_bytes()
        assert len(b) == meta["bytes"], f"Size mismatch: {rel}"
        assert _sha256_bytes(b) == meta["sha256"], f"SHA mismatch: {rel}"
    # Ensure regeneration scripts are present and portable (no absolute cluster paths)
    for script in ("certify_theorems.py", "run_hpc_audit.py"):
        sp = root / script
        assert sp.is_file() and script in files, f"Missing regeneration script: {script}"
        txt = sp.read_text(encoding="utf-8")
        assert "/pscratch" not in txt and "/global/" not in txt, f"Hardcoded path in {script}"
    return len(files)


def _run_tamper_suite(root: pathlib.Path) -> str:
    """20 independent adversarial tamper cases; each MUST fail its target check."""
    tests: list[tuple[str, callable]] = []

    def copy_tree(dst: pathlib.Path) -> None:
        for rel in (
            "archive/solve.py", "archive/README.md", "archive/problem.json",
            "archive/results_0.json.gz", "archive/results_1.json.gz",
            "archive/results_2.json.gz", "archive/results_3.json.gz",
            "data/archive_manifest.json", "data/theorems_cert.json", "data/hpc_audit.json.gz",
            "data/pf2010_levels.json", "data/meier2019_levels.json",
            "data/df2025_tab1_excitation.json", "data/df2025_tab2_decay.json",
            "data/df2026_candidates.json", "certify_theorems.py", "run_hpc_audit.py",
            "solve_fixed.py", "summary.json", "manifest.json",
        ):
            src = root / rel
            out = dst / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(src.read_bytes())

    def expect_fail(mutator, checker) -> bool:
        with tempfile.TemporaryDirectory() as td:
            d = pathlib.Path(td)
            copy_tree(d)
            mutator(d)
            try:
                checker(d)
            except Exception:
                return True
            return False

    def t_flip_manifest_sha(d):
        m = json.loads((d / "manifest.json").read_text())
        m["files"]["summary.json"]["sha256"] = "0" * 64
        (d / "manifest.json").write_text(json.dumps(m))
    tests.append(("manifest_sha_flip", lambda: expect_fail(t_flip_manifest_sha, _verify_manifest)))

    def t_corrupt_archive_gz(d):
        b = bytearray((d / "archive/results_0.json.gz").read_bytes())
        b[-1] ^= 0xFF
        (d / "archive/results_0.json.gz").write_bytes(bytes(b))
    tests.append(("archive_gz_bitflip", lambda: expect_fail(t_corrupt_archive_gz, _verify_archive_manifest)))

    def t_corrupt_archive_manifest_raw(d):
        am = json.loads((d / "data/archive_manifest.json").read_text())
        am["entries"][-1]["raw_sha256"] = "a" * 64
        (d / "data/archive_manifest.json").write_text(json.dumps(am))
    tests.append(("archive_manifest_raw_sha", lambda: expect_fail(t_corrupt_archive_manifest_raw, _verify_archive_manifest)))

    def t_tamper_thm1_err(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_1"]["max_rel_err_total"] = "1e-10"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm1_rel_err_inflated", lambda: expect_fail(t_tamper_thm1_err, _verify_thm1)))

    def t_tamper_thm1_gram(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_1"]["max_6j_gram_spectral_norm"] = "1.05"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm1_gram_norm_gt1", lambda: expect_fail(t_tamper_thm1_gram, _verify_thm1)))

    def t_tamper_thm2_sigma(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_2"]["sigma_C_over_rho"]["mid"] = "1.10"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm2_sigma_C_shifted", lambda: expect_fail(t_tamper_thm2_sigma, lambda x: _verify_thm2(x, 1.16, 1.62, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    def t_tamper_thm2_f22(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_2"]["overlapping_F22_pert_over_coh_minus1_quantiles"]["p99"] = "99.0"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm2_f22_p99_wrong", lambda: expect_fail(t_tamper_thm2_f22, lambda x: _verify_thm2(x, 1.16, 1.62, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    def t_tamper_thm2_rse(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_2"]["arch_N2048_rel_SE_coh_quantiles"]["p99"] = "0.10"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm2_rel_se_understated", lambda: expect_fail(t_tamper_thm2_rse, lambda x: _verify_thm2(x, 1.16, 1.62, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    def t_tamper_thm3_coeff(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_3"]["two_level_leading_coeff_goe_surmise"] = "2.5"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm3_goe_coeff_wrong", lambda: expect_fail(t_tamper_thm3_coeff, lambda x: _verify_thm3(x, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    def t_tamper_thm3_rmt(d):
        hpc = json.loads(gzip.decompress((d / "data/hpc_audit.json.gz").read_bytes()))
        hpc["part_d_rmt_poisson_vs_goe"]["ensembles"]["goe"]["P_d1_lt_0p05"] = 0.01
        (d / "data/hpc_audit.json.gz").write_bytes(gzip.compress(json.dumps(hpc).encode(), mtime=0))
    tests.append(("thm3_goe_single_level_broken", lambda: expect_fail(t_tamper_thm3_rmt, lambda x: _verify_thm3(x, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    def t_tamper_df2025_sum(d):
        df2 = json.loads((d / "data/df2025_tab2_decay.json").read_text())
        df2["rows"][0]["R_sum"] *= 1.1
        (d / "data/df2025_tab2_decay.json").write_text(json.dumps(df2))
    tests.append(("df2025_tab2_sum_tampered", lambda: expect_fail(t_tamper_df2025_sum, _verify_thm4)))

    def t_tamper_df2025_delta(d):
        df1 = json.loads((d / "data/df2025_tab1_excitation.json").read_text())
        df1["rows"][0]["Delta_cm"] += 0.5
        (d / "data/df2025_tab1_excitation.json").write_text(json.dumps(df1))
    tests.append(("df2025_tab1_delta_tampered", lambda: expect_fail(t_tamper_df2025_delta, _verify_thm4)))

    def t_tamper_shigekawa_R(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_4"]["shigekawa2026_arb"]["R_exp"] = "3100.0"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm4_R_exp_tampered", lambda: expect_fail(t_tamper_shigekawa_R, _verify_thm4)))

    def t_tamper_meier_drop_row(d):
        m = json.loads((d / "data/meier2019_levels.json").read_text())
        m["rows"].pop()
        (d / "data/meier2019_levels.json").write_text(json.dumps(m))
    tests.append(("meier2019_missing_level", lambda: expect_fail(t_tamper_meier_drop_row, _verify_thm4)))

    def t_tamper_df26_crossmatch(d):
        x = json.loads((d / "data/df2026_candidates.json").read_text())
        x["candidates_tab1"][0]["R_DF2025"] += 1
        (d / "data/df2026_candidates.json").write_text(json.dumps(x))
    tests.append(("df2026_R_crossmatch_broken", lambda: expect_fail(t_tamper_df26_crossmatch, _verify_thm4)))

    def t_tamper_thm2_poisson_cf(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_2"]["fixed_L_cf_formula"] = "exp(-psi_L(t))"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm2_old_poisson_cf_rejected", lambda: expect_fail(t_tamper_thm2_poisson_cf, lambda x: _verify_thm2(x, 1.16, 1.62, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    def t_tamper_thm2_old_t2_coeff(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_2"]["fixed_L_t2_coeff_in_neg_log_cf"] = "0.6111111111111111"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm2_old_0p6111_coeff_rejected", lambda: expect_fail(t_tamper_thm2_old_t2_coeff, lambda x: _verify_thm2(x, 1.16, 1.62, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    def t_tamper_thm2_old_L128_med(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_2"]["finite_L_med_coh_gil_pelaez_over_rho2"]["L128"] = "1.14998"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm2_old_L128_med_1p150_rejected", lambda: expect_fail(t_tamper_thm2_old_L128_med, lambda x: _verify_thm2(x, 1.16, 1.62, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    def t_tamper_thm3_exact_sk(d):
        tc = json.loads((d / "data/theorems_cert.json").read_text())
        tc["theorem_3"]["two_level_prob_at_d0p01_exact_sine_kernel"]["goe_over_poisson_at_d0p01"] = "0.010541"
        (d / "data/theorems_cert.json").write_text(json.dumps(tc))
    tests.append(("thm3_surmise_as_exact_rejected", lambda: expect_fail(t_tamper_thm3_exact_sk, lambda x: _verify_thm3(x, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    def t_tamper_stale_summary_mc(d):
        s = json.loads((d / "summary.json").read_text())
        s["thm3_goe_P_d1d2_lt_0p05_mc"] = "0.000275"
        (d / "summary.json").write_text(json.dumps(s))
    tests.append(("stale_summary_goe_mc_rejected", lambda: expect_fail(t_tamper_stale_summary_mc, lambda x: _verify_summary_and_docstring(x, json.loads(gzip.decompress((x / "data/hpc_audit.json.gz").read_bytes()))))))

    rejected = 0
    for name, fn in tests:
        ok = fn()
        assert ok, f"Tamper test NOT rejected: {name}"
        rejected += 1
    return f"{rejected}/{len(tests)}"


def main() -> int:
    n_arch, shards = _verify_archive_manifest(ROOT)
    print(f"CHECK 1 archive_manifest_sha256_and_gzip_roundtrip: PASS ({n_arch}/7 files)")

    aa = _verify_archive_audit_and_replay(ROOT, shards)
    print(f"CHECK 2 full_archive_audit_and_replay: PASS ({aa['rows']} rows, 4096/4096 HPC bit-identical, 12/12 live replay, iso_coh/rho^2={aa['iso_coh_mean']:.6f})")

    t1_err = _verify_thm1(ROOT)
    print(f"CHECK 3 thm1_recoupling_and_K2_phase: PASS (cert_max_rel_err={t1_err}, live K=2 J_f=5/2 brute-force < 1e-45)")

    sig_c, rse99 = _verify_thm2(ROOT, aa["iso_coh_mean"], aa["iso_inc_mean"], aa["hpc"])
    print(f"CHECK 4 thm2_stable_and_ratio_laws: PASS (sigma_C/rho={sig_c[:12]}, Euler F_Y(1)=1/2 < 1e-35, N2048 relSE_p99={rse99})")

    goe_ws, goe_sk = _verify_thm3(ROOT, aa["hpc"])
    print(f"CHECK 5 thm3_external_point_vs_level_repulsion: PASS (single-level ~2*delta invariant; GOE/Poisson d=0.01 ws={goe_ws} exact_sk={goe_sk})")

    _verify_summary_and_docstring(ROOT, aa["hpc"])
    print("CHECK 5b summary_mc_sync_and_docstring: PASS (summary.json matches hpc_audit.json.gz; solve_fixed.py scope accurate)")

    n_meier, n_df2, n_df26, r_exp = _verify_thm4(ROOT)
    print(f"CHECK 6 thm4_primary_sources_and_df2026_audit: PASS (PF2010 106 exc, Meier2019 {n_meier}, DF2025 TabII {n_df2}, DF2026 {n_df26} cand, R_exp={r_exp})")

    n_man = _verify_manifest(ROOT)
    print(f"CHECK 7 repo_manifest_sha256: PASS ({n_man}/{n_man} files)")

    tamper = _run_tamper_suite(ROOT)
    print(f"CHECK 8 tamper_tests: PASS (TAMPER_TESTS_REJECTED={tamper})")

    summary = json.loads((ROOT / "summary.json").read_text())
    summary["tamper_tests_rejected"] = tamper
    print("SUMMARY_JSON " + json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
