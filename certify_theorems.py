#!/usr/bin/env python3
"""Portable mathematical and primary-source certifications for PC-4904 (Theorems 1-4).

Regenerates data/theorems_cert.json directly from repository-bundled primary-source
tables in data/ (no external paths required). Uses SymPy (exact rational Racah/Wigner
algebra), mpmath (80-dps verification), and python-flint (Arb ball interval arithmetic).
"""
from __future__ import annotations

import json
import pathlib

import flint
import mpmath as mp
import numpy as np
from scipy import stats
from sympy import Rational
from sympy.physics.wigner import wigner_3j, wigner_6j

mp.mp.dps = 80
flint.ctx.dps = 80

ROOT = pathlib.Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "theorems_cert.json"

HA_CM = flint.arb("219474.63136320")
EV_CM = flint.arb("8065.54393734921")
OMEGA_N_CM = flint.arb("67393.34")
E_F_5F7S2_CM = flint.arb("4490")  # quoted in arXiv:1902.09256 Sec. III ("up to 4490 cm^-1")


def _arb_str(x: flint.arb, digits: int = 16) -> str:
    return x.str(digits, radius=False)


def _arb_ball(x: flint.arb) -> dict:
    return {
        "mid": _arb_str(x, 20),
        "rad": float(x.rad()),
        "lower": _arb_str(x.lower(), 20),
        "upper": _arb_str(x.upper(), 20),
    }


def _to_mp(r) -> mp.mpf:
    return mp.mpf(str(r.evalf(90)))


def certify_theorem_1() -> dict:
    """Exact angular-momentum recoupling, J_n-orthogonality, 6j cross-term, and Cauchy-Schwarz.

    Verifies arXiv:0911.3690 Eqs. (D), (GamEB_2), (GamK), (G1), (G12), (G2) by
    brute-force summation over ALL magnetic quantum numbers (M_m, M_g, m_i, m_f, m_n, m_t, q)
    for 229mTh+ (I_m = 3/2, I_g = 5/2, J_i = 3/2), complex Lorentzian denominators,
    multiple intermediate states per J_n, and both K=1 (M1) and K=2 (E2) multipoles.
    """
    Im = Rational(3, 2)
    Ig = Rational(5, 2)
    Ji = Rational(3, 2)

    def m_vals(j):
        n = int(2 * j + 1)
        return [-j + k for k in range(n)]

    def amp_dir(K, Jf, Jn):
        if not (abs(Ji - K) <= Jn <= Ji + K and abs(Jf - 1) <= Jn <= Jf + 1):
            return mp.mpc(0)
        v1 = mp.mpc(1.13 + 0.27 * float(Jn) - 0.11 * float(Jf), -0.41 + 0.09 * K) / mp.mpc(0.7 + 0.2 * float(Jn), 0.15)
        v2 = mp.mpc(-0.52 + 0.19 * float(Jf), 0.33 + 0.13 * float(Jn)) / mp.mpc(-1.3 + 0.1 * float(Jn), 0.22)
        return v1 + v2

    def amp_exc(K, Jf, Jt):
        if not (abs(Ji - 1) <= Jt <= Ji + 1 and abs(Jf - K) <= Jt <= Jf + K):
            return mp.mpc(0)
        v1 = mp.mpc(0.79 - 0.15 * float(Jt) + 0.23 * float(Jf), 0.29 - 0.07 * K) / mp.mpc(1.1 - 0.15 * float(Jt), 0.18)
        v2 = mp.mpc(0.44 + 0.11 * float(Jt), -0.61 + 0.05 * float(Jf)) / mp.mpc(-0.9 + 0.25 * float(Jt), 0.12)
        return v1 + v2

    max_err_total = mp.mpf(0)
    max_err_g1 = mp.mpf(0)
    max_err_g2 = mp.mpf(0)
    max_err_g12 = mp.mpf(0)
    max_cs_ratio = mp.mpf(0)
    min_positivity_margin = mp.mpf("inf")
    cases_checked = 0

    for K in (1, 2):
        nuc_sum = mp.mpf(0)
        for Mg in m_vals(Ig):
            for Mm in m_vals(Im):
                lam = Mg - Mm
                if abs(lam) <= K:
                    c = _to_mp(wigner_3j(Ig, K, Im, -Mg, lam, Mm))
                    nuc_sum += c * c
        assert abs(nuc_sum - 1) < mp.mpf("1e-75")

        for Jf in (Rational(1, 2), Rational(3, 2), Rational(5, 2), Rational(7, 2)):
            Jns = [Rational(x, 2) for x in range(1, 10, 2)
                   if abs(Ji - K) <= Rational(x, 2) <= Ji + K and abs(Jf - 1) <= Rational(x, 2) <= Jf + 1]
            Jts = [Rational(x, 2) for x in range(1, 10, 2)
                   if abs(Ji - 1) <= Rational(x, 2) <= Ji + 1 and abs(Jf - K) <= Rational(x, 2) <= Jf + K]
            if not Jns and not Jts:
                continue

            bf_tot = mp.mpf(0)
            bf_g1 = mp.mpf(0)
            bf_g2 = mp.mpf(0)
            bf_g12 = mp.mpf(0)
            bf_g1_offdiag = mp.mpf(0)

            for mi in m_vals(Ji):
                for mf in m_vals(Jf):
                    for q in (-1, 0, 1):
                        for lam in range(-K, K + 1):
                            d1_by_j = {}
                            for Jn in Jns:
                                mn = mf - q
                                if abs(mn) <= Jn and mn - mi == lam:
                                    ph1 = (-1) ** int(Jf - mf + Jn - mn)
                                    c = ph1 * _to_mp(wigner_3j(Jf, 1, Jn, -mf, q, mn)) * _to_mp(wigner_3j(Jn, K, Ji, -mn, lam, mi))
                                    d1_by_j[Jn] = c * amp_dir(K, Jf, Jn)
                                else:
                                    d1_by_j[Jn] = mp.mpc(0)
                            d2_val = mp.mpc(0)
                            for Jt in Jts:
                                mt = mi + q
                                if abs(mt) <= Jt and mf - mt == lam:
                                    ph2 = (-1) ** int(Jf - mf + Jt - mt)
                                    c = ph2 * _to_mp(wigner_3j(Jf, K, Jt, -mf, lam, mt)) * _to_mp(wigner_3j(Jt, 1, Ji, -mt, q, mi))
                                    d2_val += c * amp_exc(K, Jf, Jt)
                            d1_val = sum(d1_by_j.values(), mp.mpc(0))
                            bf_tot += abs(d1_val + d2_val) ** 2
                            bf_g1 += abs(d1_val) ** 2
                            bf_g2 += abs(d2_val) ** 2
                            bf_g12 += 2 * mp.re(d1_val * mp.conj(d2_val))
                            for j1 in Jns:
                                for j2 in Jns:
                                    if j1 != j2:
                                        bf_g1_offdiag += d1_by_j[j1] * mp.conj(d1_by_j[j2])

            G1 = sum(abs(amp_dir(K, Jf, Jn)) ** 2 / int(2 * Jn + 1) for Jn in Jns) if Jns else mp.mpf(0)
            G2 = sum(abs(amp_exc(K, Jf, Jt)) ** 2 / int(2 * Jt + 1) for Jt in Jts) if Jts else mp.mpf(0)
            G12 = mp.mpf(0)
            for Jt in Jts:
                for Jn in Jns:
                    s6j = _to_mp(wigner_6j(Ji, Jt, 1, Jf, Jn, K))
                    ph = (-1) ** int(Jt + Jn + K + 1)
                    G12 += 2 * ph * s6j * mp.re(amp_dir(K, Jf, Jn) * mp.conj(amp_exc(K, Jf, Jt)))
            Gtot = G1 + G12 + G2

            ts = [t for t in range(abs(K - 1), K + 2) if abs(Ji - Jf) <= t <= Ji + Jf]
            G1_t = mp.mpf(0)
            G2_t = mp.mpf(0)
            G12_t = mp.mpf(0)
            for t in ts:
                b1 = mp.mpc(0)
                for Jn in Jns:
                    b1 += (2 * t + 1) * _to_mp(wigner_6j(Ji, Jf, t, 1, K, Jn)) * amp_dir(K, Jf, Jn)
                b2 = mp.mpc(0)
                for Jt in Jts:
                    b2 += (2 * t + 1) * ((-1) ** (t + K + 1)) * _to_mp(wigner_6j(Ji, Jf, t, K, 1, Jt)) * amp_exc(K, Jf, Jt)
                G1_t += abs(b1) ** 2 / (2 * t + 1)
                G2_t += abs(b2) ** 2 / (2 * t + 1)
                G12_t += 2 * mp.re(b1 * mp.conj(b2)) / (2 * t + 1)
            assert abs(G1_t - G1) < mp.mpf("1e-70") * max(mp.mpf(1), G1)
            assert abs(G2_t - G2) < mp.mpf("1e-70") * max(mp.mpf(1), G2)
            assert abs(G12_t - G12) < mp.mpf("1e-70") * max(mp.mpf(1), abs(G12))

            scale_ref = max(mp.mpf(1), G1 + G2)
            assert abs(bf_g1 - G1) < mp.mpf("1e-70") * scale_ref
            assert abs(bf_g1_offdiag) < mp.mpf("1e-70") * scale_ref
            assert abs(bf_g2 - G2) < mp.mpf("1e-70") * scale_ref
            assert abs(bf_g12 - G12) < mp.mpf("1e-70") * scale_ref
            assert abs(bf_tot - Gtot) < mp.mpf("1e-70") * scale_ref
            max_err_g1 = max(max_err_g1, abs(bf_g1 - G1) / scale_ref, abs(bf_g1_offdiag) / scale_ref)
            max_err_g2 = max(max_err_g2, abs(bf_g2 - G2) / scale_ref)
            max_err_g12 = max(max_err_g12, abs(bf_g12 - G12) / scale_ref)
            max_err_total = max(max_err_total, abs(bf_tot - Gtot) / scale_ref)
            if G1 > 0 and G2 > 0:
                cs = abs(G12) / (2 * mp.sqrt(G1 * G2))
                max_cs_ratio = max(max_cs_ratio, cs)
            min_positivity_margin = min(min_positivity_margin, Gtot / scale_ref)
            cases_checked += 1

    max_gram_sigma = mp.mpf(0)
    for K in (1, 2):
        for Jf in (Rational(1, 2), Rational(3, 2), Rational(5, 2), Rational(7, 2)):
            Jns = [Rational(x, 2) for x in range(1, 10, 2)
                   if abs(Ji - K) <= Rational(x, 2) <= Ji + K and abs(Jf - 1) <= Rational(x, 2) <= Jf + 1]
            Jts = [Rational(x, 2) for x in range(1, 10, 2)
                   if abs(Ji - 1) <= Rational(x, 2) <= Ji + 1 and abs(Jf - K) <= Rational(x, 2) <= Jf + K]
            if not Jns or not Jts:
                continue
            M = mp.matrix(len(Jns), len(Jts))
            for i, Jn in enumerate(Jns):
                for j, Jt in enumerate(Jts):
                    M[i, j] = ((-1) ** int(Jt + Jn)) * mp.sqrt(int(2 * Jn + 1) * int(2 * Jt + 1)) * _to_mp(wigner_6j(Ji, Jt, 1, Jf, Jn, K))
            MTM = M.T * M
            eigs = mp.eigsy(MTM, eigvals_only=True)
            smax = mp.sqrt(max(mp.mpf(0), max(eigs)))
            max_gram_sigma = max(max_gram_sigma, smax)

    ws = [mp.mpf(1) / mp.sqrt(2 * j + 1) for j in (0.5, 1.5, 2.5)]
    wsum = sum(ws)
    sigmas = [w / wsum for w in ws]

    def L_I3(s):
        r = mp.sqrt(s)
        val = mp.mpc(1)
        for sj in sigmas:
            val *= mp.exp(s * sj * sj) * mp.erfc(sj * r)
        return val

    def F_I3(x):
        with mp.workdps(30):
            return mp.invertlaplace(lambda s: L_I3(s) / s, mp.mpf(x), method="talbot", degree=32)

    lo, hi = mp.mpf("0.1"), mp.mpf("2.0")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if F_I3(mid) < mp.mpf("0.5"):
            lo = mid
        else:
            hi = mid
    med_ratio_i3_over_coh = 0.5 * (lo + hi)
    i3_quants = {}
    for p_int in (5, 25, 50, 75, 95, 99):
        p = mp.mpf(p_int) / 100
        a, b = mp.mpf("1e-5"), mp.mpf("1e5")
        for _ in range(72):
            m = mp.sqrt(a * b)
            if F_I3(m) < p:
                a = m
            else:
                b = m
        i3_quants[f"p{p_int}"] = mp.nstr(mp.sqrt(a * b), 15)

    coh_unit_quants = {f"p{p}": mp.nstr(mp.tan(mp.pi * p / 200) ** 2, 15) for p in (5, 25, 50, 75, 95, 99)}

    return {
        "cases_checked_K12_Jf": cases_checked,
        "max_rel_err_G1_and_offdiag_Jn": mp.nstr(max_err_g1, 6),
        "max_rel_err_G2": mp.nstr(max_err_g2, 6),
        "max_rel_err_G12": mp.nstr(max_err_g12, 6),
        "max_rel_err_total": mp.nstr(max_err_total, 6),
        "g12_phase_correction": "(-1)^{J_t+J_n+K+1} (fixes omitted (-1)^{K+1} sign in arXiv:0911.3690 Eq. (G12) for even K=2 E2; K=1 M1 unaffected)",
        "max_6j_gram_spectral_norm": mp.nstr(max_gram_sigma, 15),
        "max_cs_ratio_observed": mp.nstr(max_cs_ratio, 15),
        "min_positivity_margin": mp.nstr(min_positivity_margin, 15),
        "incoh_3J_normalized_scales": [mp.nstr(s, 15) for s in sigmas],
        "incoh_3J_sum_sq_scales": mp.nstr(sum(s * s for s in sigmas), 15),
        "incoh_3J_over_coh_median_ratio": mp.nstr(med_ratio_i3_over_coh, 15),
        "incoh_3J_unit_quantiles": i3_quants,
        "coh_unit_quantiles": coh_unit_quants,
    }


def certify_theorem_2() -> dict:
    """Exact heavy-tailed limiting laws, moments, finite-L characteristic shift, and ratio laws."""
    inv_2j1 = (flint.arb(1) / 2 + flint.arb(1) / 4 + flint.arb(1) / 6) / 3
    assert (inv_2j1 - flint.arb(11) / 36).contains(0)
    inv_sqrt_2j1 = (flint.arb(1) / flint.arb(2).sqrt() + flint.arb(1) / 2 + flint.arb(1) / flint.arb(6).sqrt()) / 3
    pi_a = flint.arb.pi()
    E_abs_m = (flint.arb(2) / pi_a) * inv_sqrt_2j1
    E_m2 = inv_2j1
    sigma_C_over_rho = pi_a * E_abs_m
    c_L_over_rho2 = (flint.arb(2) / pi_a) * sigma_C_over_rho ** 2
    med_coh_over_rho2 = sigma_C_over_rho ** 2

    mp_erfc_inv = lambda p: mp.findroot(lambda x: mp.erfc(x) - p, mp.mpf("0.5"))
    levy_unit_quants = {}
    for p_int in (5, 25, 50, 75, 95, 99):
        p = mp.mpf(p_int) / 100
        ei = mp_erfc_inv(p)
        levy_unit_quants[f"p{p_int}"] = mp.nstr(1 / (2 * ei * ei), 15)

    c_L_mp = mp.mpf(_arb_str(c_L_over_rho2, 40))
    sigC_mp = mp.mpf(_arb_str(sigma_C_over_rho, 40))
    coh_quants_over_rho2 = {
        f"p{p}": mp.nstr((sigC_mp ** 2) * mp.tan(mp.pi * p / 200) ** 2, 15)
        for p in (5, 25, 50, 75, 95, 99)
    }
    inc_quants_over_rho2 = {
        f"p{p}": mp.nstr(c_L_mp * mp.mpf(levy_unit_quants[f"p{p}"]), 15)
        for p in (5, 25, 50, 75, 95, 99)
    }

    a_test = mp.mpf("0.15")
    lhs = mp.quad(lambda u: (1 - mp.cos(u)) / (u * u), [a_test, 1, 5, 20]) + mp.mpf(1) / 20 - mp.quadosc(lambda u: mp.cos(u) / (u * u), [20, mp.inf], period=2 * mp.pi)
    rhs = mp.pi / 2 - mp.si(a_test) + (1 - mp.cos(a_test)) / a_test
    ibp_err = abs(lhs - rhs)
    assert ibp_err < mp.mpf("1e-30"), f"IBP mismatch: {ibp_err}"

    # Fixed-L (non-Poissonized) characteristic function of Re(S) as gamma -> 0:
    #   phi_L(s) = (1 - psi_L(s) / L)^L   (NOT exp(-psi_L(s)), which is Poissonized N ~ Poisson(L)!).
    # Expanding ln phi_L(s) = L ln(1 - psi_L(s)/L) = -psi_L(s) - psi_L(s)^2/(2L) + ...
    # gives -ln phi_L(s) = (sigma_C/rho)|s| - [2 E[m^2] - (sigma_C/rho)^2 / 2] s^2 / L + O(L^-2).
    c_trunc_poisson_coeff = 2 * E_m2  # 11/18 = 0.611111... (Poissonized N ~ Poisson(L) only)
    c_trunc_fixed_L_coeff = 2 * E_m2 - med_coh_over_rho2 / 2  # ~ 0.031250665... (fixed L!)

    # Verify exact fixed-L Gil-Pelaez median of |Re S|^2 / rho^2 at L=128, 512, 2048 using (1 - psi_L/L)^L
    # AND record the superseded Poissonized exp(-psi_L) value only as a contrast diagnostic.
    finite_L_med_coh = {}
    finite_L_med_coh_poisson_contrast = {}
    with mp.workdps(18):
        for L_val in (128, 512, 2048):
            h_s = mp.mpf("0.25")
            n_s = 48  # [0, 12.0], tail exp(-12*1.077) ~ 2.4e-6
            s_grid = [mp.mpf(k) * h_s for k in range(1, n_s + 1)]

            def _eval_psi(s, Lv=L_val):
                def inner(y):
                    tot = mp.mpf(0)
                    for deg in (2, 4, 6):
                        r = y / mp.sqrt(deg)
                        a = 2 * s * r / Lv
                        val = (mp.pi / 2 - a / 2 + a ** 3 / 72) if a < mp.mpf("1e-5") else (mp.pi / 2 - mp.si(a) + (1 - mp.cos(a)) / a)
                        tot += r * val
                    return (4 / (3 * mp.pi)) * mp.besselk(0, y) * s * tot
                return mp.quad(inner, [0, 2, 8, 25])

            p_vals = [mp.mpf(0)] + [_eval_psi(sv) for sv in s_grid]
            phi_fixed = [mp.mpf(1)] + [(1 - pv / L_val) ** L_val for pv in p_vals[1:]]
            phi_pois = [mp.mpf(1)] + [mp.exp(-pv) for pv in p_vals[1:]]

            def _solve_med(phi_arr):
                def F_abs_X(x_val):
                    acc = x_val
                    for idx in range(1, n_s + 1):
                        sv = s_grid[idx - 1]
                        w = 4 if (idx % 2 == 1) else (1 if idx == n_s else 2)
                        acc += w * (mp.sin(sv * x_val) / sv) * phi_arr[idx]
                    return (2 / mp.pi) * (h_s / 3) * acc

                lo_x, hi_x = mp.mpf("0.9"), mp.mpf("1.2")
                for _ in range(36):
                    mid_x = 0.5 * (lo_x + hi_x)
                    if F_abs_X(mid_x) < mp.mpf("0.5"):
                        lo_x = mid_x
                    else:
                        hi_x = mid_x
                mx = 0.5 * (lo_x + hi_x)
                return mp.nstr(mx * mx, 8)

            finite_L_med_coh[f"L{L_val}"] = _solve_med(phi_fixed)
            finite_L_med_coh_poisson_contrast[f"L{L_val}"] = _solve_med(phi_pois)
    finite_L_note = "Fixed-L Gil-Pelaez inversion of (1 - psi_L(s)/L)^L on [0, 12.0] (h=0.25, composite Simpson; tail ~2.4e-6)"

    psi_check_inf = mp.quad(lambda y: (2 / mp.pi) * mp.besselk(0, y) * y, [0, 2, 8, 25, 60])
    assert abs(psi_check_inf - mp.mpf(2) / mp.pi) < mp.mpf("1e-20")

    def f_ratio_c2(y):
        y = mp.mpf(y)
        if abs(y - 1) < mp.mpf("1e-12"):
            return 1 / (mp.pi ** 2)
        return mp.log(y) / (mp.pi ** 2 * mp.sqrt(y) * (y - 1))

    norm_ratio = mp.quad(f_ratio_c2, [0, 1, 10, 1000, mp.inf])
    assert abs(norm_ratio - 1) < mp.mpf("1e-20")

    def F_ratio_c2(y):
        with mp.workdps(40):
            y_m = mp.mpf(y)
            if y_m <= 1:
                t0 = -mp.log(y_m)
                return mp.quad(lambda t: (1 / mp.pi ** 2) if t < mp.mpf("1e-18") else t / (2 * mp.pi ** 2 * mp.sinh(t / 2)),
                               [t0, t0 + 1, t0 + 10, mp.inf])
            t0 = mp.log(y_m)
            return 1 - mp.quad(lambda t: (1 / mp.pi ** 2) if t < mp.mpf("1e-18") else t / (2 * mp.pi ** 2 * mp.sinh(t / 2)),
                               [t0, t0 + 1, t0 + 10, mp.inf])

    assert abs(F_ratio_c2(1) - mp.mpf("0.5")) < mp.mpf("1e-35")
    scram_quants = {}
    for p_int in (5, 25, 50, 75, 95, 99):
        p = mp.mpf(p_int) / 100
        a, b = mp.mpf("1e-10"), mp.mpf("1e10")
        for _ in range(72):
            m = mp.sqrt(a * b)
            if F_ratio_c2(m) < p:
                a = m
            else:
                b = m
        scram_quants[f"p{p_int}"] = mp.nstr(mp.sqrt(a * b) - 1, 15)

    overlap_quants = {
        f"p{p}": mp.nstr(mp.mpf(p) / (100 - p) - 1, 15) for p in (5, 25, 50, 75, 95, 99)
    }
    # Correlated complex-Gaussian overlapping ratio at finite error/gamma = 0.2 (gamma*rho >> 1):
    # Hermitian correlation r(a) = E[1 / (1 + a^2 Z^2)] with a = error/gamma = 0.2;
    # CDF of Y = |Z1|^2 / |Z2|^2 is 0.5 * (1 + (y - 1) / sqrt((y + 1)^2 - 4 r^2 y)).
    a_ovl = mp.mpf("0.2")
    r_ovl_0p2 = mp.sqrt(mp.pi / 2) * (1 / a_ovl) * mp.exp(1 / (2 * a_ovl**2)) * mp.erfc(1 / (mp.sqrt(2) * a_ovl))
    lo_y, hi_y = mp.mpf("1.0"), mp.mpf("50.0")
    for _ in range(80):
        my = 0.5 * (lo_y + hi_y)
        Fy = mp.mpf("0.5") * (1 + (my - 1) / mp.sqrt((my + 1) ** 2 - 4 * r_ovl_0p2**2 * my))
        if Fy < mp.mpf("0.99"):
            lo_y = my
        else:
            hi_y = my
    ovl_p99_err_over_g_0p2 = 0.5 * (lo_y + hi_y) - 1

    N_arch = 2048
    rel_se_coh_arch = {}
    for p_int in (5, 25, 50, 75, 95, 99):
        p = mp.mpf(p_int) / 100
        rse = 2 * mp.pi * mp.sqrt(p * (1 - p) / N_arch) / mp.sin(mp.pi * p)
        rel_se_coh_arch[f"p{p_int}"] = mp.nstr(rse, 8)

    mean_pref_asymp = (flint.arb(11) * pi_a) / 18
    mean_over_med_pref = mean_pref_asymp / med_coh_over_rho2

    ex_means = {}
    for label, rho_v, gam_v in [("iso_rho10_g1e-7", 10, 1e-7), ("ovl_rho1000_g1e-3", 1000, 1e-3)]:
        r_a = flint.arb(str(rho_v))
        g_a = flint.arb(str(gam_v))
        mu = (flint.arb(11) * r_a / (9 * g_a)) * (flint.arb(128) / (r_a * g_a)).atan()
        ex_means[label] = _arb_str(mu, 16)

    return {
        "E_inv_2J1_exact": "11/36",
        "E_inv_sqrt_2J1": _arb_ball(inv_sqrt_2j1),
        "E_abs_m": _arb_ball(E_abs_m),
        "E_m2": _arb_ball(E_m2),
        "sigma_C_over_rho": _arb_ball(sigma_C_over_rho),
        "c_L_over_rho2": _arb_ball(c_L_over_rho2),
        "med_coh_over_rho2": _arb_ball(med_coh_over_rho2),
        "coh_lim_quantiles_over_rho2": coh_quants_over_rho2,
        "inc_lim_quantiles_over_rho2": inc_quants_over_rho2,
        "ibp_finite_window_identity_err": mp.nstr(ibp_err, 6),
        "fixed_L_cf_formula": "(1 - psi_L(t)/L)^L",
        "fixed_L_t2_coeff_in_neg_log_cf": _arb_str(c_trunc_fixed_L_coeff, 16),
        "poissonized_truncation_variance_coeff_2Em2": _arb_str(c_trunc_poisson_coeff, 16),
        "finite_L_med_coh_gil_pelaez_over_rho2": finite_L_med_coh,
        "finite_L_med_coh_poisson_contrast_over_rho2": finite_L_med_coh_poisson_contrast,
        "finite_L_note": finite_L_note,
        "mean_asymp_coeff_rho_over_gamma": _arb_str(mean_pref_asymp, 16),
        "mean_over_med_coeff_inv_rho_gamma": _arb_str(mean_over_med_pref, 16),
        "exact_finite_L_means": ex_means,
        "scrambling_ratio_norm_err": mp.nstr(abs(norm_ratio - 1), 6),
        "scrambling_pert_over_coh_minus1_quantiles": scram_quants,
        "overlapping_F22_conditions": "gamma*rho >> 1 AND error/gamma >> 1",
        "overlapping_F22_pert_over_coh_minus1_quantiles": overlap_quants,
        "overlapping_finite_err_over_gamma_0p2_check": {
            "correlation_r": mp.nstr(r_ovl_0p2, 10),
            "p99_pert_over_coh_minus1_exact": mp.nstr(ovl_p99_err_over_g_0p2, 10),
        },
        "arch_N2048_rel_SE_coh_quantiles": rel_se_coh_arch,
    }


def certify_theorem_3() -> dict:
    """Exact spacing & external-point nearest-level laws for Poisson, GOE (beta=1), GUE (beta=2)."""
    def two_lvl_surmise(d, beta):
        if beta == 0:
            return mp.quad(lambda x: mp.quad(lambda s: mp.exp(-s), [0, d - x]), [-d, d])
        if beta == 1:
            return mp.quad(lambda x: mp.quad(lambda s: (mp.pi / 2) * s * mp.exp(-mp.pi * s * s / 4), [0, d - x]), [-d, d])
        if beta == 2:
            return mp.quad(lambda x: mp.quad(lambda s: (32 / mp.pi ** 2) * s * s * mp.exp(-4 * s * s / mp.pi), [0, d - x]), [-d, d])

    d_small = mp.mpf("1e-3")
    c0_num = two_lvl_surmise(d_small, 0) / d_small ** 2
    c1_num = two_lvl_surmise(d_small, 1) / d_small ** 3
    c2_num = two_lvl_surmise(d_small, 2) / d_small ** 4
    c0_ex = mp.mpf(2)
    c1_ws = 2 * mp.pi / 3
    c2_ws = 128 / (3 * mp.pi ** 2)
    # Exact infinite-N bulk sine-kernel small-delta leading coefficients (Mehta R_2(s)):
    #   GOE: R_2(s) = (pi^2/6)*s + O(s^2) => (1/2) int_{-d}^d int_{-d}^d (pi^2/6)|x-y| dx dy = (2*pi^2/9)*d^3
    #   GUE: R_2(s) = (pi^2/3)*s^2 + O(s^4) => (1/2) int_{-d}^d int_{-d}^d (pi^2/3)(x-y)^2 dx dy = (4*pi^2/9)*d^4
    # Cross-check exact Mehta GOE & GUE R_2(s) numerically at s=1e-4!
    def R2_gue(s):
        return 1 - (mp.sin(mp.pi * s) / (mp.pi * s)) ** 2
    def R2_goe(s):
        S = mp.sin(mp.pi * s) / (mp.pi * s)
        dS = (mp.pi * s * mp.cos(mp.pi * s) - mp.sin(mp.pi * s)) / (mp.pi * s * s)
        return 1 - S * S - dS * (mp.mpf("0.5") - mp.si(mp.pi * s) / mp.pi)
    s_chk = mp.mpf("1e-4")
    assert abs(R2_goe(s_chk) / s_chk - mp.pi**2 / 6) / (mp.pi**2 / 6) < mp.mpf("1e-3")
    assert abs(R2_gue(s_chk) / (s_chk**2) - mp.pi**2 / 3) / (mp.pi**2 / 3) < mp.mpf("1e-6")
    c1_ex_sk = 2 * mp.pi**2 / 9
    c2_ex_sk = 4 * mp.pi**2 / 9
    d_ref = mp.mpf("0.01")
    pois_d_ref = two_lvl_surmise(d_ref, 0)
    goe_sk_d_ref = mp.quad(lambda x: mp.quad(lambda y: R2_goe(abs(x - y)) if abs(x - y) > 0 else 0, [-d_ref, d_ref]), [-d_ref, d_ref]) / 2
    gue_sk_d_ref = mp.quad(lambda x: mp.quad(lambda y: R2_gue(abs(x - y)) if abs(x - y) > 0 else 0, [-d_ref, d_ref]), [-d_ref, d_ref]) / 2
    return {
        "external_point_single_level_law": "P(|d_1| < delta) ~ 2*rho*delta for all beta_D in {0, 1, 2}",
        "two_level_leading_coeff_poisson": mp.nstr(c0_ex, 15),
        "two_level_leading_coeff_goe_surmise": mp.nstr(c1_ws, 15),
        "two_level_leading_coeff_gue_surmise": mp.nstr(c2_ws, 15),
        "two_level_leading_coeff_goe_sine_kernel_exact": mp.nstr(c1_ex_sk, 15),
        "two_level_leading_coeff_gue_sine_kernel_exact": mp.nstr(c2_ex_sk, 15),
        "two_level_check_rel_err_d1e3": {
            "poisson": mp.nstr(abs(c0_num - c0_ex) / c0_ex, 6),
            "goe_surmise": mp.nstr(abs(c1_num - c1_ws) / c1_ws, 6),
            "gue_surmise": mp.nstr(abs(c2_num - c2_ws) / c2_ws, 6),
        },
        "two_level_prob_at_d0p01_wigner_surmise": {
            "poisson": mp.nstr(pois_d_ref, 10),
            "goe_surmise": mp.nstr(two_lvl_surmise(d_ref, 1), 10),
            "gue_surmise": mp.nstr(two_lvl_surmise(d_ref, 2), 10),
            "goe_surmise_over_poisson": mp.nstr(two_lvl_surmise(d_ref, 1) / pois_d_ref, 10),
            "gue_surmise_over_poisson": mp.nstr(two_lvl_surmise(d_ref, 2) / pois_d_ref, 10),
        },
        "two_level_prob_at_d0p01_exact_sine_kernel": {
            "poisson_exact": mp.nstr(pois_d_ref, 10),
            "goe_exact_expected_pairs": mp.nstr(goe_sk_d_ref, 10),
            "gue_exact_expected_pairs": mp.nstr(gue_sk_d_ref, 10),
            "goe_over_poisson_leading_pi2_d_over_9": mp.nstr((mp.pi**2 / 9) * d_ref, 10),
            "goe_over_poisson_at_d0p01": mp.nstr(goe_sk_d_ref / pois_d_ref, 10),
            "gue_over_poisson_at_d0p01": mp.nstr(gue_sk_d_ref / pois_d_ref, 10),
        },
    }


def certify_theorem_4() -> dict:
    """Exact Arb/interval audit of primary sources: PF2010, Meier2019, DF2025, DF2026, Shigekawa2026.

    Note: Single-final-state (5f 7s^2, 4490 cm^-1) R_n inversion and real-spectrum Th+ rate
    figures are WITHDRAWN because published PF2010 tables cover only 5f 7s^2, whereas DF2025
    Table II spreads the rate across all allowed J_f and arXiv:2612.37922 Tables 2-3 do not
    list 4490 cm^-1 among lines exceeding 1% of the total rate.
    """
    # 1. Porsev & Flambaum 2010 (arXiv:1002.2460) Table III algebraic conversion check
    #    and empirical R_n heavy-tail shape for the 6d^2 7s -> n -> 5f 7s^2 channel alone.
    pf = json.loads((DATA_DIR / "pf2010_levels.json").read_text())
    tab3_checks = []
    for wN_i, wres_i, Rn_s, Jn_i, G1_pub, b_pub in [
        (28231, 28824, "0.2", 2.5, 4570, 225),
        (44363, 44389, "0.001", 2.5, 11880, 720),
    ]:
        dw_au = (flint.arb(wres_i) - flint.arb(wN_i)) / HA_CM
        G1 = flint.arb(Rn_s) / (flint.arb(int(2 * Jn_i + 1)) * dw_au ** 2)
        wf_over_wN = (flint.arb(wN_i) - E_F_5F7S2_CM) / flint.arb(wN_i)
        beta = (wf_over_wN ** 3) * G1 / flint.arb(12)
        tab3_checks.append({
            "omega_N_cm": wN_i,
            "omega_res_cm": wres_i,
            "R_n_au": Rn_s,
            "G1_calc": _arb_str(G1, 8),
            "G1_pub": G1_pub,
            "G1_rel_diff": _arb_str(abs(G1 - G1_pub) / G1_pub, 6),
            "beta_calc_Ef4490": _arb_str(beta, 8),
            "beta_pub": b_pub,
            "beta_rel_diff": _arb_str(abs(beta - b_pub) / b_pub, 6),
        })

    pf_exc = np.array([r["R_n_au"] for r in pf["rows"] if r["E_exp_cm"] != 0], dtype=float)
    pf_log10 = np.log10(pf_exc)
    pf_stats = {
        "channel_note": "Single odd-parity final state 5f 7s^2 (J_f=5/2, 4490 cm^-1) only; not total Th+ EB rate",
        "n_excited_levels": int(len(pf_exc)),
        "min_au": float(np.min(pf_exc)),
        "max_au": float(np.max(pf_exc)),
        "mean_au": float(np.mean(pf_exc)),
        "median_au": float(np.median(pf_exc)),
        "mean_over_median": float(np.mean(pf_exc) / np.median(pf_exc)),
        "quantiles_au": {f"p{p}": float(np.percentile(pf_exc, p)) for p in (5, 25, 50, 75, 95, 99)},
        "log10_mean": float(np.mean(pf_log10)),
        "log10_std": float(np.std(pf_log10, ddof=1)),
    }

    # 2. Dzuba & Flambaum 2025 (arXiv:2502.12028) Table I (9 rows) & Table II (36 rows)
    df1 = json.loads((DATA_DIR / "df2025_tab1_excitation.json").read_text())
    df2 = json.loads((DATA_DIR / "df2025_tab2_decay.json").read_text())
    Et = flint.arb("36390.53")
    tab1_max_delta_err = 0.0
    tab1_max_w2_err = 0.0
    for r in df1["rows"]:
        d_calc = float(flint.arb(str(r["E_n_cm"])) - flint.arb(str(r["E_s_cm"])) - OMEGA_N_CM)
        tab1_max_delta_err = max(tab1_max_delta_err, abs(d_calc - r["Delta_cm"]))
        w2_calc = float(OMEGA_N_CM + flint.arb(str(r["E_s_cm"])) - Et)
        tab1_max_w2_err = max(tab1_max_w2_err, abs(w2_calc - r["omega_2_cm"]))

    tab2_max_sum_rel = 0.0
    tab2_max_den_diff = 0.0
    r32 = np.array([r["R_sum"] for r in df2["rows"] if r["J_n"] == 1.5], dtype=float)
    r52 = np.array([r["R_sum"] for r in df2["rows"] if r["J_n"] == 2.5], dtype=float)
    r_all = np.concatenate([r32, r52])
    jf32_fracs = np.array([[p / r["R_sum"] for p in r["partial_Jf"]] for r in df2["rows"] if r["J_n"] == 1.5])
    jf52_fracs = np.array([[p / r["R_sum"] for p in r["partial_Jf"]] for r in df2["rows"] if r["J_n"] == 2.5])
    for r in df2["rows"]:
        s_calc = sum(r["partial_Jf"])
        tab2_max_sum_rel = max(tab2_max_sum_rel, abs(s_calc - r["R_sum"]) / r["R_sum"])
        tab2_max_den_diff = max(tab2_max_den_diff, abs((r["E_n_calc_cm"] - 67378.61) - r["dE_n_cm"]))

    # 3. Dzuba & Flambaum 2026 (arXiv:2612.37922) Tables 1-3 cross-check
    df26 = json.loads((DATA_DIR / "df2026_candidates.json").read_text())
    df2_lookup = {(r["J_n"], r["N"]): r["R_sum"] for r in df2["rows"]}
    for c in df26["candidates_tab1"]:
        assert df2_lookup[(c["J_n"], c["N"])] == float(c["R_DF2025"]), f"DF2026 vs DF2025 mismatch: {c}"
    p32_sums = [sum(r["beta_tilde"][i] for r in df26["tab2_Jn32_rows"]) for i in range(2)]
    p52_sums = [sum(r["beta_tilde"][i] for r in df26["tab3_Jn52_rows"]) for i in range(4)]
    rab32 = [c["R_AB"] for c in df26["candidates_tab1"][:2]]
    rab52 = [c["R_AB"] for c in df26["candidates_tab1"][2:]]
    assert all(0 < s <= t for s, t in zip(p32_sums, rab32))
    assert all(0 < s <= t for s, t in zip(p52_sums, rab52))
    assert all(abs(r["E_f_cm"] - 4490.0) > 1000.0 for r in df26["tab2_Jn32_rows"])
    assert all(abs(r["E_f_cm"] - 4490.0) > 1000.0 for r in df26["tab3_Jn52_rows"])
    df26_summary = {
        "source": df26["source"],
        "n_candidates": len(df26["candidates_tab1"]),
        "R_AB_range": [min(c["R_AB"] for c in df26["candidates_tab1"]), max(c["R_AB"] for c in df26["candidates_tab1"])],
        "R_A_range": [min(c["R_A"] for c in df26["candidates_tab1"]), max(c["R_A"] for c in df26["candidates_tab1"])],
        "df2025_R_cross_match": "6/6 EXACT",
        "tab2_Jn32_strong_lines": df26["tab2_Jn32_count"],
        "tab2_Jn32_Ef_min_max_cm": df26["tab2_Jn32_Ef_min_max_cm"],
        "tab2_Jn32_listed_frac_of_R_AB": [round(s / t, 4) for s, t in zip(p32_sums, rab32)],
        "tab3_Jn52_strong_lines": df26["tab3_Jn52_count"],
        "tab3_Jn52_Ef_min_max_cm": df26["tab3_Jn52_Ef_min_max_cm"],
        "tab3_Jn52_listed_frac_of_R_AB": [round(s / t, 4) for s, t in zip(p52_sums, rab52)],
        "contains_4490cm_above_1pct": False,
        "R_exp_CaF2": "3.78(67)e3",
        "R_exp_ThIV": "3.04(+1.41/-0.84)e3",
    }

    # 4. Meier et al. 2019 (arXiv:1902.09256) all 210 levels
    meier = json.loads((DATA_DIR / "meier2019_levels.json").read_text())
    Es = np.array([r["E_cm"] for r in meier["rows"]], dtype=float)
    bins = [(60000, 65000), (65000, 70000), (70000, 75000), (75000, 80000)]
    bin_stats = {}
    for lo, hi in bins:
        cnt = int(np.sum((Es >= lo) & (Es < hi)))
        width_ev = (hi - lo) / float(EV_CM)
        bin_stats[f"{lo}-{hi}_cm"] = {"count": cnt, "rho_total_per_ev": round(cnt / width_ev, 3), "mean_spacing_cm": round((hi - lo) / cnt, 2) if cnt else None}
    win = Es[(Es >= 64893.34) & (Es <= 69893.34)]
    rho_local_ev = len(win) / (5000.0 / float(EV_CM))
    e32 = np.sort([r["E_cm"] for r in meier["rows"] if r["J_str"] == "3/2" and 65000 <= r["E_cm"] <= 79100])
    spac32 = np.diff(e32)
    s_norm32 = spac32 / np.mean(spac32)
    ks_pois = stats.kstest(s_norm32, "expon")
    ks_goe = stats.kstest(s_norm32, lambda s: 1.0 - np.exp(-0.25 * np.pi * s * s))
    idx_near = int(np.argmin(np.abs(Es - float(OMEGA_N_CM))))
    nearest = meier["rows"][idx_near]
    delta_near_cm = flint.arb(str(nearest["E_cm"])) - OMEGA_N_CM
    delta_near_ev = delta_near_cm / EV_CM
    delta_near_au = delta_near_cm / HA_CM

    # 5. Shigekawa et al. 2026 (arXiv:2610.31009v1) exact Arb error propagation
    ln2 = flint.arb(2).log()
    lam_1p = flint.arb("1.50")
    s_lam_1p = flint.arb("0.26")
    t_half_1p = ln2 / lam_1p
    s_t_half_1p = ln2 * s_lam_1p / (lam_1p ** 2)
    lam_g = flint.arb("5.1e-4")
    s_lam_g = flint.arb("1.5e-4")
    R_exp = lam_1p / lam_g
    s_R_exp = R_exp * ((s_lam_1p / lam_1p) ** 2 + (s_lam_g / lam_g) ** 2).sqrt()
    ratio_2899_z = (flint.arb(2899) - R_exp) / s_R_exp
    R_from_Th3_Thalf = flint.arb(1400) / flint.arb("0.46")

    theory_err_cm = flint.arb("3000")
    theory_err_ev = theory_err_cm / EV_CM
    ratio_theory_to_solve_max_err = theory_err_ev / flint.arb("0.01")

    return {
        "pf2010_tab3_checks": tab3_checks,
        "pf2010_empirical_Rn_stats": pf_stats,
        "df2025_tab1_max_delta_err_cm": round(tab1_max_delta_err, 6),
        "df2025_tab1_max_omega2_err_cm": round(tab1_max_w2_err, 6),
        "df2025_tab2_count": len(df2["rows"]),
        "df2025_tab2_max_sum_rel_err": round(tab2_max_sum_rel, 6),
        "df2025_tab2_max_dE_rounding_cm": round(tab2_max_den_diff, 3),
        "df2025_tab2_R_range": [float(np.min(r_all)), float(np.max(r_all))],
        "df2025_tab2_Jn32_median_min_max": [float(np.median(r32)), float(np.min(r32)), float(np.max(r32))],
        "df2025_tab2_Jn52_median_min_max": [float(np.median(r52)), float(np.min(r52)), float(np.max(r52))],
        "df2025_tab2_Jn32_mean_Jf_branching": [round(float(x), 4) for x in np.mean(jf32_fracs, axis=0)],
        "df2025_tab2_Jn52_mean_Jf_branching": [round(float(x), 4) for x in np.mean(jf52_fracs, axis=0)],
        "df2025_tab2_frac_within_1sigma_Rexp": float(np.mean((r_all >= float(R_exp - s_R_exp)) & (r_all <= float(R_exp + s_R_exp)))),
        "df2025_tab2_frac_within_2sigma_Rexp": float(np.mean((r_all >= float(R_exp - 2 * s_R_exp)) & (r_all <= float(R_exp + 2 * s_R_exp)))),
        "df2026_candidates_and_spectra": df26_summary,
        "meier2019_total_levels": len(meier["rows"]),
        "meier2019_bins": bin_stats,
        "meier2019_rho_total_near_omegaN_per_ev": round(rho_local_ev, 3),
        "meier2019_J32_spacing_ks": {
            "n_spacings": int(len(s_norm32)),
            "ks_poisson_stat": round(float(ks_pois.statistic), 4),
            "ks_poisson_p": round(float(ks_pois.pvalue), 4),
            "ks_goe_surmise_stat": round(float(ks_goe.statistic), 4),
            "ks_goe_surmise_p": round(float(ks_goe.pvalue), 4),
        },
        "nearest_exp_level": {
            "E_cm": nearest["E_cm"],
            "sigma_cm": nearest["sigma_cm"],
            "J_str": nearest["J_str"],
            "Delta_cm": _arb_str(delta_near_cm, 10),
            "Delta_meV": _arb_str(delta_near_ev * 1000, 10),
            "Delta_au": _arb_str(delta_near_au, 10),
        },
        "shigekawa2026_arb": {
            "T_half_s": _arb_str(t_half_1p, 8),
            "sigma_T_half_s": _arb_str(s_t_half_1p, 8),
            "R_exp": _arb_str(R_exp, 10),
            "sigma_R_exp": _arb_str(s_R_exp, 10),
            "R_from_1400_over_0p46": _arb_str(R_from_Th3_Thalf, 10),
            "solvepy_2899_rel_diff_from_Rexp": _arb_str((flint.arb(2899) - R_exp) / R_exp, 6),
            "solvepy_2899_zscore": _arb_str(ratio_2899_z, 6),
        },
        "withdrawn_single_final_state_5f7s2_notice": (
            "Single-final-state (5f 7s^2, 4490 cm^-1) R_n inversion and real-spectrum Th+ MC rate figures "
            "were withdrawn after checking DF2025 Table II partial-J_f branching and arXiv:2612.37922 Tables 2-3 "
            "(which omit 4490 cm^-1 above 0.01*R). Multi-final-state matrix elements are not published in PF2010."
        ),
        "solvepy_error_gap": {
            "df2025_theory_err_cm": 3000,
            "df2025_theory_err_ev": _arb_str(theory_err_ev, 8),
            "solvepy_max_err_ev": 0.01,
            "ratio_theory_over_solvepy_max": _arb_str(ratio_theory_to_solve_max_err, 6),
        },
    }


def main() -> int:
    res = {
        "theorem_1": certify_theorem_1(),
        "theorem_2": certify_theorem_2(),
        "theorem_3": certify_theorem_3(),
        "theorem_4": certify_theorem_4(),
    }
    OUT_PATH.write_text(json.dumps(res, indent=2) + "\n")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    print("Thm 1 max_rel_err_total:", res["theorem_1"]["max_rel_err_total"],
          "max_gram_sigma:", res["theorem_1"]["max_6j_gram_spectral_norm"],
          "I3/coh med:", res["theorem_1"]["incoh_3J_over_coh_median_ratio"])
    print("Thm 2 sigma_C/rho:", res["theorem_2"]["sigma_C_over_rho"]["mid"],
          "med_coh/rho^2:", res["theorem_2"]["med_coh_over_rho2"]["mid"],
          "inc_med/rho^2:", res["theorem_2"]["inc_lim_quantiles_over_rho2"]["p50"],
          "scram p95/p99:", res["theorem_2"]["scrambling_pert_over_coh_minus1_quantiles"]["p95"],
          res["theorem_2"]["scrambling_pert_over_coh_minus1_quantiles"]["p99"],
          "N2048 relSE p99:", res["theorem_2"]["arch_N2048_rel_SE_coh_quantiles"]["p99"])
    print("Thm 3 two-lvl coeffs err:", res["theorem_3"]["two_level_check_rel_err_d1e3"],
          "goe_ws/pois@0.01:", res["theorem_3"]["two_level_prob_at_d0p01_wigner_surmise"]["goe_surmise_over_poisson"],
          "goe_exact/pois@0.01:", res["theorem_3"]["two_level_prob_at_d0p01_exact_sine_kernel"]["goe_over_poisson_at_d0p01"])
    print("Thm 4 R_exp:", res["theorem_4"]["shigekawa2026_arb"]["R_exp"],
          "+/-", res["theorem_4"]["shigekawa2026_arb"]["sigma_R_exp"],
          "DF2026 cross-match:", res["theorem_4"]["df2026_candidates_and_spectra"]["df2025_R_cross_match"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
