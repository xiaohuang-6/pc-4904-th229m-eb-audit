# Engineering & Compute Log (PC-4904)

All cluster accounts, node hostnames, job IDs, and local filesystem paths are redacted.

1. **Duplicate check:** Confirmed zero existing solution issues for `PC-4904` in `OpenRSI-Foundation/physics-commons` (`--state all`) and zero entries in live `commons_contributions.json`.
2. **Primary-source retrieval:** Downloaded and inspected full sources for `arXiv:2502.12028` (LaTeX), `arXiv:2610.31009v1` (PDF text extracted), `arXiv:0911.3690` (LaTeX), `arXiv:1002.2460` (LaTeX), and `arXiv:1902.09256` (LaTeX). Extracted clean JSON datasets for `PF2010` (106 excited states + GS), `Meier 2019` (210 levels), `DF2025` Table I (9 rows), and `DF2025` Table II (36 rows).
3. **Archive packaging:** Losslessly compressed `results_0..3.json` with `gzip -9 -n`, verified exact roundtrip SHA-256 against the originals in `data/archive_manifest.json`, and omitted the original batch submission script from the public repo.
4. **Theorem certification (compute node, 1 CPU core, 80-dps `mpmath` + `python-flint` + `SymPy`):**
   - Caught and fixed `int(Rational(3,2))` truncation in `2*int(Jn)+1` (replaced with `int(2*Jn+1)`).
   - Caught and fixed spurious `(2K+1)` multiplier on `bf_*` in Theorem 1.
   - Caught and fixed a factor-of-2 in `f_ratio_c2` (`1/pi^2` for `C_1^2/C_2^2`) and replaced direct quadrature near `y=1` with the exact substitution `y = exp(-t)` (`t/(2*pi^2*sinh(t/2))`, error `0.0`).
   - Replaced oscillatory `mp.quad` on `[0.15, inf]` with `mp.quadosc` (`ibp_err = 0.0`).
   - Discovered and fixed the omitted `(-1)^{K+1}` phase in `arXiv:0911.3690` Eq. `(G12)` for even `K=2` (E2) in the Varshalovich convention; final brute-force magnetic-substate certification hit `max_rel_err_total = 3.29783e-81`.
5. **Full HPC audit & convergence suite (128-core CPU node, `33.91 s` total):**
   - Part A: replayed all `4,096` archived rows (`4,096/4,096` bit-for-bit identical, `max_rel_err = 0.0`, `3.17 s`).
   - Part B: `L in {128, 512, 2048}` and `N` up to `65,536` convergence checks + 200-replicate `p99` jitter check (`6.15 s`).
   - Part C: 100-point grid comparing repaired incoherent-over-$J_n$ solver vs. erroneous coherent sum (`gamma` extended to `1e-9 eV`, `error` extended to `0.37 eV`) + `L=512, N=65536` precision check (`13.66 s`).
   - Part D: unfolded `128x128` Poisson (`65,536`), GOE (`32,768`), and GUE (`16,384`) RMT tests (`2.60 s`).
   - Part E: 200,000-trial real-spectrum `Meier 2019` + `PF2010` Monte Carlo (3 error modes) + 1,000,000-draw `Shigekawa 2026` ratio MC (`8.32 s`).
6. **Verification gates:** Double local `verify.sh`, byte-identity vs `check_output.txt`, `14/14` tamper suite, `PYC_COUNT=0`, `LEAK_HITS=0` (plain + decompressed `.gz`), balanced `$` check, clean-clone remote replay, and HTTP 200 checks.
7. **Revision 1 (addressing `pc-intake:revision-1` on Issue #8168):**
   - Opened `arXiv:2612.37922` (Dzuba & Flambaum, Dec 2026) LaTeX source directly, extracted Tables 1–3 to `data/df2026_candidates.json` (6/6 exact `R` cross-match to `DF2025` Table II; `28` + `22` strong lines above `0.01*R`; `4490 cm^-1` absent from both tables). Withdrew the single-final-state (`5f 7s^2`, `4490 cm^-1`) $R_n^{\mathrm{req}}$ inversion and real-spectrum Th$^+$ MC rate/dominance figures, stating clearly what remains on the $^{229\mathrm{m}}\mathrm{Th}^+$ bridge rate.
   - Added portable, path-free `certify_theorems.py` and `run_hpc_audit.py` (with SHA-256 deterministic seeding, replacing `hash(str)`) to the repository root and regenerated `data/theorems_cert.json` and `data/hpc_audit.json.gz` directly from `archive/` and `data/` on a 128-core Slurm CPU node (`26.71 s`; `4,096/4,096` bit-identical replay).
   - Removed former defect (7) (`required_normalization[p99]` vs `2899/coh[p5]`): `archive/solve.py` computes percentiles of `2899/coh` directly, so `p99(2899/coh) = 2899/p1(coh)` is not an error in that code. Updated `verify.py` (`15/15` tamper tests), `summary.json`, `manifest.json`, and `check_output.txt`.
8. **Revision 2 (addressing `pc-intake:revision-2` on Issue #8168):**
   - Fixed Theorem 2(3) in `certify_theorems.py`, `proof.md`, `README.md`, and `summary.json`: fixed-`L` characteristic function is `(1 - psi_L(t)/L)^L` (not Poissonized `exp(-psi_L(t))`), giving `-ln phi_L(t) = sigma_C|t| - 0.031250665 rho^2 t^2/L + O(L^-2)` (retracting `-0.6111` for fixed `L`, retained only as Poissonized contrast) and fixed-`L` Gil–Pelaez medians `L=128 -> 1.159204`, `L=512 -> 1.159596`, `L=2048 -> 1.159689` (vs. Poissonized `1.150168, 1.157332, 1.159123`).
   - Fixed Theorem 2(4): explicit condition `gamma*rho >> 1 AND error/gamma >> 1` for `F(2,2)`; verified correlated complex-Gaussian limit at `error/gamma = 0.2` (`r = 0.964041`, exact `p99 = 7.736966`, MC `6.2823` at `rho*gamma=10`, `7.5557` at `50`, `7.7847` at `100`; `error = 0` gives `0.0`).
   - Fixed Theorem 3: labeled `0.010541` (`0.000218`) explicitly as Wigner-surmise approximation; added exact infinite-`N` Mehta sine-kernel `R_2(s)` coefficients `c_1 = 2*pi^2/9`, `c_2 = 4*pi^2/9`, leading ratio `(pi^2/9)*delta = 0.010966`, and numerical quadrature at `delta = 0.01` (`GOE/Poisson = 0.011038`, `GUE/Poisson = 0.000221`).
   - Synced all MC figures in `proof.md`, `README.md`, `summary.json`, and issue body verbatim to regenerated `data/hpc_audit.json.gz` (e.g., `fc_wrong_p99 = 44,997.01` vs `4,540.75` = `9.91x`, scrambling `p99 = 69,843.58`, deep-overlap `p99 = 104.573`, GOE `P(|d1|,|d2|<0.05) = 0.000305` vs Poisson `0.004349`, archive replay `3.11 s`).
   - Renamed/re-scoped `solve_fixed.py` docstring, `README.md`, and issue title/body to accurately describe it as a synthetic-ensemble and archive-replay script (not a first-principles Th+ solver; real-spectrum sampling, `PF2010` bootstrap, GOE/GUE sweeps, and multi-final-state sums are not implemented in it).
   - Strengthened `verify.py` (`20/20` tamper tests rejected, including rejecting old `exp(-psi_L)`, `0.6111` fixed-`L` coeff, `L=128 = 1.14998`, Wigner surmise claimed as exact sine kernel, and stale `0.000275` GOE MC in `summary.json`).
