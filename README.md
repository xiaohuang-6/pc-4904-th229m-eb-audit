# PC-4904: Forensic Audit, Exact Recoupling & Heavy-Tail Theorems, and Synthetic-Ensemble/Replay Scripts for $^{229\mathrm{m}}\mathrm{Th}^+$

**Problem:** [PC-004904 · Accurate electronic-structure calculation of the electronic-bridge decay ratio in singly charged thorium-229m](https://openrsi.foundation/openrsi-physics/#commons/p/PC-004904)  
**Claim type:** `partial result` (the full ab initio CI+SD+RPA calculation and spectroscopic $J_n$ assignment of $^{229\mathrm{m}}\mathrm{Th}^+$ remain open per `arXiv:2610.31009v1`, Discussion, p. 10).

---

## Summary of Key Findings

| Component | Key Verified Result |
|---|---|
| **Archive replay** (`archive/results_0..3.json.gz`) | **`4,096 / 4,096` rows bit-for-bit identical** (`max_rel_err = 0.0`) on 128-core CPU replay (`3.11 s`). |
| **Defect 1 (inter-channel coherence)** | `archive/solve.py` sums $J_n \in \{1/2, 3/2, 5/2\}$ coherently, violating Wigner–Eckart orthogonality in $G_1^{(1)}$. Fixing this shifts the isolated median by **`1.266047x`** (MC **`1.266507x`**), raises `p5` by **`11.14x`** (MC `73.18` vs `6.72`, `10.89x` at $\rho=30, \gamma=10^{-9}, L=512$), and cuts false `fc_p99` by **`9.91x`** at $\rho=1000, \gamma=10^{-7}, \sigma_{\mathrm{err}}=0.01$ (`44,997` vs `4,541`; max grid ratio `15.42x` at $\rho=10, \gamma=10^{-5}, \sigma_{\mathrm{err}}=0.37$). |
| **Defects 2–6** | Omitted final-state sum & $(\omega_f/\omega_N)^3/[3(2J_i+1)]$; bare `2899` vs `2941(1004)`; `37.20x` gap between max `error` (`0.01 eV`) and `arXiv:2502.12028` theory error (`0.372 eV = 3000 cm^-1`); `15.6%` window-boundary ratio; `43.98%` exact `N=2048` `p99` sampling SE (archive median cross-task CV `38.89%`). *(Prior defect 7 removed: `archive/solve.py` computes percentiles of `2899/coh` directly, so `p99(2899/coh) = 2899/p1(coh)` is not a bug.)* |
| **Theorem 1** (exact recoupling + `G12` sign) | Verified by brute-force magnetic-substate sums across all 8 active $(K, J_f)$ channels to **`3.29783e-81`** (80-dps `mpmath` + SymPy). Identifies omitted `(-1)^{K+1}` phase in `arXiv:0911.3690` Eq. `(G12)` for even $K=2$ (E2); $K=1$ (M1) is unaffected. Proves positivity $G_1^{(K)} + G_{12}^{(K)} + G_2^{(K)} \ge 0$ (`max_gram_sigma = 1.0`). |
| **Theorem 2** (exact stable & ratio laws) | Closed-form $\mathbb{E}[\mathrm{coh}] = \mathbb{E}[\mathrm{inc}] = \frac{11\rho}{9\gamma}\arctan(L/(\rho\gamma))$, Cauchy scale $\sigma_C/\rho = 1.0769033811002736938$ (Arb rad $< 2\times 10^{-80}$), $\mathrm{med}(\mathrm{coh})/\rho^2 = 1.159721$ (archive `1.160766`), $\mathrm{med}(\mathrm{inc})/\rho^2 = 1.622867$ (archive `1.616986`), fixed-$L$ CF $(1-\psi_L(t)/L)^L$ (`-ln phi_L` $t^2$ coeff `0.031250665`, $L=128$ median `1.159204`), exact scrambling $C_1^2/C_2^2$ law (`p95 = 1404.40`, `p99 = 71270.53`; MC `1256.06`, `69843.58`), and overlapping $F(2,2)$ law requiring **both** $\gamma\rho \gg 1$ and $\sigma_{\mathrm{err}}/\gamma \gg 1$ (`p95 = 18`, `p99 = 98`; deep-overlap MC `18.21`, `104.57`). |
| **Theorem 3** (Poisson vs. GOE/GUE) | Single-level distance to fixed nuclear $\omega_N$ stays $\mathbb{P}(|d_1|<\delta) \sim 2\rho\delta$ across all $\beta_D \in \{0,1,2\}$ (MC at $\delta=0.05$: `0.0965 / 0.1017 / 0.1019`), while two-level near-degeneracy collapses at $\rho\delta=0.01$ by `0.010541` (Wigner surmise) / `0.011038` (exact Mehta sine kernel; leading $(\pi^2/9)\delta = 0.010966$); MC at $\delta=0.05$: `0.000305` (GOE) vs `0.004349` (Poisson), `0.0` (GUE). |
| **Theorem 4** (primary-source Th$^+$ audit) | `PF2010` Table III reproduced (`0.03%–0.58%`, single $5f\,7s^2$ channel); `DF2025` Tables I & II audited (9 & 36 rows, `R in [266, 131000]`); `DF2026` (`arXiv:2612.37922`) Tables 1–3 cross-matched (6 candidates, `R_AB in [2544, 4660]`, $4490\ \mathrm{cm}^{-1}$ absent above `0.01*R`); `Meier 2019` 210 levels (`rho_total = 70.977 eV^-1` near $\omega_N$; `J=3/2` KS GOE `p=0.341` vs Poisson `p=0.060`); `Shigekawa 2026` $R_{\exp} = 2941.18 \pm 1004.10$ (asym. 68% CI `[2204, 4429]`). *(Single-final-state $5f\,7s^2$ $R_n^{\mathrm{req}}$ and real-spectrum Th$^+$ MC rate figures withdrawn; see `proof.md` Sec. 5.)* |

## Repository Layout

- `proof.md` — full proofs of Theorems 1–4, defect audit, and upstream errata notes.
- `solve_fixed.py` — synthetic-ensemble and archive-replay script supporting `--mode fixed_single` and `--mode archive_replay_shard` (NOT a first-principles $\mathrm{Th}^+$ solver; does not implement real-spectrum sampling, a `PF2010` $R_n$ bootstrap, GOE/GUE sweeps, or multi-final-state sums — RMT and ratio MC live in `run_hpc_audit.py`).
- `certify_theorems.py`, `run_hpc_audit.py` — portable regeneration scripts that reproduce `data/theorems_cert.json` and `data/hpc_audit.json.gz` directly from `archive/` and `data/` (SHA-256 deterministic seeding; no external paths).
- `verify.sh`, `verify.py`, `check_output.txt` — self-contained deterministic verification suite (`20/20` tamper tests rejected; byte-identical output across repeated runs).
- `summary.json` — compact canonical results JSON.
- `manifest.json` — SHA-256 checksums and byte sizes for every tracked file (excluding itself).
- `log.md`, `trace/events.jsonl` — factual session log and redacted event trace.
- `archive/` — original `solve.py`, `README.md`, `problem.json`, and lossless `gzip -9 -n` copies of `results_0..3.json`. (Original batch submission script omitted to exclude cluster account/path metadata.)
- `data/` — `archive_manifest.json`, `theorems_cert.json`, `hpc_audit.json.gz`, and extracted primary-source tables (`pf2010_levels.json`, `meier2019_levels.json`, `df2025_tab1_excitation.json`, `df2025_tab2_decay.json`, `df2026_candidates.json`).

## Reproduction

```sh
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
```

Requires Python 3 with `numpy`, `scipy`, `mpmath`, `sympy`, and `python-flint`.

## Primary Sources Opened Directly

- S. G. Porsev and V. V. Flambaum, *Effect of atomic electrons on the 7.6-eV nuclear transition in $^{229}\mathrm{Th}^{3+}$*, Phys. Rev. A **81**, 032504 (2010), https://arxiv.org/abs/0911.3690
- S. G. Porsev and V. V. Flambaum, *Electronic bridge process in $^{229}\mathrm{Th}^+$*, Phys. Rev. A **81**, 042516 (2010), https://arxiv.org/abs/1002.2460
- D.-M. Meier et al., *Electronic level structure of $\mathrm{Th}^+$ in the range of the $^{229m}\mathrm{Th}$ isomer energy*, Phys. Rev. A **99**, 052514 (2019), https://arxiv.org/abs/1902.09256
- V. A. Dzuba and V. V. Flambaum, *Resonance nuclear excitation of the $^{229}\mathrm{Th}$ nucleus via electronic bridge process in Th II*, Phys. Rev. A **111**, L041103 (2025), https://arxiv.org/abs/2502.12028
- Y. Shigekawa et al., *Lifetime of the singly charged $^{229}\mathrm{Th}$ nuclear isomer*, Nat. Phys. **22**, 832–837 (2026), https://arxiv.org/abs/2610.31009 (DOI: `10.1038/s41567-026-03251-1`)
- V. A. Dzuba and V. V. Flambaum, *Photon spectra and emission rates in electronic-bridge-assisted decay of the nuclear isomeric state in the $^{229}\mathrm{Th}^+$ ion* (2026), https://arxiv.org/abs/2612.37922
