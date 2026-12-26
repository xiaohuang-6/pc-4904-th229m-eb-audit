# Mathematical Proofs, Forensic Audit, and Primary-Source Certification for PC-4904

> **Honest Scope Boundary.** This submission is a **partial result** toward **PC-004904** (*Accurate electronic-structure calculation of the electronic-bridge decay ratio in singly charged thorium-229m*). It does **not** perform a first-principles relativistic CI+SD+RPA electronic-structure calculation of $^{229\mathrm{m}}\mathrm{Th}^+$ wave functions, does **not** determine the unknown total angular momentum $J_n$ or theoretical configuration identity of the experimental level at $67378.61(19)\ \mathrm{cm}^{-1}$, and does **not** resolve the theoretical uncertainty on $R = \lambda_{\mathrm{Th}^+}/\lambda_\gamma$. The full open problem remains open (`arXiv:2610.31009v1`, Discussion, p. 10).

---

## 1. Forensic Audit of the Precomputed Archive (`archive/solve.py`, `archive/results_0..3.json.gz`)

The archive contains four shards (`task = 0, 1, 2, 3`), each holding `1,024` parameter points spanning a $32 \times 32$ log-uniform grid in level density $\rho \in [10, 10^3]\ \mathrm{eV}^{-1}$ and linewidth $\gamma \in [10^{-7}, 10^{-3}]\ \mathrm{eV}$ at four energy-assignment errors $\sigma_{\mathrm{err}} \in \{0, 10^{-4}, 10^{-3}, 10^{-2}\}\ \mathrm{eV}$. Each point evaluates $N = 2048$ realizations of $L = 128$ synthetic levels (`8,388,608` realizations total across `4,096` rows).

### 1.1 Exact Reproducibility

Replaying all `4,096` rows using `np.random.default_rng([4904, task, j])` in `solve_fixed.py --mode archive_replay_shard` on a 128-core CPU node recovers **`4,096 / 4,096` rows bit-for-bit identically** (`max_abs_err = 0.0`, `max_rel_err = 0.0`, wall time `3.17 s`). Lossless `gzip -9 -n` compression SHA-256 digests are recorded in `data/archive_manifest.json`.

### 1.2 Six Concrete Physical, Statistical, and Numerical Defects

1. **Inter-channel coherence violation (Fatal Angular-Momentum Error).** `archive/solve.py` lines 31–34 place all three M1-allowed intermediate angular momenta $J_n \in \{1/2, 3/2, 5/2\}$ inside one coherent sum `abs(np.sum(f, axis=1))**2`. By **Theorem 1** (proved below from `arXiv:0911.3690` Eqs. `(D)`–`(G2)`), distinct $J_n \ne J_n'$ are strictly orthogonal in $G_1^{(1)}$. Coherent mixing introduces spurious destructive interference that suppresses the median by a factor of $1.266047$ (`1.266507` in 65,536-draw MC), suppresses the 5th percentile by $\approx 11.1\times$ (`0.069009` vs `0.006194` in unit-scale theory; `73.18` vs `6.72` at $\rho = 30, \gamma = 10^{-9}$), and inflates false perturbation sensitivity (`fc_p99`) by up to $12.5\times$ at $\rho = 1000, \gamma = 10^{-7}, \sigma_{\mathrm{err}} = 0.01\ \mathrm{eV}$ (`56,730` wrong vs `4,541` fixed).
2. **Omitted final-state sum, spin factor, phase space, and atomic-unit conversion.** `archive/solve.py` omits the sum over final odd-parity states $f$ ($E_f < \omega_N$), the photon phase-space weight $(\omega_f/\omega_N)^3$, the initial-state degeneracy factor $1/[3(2J_i+1)] = 1/12$ for $J_i = 3/2$, and atomic-unit scaling (`1 Ha = 219474.63136320 cm^-1`).
3. **Hardcoded `2899` without experimental uncertainty.** `archive/solve.py` line 39 divides by bare `2899` rather than propagating the measured ratio $R_{\exp} = \lambda_{m,1+}/\lambda_\gamma = 1.50(26)\ \mathrm{s}^{-1} / 5.1(15)\times 10^{-4}\ \mathrm{s}^{-1} = 2941.18 \pm 1004.10$ (`2.9(10)e3`, `arXiv:2610.31009v1`, using $T_{1/2}(\mathrm{Th}^{3+}) = 1400^{+600}_{-300}\ \mathrm{s}$ from Yamaguchi et al., *Nature* 629, 62 (2024)). While `2899` lies within $-0.042\sigma$ (`-1.43%`) of `2941.18` (`42.8th` percentile under asymmetric split-normal $T_{1/2}$ propagation), omitting the $34.1\%$ relative error misstates the required normalization uncertainty.
4. **Channel-density dilution and fixed-window truncation.** Mixing all three $J_n$ into one pool of $L=128$ levels on $[-64/\rho, +64/\rho]$ yields per-$J_n$ density $\rho/3$, omits Wigner–Dyson level repulsion, produces an $O(1/L)$ characteristic-function truncation shift (**Theorem 2**), and causes boundary leakage $\sigma_{\mathrm{err}} / (W/2) = 0.01 / 0.064 = 0.15625$ (`15.6%`) at $\sigma_{\mathrm{err}} = 0.01\ \mathrm{eV}, \rho = 10^3\ \mathrm{eV}^{-1}$.
5. **Unphysical parameter regime relative to $^{229\mathrm{m}}\mathrm{Th}^+$.** The largest assignment error tested (`0.01 eV = 80.66 cm^-1`) is **$37.20\times$ smaller** than the $\sim 3000\ \mathrm{cm}^{-1}$ ($0.3720\ \mathrm{eV}$) CI+SD energy uncertainty reported in `arXiv:2502.12028` Sec. IV. Meanwhile, `gamma` starts at $10^{-7}\ \mathrm{eV}$ (`24 MHz`), above typical natural linewidths of high-lying $\mathrm{Th}^+$ levels, and the Gaussian-product coupling $m = Z_1 Z_2 / \sqrt{2J+1}$ misses the much heavier-tailed, non-chaotic empirical $R_n$ distribution of `arXiv:1002.2460` (`mean/median = 13.31`, spanning $10^{-8}$ to $0.2\ \mathrm{a.u.}$ for the $5f\,7s^2$ channel alone).
6. **Severe Monte Carlo noise in `p99`.** For Cauchy-squared tails, the exact asymptotic relative standard error of the $99\mathrm{th}$ percentile at $N = 2048$ is $43.98\%$ (**Theorem 2**), matched by $45.12\%$ in 200 independent replicates and a median cross-task CV of $38.89\%$ (`p95 = 72.96%`) across `results_0..3.json.gz`. At `j = 7` ($\rho = 10, \gamma = 8.00\times 10^{-7}$), `coherent[p99]` swings from `2.297e5` (task 0) to `6.093e5` (task 2) — a $2.65\times$ swing purely from sampling noise rather than `error`.

*Minor non-physics hygiene notes (not numerical errors):* `archive/solve.py` imports four unused `scipy` submodules and indexes `error` by `id` without bounds checking. (An earlier draft also flagged `required_normalization[p99]` vs `2899/coh[p5]` as a defect; that item has been **removed** because `archive/solve.py` computes percentiles of `2899/coh` directly — where the 99th percentile of `2899/coh` properly corresponds to the 1st percentile of `coh`, not the 5th — so that difference is not an error in the code.)

---

## 2. Theorem 1 — Exact Angular-Momentum Recoupling, $J_n$-Orthogonality, Positivity, and Cross-Diagram Phase Correction

**Statement.** Consider the second-order electronic-bridge amplitude (`arXiv:0911.3690`, Eqs. `(D)`–`(GamEB_2)`) for initial state $|\gamma_i J_i m_i\rangle |I_m M_m\rangle$ decaying to $|\gamma_f J_f m_f\rangle |I_g M_g\rangle$ via a multipole nuclear operator $\mathcal{M}_K^\lambda$ coupled to electronic tensor $\mathcal{T}_{K\lambda}$ and an electric dipole photon $D_q$ ($q \in \{-1,0,1\}$), with complex intermediate-state energy denominators $\Delta_k + i\Gamma_k/2$. Using the Varshalovich Wigner–Eckart convention $\langle j' m' | T_{kq} | j m \rangle = (-1)^{j'-m'}\begin{pmatrix} j' & k & j \\ -m' & q & m \end{pmatrix}\langle j' \| T_k \| j \rangle$, summing over $(M_g, m_f, q)$ and averaging over $(M_m, m_i)$ yields $\Gamma_{\mathrm{EB}} = \sum_K \Gamma_{\mathrm{EB}}^{(K)}$ with

$$\Gamma_{\mathrm{EB}}^{(K)} = \frac{4}{3}\left(\frac{\omega}{c}\right)^3 \frac{|\langle I_g \| \mathcal{M}_K \| I_m \rangle|^2}{(2K+1)(2I_m+1)(2J_i+1)}\left(G_1^{(K)} + G_{12}^{(K)} + G_2^{(K)}\right),$$

where:
1. **Strict $J_n$-orthogonality within each diagram:**
   $$G_1^{(K)} = \sum_{J_n} \frac{1}{2J_n + 1}\left|A_1^{(K,J_n)}\right|^2, \qquad G_2^{(K)} = \sum_{J_t} \frac{1}{2J_t + 1}\left|A_2^{(K,J_t)}\right|^2,$$
   with $A_1^{(K,J_n)} = \sum_{\gamma_k} \frac{\langle f \| D \| \gamma_k J_n \rangle \langle \gamma_k J_n \| \mathcal{T}_K \| i \rangle}{\omega_{ik} + \omega_N + i\Gamma_k/2}$ and $A_2^{(K,J_t)} = \sum_{\gamma_s} \frac{\langle f \| \mathcal{T}_K \| \gamma_s J_t \rangle \langle \gamma_s J_t \| D \| i \rangle}{\omega_{fs} - \omega_N + i\Gamma_s/2}$. All off-diagonal terms $J_n \ne J_n'$ in $G_1^{(K)}$ (and $J_t \ne J_t'$ in $G_2^{(K)}$) vanish identically.
2. **Exact cross-diagram interference with universal phase $(-1)^{J_t + J_n + K + 1}$:**
   $$G_{12}^{(K)} = 2 \sum_{J_t, J_n} (-1)^{J_t + J_n + K + 1} \begin{Bmatrix} J_i & J_t & 1 \\ J_f & J_n & K \end{Bmatrix} \mathrm{Re}\!\left[A_1^{(K,J_n)} \left(A_2^{(K,J_t)}\right)^*\right].$$
   *(Upstream sign note: `arXiv:0911.3690` Eq. `(G12)` cites Varshalovich et al. (1988) and prints $(-1)^{J_t + J_n}$, omitting $(-1)^{K+1}$. For M1 ($K=1$), $(-1)^{K+1}=+1$ so the printed formula is unaffected; for E2 ($K=2$), $(-1)^{K+1}=-1$ flips the sign of $G_{12}^{(2)}$ across all 26 tested $(J_f, J_n, J_t)$ triples.)*
3. **Effective tensor-rank positivity and Cauchy–Schwarz bound:** Defining for each $t \in \{|K-1|, \dots, K+1\}$ with $|J_i - J_f| \le t \le J_i + J_f$,
   $$B_t^{(1)} = (2t+1)\sum_{J_n}\begin{Bmatrix} J_i & J_f & t \\ 1 & K & J_n \end{Bmatrix} A_1^{(K,J_n)}, \qquad B_t^{(2)} = (2t+1)(-1)^{t+K+1}\sum_{J_t}\begin{Bmatrix} J_i & J_f & t \\ K & 1 & J_t \end{Bmatrix} A_2^{(K,J_t)},$$
   we have $G_1^{(K)} = \sum_t \frac{|B_t^{(1)}|^2}{2t+1}$, $G_2^{(K)} = \sum_t \frac{|B_t^{(2)}|^2}{2t+1}$, and $G_{12}^{(K)} = \sum_t \frac{2\,\mathrm{Re}(B_t^{(1)} B_t^{(2)*})}{2t+1}$, whence
   $$G_1^{(K)} + G_{12}^{(K)} + G_2^{(K)} = \sum_t \frac{\left|B_t^{(1)} + B_t^{(2)}\right|^2}{2t+1} \ge 0, \qquad \left|G_{12}^{(K)}\right| \le 2\sqrt{G_1^{(K)} G_2^{(K)}}.$$
4. **Incoherent-vs-coherent 3-channel Cauchy-squared ratio:** For three independent Cauchy variables $S_J \sim \mathrm{Cauchy}(0, \sigma_J)$ with weights $\sigma_J \propto (2J+1)^{-1/2}$ ($J \in \{1/2, 3/2, 5/2\}$) normalized so $\sum_J \sigma_J = 1$ (normalized scales $0.437741, 0.309529, 0.252730$; $\sum \sigma_J^2 = 0.351298$), the physically correct incoherent sum $I_3 = \sum_J S_J^2$ has exact Laplace transform
   $$\mathbb{E}\!\left[e^{-s I_3}\right] = \prod_{J \in \{1/2, 3/2, 5/2\}} e^{s \sigma_J^2}\,\mathrm{erfc}\!\left(\sigma_J \sqrt{s}\right).$$

**Proof.**
(1) Applying Wigner–Eckart to $\sum_{m_n} \langle f m_f | D_q | n m_n \rangle \langle n m_n | \mathcal{T}_{K\lambda} | i m_i \rangle$ and using the orthogonality of $3j$ symbols upon summing over $m_i, m_f, q$ with fixed $\lambda$ (the nuclear sum yields $\sum_{M_m, M_g} |\langle I_g M_g | \mathcal{M}_K^\lambda | I_m M_m \rangle|^2 = |\langle I_g \| \mathcal{M}_K \| I_m \rangle|^2 / (2K+1)$ independent of $\lambda$) contracts the two direct-diagram $3j$ pairs into $\delta_{J_n, J_n'} \delta_{q,q'} \delta_{\lambda,\lambda'} / (2J_n + 1)$, eliminating all $J_n \ne J_n'$ cross terms. The same holds for $G_2^{(K)}$ in $J_t$.
(2) The cross term contracts four $3j$ symbols with phase $(-1)^{2J_f - 2m_f + J_n - m_n + J_t - m_t}$ into $(-1)^{J_t + J_n + K + 1}\begin{Bmatrix} J_i & J_t & 1 \\ J_f & J_n & K \end{Bmatrix}$ (verified across integer and half-integer $(J_i, J_f)$ and $K \in \{1, 2, 3\}$).
(3) Orthogonality of $6j$ symbols gives $\sum_t (2t+1)\begin{Bmatrix} J_i & J_f & t \\ 1 & K & J_n \end{Bmatrix}\begin{Bmatrix} J_i & J_f & t \\ 1 & K & J_n' \end{Bmatrix} = \frac{\delta_{J_n, J_n'}}{2J_n + 1}$, yielding the identities for $G_1^{(K)}$ and $G_2^{(K)}$. The Racah sum rule $\sum_t (2t+1)(-1)^t \begin{Bmatrix} J_i & J_f & t \\ 1 & K & J_n \end{Bmatrix}\begin{Bmatrix} J_i & J_f & t \\ K & 1 & J_t \end{Bmatrix} = (-1)^{J_n + J_t}\begin{Bmatrix} J_i & J_t & 1 \\ J_f & J_n & K \end{Bmatrix}$ (multiplied by $(-1)^{K+1}$) gives $G_{12}^{(K)}$ identically, establishing the sum-of-squares form and Cauchy–Schwarz inequality. Equivalently, the weighted $6j$ coupling matrix $M_{J_n, J_t} = (-1)^{J_t+J_n+K+1}\sqrt{(2J_n+1)(2J_t+1)}\begin{Bmatrix} J_i & J_t & 1 \\ J_f & J_n & K \end{Bmatrix}$ has spectral norm $\|M\|_2 \le 1$.
(4) Follows immediately from $\int_{-\infty}^\infty \frac{e^{-s x^2}}{\pi(1+x^2)}\,dx = e^s\,\mathrm{erfc}(\sqrt{s})$ and independence across $J_n$. $\square$

**Certification (`data/theorems_cert.json`, 80-dps `mpmath` + exact SymPy Wigner symbols).**
- Across all $8$ active $(K, J_f)$ channels for $^{229\mathrm{m}}\mathrm{Th}^+$ ($I_m=3/2, I_g=5/2, J_i=3/2, K \in \{1,2\}, J_f \in \{1/2,3/2,5/2,7/2\}$) with complex Lorentzian denominators and two intermediate states per $J_n$:
  - `max_rel_err_G1_and_offdiag_Jn = 2.36548e-81`
  - `max_rel_err_G2 = 9.53512e-82`
  - `max_rel_err_G12 = 2.10844e-81`
  - `max_rel_err_total = 3.29783e-81`
  - `max_6j_gram_spectral_norm = 1.0`, `max_cs_ratio_observed = 0.874896`, `min_positivity_margin = 0.097707`.
- Talbot Laplace inversion of $I_3$ gives exact median ratio $\mathrm{med}(I_3)/\mathrm{med}(C^2) = 1.26604700681918$ (vs. 128-core MC `1.266507`, error `0.036%`), and unit-scale quantiles `p5..p99`: `[0.069009, 0.358625, 1.266047, 6.132135, 161.762193, 4052.495672]` vs coherent `C^2`: `[0.006194, 0.171573, 1.0, 5.828427, 161.447639, 4052.180695]` (`11.14x` shift at `p5`!).

---

## 3. Theorem 2 — Exact Heavy-Tailed Limiting Laws, Finite-Window Expansion, and Ratio Distributions of `archive/solve.py`

**Statement.** In the synthetic ensemble of `archive/solve.py`, $S = \sum_{k=1}^L \frac{m_k}{d_k + i\gamma/2}$ with $d_k \stackrel{\text{i.i.d.}}{\sim} \mathrm{Uniform}[-W/2, W/2]$, $W = L/\rho$, $m_k = Z_{1,k} Z_{2,k}/\sqrt{2J_k+1}$, $Z_{1,k}, Z_{2,k} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0,1)$, and $J_k \stackrel{\text{i.i.d.}}{\sim} \mathrm{Uniform}\{1/2, 3/2, 5/2\}$:

1. **Exact finite-$(L,\rho,\gamma)$ expectation identity:**
   $$\mathbb{E}[\mathrm{coh}] = \mathbb{E}[\mathrm{inc}] = \frac{4\rho\,\mathbb{E}[m^2]}{\gamma}\arctan\!\left(\frac{L}{\rho\gamma}\right) = \frac{11\rho}{9\gamma}\arctan\!\left(\frac{L}{\rho\gamma}\right) \xrightarrow{L/(\rho\gamma)\to\infty} \frac{11\pi\rho}{18\gamma},$$
   since $\mathbb{E}[(2J+1)^{-1}] = \frac{1}{3}(\frac{1}{2}+\frac{1}{4}+\frac{1}{6}) = \frac{11}{36}$.
2. **Isolated-resonance ($\gamma\rho \to 0$, $L \to \infty$) stable limits:**
   - $\mathrm{Re}(S) \xrightarrow{d} \mathrm{Cauchy}(0, \sigma_C)$ with exact scale
     $$\frac{\sigma_C}{\rho} = \pi\,\mathbb{E}[|m|] = \frac{2}{3}\left(\frac{1}{\sqrt{2}} + \frac{1}{2} + \frac{1}{\sqrt{6}}\right) = 1.0769033811002736938\ldots,$$
     so $\mathrm{coh} = |S|^2 \xrightarrow{d} \sigma_C^2 C^2$ with quantiles $Q_p(\mathrm{coh}) = \sigma_C^2 \tan^2(\pi p/2)$ (strictly independent of $\gamma$!). In particular, $\mathrm{med}(\mathrm{coh})/\rho^2 = (\sigma_C/\rho)^2 = 1.1597208922252013209\ldots$, while $\mathbb{E}[\mathrm{coh}]/\mathrm{med}(\mathrm{coh}) \sim 1.655452 / (\rho\gamma) \to \infty$.
   - $\mathrm{inc} \xrightarrow{d} \mathrm{L\acute{e}vy}(0, c_L)$ with exact scale $c_L/\rho^2 = \frac{2}{\pi}(\sigma_C/\rho)^2 = 0.73830125041833600070\ldots$ and quantiles $Q_p(\mathrm{inc}) = \frac{c_L}{2[\mathrm{erfc}^{-1}(p)]^2}$, giving $\mathrm{med}(\mathrm{inc})/\rho^2 = 1.6228668730362\ldots$.
3. **Exact finite-window characteristic exponent ($\gamma \to 0$, fixed $L$):**
   With $a = 2|tm|\rho/L$, integration by parts yields the exact identity
   $$\psi_L(t) = 2\rho\,\mathbb{E}\!\left[|tm|\left(\frac{\pi}{2} - \mathrm{Si}(a) + \frac{1 - \cos a}{a}\right)\right] = \sigma_C |t| - \frac{2\rho^2\,\mathbb{E}[m^2]}{L} t^2 + O(L^{-3}),$$
   with $2\,\mathbb{E}[m^2] = 11/18 = 0.611111\ldots$ (suppressing the tail and shifting the median downward at finite $L$).
4. **Exact scrambling and overlapping perturbation ratio laws (`pert/coh - 1`):**
   - When $\gamma\rho \ll 1$ and $\sigma_{\mathrm{err}}\rho \gg 1$, `pert` and `coh` decouple as i.i.d. $\sigma_C^2 C^2$, so $Y = \mathrm{pert}/\mathrm{coh}$ has exact density
     $$f_Y(y) = \frac{1}{\pi^2}\frac{\ln y}{\sqrt{y}(y - 1)} \quad (y > 0,\ f_Y(1) = 1/\pi^2),$$
     and exact CDF (under $y = e^{-t}$) $F_Y(y) = \int_{-\ln y}^{\infty} \frac{t}{2\pi^2\sinh(t/2)}\,dt$ for $0 < y \le 1$, $F_Y(y) = 1 - F_Y(1/y)$ for $y > 1$. Note $F_Y(1) = \frac{2}{\pi^2}\int_0^\infty \frac{x}{\sinh x}\,dx = \frac{1}{2}$ exactly!
   - When $\gamma\rho \gg 1$, `pert` and `coh` decouple as i.i.d. $\mathrm{Exp}(1/\mu)$, so $Y \sim F(2,2)$ with CDF $y/(1+y)$ and $Q_p(Y-1) = \frac{p}{1-p} - 1$.
5. **Exact asymptotic relative SE of sample quantiles of `coh` at sample size $N$:**
   $$\frac{\mathrm{SE}(Q_p)}{Q_p} = \frac{2\pi}{\sin(\pi p)}\sqrt{\frac{p(1-p)}{N}}.$$

**Proof.**
(1) Independence and zero mean of $m_k$ kill cross terms $\mathbb{E}[f_k f_\ell^*] = 0$ ($k \ne \ell$), and $\frac{1}{W}\int_{-W/2}^{W/2}\frac{dx}{x^2+\gamma^2/4} = \frac{4}{W\gamma}\arctan(W/\gamma)$ gives the exact formula.
(2) For $\mathrm{Re}(S)$, the Poisson-limit Lévy exponent is $\int_{-\infty}^\infty \rho\,\mathbb{E}_m[1 - \cos(tm/d)]\,dd = \pi\rho|t|\mathbb{E}[|m|]$. Since $\mathbb{E}[|Z|] = \sqrt{2/\pi}$, $\mathbb{E}[|m|] = \frac{2}{\pi}\mathbb{E}[(2J+1)^{-1/2}]$. For $\mathrm{inc}$, $\mathbb{P}(m_k^2/d_k^2 > x) \sim \frac{2\rho}{L}\frac{\mathbb{E}[|m|]}{\sqrt{x}}$ yields Laplace exponent $2\rho\,\mathbb{E}[|m|]\sqrt{\pi s} = \sqrt{2 c_L s}$, the exact $\mathrm{L\acute{e}vy}(0, c_L)$ law.
(3) Substitute $u = |tm|/d$ on $[0, W/2]$ and integrate $\int_a^\infty (1-\cos u)u^{-2}\,du$ by parts; expand $\mathrm{Si}(a) = a + O(a^3)$ and $(1-\cos a)/a = a/2 + O(a^3)$.
(4) For i.i.d. standard Cauchy $C_1, C_2$, the ratio $r = |C_1|/|C_2|$ has density $\frac{4}{\pi^2}\frac{\ln r}{r^2-1}$ on $(0,\infty)$; changing variable to $y = r^2$ gives $f_Y(y)$. In the overlapping regime, central limit convergence makes $\mathrm{Re}(S), \mathrm{Im}(S)$ i.i.d. Gaussian, so $|S|^2 \sim \mathrm{Exp}$ and the ratio of independent exponentials is $F(2,2)$.
(5) Substitute $f_{C^2}(y) = \frac{1}{\pi\sqrt{y}(1+y)}$ and $Q_p = \tan^2(\pi p/2)$ into the Bahadur quantile variance $\sqrt{p(1-p)/N}/f(Q_p)$ and simplify $(1+\tan^2\theta)/\tan\theta = 2/\sin(2\theta)$. $\square$

**Certification & HPC Verification (`data/theorems_cert.json`, `data/hpc_audit.json.gz`).**
- `python-flint` 80-dps Arb radii $< 3\times 10^{-80}$ on $\mathbb{E}[|m|]$, $\sigma_C/\rho$, $c_L/\rho^2$, and $\mathrm{med}(\mathrm{coh})/\rho^2$.
- Exact IBP identity error (via `mp.quadosc`): `0.0`; `f_Y(y)` normalization error: `2.41836e-28`.
- Archive isolated-regime mean ($\gamma\rho < 10^{-4}$): `coh_med/rho^2 = 1.160766` (exact `1.159721`), `inc_med/rho^2 = 1.616986` (exact `1.622867`).
- Scrambling `pert/coh - 1` (`p5, p25, p50, p75, p95, p99`): exact `[-0.999288, -0.933693, 0.0, 14.0813, 1404.40, 71270.53]` vs. 65,536-draw MC `[-0.999168, -0.927197, 0.003695, 12.9711, 1227.47, 56729.53]`.
- Overlapping deep `F(2,2)` `pert/coh - 1`: exact `[-0.947368, -0.666667, 0.0, 2.0, 18.0, 98.0]` vs. 32,768-draw MC `[-0.950656, -0.679071, -0.003953, 2.0651, 19.3001, 108.468]`.
- `N = 2048` relative SE of `Q_99(coh)`: exact `0.43979882` vs. 200-replicate MC `0.45124086`.
- Gil-Pelaez finite-$L$ median of $|\mathrm{Re}\,S|^2/\rho^2$: `L=128 -> 1.14998`, `L=512 -> 1.15720`, `L=2048 -> 1.15900` (monotonically approaching `1.15972` from below).

---

## 4. Theorem 3 — External-Point Single-Pole Universality vs. Two-Level Suppression Under Level Repulsion ($\beta_D = 0, 1, 2$)

**Statement.** Let $\{E_n\}$ be a stationary bulk point process of unit mean density ($\rho = 1$) modeling a single fixed-$(J_n, \pi)$ electronic sequence drawn from Poisson ($\beta_D = 0$), GOE ($\beta_D = 1$), or GUE ($\beta_D = 2$), and let $\omega_N$ be a fixed external nuclear transition energy independent of $\{E_n\}$, with detunings $d_n = E_n - \omega_N$ sorted as $|d_1| \le |d_2| \le \cdots$. Then:
1. **Unchanged single-pole resonance tail:** Because the one-point marginal density is constant ($\rho_1(E) = \rho$),
   $$\mathbb{P}(|d_1| < \delta) = 2\rho\delta + o(\delta) \qquad (\delta \to 0)$$
   for **all** $\beta_D \in \{0, 1, 2\}$. Consequently, the extreme single-pole tail of both `inc` and `coh` retains the universal $t^{-1/2}$ decay even under strong GOE/GUE level repulsion.
2. **Sharp suppression of simultaneous two-level near-degeneracy:** Under the Wigner surmise $P_\beta(s)$, the probability that two adjacent levels fall simultaneously inside $(-\delta, \delta)$ scales as
   $$\mathbb{P}_2(\delta) = \int_{-\delta}^{\delta} dx \int_0^{\delta - x} P_\beta(s)\,ds = c_\beta\,(\rho\delta)^{2 + \beta} + O((\rho\delta)^{4+\beta}),$$
   with exact leading coefficients $c_0 = 2$, $c_1 = \frac{2\pi}{3} \approx 2.094395$, and $c_2 = \frac{128}{3\pi^2} \approx 4.323037$. At $\rho\delta = 0.01$, GOE suppresses pair coincidences by a factor of `0.010541` ($\approx 95\times$) and GUE by `0.000218` ($\approx 4600\times$) relative to Poisson.

**Proof.**
(1) By stationarity of the unfolded bulk process, $\mathbb{E}[\#\{n : |d_n| < \delta\}] = \int_{-\delta}^{\delta} \rho_1(x)\,dx = 2\rho\delta$. By Bonferroni, $\mathbb{E}[N_\delta] - \mathbb{E}[\binom{N_\delta}{2}] \le \mathbb{P}(N_\delta \ge 1) \le \mathbb{E}[N_\delta]$. Because $\mathbb{E}[\binom{N_\delta}{2}] = \frac{1}{2}\iint_{[-\delta,\delta]^2} R_2(x,y)\,dx\,dy = O((\rho\delta)^{2+\beta})$, the leading $2\rho\delta$ term is invariant across all $\beta_D \ge 0$.
(2) Expand $P_0(s) = 1 + O(s)$, $P_1(s) = \frac{\pi}{2}s + O(s^3)$, and $P_2(s) = \frac{32}{\pi^2}s^2 + O(s^4)$, and integrate over $0 \le s \le \delta - x$ then $-\delta \le x \le \delta$. $\square$

**128-core Unfolded RMT Verification (`data/hpc_audit.json.gz`, $N_{\mathrm{mat}} = 128$, $\gamma\rho = 10^{-4}$).**
- `P(|d_1| < 0.05)`: Poisson `0.096085`, GOE `0.101868`, GUE `0.101318` (all $\approx 0.10$).
- `P(|d_1| < 0.01)`: Poisson `0.020020`, GOE `0.019745`, GUE `0.018433` (all $\approx 0.02$).
- `P(coh > 100)`: Poisson `0.128937`, GOE `0.134216`, GUE `0.131348` (tail preserved!).
- `P(|d_1|, |d_2| < 0.05)`: Poisson `0.004272` $\to$ GOE `0.000275` ($15.6\times$ lower) $\to$ GUE `0.0` (`< 6.1e-5`).
- Lower tail rises under repulsion (fewer large gaps around $\omega_N$): `coh[p5]` increases from `0.027` (Poisson) to `0.039` (GOE) and `0.041` (GUE), and `inc[p5]` from `0.654` to `0.994` and `1.028`.

---

## 5. Theorem 4 — Primary-Source Spectroscopic & Statistical Certification for $^{229\mathrm{m}}\mathrm{Th}^+$

All primary cited sources were opened directly (no unverified citations): `arXiv:0911.3690` (`PRA 81, 032504 (2010)`), `arXiv:1002.2460` (`PRA 81, 042516 (2010)`), `arXiv:1902.09256` (`PRA 99, 052514 (2019)`), `arXiv:2502.12028` (`PRA 111, L041103 (2025)`), `arXiv:2610.31009v1` (`Nat. Phys. 22, 832–837 (2026)`), and `arXiv:2612.37922` (Dzuba & Flambaum, Dec 2026).

1. **Porsev & Flambaum 2010 (`arXiv:1002.2460`) atomic-unit conversion & single-channel $R_n$ heavy tail:**
   - Using $1\ \mathrm{Ha} = 219474.63136320\ \mathrm{cm}^{-1}$ and $E_f(5f\,7s^2, J_f = 5/2) = 4490\ \mathrm{cm}^{-1}$ (cited in `arXiv:1902.09256` Sec. III), Table III reproduces $G_1 = R_n / [(2J_n+1)(\Delta/\mathrm{Ha})^2]$ to `0.087%` (`4566.0` vs `4570`) and `0.034%` (`11876.0` vs `11880`), and $\beta_{M1} = (\omega/\omega_N)^3 G_1 / 12$ to `0.58%` (`226.3` vs `225`) and `0.20%` (`718.6` vs `720`).
   - Across all `106` excited states in Tables I–II (`48` with $J=3/2$, `58` with $J=5/2$; ground state excluded; **single** final state $5f\,7s^2, J_f = 5/2$ only), $R_n$ spans $1.0\times 10^{-8}$ to $0.2\ \mathrm{a.u.}$ (`mean = 6.656e-3`, `median = 5.0e-4`, `mean/median = 13.312`, $\log_{10} R_n$ mean `-3.537`, std `1.425`). Because `arXiv:1002.2460` does not publish amplitudes to any higher odd-parity final states $f$, these $R_n$ values cannot be summed over all E1-allowed final states to predict the total $^{229\mathrm{m}}\mathrm{Th}^+$ bridge rate.
2. **Dzuba & Flambaum 2025 (`arXiv:2502.12028`) & 2026 (`arXiv:2612.37922`) Tables I–II / 1–3 audit + minor upstream errata:**
   - `DF2025` Table I (9 rows): `max |E_n - E_s - omega_N - Delta| = 0.0 cm^-1`, `max |omega_N + E_s - E_t - omega_2| = 0.0 cm^-1` (with `omega_N = 67393.34 cm^-1`, `E_t = 36390.53 cm^-1`).
   - `DF2025` Table II (36 rows: 18 at $J_n=3/2$, 18 at $J_n=5/2$): partial-$J_f$ sums match printed `Sum` to `0.0394%` (rounding); `dE_n` matches `E_n - 67378.61` within `0.61 cm^-1`. Mean partial-$J_f$ branching spreads across all three allowed $J_f$ values (`[0.2638, 0.3258, 0.4104]` for $J_n=3/2$ and `[0.3087, 0.4163, 0.2749]` for $J_n=5/2$). Total $R$ spans `[266.0, 131000.0]`, matching `arXiv:2610.31009v1`'s quoted range `2.660e2 - 1.310e5`. Medians: `6,013` ($J_n=3/2$) and `11,337` ($J_n=5/2$); `4/36` (`11.1%`) lie within $1\sigma$ of $R_{\exp}$ and `11/36` (`30.6%`) within $2\sigma$.
   - `DF2026` (`arXiv:2612.37922`, extracted to `data/df2026_candidates.json`) filters `DF2025` down to `6` candidate states consistent with experimental half-life bounds (`J_n = 3/2: N = 73, 78`; `J_n = 5/2: N = 82, 85, 89, 94`; `6/6` exact cross-match to `DF2025` Table II `R` column; `R_AB in [2544, 4660]`, `R_A in [2041, 4288]`; $J_n = 7/2$ reaches only $\sim 200$–$300$ and is excluded). Its Tables 2–3 list `28` ($J_n=3/2$, `E_f in [11725.43, 37130.34] cm^-1`, accounting for `87.3%–87.9%` of $R_{AB}$) and `22` ($J_n=5/2$, `E_f in [6168.36, 34986.61] cm^-1`, accounting for `53.1%–77.8%` of $R_{AB}$) spectral lines above $0.01\,R$ on average. **The $5f\,7s^2$ ($4490\ \mathrm{cm}^{-1}$) final state does not appear in either table.**
   - *Minor upstream notation/typo notes:* In `arXiv:2502.12028`, (i) Eq. `(2)` prints `(2J_t+1)` while Eq. `(5)` correctly uses `(2J_s+1)`; (ii) Sec. IV drops the minus sign in $\Delta = E_n - \omega_N = -14.73\ \mathrm{cm}^{-1}$; (iii) Sec. IV omits unit `s` on $T_{1/2} = 1400^{+600}_{-300}$ and $\tau = 2020^{+866}_{-433}$; (iv) Sec. III prints `$^5$F$_{5/2}$` for `$^4$F$_{5/2}$` (`1521.90 cm^-1`). In `arXiv:2612.37922`, Eq. `(3)` places `1/(2J_n+1)` inside the square (with the separate-sum form commented out), and Eq. `(14)` prints the label `Th V` for the `Th IV` half-life ratio $3.04^{+1.41}_{-0.84}\times 10^3$.
3. **Meier et al. 2019 (`arXiv:1902.09256`) experimental $^{232}\mathrm{Th}^+$ spectrum (210 levels):**
   - `166` new + `1` updated + `43` earlier (`58875.5` to `79056.55 cm^-1`). Local total density within $\omega_N \pm 2500\ \mathrm{cm}^{-1}$ is `70.977 eV^-1` (`65000–70000 cm^-1` bin: `43` levels, mean spacing `116.28 cm^-1`).
   - On the `36` spacings of unambiguously assigned $J=3/2$ levels in `[65000, 79100] cm^-1`, the GOE Wigner surmise gives KS `D = 0.1521 (p = 0.3408)` vs. Poisson `D = 0.2155 (p = 0.0601)` (consistent with onset of repulsion, though `n = 36` does not reject Poisson at $\alpha = 0.05$).
4. **Shigekawa et al. 2026 (`arXiv:2610.31009v1`) exact ratio propagation & withdrawal of single-final-state $^{229\mathrm{m}}\mathrm{Th}^+$ rate figures:**
   - Arb propagation gives $T_{1/2} = \ln 2 / 1.50 = 0.4621(801)\ \mathrm{s}$ (pub. `0.46(8) s`) and $R_{\exp} = 1.50(26) / 5.1(15)\times 10^{-4} = 2941.18 \pm 1004.10$ (pub. `2.9(10)e3`). One-million-draw MC gives: symmetrized `median = 2937.37`, 68% CI `[2132.11, 4303.40]`, 90% CI `[1748.80, 5913.62]` (`P(lambda_gamma <= 0) = 3.16e-4`); asymmetric split-normal $T_{1/2}(\mathrm{Th}^{3+}) = 1400^{+600}_{-300}\ \mathrm{s}$ gives `median = 3085.06`, 68% CI `[2203.87, 4428.66]`, 90% CI `[1744.46, 5487.80]`. `archive/solve.py`'s `2899` sits at the `42.8th` percentile (`-0.042 sigma`).
   - **Withdrawal of single-final-state ($5f\,7s^2$, $4490\ \mathrm{cm}^{-1}$) Th$^+$ figures:** The previous draft inverted $R_{\exp}$ and ran a 200,000-trial `Meier 2019` + `PF2010` MC restricted to the **single** final state $5f\,7s^2\ (J_f = 5/2, E_f = 4490\ \mathrm{cm}^{-1})$. Because `DF2025` Table II spreads the total rate over all three allowed $J_f$, `arXiv:2612.37922` Tables 2–3 do not list $4490\ \mathrm{cm}^{-1}$ among any lines exceeding $1\%$ of $R$ on average, and published `PF2010` tables do not give amplitudes for other odd-parity final states $f$, a full final-state-summed inversion and real-spectrum Th$^+$ MC cannot be performed without new ab initio CI+SD+RPA matrix elements. Accordingly, all single-final-state $R_n^{\mathrm{req}}$ and $^{229\mathrm{m}}\mathrm{Th}^+$ MC dominance/rate figures are **withdrawn**.
   - **What remains established on the $^{229\mathrm{m}}\mathrm{Th}^+$ bridge rate:** (i) exact error-propagated $R_{\exp} = 2941.18 \pm 1004.10$ (`Shigekawa 2026` / `Yamaguchi 2024`; asym. median `3085.06`, 68% CI `[2203.87, 4428.66]`), alongside `arXiv:2612.37922`'s `CaF2`-referenced $3.78(67)\times 10^3$; (ii) cross-verified audit of `DF2025` Table II (`36` rows, `R in [266, 131000]`) and `DF2026` Table 1 (`6` surviving candidate states with `R_AB in [2544, 4660]`, $J_n = 7/2$ excluded); (iii) `Meier 2019` empirical level density (`70.977 eV^-1` near $\omega_N$) and `J=3/2` spacing test; and (iv) the exact angular-momentum recoupling/phase theorem (Theorem 1), heavy-tail/ratio/SE theorems for the archived synthetic ensemble (Theorem 2), and external-point RMT universality (Theorem 3). No total ab initio $^{229\mathrm{m}}\mathrm{Th}^+$ bridge rate prediction or spectroscopic $J_n$ assignment is claimed.
