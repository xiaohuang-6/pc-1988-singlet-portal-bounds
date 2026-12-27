# Exact Real-Singlet Higgs-Portal Theorems, Global-Vacuum Sturm Certificates, Finite-Energy Unitarity, 1-Loop RG/Oblique Constraints, and LHC Run 2 Recast (PC-1988)

**Claim type:** `partial result` toward Physics Commons **`PC-1988`** (`PC-001988`: *Uniqueness of the 125 GeV Higgs boson versus existence of extended scalar sectors*).

**Scope statement.** This contribution does **not** prove whether the observed 125 GeV Higgs boson is unique in nature, does **not** replace official ATLAS/CMS workspace combinations, and does **not** duplicate the arbitrary-$N$ hypercharge-$1/2$ Higgs-doublet (`NHDM`) SDP mass ceiling already accepted in [issue #1940](https://github.com/OpenRSI-Foundation/physics-commons/issues/1940) (B. Chen, commit `b997cde1`) and reviewed in [issue #1958](https://github.com/OpenRSI-Foundation/physics-commons/issues/1958) (X. Zhang & Z. Cui). Instead, it solves complementary open parts explicitly posed in the `PC-1988` statement and `entry_point` (Higgs-portal singlet extensions, finite-energy exchange, loop corrections, RG running, and recasting current LHC coupling fits), and explicitly respects [open challenge #10848](https://github.com/OpenRSI-Foundation/physics-commons/issues/10848) regarding `PC-1988` `settled[0]` (`arXiv:2609.18607v1`).

All symbolic identities are verified in `SymPy 1.14.0`, all high-precision enclosures and certified quadratures use `python-flint 0.9.0` (Arb at 80 decimal digits, `ctx.dps = 80`), the global-vacuum counterexample is certified with exact `fractions.Fraction` Sturm sequences (zero floating-point arithmetic), and independent numerical scans are performed in self-contained C++17 + OpenMP (`singlet_scanner.cpp`, 16 threads, zero `-Wall -Wextra` warnings).

---

## 1. Theorem 1 — Universal $\kappa_V \le 1$ Sum Rule, Exact $\binom{N+5}{2}$-Channel Unitarity, Lossless $N \to 1$ Compression, and $\mathbb{Z}_2$ $\kappa_\lambda = 1$ No-Go Theorem

### 1.1 Setup and Tree-Level $\kappa_V$ Diagnostic

Consider the Standard Model electroweak gauge sector extended by an arbitrary finite number $M \ge 1$ of hypercharge-$1/2$ complex scalar doublets $\Phi_a$ ($a = 1,\dots,M$) and $N \ge 0$ canonical real gauge-singlet scalars $\sigma_i$ ($i = 1,\dots,N$). For general scalar multiplets with weak isospin $T_k$, hypercharge $Y_k$, and vacuum expectation values $v_k$ ($c_k = 1$ for real, $2$ for complex multiplets):
$$m_W^2 = \frac{g^2}{4}\sum_k c_k \big[T_k(T_k+1) - Y_k^2\big] v_k^2, \qquad \rho_{\mathrm{tree}} = \frac{\sum_k c_k [T_k(T_k+1)-Y_k^2] v_k^2}{2 \sum_k c_k Y_k^2 v_k^2}.$$
Every doublet has $T=1/2, Y=1/2 \implies T(T+1)-Y^2 = 1/2$, while every singlet has $T=Y=0$. By orthogonality of the neutral CP-even mass-eigenstate rotation matrix $U$, the normalized coupling $\kappa_V = g_{hVV}/g_{hVV}^{\mathrm{SM}}$ of any single neutral eigenstate $h$ satisfies:
$$|\kappa_V| = \left|\frac{\sum_{a=1}^M U_{a0} v_a}{v}\right| \le \frac{\sqrt{\sum_{a=1}^M U_{a0}^2}\sqrt{\sum_{a=1}^M v_a^2}}{v} \le 1, \qquad v = \sqrt{\sum_{a=1}^M v_a^2} \approx 246.2197\text{ GeV},$$
with $\rho_{\mathrm{tree}} = 1$ identically. For pure `SM + N` real singlets ($M = 1, N \ge 1$), $\kappa_V = \kappa_F = U_{10} = \cos\theta \in [-1, 1]$ identically across all gauge bosons and SM fermions.

By contrast, in the custodial-preserving Georgi–Machacek (`GM`) $Y=1$ triplet model (`arXiv:1404.2640`), defining $v_\phi = v c_H$, $v_\chi = v s_H / \sqrt{8}$ ($c_H^2 + s_H^2 = 1$), and CP-even mixing angle $\alpha$:
$$\kappa_V^{\mathrm{GM}} = c_H \cos\alpha - \sqrt{\frac{8}{3}}\,s_H \sin\alpha \le \sqrt{1 + \frac{5}{3} s_H^2} \le \sqrt{\frac{8}{3}} = 1.632993161855452\ldots$$
(verified symbolically against $\cos\alpha (v_\phi/v) - \frac{8}{\sqrt{3}}\sin\alpha(v_\chi/v)$ in `analytic_theorems.py`). Thus any established measurement $\kappa_V > 1$ excludes **all** pure doublet+singlet extensions at tree level.

### 1.2 Exact `SM + 1` Contact Unitarity Matrix & Lossless $N \to 1$ Compression

Write the canonical `SM + N` real-singlet Lagrangian as $\mathcal{L}_s = |D_\mu \Phi|^2 + \frac{1}{2}\sum_{i=1}^N (\partial_\mu \sigma_i)^2 - V(\Phi, \vec{\sigma})$ with the **most general** renormalizable gauge-invariant potential (no $\mathbb{Z}_2$ or flavor symmetry assumed):
$$V(\Phi, \vec{\sigma}) = \lambda_H (|\Phi|^2 - v^2/2)^2 + \left(a_i \sigma_i + \frac{1}{2}\lambda_{HS,ij} \sigma_i \sigma_j\right)(|\Phi|^2 - v^2/2) + \frac{1}{2} M_{ij}^2 \sigma_i \sigma_j + \frac{1}{3} b_{ijk} \sigma_i \sigma_j \sigma_k + \frac{1}{4}\lambda_{ijkl} \sigma_i \sigma_j \sigma_k \sigma_l,$$
where linear tadpoles are shifted so $\langle\Phi\rangle = (0, v/\sqrt{2})^T$ and $\langle\vec{\sigma}\rangle = 0$ is a stationary point (with $V(v, 0) = 0$).

**Lemma 1 (Exact $15 \times 15$ `SM + 1` spectrum).** On the normalized two-particle basis $\{|f_i f_j\rangle : i < j\} \cup \{|f_i f_i\rangle/\sqrt{2}\}$ with $f = (g_1, g_2, g_3, \phi, \sigma)$, the high-energy contact scattering matrix $M_{(ij),(kl)} = -n_{ij} n_{kl} \partial_{f_i}\partial_{f_j}\partial_{f_k}\partial_{f_l} V_4$ (verified in SymPy from all 225 entries) has exact eigenvalues:
$$-2\lambda_H \;(\text{mult. }9), \qquad -\lambda_{HS}\;(\text{mult. }4), \qquad e_{\pm} = -\left[3\lambda_H + \frac{3}{2}\lambda_S \pm \frac{1}{2}\sqrt{9(2\lambda_H - \lambda_S)^2 + 4\lambda_{HS}^2}\right]\;(\text{mult. }1, 1).$$
Imposing $|\operatorname{Re} a_0| = |M|/(16\pi) \le 1/2 \iff \|M\|_2 \le L \equiv 8\pi$ yields:
$$6\lambda_H \le L, \qquad 3\lambda_S \le L, \qquad |\lambda_{HS}| \le L, \qquad (L - 6\lambda_H)(L - 3\lambda_S) \ge \lambda_{HS}^2.$$
For $\lambda_{HS} = \lambda_S = 0$ this recovers the Lee–Quigg–Thacker SM bound $m_h \le v\sqrt{8\pi/3} = 712.65945\text{ GeV}$ (PDG 2026: $v = 246.21967\text{ GeV}$). For pure $\sigma$ scattering ($\lambda_H = \lambda_{HS} = 0$), $3\lambda_S \le 8\pi \iff \lambda_S \le 8\pi/3$, matching `arXiv:1501.02234v2` Eq. (29) ($\tan^2\beta \le 16\pi v^2 / (3 m_H^2)$).

**Theorem 1 (Lossless $N \to 1$ compression).** Fix any $N \ge 1$, $r = m_h^2/v^2 \in (0, 8\pi/3]$, $c = \kappa_V \in (0, 1)$, $s = \sqrt{1-c^2} > 0$, optional $k = \kappa_\lambda \equiv \partial_h^3 V|_{\mathrm{vac}} / (3 m_h^2/v)$, and target mass threshold $T \ge 0$. There exists an `SM + N` real-singlet potential with a global EW minimum at $(\langle\Phi\rangle=(0,v/\sqrt{2})^T, \langle\vec{\sigma}\rangle=0)$, an identified neutral mass eigenstate $h$ with parameters $(r, c[, k])$, full $\binom{N+5}{2}$-channel tree unitarity $\|M_N\|_2 \le 8\pi$, and all $N$ remaining neutral physical scalars satisfying $m_a^2 \ge v^2 T$ **if and only if** the reduced $N = 1$ system on $(\Phi, \sigma_1)$ is feasible.

*Proof.* ($\Rightarrow$) Rotate $\vec{\sigma} \in \mathbb{R}^N$ orthogonally so that $h = c\phi + s\sigma_1$ has zero component along $\vec{\sigma}_\perp = (\sigma_2,\dots,\sigma_N)$. Restricting $V$ to $\vec{\sigma}_\perp = 0$ defines $V_{\mathrm{red}}(\Phi, \sigma_1)$: (i) $V_{\mathrm{red}}$ has the same stationary point and global minimum inequality $V_{\mathrm{red}}(\Phi,\sigma_1) = V(\Phi,\sigma_1,0) \ge 0$; (ii) since $h \in \operatorname{span}(\phi,\sigma_1)$ is an eigenvector of the full Hessian $\mathcal{M}^2$, $\mathcal{M}^2_{h,\sigma_\perp} = 0$, so $h$ remains an eigenstate of the $2\times 2$ block $\mathcal{M}^2_{\mathrm{red}}$ with identical $(r, c)$, and the orthogonal unit vector $H_{\mathrm{red}} = -s\phi + c\sigma_1$ satisfies $m_{H,\mathrm{red}}^2 = H_{\mathrm{red}}^T \mathcal{M}^2 H_{\mathrm{red}} \ge \min_{a=1}^N m_a^2 \ge v^2 T$ (Rayleigh quotient); (iii) $\partial_h^3 V_{\mathrm{red}}|_{\mathrm{vac}} = \partial_h^3 V|_{\mathrm{vac}}$, preserving $k$; (iv) the $15 \times 15$ contact matrix $M_1$ is a principal submatrix of $M_N$ (explicitly verified in SymPy for $N=2$ [$21\times 21$] and $N=3$ [$28\times 28$]), so $\|M_1\|_2 \le \|M_N\|_2 \le 8\pi$ by Cauchy interlacing.

($\Leftarrow$) Given any feasible $N=1$ potential $V_{\mathrm{red}}(\Phi, \sigma_1)$ with $m_H^2 \ge v^2 T$, set $V(\Phi, \sigma_1, \vec{\sigma}_\perp) = V_{\mathrm{red}}(\Phi, \sigma_1) + \frac{1}{2} v^2 T \|\vec{\sigma}_\perp\|^2$. All added quartics vanish, so $M_N = \operatorname{block\_diag}(M_1, 0)$ preserves $\|M_N\|_2 = \|M_1\|_2 \le 8\pi$; global minimality is preserved because $\frac{1}{2} v^2 T \|\vec{\sigma}_\perp\|^2 \ge 0$; all $N-1$ decoupled states have mass $v\sqrt{T}$; and $(r, c, k)$ are unchanged. $\square$

*Independent Monte Carlo check.* `singlet_scanner.cpp` Part D tested `50,000` random general quartic potentials at $N = 2$ (`20,000`), $N = 3$ (`20,000`), and $N = 5$ (`10,000`): **`0 / 50,000` violations**, `max(||M_1||_2 / ||M_N||_2) = 0.9999999371 <= 1`.

### 1.3 Closed-Form Mass Ceilings, $\mathcal{O}(s^{-1})$ Scaling, and $\mathbb{Z}_2$ $\kappa_\lambda = 1$ No-Go Theorem

From the gauge-basis Hessian $m_{11}^2 = 2\lambda_H v^2 = c^2 m_h^2 + s^2 m_H^2$, $m_{12}^2 = a_1 v = cs(m_h^2 - m_H^2)$, $m_{22}^2 = s^2 m_h^2 + c^2 m_H^2$, and the SymPy-verified exact trilinear identities:
$$\kappa_\lambda^{\mathrm{non-}\mathbb{Z}_2} = c^3 + c s^2 \frac{\lambda_{HS}}{r} + \frac{2}{3} s^3 \frac{b_3}{r v}, \qquad \kappa_\lambda^{\mathbb{Z}_2} = c^3 + s^3 \frac{v}{w}$$
(for broken $\mathbb{Z}_2$ with $a_1 = \lambda_{HS} w$, $b_3 = 3\lambda_S w$, $\langle\sigma\rangle = w \ne 0$, where $4\lambda_H\lambda_S - \lambda_{HS}^2 = m_h^2 m_H^2/(v^2 w^2) > 0$ holds automatically), we obtain sharp ceilings directly comparable to `#1940`/`#1958`:

| Extension | $\kappa_\lambda$ | Ceiling at `#1940` benchmark ($v=246, m_h=125, \kappa_V=99/101$) | Near-alignment scaling ($s \downarrow 0$) |
| :--- | :--- | :--- | :--- |
| Arbitrary-$N$ doublets (`#1940`, `#1958`) | free | `(789.685, 789.688) GeV` | $\mathcal{O}(s^{-1/2})$ |
| Arbitrary-$N$ doublets (`#1940`, `#1958`) | $\kappa_\lambda = 1$ | `(615.111, 615.114) GeV` | $\to 615.00753\text{ GeV}$ ($\mathcal{O}(s^0)$) |
| **Arbitrary-$N$ real singlets (non-$\mathbb{Z}_2$)** | free | **`3542.082 GeV`** ($\kappa_\lambda = c^3 = 0.9418$, $\lambda_{HS}=0, \lambda_S \downarrow 0^+$) | $v\sqrt{8\pi/3 - r}/s = 700.966\text{ GeV}/s$ ($\mathcal{O}(s^{-1})$) |
| **Arbitrary-$N$ real singlets (non-$\mathbb{Z}_2$)** | $\kappa_\lambda = 1$ | **`3542.082 GeV`** ($\lambda_{HS}=0, \lambda_S = 0.2848 < 8\pi/3$) | $v\sqrt{8\pi/3 - r}/s = 700.966\text{ GeV}/s$ ($\mathcal{O}(s^{-1})$) |
| **$\mathbb{Z}_2$-symmetric broken `RxSM`** | free ($w \to \infty$) | **`3542.082 GeV`** (requires $w \to \infty$, $\kappa_\lambda \to c^3$) | $\mathcal{O}(s^{-1})$ (requires $w \to \infty$) |
| **$\mathbb{Z}_2$-symmetric broken `RxSM`** | $\kappa_\lambda = 1$ | **`134.620 GeV`** ($w/v = 0.13333$) | **No-go for $|\sin\theta| < 0.184610$!** |

**Corollary ($\mathbb{Z}_2$ `RxSM` $\kappa_\lambda = 1$ no-go theorem).** In broken-phase $\mathbb{Z}_2$-symmetric `RxSM`, fixing $\kappa_\lambda = 1$ uniquely fixes $w/v = s^3/(1-c^3) = s(1+c)/(1+c+c^2)$ (requiring $\operatorname{sgn}(w)=\operatorname{sgn}(s)$). Tree-level unitarity $3\lambda_S = \frac{3(s^2 r + c^2 T)}{2(w/v)^2} \le 8\pi$ with $T \ge r$ forces $w/v \ge u_{\min} = \sqrt{3r/(16\pi)}$, yielding:
- `#1940` benchmark ($v=246, m_h=125$): $|\sin\theta| \ge 0.18460960$, $\kappa_V \le 0.98281193$, $\sin^2\theta \ge 0.03408070$.
- **PDG 2026** ($v=246.21967, m_h=125.1$): **$|\sin\theta| \ge 0.18459274$, $\kappa_V \le 0.98281510$, $\sin^2\theta \ge 0.03407448$**.

The same condition bounds the allowed $\mathbb{Z}_2$ $\kappa_\lambda$ range at any $s$: $\kappa_\lambda \in [c^3 - s^3/u_{\min},\; c^3 + s^3/u_{\min}]$, which excludes $\kappa_\lambda = 1$ identically for $|\sin\theta| \le 0.15$ ($\kappa_\lambda^{\max} = 0.99363$ at $s=0.15$, $0.99309$ at $s=0.10$, $0.99726$ at $s=0.05$). Notably, while current ATLAS Run 2 inclusive Higgs rates still leave a narrow window open ($|\sin\theta| \le 0.3064$), the **projected** HL-LHC 68% sensitivity $\kappa_Z > 0.987$ reported in `arXiv:2609.18607v1` Table 10 would exclude the exact $\kappa_\lambda = 1$ broken-$\mathbb{Z}_2$ `RxSM` completely.

For PDG 2026 inputs, the non-$\mathbb{Z}_2$ ceiling scales smoothly from `1337.709 GeV` ($\kappa_V = 0.85$), `1614.420 GeV` ($0.90$), `2250.377 GeV` ($0.95$), `3527.859 GeV` ($0.98$), `4975.038 GeV` ($0.99$), `7025.836 GeV` ($0.995$), `15692.531 GeV` ($0.999$), to `49611.553 GeV` ($0.9999$), with $s M_* \to 701.59353\text{ GeV}$ (and at `#1940` benchmark, $s M_* - 700.96552 = 0.1114, 0.001115, 1.115\times 10^{-5}, 1.115\times 10^{-7}\text{ GeV}$ at $s=10^{-1},10^{-2},10^{-3},10^{-4}$).

---

## 2. Theorem 2 — Exact Piecewise-Quartic Global-Vacuum Classification & Rational Sturm-Certified Case-2 Copositive Witness

Set $v = 1$ and $X = \phi^2 - 1 \ge -1$, $g(\sigma) = a_1 \sigma + \frac{1}{2}\lambda_{HS}\sigma^2$. Minimizing $V(X, \sigma) = \frac{\lambda_H}{4}X^2 + \frac{1}{2}g(\sigma)X + \frac{1}{2}m_{22}^2\sigma^2 + \frac{1}{3}b_3\sigma^3 + \frac{\lambda_S}{4}\sigma^4$ analytically over $X \ge -1$ (exact for $\lambda_H > 0$) yields the univariate piecewise-quartic envelope:
$$V_{\min}(\sigma) = \begin{cases} P_1(\sigma) = \sigma^2 \left(\tfrac{1}{2}A_2 + \tfrac{1}{3}A_3 \sigma + \tfrac{1}{4}A_4 \sigma^2\right), & g(\sigma) < \lambda_H \quad (\text{Case 1: broken } \phi > 0), \\ P_0(\sigma) = \tfrac{\lambda_H}{4} - \tfrac{1}{2}g(\sigma) + \tfrac{1}{2}m_{22}^2\sigma^2 + \tfrac{1}{3}b_3\sigma^3 + \tfrac{\lambda_S}{4}\sigma^4, & g(\sigma) \ge \lambda_H \quad (\text{Case 2: unbroken } \phi = 0), \end{cases}$$
where $A_2 = m_{22}^2 - a_1^2/(2\lambda_H) = rT/(2\lambda_H) > 0$, $A_3 = b_3 - 3a_1\lambda_{HS}/(4\lambda_H)$, and $A_4 = \lambda_S - \lambda_{HS}^2/(4\lambda_H)$, satisfying the exact identity $P_0 - P_1 = \frac{\lambda_H}{4}(X^* + 1)^2 \ge 0$ (verified in SymPy).

**Crucial distinction (copositivity vs. $A_4 \ge 0$).** True BFB copositivity requires only $\lambda_H > 0, \lambda_S > 0, \lambda_{HS} > -2\sqrt{\lambda_H\lambda_S}$. The naive broken-only criterion ($A_4 \ge 0$ and $A_3^2 \le \frac{9}{2} A_2 A_4$) is **sufficient** for global stability at $(1,0)$, **but strictly NOT necessary**: in the positive-portal copositive regime $\lambda_{HS} > +2\sqrt{\lambda_H\lambda_S}$, we have $A_4 < 0$, yet global stability still holds whenever $P_1 \ge 0$ on $\{g \le \lambda_H\}$ and $P_0 \ge 0$ on $\{g \ge \lambda_H\}$.

**Certified integer-parameter counterexample (exact rational Sturm proof, zero floats).** At $v=246\text{ GeV}, m_h=125\text{ GeV}, \kappa_V=99/101, s=20/101, T=10$ ($m_H = 777.920\text{ GeV}$):
- $\lambda_H = \frac{43911625}{137183048}$, $m_{22}^2 = \frac{1484355790}{154330929}$, $a_1/v = -\frac{32424425}{17147881}$, and choose **$\lambda_S = 6,\; \lambda_{HS} = 7,\; b_3/v = 5$**.
- Exact BFB holds ($\lambda_H, \lambda_S, \lambda_{HS} > 0$), exact 15-channel unitarity holds with conservative rational lower bound $\pi_{\mathrm{lo}} = 314159265/10^8 < \pi$.
- Yet $A_4 = -\frac{1417022588}{43911625} \approx -32.2699 < 0$, violating the naive broken-only criterion.
- With exact rational brackets around the two roots of $g(\sigma) = \lambda_H$ (`ln_out = -271/2000 < ln_in = -169/1250 < 0 < rp_in = 1351/2000 < rp_out = 3379/5000`), independent pure-`Fraction` Sturm sequences certify **0 real roots** for: (i) $Q_1(\sigma)$ (degree 2, chain length 3) on $[-271/2000,\, 3379/5000]$ with $Q_1(0) > 0$; (ii) $P_0(\sigma)$ (degree 4, chain length 5) on $(-\infty,\, -169/1250]$ with $P_0(-2271/2000) > 0$; and (iii) $P_0(\sigma)$ on $[1351/2000,\, +\infty)$ with $P_0(8379/5000) > 0$.
- The resulting trilinear modifier is **$\kappa_\lambda = \frac{1341988683}{643938125} \approx 2.084034$**, exceeding the maximum over the **entire** naive broken-only unitarity region (`1.256532`) by a factor of **`1.6586×`**.

Across the C++17 sweep (`singlet_scanner.cpp` Part A, 38 points, `0/38` false positives on independent 2D $(\phi,\sigma)$ grid checks), Case 2 more than **doubles** the upper $\kappa_\lambda$ bound at small mixing — e.g. at $\kappa_V = 0.980, m_H = 1500\text{ GeV}$: naive `[+0.624, +1.259]` vs exact **`[+0.624, +2.693]`** (`+1.434` gain); at $\kappa_V = 0.990, m_H = 1500\text{ GeV}$: naive `[+0.811, +1.130]` vs exact **`[+0.811, +2.446]`** (`+1.317` gain).

---

## 3. Theorem 3 — Exact Finite-Energy $2 \to 2$ Partial-Wave Unitarity ($s, t, u$ Scalar Exchanges)

Including all $s$-, $t$-, and $u$-channel exchanges of $h$ and $H$, the $J=0$ partial-wave amplitude for elastic $hh \to hh$ scattering is:
$$a_0^{hh\to hh}(s) = \frac{\beta_h}{32\pi}\left[-\lambda_{hhhh} - \frac{\lambda_{hhh}^2}{s - m_h^2} - \frac{\lambda_{hhH}^2}{s - m_H^2} + \frac{2\lambda_{hhh}^2}{s - 4m_h^2}\ln\!\left(1 + \frac{s - 4m_h^2}{m_h^2}\right) + \frac{2\lambda_{hhH}^2}{s - 4m_h^2}\ln\!\left(1 + \frac{s - 4m_h^2}{m_H^2}\right)\right],$$
where $\beta_h = \sqrt{1 - 4m_h^2/s}$ and for the exact rotation convention $h = c\phi + s\sigma, H = -s\phi + c\sigma$ (all signs SymPy-certified in `analytic_theorems.py` and `verify.py`):
$$\lambda_{hhH} = \frac{cs(sv - cw)}{vw}(2m_h^2 + m_H^2), \qquad \lambda_{hHH} = \frac{cs(sw + cv)}{vw}(m_h^2 + 2m_H^2), \qquad \lambda_{HHH} = \frac{3m_H^2}{v}\left(-s^3 + c^3\frac{v}{w}\right).$$
Direct comparison against 80-dps `flint.acb.integral` quadrature across $\sqrt{s} \in [300, 10000]\text{ GeV}$ ($m_H=500\text{ GeV}, s_\theta=0.20, w=2v$) gives **relative error `0e-70` to `0e-78`** (exact within the 80-dps ball).

In the coupled 2-channel $(hh, HH)$ neutral matrix (`singlet_scanner.cpp` Part C, $m_H=600\text{ GeV}, s_\theta=0.25, w=v$, contact limit $|a_0(\infty)| = 0.14173$), finite-energy exchange produces a **52% overshoot** just above the $2m_H$ threshold ($\sqrt{s} = 1300\text{ GeV}$: $|a_0| = 0.21548$, ratio **`1.5204×`**), a destructive dip at $3000\text{ GeV}$ ($0.02371$, `0.1673×`), and clean convergence to `0.9920×` at $50\text{ TeV}$.

---

## 4. Theorem 4 — Unbroken-$\mathbb{Z}_2$ "Nightmare Scenario" 1-Loop Shift & Calculation Audit of `arXiv:1305.5251`

For $N$ degenerate real singlets $\mathcal{L} \supset -\frac{1}{2}\lambda_{HS}|\Phi|^2\sum_{i=1}^N \sigma_i^2$ (or $n_\phi$ complex singlets $-\lambda_\phi |H|^2 \sum |\phi_i|^2$, which equals $2 n_\phi$ real scalars), exact 1-loop Higgs wavefunction renormalization yields, for $m_\phi > m_h/2$ ($\tau \equiv m_h^2/(4m_\phi^2) \in (0, 1)$):
$$\frac{\delta\sigma_{Zh}}{\sigma_{Zh}^{\mathrm{SM}}} = -\frac{N \lambda_{HS}^2 v_{246}^2}{32\pi^2 m_\phi^2} I(\tau) = -\frac{n_\phi \lambda_\phi^2 v_{246}^2}{16\pi^2 m_\phi^2} I(\tau), \qquad I(\tau) = \int_0^1 \frac{x(1-x)\,dx}{1 - 4\tau x(1-x)} = \frac{1}{4\tau}\left(\frac{\arcsin\sqrt{\tau}}{\sqrt{\tau(1-\tau)}} - 1\right).$$
Direct comparison against 80-dps `acb.integral` across $m_\phi \in [65, 1000]\text{ GeV}$ gives relative error **`0e-70` to `0e-78`**. As $m_\phi \gg m_h$, $I(\tau) \to 1/6$, matching the SMEFT Wilson coefficient $c_H = N\lambda_{HS}^2/(192\pi^2)$ (real) and $n_\phi\lambda_\phi^2/(96\pi^2)$ (complex) in $\frac{c_H}{m_\phi^2}\cdot \frac{1}{2}(\partial_\mu |H|^2)^2$.

**Primary-source calculation audit of Craig–Englert–McCullough (`arXiv:1305.5251`, *PRL* 111, 121803, Eqs. 10–14).**
1. **VEV normalization:** Eqs. (11)–(13) are exact specifically in the **$v = v_{\mathrm{EW}}/\sqrt{2} = 174.1036\text{ GeV}$** normalization ($\delta\sigma_{Zh} = -n_\phi |\lambda_\phi|^2 v_{174}^2/(48\pi^2 m_\phi^2) = -n_\phi |\lambda_\phi|^2 v_{246}^2/(96\pi^2 m_\phi^2)$).
2. **Branch-cut discontinuity in Eq. (14):** The printed formula $F(\tau) = \frac{1}{4\sqrt{\tau(\tau-1)}}\ln\!\frac{1-2\tau-2\sqrt{\tau(\tau-1)}}{1-2\tau+2\sqrt{\tau(\tau-1)}}$ evaluated on the principal branch of $\ln$ agrees exactly for $\tau < 1/2$ ($m_\phi > m_h/\sqrt{2} = 88.459\text{ GeV}$, diff `0.0`), but jumps discontinuously by **$+\pi/(2\sqrt{\tau(1-\tau)})$** for $\tau \in (1/2, 1)$ ($m_\phi \in (62.55, 88.46)\text{ GeV}$): at $m_\phi = 80\text{ GeV}$ the jump is **`+3.22248727`** (exact match to predicted `+3.222487271`), flipping the sign of $1+F$; at $m_\phi = 65\text{ GeV}$ it reaches **`+6.00200016`**. The $\arcsin$ form above is manifestly real and smooth on the entire domain $m_\phi > m_h/2$.

For $m_\sigma < m_h/2$, the exact invisible decay width is $\Gamma(h \to \sigma\sigma) = \frac{N \lambda_{HS}^2 v_{246}^2}{32\pi m_h}\sqrt{1 - 4m_\sigma^2/m_h^2}$.

---

## 5. Theorem 5 — 1-Loop $O(N)$ Coleman–Weinberg RGEs, Threshold Matching, and Exact 1-Loop Oblique $(\Delta S, \Delta T, \Delta U)$

### 5.1 Beta Functions & Tree-Level Threshold Matching

From $\beta_V = \frac{1}{32\pi^2}\mathrm{Tr}[\mathcal{M}^4]$ for $O(N)$-symmetric `SM + N` real singlets (derived in SymPy), the scalar 1-loop beta functions in $d/d\ln\mu$ (times $16\pi^2$) are:
$$\beta_{\lambda_H}^{\mathrm{scalar}} = 24\lambda_H^2 + \frac{N}{2}\lambda_{HS}^2, \qquad \beta_{\lambda_{HS}}^{\mathrm{scalar}} = 2\lambda_{HS}\big[6\lambda_H + (N+2)\lambda_S + 2\lambda_{HS}\big], \qquad \beta_{\lambda_S}^{\mathrm{scalar}} = 2(N+8)\lambda_S^2 + 2\lambda_{HS}^2.$$
At $N=1$, dividing by $2$ (for $t = 2\ln(\mu/v)$) matches `arXiv:1501.02234v2` Eqs. (31)–(33) identically. Integrating out a heavy singlet with $\langle\sigma\rangle = w \ne 0$ yields the exact positive tree-level matching shift $\lambda_H^{\mathrm{UV}} = \lambda_H^{\mathrm{SM}}(m_H) + \lambda_{HS}^2/(4\lambda_S)$ (SymPy-verified).

Evolving from PDG 2026 inputs mapped via Buttazzo et al. (`arXiv:1307.3536v4`, Eqs. 55–60) at $\mu_0 = m_t = 172.60\text{ GeV}$ (`g1=0.46285, g2=0.64760, g3=1.16380, yt=0.93321, lamH=0.12597`; RK4 step-halving error **`8.24e-15`**):
- **Pure SM 1-loop baseline** (caveat: 1-loop running with NNLO $\overline{\mathrm{MS}}$ inputs, vs. Buttazzo's 3-loop $\sim 10^{10}\text{ GeV}$): $\log_{10}(\Lambda_I/\mathrm{GeV}) = 8.244$ ($\lambda_H(M_{\mathrm{Pl}}) = -0.03066$), shifting to $7.908 / 8.626$ for $m_t \pm 0.59\text{ GeV}$ and $8.425 / 8.080$ for $\alpha_s \pm 0.0009$.
- **Unbroken-$\mathbb{Z}_2$ $O(N)$ stability-to-$M_{\mathrm{Pl}}$ corridor at $\mu_0 = 500\text{ GeV}$** (`7,200`-point grid):
  - $N=1$: $\lambda_{HS} \in [0.3933,\, 0.5849]$ (`176` pts)
  - $N=2$: $\lambda_{HS} \in [0.2824,\, 0.5345]$ (`260` pts) — lower edge scales cleanly as $\lambda_{HS}^{\min}(1)/\sqrt{N}$!
  - $N=4$: $\lambda_{HS} \in [0.2017,\, 0.4538]$ (`242` pts)
  - $N=8$: $\lambda_{HS} \in [0.1412,\, 0.3630]$ (`164` pts)
- **Broken-$\mathbb{Z}_2$ threshold matching impact** (`1,050`-point grid at $\lambda_S = 0.15$): **`199 / 1,050`** points are stable and perturbative to $M_{\mathrm{Pl}}$ *with* exact tree-level matching vs **`0 / 1,050`** *without* it. Scanning $\lambda_S \in [0.02, 0.50]$, the maximal mixing compatible with $M_{\mathrm{Pl}}$ stability/perturbativity tightens from `0.40` ($m_H=300\text{ GeV}$), `0.26` ($500\text{ GeV}$), `0.21` ($600\text{ GeV}$), `0.17` ($750\text{ GeV}$), `0.12` ($1\text{ TeV}$), `0.08` ($1.5\text{ TeV}$), to `0.06` ($2\text{ TeV}$) — far tighter than Run 2 coupling fits above $500\text{ GeV}$!

### 5.2 Exact 1-Loop Oblique Parameters $(\Delta S, \Delta T, \Delta U)$

For pure `SM + N` real singlets, $\Delta\mathcal{O} = \sum_{a=1}^N U_{1a}^2 [\mathcal{O}_H(m_a) - \mathcal{O}_H(m_h)]$ ($\sum U_{1a}^2 = s^2$). Computing exact UV-finite Feynman-parameter Passarino–Veltman vacuum polarizations in 80-dps `acb.integral` (PDG 2026: $M_Z=91.1879, M_W=80.363, M_H=125.1\text{ GeV}$, $c_W^2 = 0.77667237$):
- Differential large-$m_H$ slopes match Peskin–Takeuchi: $dS/d\ln m_H^2 = +0.02652587$ (vs. $+1/(12\pi) = +0.02652582$) and $dT/d\ln m_H^2 = -0.07684383$ (vs. $-3/(16\pi c_W^2) = -0.07684463$); $U(100\text{ TeV}) = -0.004141$.
- Closed-form textbook $T_H(1000) - T_H(125.1)$ agrees to **`0e-69`**!
- Monotonicity ($S_H' > 0, T_H' < 0$ for all $m_H > m_h$) holds strictly across all tabulated points, proving by Jensen/extremality that any $N$-singlet sector with all $m_a \ge M_*$ obeys $|\Delta S| \ge s^2 S_H(M_*)$ and $|\Delta T| \ge s^2 |T_H(M_*)|$.

---

## 6. Direct Experimental Recast of LHC Run 2 (+ Run 3 Context) & Projected Future Colliders

**Methodological caveat:** Full ATLAS/CMS RooFit workspaces are not published inside the arXiv texts. All mixing bounds below are explicit approximate Gaussian / physical-boundary truncated profile-likelihood recasts ($\sin^2\theta \ge 0$) from the published summary intervals.

### 6.1 Current Published Experimental Bounds

1. **Universal real-singlet mixing ($m_H > m_h/2$, $\mu = \cos^2\theta = 1 - \sin^2\theta$):**
   - **ATLAS Run 2 legacy (`arXiv:2608.07332v1`, CERN-EP-2026-228)**, $\mu = 0.990^{+0.053}_{-0.051}$: $\sin^2\theta \le 0.09389$ (**$|\sin\theta| \le 0.30641$**) one-sided 95% CL ($\Delta\chi^2 = 2.706$); $\sin^2\theta \le 0.10996$ (**$|\sin\theta| \le 0.33160$**) two-sided 95% CL ($\Delta\chi^2 = 3.841$). Table 8 Scenario 2 ($\kappa_V \le 1$) quotes $\kappa_V = 1.00^{+0.00}_{-0.05}$, $B_{\mathrm{inv}} < 12\%$ (exp. 7.6%), $B_{\mathrm{u}} < 18\%$ (exp. 20%); Table 10 quotes $\kappa_\lambda \in [-1.5, 6.5]$ (others fixed) and $[-2.1, 5.9]$ (generic); Eq. (6) quotes $\Gamma_H = 3.6^{+2.1}_{-1.6}\text{ MeV}$.
   - **CMS Run 2 legacy (`arXiv:2207.00043`, *Nature* 607, 60)**, $\mu = 1.002 \pm 0.057$: $\sin^2\theta \le 0.09178$ (**$|\sin\theta| \le 0.30295$**) one-sided 95% CL; $\sin^2\theta \le 0.10974$ (**$|\sin\theta| \le 0.33126$**) two-sided 95% CL; $\mathcal{B}_{\mathrm{Inv.}} < 0.16$, $\mathcal{B}_{\mathrm{Undet.}} < 0.16$, $\Gamma_H = 3.2^{+2.4}_{-1.7}\text{ MeV}$.
   - **Naive uncorrelated inverse-variance illustration** (ignoring correlated signal-theory uncertainties between ATLAS and CMS): $\mu = 0.99545 \pm 0.03842 \implies |\sin\theta| \le 0.26026$ (1-sided) / $0.28256$ (2-sided).
   - **ATLAS + CMS Run 2 HH (`arXiv:2602.23991v2`, PRL `10.1103/27s7-2frt`)**: $-0.71 < \kappa_\lambda < 6.1$ and $0.73 < \kappa_{2V} < 1.3$ (95% CL obs.).
   - **Moriond 2026 Run 2+3 summary (`arXiv:2606.05897v1`, `PC-1988` `settled[1]`)**: CMS $m_H = 125.14 \pm 0.11\text{ (syst)} \pm 0.10\text{ (stat)}\text{ GeV}$ (Run 2 $\gamma\gamma$), $125.07 \pm 0.13\text{ GeV}$ (Run 1+2), $\Gamma_H = 3.9^{+2.7}_{-2.2}\text{ MeV}$ ($WW^*$), $\Gamma_H < 92\text{ MeV}$ (95% CL, $\gamma\gamma$).
2. **PDG 2026 EW oblique exclusion (`rpp2026-rev-standard-model.pdf`, Table 10.8, p. 43: $S = 0.008 \pm 0.071, T = 0.021 \pm 0.055, \rho_{ST} = 0.92$ for $U=0$):**
   - At $\Delta\chi^2 = 3.841$ ($U=0$): $|\sin\theta| \le 0.4771$ ($300\text{ GeV}$), $0.3701$ ($500\text{ GeV}$), $0.3141$ ($800\text{ GeV}$), **`0.2947` ($1000\text{ GeV}$ — overtakes ATLAS $\mu$!)**, `0.2667` ($1.5\text{ TeV}$), `0.2509` ($2\text{ TeV}$), `0.2327` ($3\text{ TeV}$). (Full 3-parameter free-$U$ fit yields even tighter `0.2884` at $1\text{ TeV}$.)
3. **Unbroken-$\mathbb{Z}_2$ invisible portal ($m_S < m_h/2$, using $\Gamma_H^{\mathrm{SM}} \approx 4.10\text{ MeV}$):**
   - From **ATLAS Run 1+2 $H\to\mathrm{inv}$ `arXiv:2301.10731`** ($B_{\mathrm{inv}} < 0.107$, exp. `0.077`): $|\lambda_{HS}| \le 0.01010$ ($m_S=1\text{ GeV}$), `0.01078` ($30\text{ GeV}$), `0.01302` ($50\text{ GeV}$), `0.01899` ($60\text{ GeV}$), `0.02775` ($62\text{ GeV}$). (For $N$ degenerate real singlets, divide by $\sqrt{N}$.)
   - From `ATLAS 2608.07332` ($< 0.12$): `0.01150` at $30\text{ GeV}$. From `CMS 2207.00043` ($< 0.16$): `0.01359` at $30\text{ GeV}$. (CMS Run 1+2 VBF `arXiv:2201.11585` gives $B_{\mathrm{inv}} < 0.18$, exp. `0.10`.)

### 6.2 Projected Future-Collider Sensitivities (`arXiv:2609.18607v1`, NOT Current Bounds)

Per [open challenge #10848](https://github.com/OpenRSI-Foundation/physics-commons/issues/10848), `arXiv:2609.18607v1` (PC-1988 `settled[0]`) documents **projected** future-collider sensitivities rather than updated current global BSM scalar mixing bounds, and explicitly states in Sec. 3.4 that $\mathrm{BR}_{\mathrm{unt}}$ is assumed experimentally unconstrained. Reading strictly as **projections** from Tables 10 & 12:
- **HL-LHC** (projected $\kappa_Z^{(68\%)} > 0.987$, $\mathrm{BR}_{\mathrm{inv}}^{(95\%)} \le 1.9\%$): closes the exact $\kappa_\lambda=1$ $\mathbb{Z}_2$ `RxSM` window ($\kappa_V \le 0.9828$) and pushes $|\lambda_{HS}(30\text{ GeV})| \le 0.00433$.
- **FCC-hh** (projected $\mathrm{BR}_{\mathrm{inv}}^{(95\%)} \le 0.026\%$): pushes $|\lambda_{HS}(30\text{ GeV})| \le 0.000502$ ($21\times$ tighter than ATLAS Run 1+2).
- **LCF 1000 + MuC 10** (Table 12, projected $\kappa_Z^{(68\%)} = 0.13\%$): pushes non-$\mathbb{Z}_2$ ceiling up to $M_* \propto s^{-1}$ into the multi-TeV regime, complementing direct recoil-mass $e^+e^- \to ZS$ searches highlighted in `arXiv:2503.19983v5` Sec. 3.6.2.

---

## 7. Primary-Source Audit Summary (`data/source_audit.json`)

Strictly separated without hardcoded `verified=True`/`confirmed=True` flags:
- **`checked_by_calculation` (5):** `arXiv:1404.2640` ($\kappa_V^{\mathrm{GM}}$), `arXiv:1501.02234v2` (Eqs. 29, 31–33; non-canonical $S = \sigma/\sqrt{2}$ noted), `arXiv:1305.5251` (Eqs. 10–14; $v_{174}$ convention + branch-cut jump $+\pi/(2\sqrt{\tau(1-\tau)})$ below $88.459\text{ GeV}$), `arXiv:1307.3536v4` (Eqs. 55–60), and `PC-1988:#1940+#1958` (side-by-side benchmark comparison).
- **`manual_reading_only` (12):** `arXiv:1204.3369`, `arXiv:2211.11084`, `arXiv:2503.19983v5`, `arXiv:2606.05897v1`, `arXiv:2609.18607v1`, `arXiv:2608.07332v1`, `arXiv:2602.23991v2`, `arXiv:2207.00043`, `arXiv:2301.10731`, `arXiv:2201.11585`, `PDG-2026-EW` (`rpp2026-rev-standard-model.pdf`), and `arXiv:1502.01361`.

---

## 8. Limitations & Open Directions

1. **1-loop RGE truncation:** Part B evolves 1-loop `SM + O(N)` beta functions from Buttazzo et al.'s NNLO $\overline{\mathrm{MS}}$ inputs; full 2-loop singlet + 3-loop SM RGEs shift $\Lambda_I$ upward toward $\sim 10^{10}\text{ GeV}$ and tighten Landau poles slightly at large $N$.
2. **Approximate experimental recast:** Gaussian/truncated profile-likelihood recasts omit correlated STXS shapes, $H\gamma\gamma$ loops, and ATLAS/CMS inter-experiment theory correlations; exact recasts require published RooFit/HistFactory workspaces.
3. **Direct resonance searches omitted:** Heavy scalar searches ($pp \to H \to ZZ/WW/hh$) and dark-matter direct detection (for unbroken $\mathbb{Z}_2$ $S$) further constrain specific regions of $(m_H, |\sin\theta|)$ and $(m_S, |\lambda_{HS}|)$ beyond the universal Higgs-property bounds quantified here.
4. **Open question:** Does adding an $SU(2)_L$ triplet with $\rho_{\mathrm{tree}} = 1$ (Georgi–Machacek) admit a similar lossless $N \to 1$ SDP compression when global minimality and custodial breaking loops are imposed?
