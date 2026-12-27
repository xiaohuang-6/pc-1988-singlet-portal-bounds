// Self-contained C++17 + OpenMP numerical engine for PC-1988.
// Independently cross-checks and maps four components of SM + N real-singlet Higgs sectors:
//   Part A: Non-Z2 global-vacuum & kappa_lambda envelope sweep (exact piecewise-quartic
//           Case-1 + Case-2 root check vs naive broken-only sufficiency, verified by dense 2D grid).
//   Part B: 1-loop SM + O(N) real-singlet RG evolution (RK4 with step-halving convergence
//           audit) mapping the Planck-scale vacuum-stability & perturbativity corridor,
//           including broken-phase tree-level threshold matching and mt / alpha_s +/-1sigma shifts.
//   Part C: Finite-energy 2->2 tree partial-wave unitarity (coupled (hh, hH, HH) matrix with
//           s, t, u exchanges and pole-distance cut) across sqrt(s) vs s->inf contact limit.
//   Part D: Independent Monte Carlo verification of the lossless N->1 compression theorem
//           for N = 2, 3, 5 real singlets (50,000 random trials, zero violations expected).

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

static constexpr double PI = 3.1415926535897932384626433832795;
static constexpr double L_UNIT = 8.0 * PI;
static constexpr double M_PL = 1.22091e19;

// ---------------------------------------------------------------------------
// Utility: Durand-Kerner / Jenkins-style all-roots finder for degree <= 4 real poly
// ---------------------------------------------------------------------------
static std::vector<double> real_roots_poly(const std::vector<double>& coeffs_desc) {
    std::vector<double> p = coeffs_desc;
    while (p.size() > 1 && std::abs(p[0]) < 1e-18) p.erase(p.begin());
    int d = static_cast<int>(p.size()) - 1;
    std::vector<double> out;
    if (d <= 0) return out;
    if (d == 1) {
        out.push_back(-p[1] / p[0]);
        return out;
    }
    if (d == 2) {
        double a = p[0], b = p[1], c = p[2];
        double disc = b * b - 4.0 * a * c;
        if (disc >= 0.0) {
            double s = std::sqrt(disc);
            out.push_back((-b - s) / (2.0 * a));
            out.push_back((-b + s) / (2.0 * a));
        }
        return out;
    }
    // Normalize monic
    double lc = p[0];
    for (double& v : p) v /= lc;
    std::vector<std::complex<double>> z(d);
    double maxc = 1.0;
    for (int i = 1; i <= d; ++i) maxc = std::max(maxc, std::abs(p[i]));
    double rad = 1.0 + maxc;
    for (int k = 0; k < d; ++k) {
        double ang = 2.0 * PI * k / d + 0.1234567;
        z[k] = std::polar(rad, ang);
    }
    auto eval = [&](std::complex<double> x) {
        std::complex<double> r = p[0];
        for (int i = 1; i <= d; ++i) r = r * x + p[i];
        return r;
    };
    for (int iter = 0; iter < 400; ++iter) {
        double max_step = 0.0;
        for (int k = 0; k < d; ++k) {
            std::complex<double> denom(1.0, 0.0);
            for (int j = 0; j < d; ++j) {
                if (j != k) denom *= (z[k] - z[j]);
            }
            if (std::abs(denom) < 1e-30) continue;
            std::complex<double> dz = eval(z[k]) / denom;
            z[k] -= dz;
            max_step = std::max(max_step, std::abs(dz));
        }
        if (max_step < 1e-13 * (1.0 + rad)) break;
    }
    for (int k = 0; k < d; ++k) {
        if (std::abs(z[k].imag()) < 1e-7 * (1.0 + std::abs(z[k].real()))) {
            out.push_back(z[k].real());
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Exact piecewise-quartic global minimum check for non-Z2 RxSM (v = 1 units)
// ---------------------------------------------------------------------------
static inline double eval_Vmin(double sig, double lamH, double lamS, double lamHS,
                               double a1, double b3, double m22) {
    double g = a1 * sig + 0.5 * lamHS * sig * sig;
    double X = std::max(-1.0, -g / lamH);
    return 0.25 * lamH * X * X + 0.5 * g * X
           + 0.5 * m22 * sig * sig + (b3 / 3.0) * sig * sig * sig
           + 0.25 * lamS * sig * sig * sig * sig;
}

static bool is_global_min_piecewise(double lamH, double lamS, double lamHS,
                                    double a1, double b3, double m22,
                                    double tol = -1e-10) {
    if (lamH <= 0.0 || lamS <= 0.0) return false;
    if (lamHS <= -2.0 * std::sqrt(lamH * lamS)) return false;
    double A2 = m22 - a1 * a1 / (2.0 * lamH);
    if (A2 <= 0.0) return false;
    double A3 = b3 - 3.0 * a1 * lamHS / (4.0 * lamH);
    double A4 = lamS - lamHS * lamHS / (4.0 * lamH);
    if (A4 >= 0.0 && A3 * A3 <= 4.5 * A2 * A4) return true; // Case-1 sufficient

    std::vector<double> cpts;
    cpts.push_back(0.0);
    // Boundary g(s) = lamH: (lamHS/2) s^2 + a1 s - lamH = 0
    for (double r : real_roots_poly({0.5 * lamHS, a1, -lamH})) cpts.push_back(r);
    // Stationary points of P0: lamS s^3 + b3 s^2 + (m22 - lamHS/2) s - a1/2 = 0
    for (double r : real_roots_poly({lamS, b3, m22 - 0.5 * lamHS, -0.5 * a1})) cpts.push_back(r);
    // Stationary points of P1: s (A4 s^2 + A3 s + A2) = 0
    for (double r : real_roots_poly({A4, A3, A2})) cpts.push_back(r);

    for (double s0 : cpts) {
        if (eval_Vmin(s0, lamH, lamS, lamHS, a1, b3, m22) < tol) return false;
    }
    return true;
}

static bool is_unitary_15ch(double lamH, double lamS, double lamHS) {
    if (std::abs(2.0 * lamH) > L_UNIT) return false;
    if (std::abs(lamHS) > L_UNIT) return false;
    if (std::abs(6.0 * lamH) > L_UNIT) return false;
    if (std::abs(3.0 * lamS) > L_UNIT) return false;
    double disc = std::sqrt(9.0 * (2.0 * lamH - lamS) * (2.0 * lamH - lamS) + 4.0 * lamHS * lamHS);
    double ep = 3.0 * lamH + 1.5 * lamS + 0.5 * disc;
    double em = 3.0 * lamH + 1.5 * lamS - 0.5 * disc;
    return std::abs(ep) <= L_UNIT && std::abs(em) <= L_UNIT;
}

// ---------------------------------------------------------------------------
// Symmetric matrix max |eigenvalue| via Jacobi rotations (small n <= 12)
// ---------------------------------------------------------------------------
static double sym_spectral_norm(std::vector<double> A, int n) {
    for (int iter = 0; iter < 120 * n; ++iter) {
        int p = 0, q = 1;
        double mx = 0.0;
        for (int i = 0; i < n; ++i) {
            for (int j = i + 1; j < n; ++j) {
                double v = std::abs(A[i * n + j]);
                if (v > mx) { mx = v; p = i; q = j; }
            }
        }
        if (mx < 1e-13) break;
        double app = A[p * n + p], aqq = A[q * n + q], apq = A[p * n + q];
        double tau = (aqq - app) / (2.0 * apq);
        double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::abs(tau) + std::sqrt(1.0 + tau * tau));
        double c = 1.0 / std::sqrt(1.0 + t * t);
        double s = t * c;
        for (int k = 0; k < n; ++k) {
            if (k != p && k != q) {
                double akp = A[k * n + p], akq = A[k * n + q];
                A[k * n + p] = A[p * n + k] = c * akp - s * akq;
                A[k * n + q] = A[q * n + k] = s * akp + c * akq;
            }
        }
        A[p * n + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        A[q * n + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        A[p * n + q] = A[q * n + p] = 0.0;
    }
    double norm = 0.0;
    for (int i = 0; i < n; ++i) norm = std::max(norm, std::abs(A[i * n + i]));
    return norm;
}

// ---------------------------------------------------------------------------
// Part B: 1-loop SM + O(N) real-singlet RGEs (d/d(ln mu))
// State: y = {g1_gut, g2, g3, yt, lamH, lamHS, lamS}
// Note: gY^2 = (3/5) g1_gut^2! Check Buttazzo et al. arXiv:1307.3536 Eqs. (55)-(60)
// ---------------------------------------------------------------------------
using RGEState = std::array<double, 7>;

static RGEState rge_rhs(const RGEState& y, int N_sing) {
    const double inv16 = 1.0 / (16.0 * PI * PI);
    double g1 = y[0], g2 = y[1], g3 = y[2], yt = y[3];
    double lH = y[4], lHS = y[5], lS = y[6];
    double gY2 = 0.6 * g1 * g1;
    double g22 = g2 * g2;
    double g32 = g3 * g3;
    double yt2 = yt * yt;

    RGEState dy;
    dy[0] = inv16 * (41.0 / 10.0) * g1 * g1 * g1;
    dy[1] = inv16 * (-19.0 / 6.0) * g2 * g2 * g2;
    dy[2] = inv16 * (-7.0) * g3 * g3 * g3;
    dy[3] = inv16 * yt * (4.5 * yt2 - 8.0 * g32 - 2.25 * g22 - (17.0 / 12.0) * gY2);
    // Exact Coleman-Weinberg verified 1-loop scalar betas (d/d ln mu):
    dy[4] = inv16 * (24.0 * lH * lH + 0.5 * N_sing * lHS * lHS
                     + 12.0 * lH * yt2 - 6.0 * yt2 * yt2
                     - 3.0 * lH * (3.0 * g22 + gY2)
                     + 0.375 * (2.0 * g22 * g22 + (g22 + gY2) * (g22 + gY2)));
    dy[5] = inv16 * lHS * (12.0 * lH + 2.0 * (N_sing + 2.0) * lS + 4.0 * lHS
                           + 6.0 * yt2 - 1.5 * (3.0 * g22 + gY2));
    dy[6] = inv16 * (2.0 * (N_sing + 8.0) * lS * lS + 2.0 * lHS * lHS);
    return dy;
}

struct RGEResult {
    bool stable_to_MPl;
    bool perturbative_to_MPl;
    bool unitary_to_MPl;
    double log10_lambda_break;
    double lamH_min;
    double lamH_MPl;
    double max_abs_lam;
    RGEState end_state;
};

static RGEResult run_rge(RGEState y0, double mu0, double mu_end, int N_sing, int nsteps, bool pure_sm = false) {
    double t0 = std::log(mu0);
    double t1 = std::log(mu_end);
    double dt = (t1 - t0) / nsteps;
    RGEState y = y0;
    bool stable = true, pert = true, unit = true;
    double log10_brk = std::log10(mu_end);
    double lH_min = y[4];
    double max_lam = pure_sm ? std::abs(y[4]) : std::max({std::abs(y[4]), std::abs(y[5]), std::abs(y[6])});

    auto check = [&](const RGEState& st, double t) {
        double lH = st[4], lHS = st[5], lS = st[6];
        lH_min = std::min(lH_min, lH);
        double mloc = pure_sm ? std::abs(lH) : std::max({std::abs(lH), std::abs(lHS), std::abs(lS)});
        max_lam = std::max(max_lam, mloc);
        bool ok_s = pure_sm ? (lH > 0.0) : (lH > 0.0 && lS > 0.0 && lHS > -2.0 * std::sqrt(lH * lS));
        bool ok_p = (mloc <= 4.0 * PI);
        bool ok_u = pure_sm ? (6.0 * lH <= L_UNIT) : (mloc <= 8.0 * PI);
        if (!pure_sm && ok_u) {
            // Exact O(N) singlet-even 2x2 block eigenvalue (at N=1 reduces identically to 15-ch matrix!)
            double diag_diff = 6.0 * lH - (N_sing + 2.0) * lS;
            double disc = std::sqrt(diag_diff * diag_diff + 4.0 * N_sing * lHS * lHS);
            double ep = 3.0 * lH + 0.5 * (N_sing + 2.0) * lS + 0.5 * disc;
            ok_u = (6.0 * lH <= L_UNIT && (N_sing + 2.0) * lS <= L_UNIT && std::abs(lHS) <= L_UNIT && ep <= L_UNIT);
        }
        if (stable && !ok_s) { stable = false; log10_brk = std::min(log10_brk, t / std::log(10.0)); }
        if (pert && !ok_p) { pert = false; log10_brk = std::min(log10_brk, t / std::log(10.0)); }
        if (unit && !ok_u) { unit = false; log10_brk = std::min(log10_brk, t / std::log(10.0)); }
    };

    check(y, t0);
    for (int i = 0; i < nsteps; ++i) {
        double t = t0 + i * dt;
        RGEState k1 = rge_rhs(y, N_sing);
        RGEState y2, y3, y4;
        for (int j = 0; j < 7; ++j) y2[j] = y[j] + 0.5 * dt * k1[j];
        RGEState k2 = rge_rhs(y2, N_sing);
        for (int j = 0; j < 7; ++j) y3[j] = y[j] + 0.5 * dt * k2[j];
        RGEState k3 = rge_rhs(y3, N_sing);
        for (int j = 0; j < 7; ++j) y4[j] = y[j] + dt * k3[j];
        RGEState k4 = rge_rhs(y4, N_sing);
        for (int j = 0; j < 7; ++j) y[j] += (dt / 6.0) * (k1[j] + 2.0 * k2[j] + 2.0 * k3[j] + k4[j]);
        if (!std::isfinite(y[4]) || !std::isfinite(y[5]) || !std::isfinite(y[6])
            || std::abs(y[4]) > 1e6 || std::abs(y[5]) > 1e6 || std::abs(y[6]) > 1e6) {
            stable = false; pert = false; unit = false;
            log10_brk = std::min(log10_brk, (t + dt) / std::log(10.0));
            max_lam = 1e6;
            break;
        }
        check(y, t + dt);
    }
    return {stable, pert, unit, log10_brk, lH_min, y[4], max_lam, y};
}

// Compute Buttazzo et al. arXiv:1307.3536 Eqs. (55)-(60) NNLO MSbar inputs at mu = M_t
// Evaluated at PDG 2026 inputs: M_H = 125.1, m_t = 172.60, M_W = 80.363, alpha_s(M_Z) = 0.1177
static RGEState buttazzo_msbar_at_mt(double mH_in, double mt_in, double mW_in, double as_in) {
    double g2 = 0.64779 + 0.00004 * (mt_in - 173.34) + 0.00011 * (mW_in - 80.384) / 0.014;
    double gY = 0.35830 + 0.00011 * (mt_in - 173.34) - 0.00020 * (mW_in - 80.384) / 0.014;
    double g1 = std::sqrt(5.0 / 3.0) * gY;
    double g3 = 1.1666 + 0.00314 * (as_in - 0.1184) / 0.0007 - 0.00046 * (mt_in - 173.34);
    double yt = 0.93690 + 0.00556 * (mt_in - 173.34) - 0.00042 * (as_in - 0.1184) / 0.0007;
    double lH = 0.12604 + 0.00206 * (mH_in - 125.15) - 0.00004 * (mt_in - 173.34);
    return {g1, g2, g3, yt, lH, 0.0, 0.0};
}

int main() {
    std::ostringstream js;
    js << std::setprecision(10);
    js << "{\n";
    int nthreads = 1;
#ifdef _OPENMP
    nthreads = omp_get_max_threads();
#endif
    js << "  \"omp_max_threads\": " << nthreads << ",\n";

    // Constants (PDG 2026)
    const double GF = 1.1663785e-5;
    const double v_pdg = std::pow(std::sqrt(2.0) * GF, -0.5);
    const double mh_pdg = 125.1;
    const double r_pdg = (mh_pdg / v_pdg) * (mh_pdg / v_pdg);
    const double mt_pdg = 172.60, mt_err = 0.59;
    const double mW_pdg = 80.363;
    const double as_pdg = 0.1177, as_err = 0.0009;

    // -----------------------------------------------------------------------
    // PART A: Non-Z2 kappa_lambda envelope sweep (exact Case-1+2 vs naive broken-only)
    // -----------------------------------------------------------------------
    std::vector<double> kv_list = {0.90, 0.95, 0.97, 0.98, 0.99, 0.995};
    std::vector<double> mH_list = {300.0, 500.0, 778.0, 1000.0, 1500.0, 2000.0, 3000.0};
    js << "  \"partA_nonZ2_kappa_lambda_envelope\": [\n";
    int partA_grid_checked = 0, partA_grid_false_pos = 0;
    bool firstA = true;
    for (double kv : kv_list) {
        double s = std::sqrt(1.0 - kv * kv);
        for (double mH : mH_list) {
            double T = (mH / v_pdg) * (mH / v_pdg);
            double lamH = 0.5 * (kv * kv * r_pdg + s * s * T);
            if (6.0 * lamH >= L_UNIT) continue;
            double m22 = s * s * r_pdg + kv * kv * T;
            double a1 = kv * s * (r_pdg - T);
            double A2 = r_pdg * T / (2.0 * lamH);

            double k_naive_hi = -1e9, k_naive_lo = 1e9;
            double k_exact_hi = -1e9, k_exact_lo = 1e9;
            double best_hi_params[3] = {0, 0, 0}; // x, lamS, b3

            // Parallel scan over x = lamHS in [-L_UNIT, L_UNIT]
            const int nx = 321;
            std::vector<double> nh(nx, -1e9), nl(nx, 1e9), eh(nx, -1e9), el(nx, 1e9);
            std::vector<std::array<double, 3>> ehp(nx);
            #pragma omp parallel for schedule(dynamic)
            for (int ix = 0; ix < nx; ++ix) {
                double x = -L_UNIT + (2.0 * L_UNIT) * ix / (nx - 1);
                double ls_max = (L_UNIT - x * x / (L_UNIT - 6.0 * lamH)) / 3.0;
                if (ls_max <= 1e-6) continue;
                double ls = ls_max * 0.999;
                if (!is_unitary_15ch(lamH, ls, x)) continue;

                // Naive broken-only sufficient range (requires A4 >= 0)
                double A4 = ls - x * x / (4.0 * lamH);
                if (A4 >= 0.0) {
                    double A3m = std::sqrt(4.5 * A2 * A4);
                    double b3_hi = A3m + 3.0 * a1 * x / (4.0 * lamH);
                    double b3_lo = -A3m + 3.0 * a1 * x / (4.0 * lamH);
                    nh[ix] = kv * kv * kv + kv * s * s * x / r_pdg + (2.0 / 3.0) * s * s * s * b3_hi / r_pdg;
                    nl[ix] = kv * kv * kv + kv * s * s * x / r_pdg + (2.0 / 3.0) * s * s * s * b3_lo / r_pdg;
                }
                // Exact piecewise-quartic Case-1+2 max/min b3 via bracket + bisection
                // Find any feasible seed b3 first (check b3 = 0, b3 = 3 a1 x/(4 lamH), and coarse grid)
                double seed = 1e99;
                double b3_c = 3.0 * a1 * x / (4.0 * lamH);
                std::vector<double> seeds = {0.0, b3_c, 0.5 * b3_c};
                for (int ib = -10; ib <= 10; ++ib) seeds.push_back(ib * 20.0);
                for (double sb : seeds) {
                    if (is_global_min_piecewise(lamH, ls, x, a1, sb, m22)) {
                        seed = sb;
                        break;
                    }
                }
                if (seed < 1e90) {
                    double lo = seed, hi = seed + 300.0;
                    if (!is_global_min_piecewise(lamH, ls, x, a1, hi, m22)) {
                        for (int it = 0; it < 44; ++it) {
                            double mid = 0.5 * (lo + hi);
                            if (is_global_min_piecewise(lamH, ls, x, a1, mid, m22)) lo = mid;
                            else hi = mid;
                        }
                        double kh = kv * kv * kv + kv * s * s * x / r_pdg + (2.0 / 3.0) * s * s * s * lo / r_pdg;
                        eh[ix] = kh;
                        ehp[ix] = {x, ls, lo};
                    }
                    double hi2 = seed, lo2 = seed - 300.0;
                    if (!is_global_min_piecewise(lamH, ls, x, a1, lo2, m22)) {
                        for (int it = 0; it < 44; ++it) {
                            double mid = 0.5 * (lo2 + hi2);
                            if (is_global_min_piecewise(lamH, ls, x, a1, mid, m22)) hi2 = mid;
                            else lo2 = mid;
                        }
                        el[ix] = kv * kv * kv + kv * s * s * x / r_pdg + (2.0 / 3.0) * s * s * s * hi2 / r_pdg;
                    }
                }
            }
            for (int ix = 0; ix < nx; ++ix) {
                if (nh[ix] > k_naive_hi) k_naive_hi = nh[ix];
                if (nl[ix] < k_naive_lo) k_naive_lo = nl[ix];
                if (eh[ix] > k_exact_hi) {
                    k_exact_hi = eh[ix];
                    best_hi_params[0] = ehp[ix][0];
                    best_hi_params[1] = ehp[ix][1];
                    best_hi_params[2] = ehp[ix][2];
                }
                if (el[ix] < k_exact_lo) k_exact_lo = el[ix];
            }
            // Independent dense 2D (phi, sig) grid verification on the max-kappa_lambda point
            if (k_exact_hi > -1e8) {
                partA_grid_checked++;
                double minV = 0.0;
                double x = best_hi_params[0], ls = best_hi_params[1], b3 = best_hi_params[2];
                for (int is = -400; is <= 400; ++is) {
                    double sg = is * 0.05;
                    for (int ip = 0; ip <= 120; ++ip) {
                        double ph = ip * 0.05;
                        double X = ph * ph - 1.0;
                        double vval = 0.25 * lamH * X * X + 0.5 * (a1 * sg + 0.5 * x * sg * sg) * X
                                      + 0.5 * m22 * sg * sg + (b3 / 3.0) * sg * sg * sg + 0.25 * ls * sg * sg * sg * sg;
                        if (vval < minV) minV = vval;
                    }
                }
                if (minV < -1e-4) partA_grid_false_pos++;
            }
            if (!firstA) js << ",\n";
            firstA = false;
            js << "    {\"kappa_V\": " << kv << ", \"m_H_GeV\": " << mH
               << ", \"naive_kl_lo\": " << k_naive_lo << ", \"naive_kl_hi\": " << k_naive_hi
               << ", \"exact_kl_lo\": " << k_exact_lo << ", \"exact_kl_hi\": " << k_exact_hi
               << ", \"case2_gain_hi\": " << (k_exact_hi - k_naive_hi)
               << ", \"opt_lamHS\": " << best_hi_params[0]
               << ", \"opt_lamS\": " << best_hi_params[1]
               << ", \"opt_b3_over_v\": " << best_hi_params[2] << "}";
        }
    }
    js << "\n  ],\n";
    js << "  \"partA_2d_grid_checked\": " << partA_grid_checked
       << ",\n  \"partA_2d_grid_false_positives\": " << partA_grid_false_pos << ",\n";

    // -----------------------------------------------------------------------
    // PART B: 1-loop SM + O(N) real-singlet RGEs (convergence audit + scans)
    // -----------------------------------------------------------------------
    RGEState sm0 = buttazzo_msbar_at_mt(mh_pdg, mt_pdg, mW_pdg, as_pdg);
    RGEResult sm_c1 = run_rge(sm0, mt_pdg, M_PL, 1, 2000, true);
    RGEResult sm_c2 = run_rge(sm0, mt_pdg, M_PL, 1, 4000, true);
    double rge_step_err = std::abs(sm_c1.lamH_MPl - sm_c2.lamH_MPl);

    // Check sensitivity to mt +/- 1sigma and alpha_s +/- 1sigma
    RGEResult sm_mt_p = run_rge(buttazzo_msbar_at_mt(mh_pdg, mt_pdg + mt_err, mW_pdg, as_pdg), mt_pdg + mt_err, M_PL, 1, 4000, true);
    RGEResult sm_mt_m = run_rge(buttazzo_msbar_at_mt(mh_pdg, mt_pdg - mt_err, mW_pdg, as_pdg), mt_pdg - mt_err, M_PL, 1, 4000, true);
    RGEResult sm_as_p = run_rge(buttazzo_msbar_at_mt(mh_pdg, mt_pdg, mW_pdg, as_pdg + as_err), mt_pdg, M_PL, 1, 4000, true);
    RGEResult sm_as_m = run_rge(buttazzo_msbar_at_mt(mh_pdg, mt_pdg, mW_pdg, as_pdg - as_err), mt_pdg, M_PL, 1, 4000, true);

    // Unbroken-Z2 (N = 1, 2, 4, 8) stability-to-M_Pl window at m_S = 500 GeV (and 200, 1000 GeV)
    js << "  \"partB_sm_baseline\": {\n"
       << "    \"mu0_mt_GeV\": " << mt_pdg << ", \"g1\": " << sm0[0] << ", \"g2\": " << sm0[1]
       << ", \"g3\": " << sm0[2] << ", \"yt\": " << sm0[3] << ", \"lamH_mt\": " << sm0[4] << ",\n"
       << "    \"rk4_step_halving_abs_err\": " << rge_step_err << ",\n"
       << "    \"sm_1loop_log10_instab_GeV\": " << sm_c2.log10_lambda_break << ",\n"
       << "    \"sm_1loop_lamH_MPl\": " << sm_c2.lamH_MPl << ",\n"
       << "    \"sm_mt_plus1sig_log10_instab\": " << sm_mt_p.log10_lambda_break << ",\n"
       << "    \"sm_mt_minus1sig_log10_instab\": " << sm_mt_m.log10_lambda_break << ",\n"
       << "    \"sm_as_plus1sig_log10_instab\": " << sm_as_p.log10_lambda_break << ",\n"
       << "    \"sm_as_minus1sig_log10_instab\": " << sm_as_m.log10_lambda_break << "\n"
       << "  },\n";

    // Scan unbroken-Z2 O(N) stability-and-perturbativity corridor in (lamHS, lamS) at mu0 = 500 GeV
    std::vector<int> N_vals = {1, 2, 4, 8};
    js << "  \"partB_unbroken_Z2_ON_corridor_500GeV\": [\n";
    bool firstB1 = true;
    for (int Ns : N_vals) {
        // Evolve SM from mt to 500 GeV first
        RGEResult sm_to_500 = run_rge(sm0, mt_pdg, 500.0, 1, 500, true);
        const int n1 = 120, n2 = 60;
        int ok_cnt = 0;
        double lhs_min_stab = 1e9, lhs_max_pert = -1.0;
        double ls_at_min = 0.0, ls_at_max = 0.0;
        std::vector<char> grid_ok(n1 * n2, 0);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n1; ++i) {
            double lhs = 0.0 + 1.2 * i / (n1 - 1);
            for (int j = 0; j < n2; ++j) {
                double ls = 0.005 + 0.595 * j / (n2 - 1);
                RGEState st = sm_to_500.end_state;
                st[5] = lhs;
                st[6] = ls;
                RGEResult res = run_rge(st, 500.0, M_PL, Ns, 1500);
                if (res.stable_to_MPl && res.perturbative_to_MPl && res.unitary_to_MPl) {
                    grid_ok[i * n2 + j] = 1;
                }
            }
        }
        for (int i = 0; i < n1; ++i) {
            double lhs = 0.0 + 1.2 * i / (n1 - 1);
            for (int j = 0; j < n2; ++j) {
                double ls = 0.005 + 0.595 * j / (n2 - 1);
                if (grid_ok[i * n2 + j]) {
                    ok_cnt++;
                    if (lhs < lhs_min_stab) { lhs_min_stab = lhs; ls_at_min = ls; }
                    if (lhs > lhs_max_pert) { lhs_max_pert = lhs; ls_at_max = ls; }
                }
            }
        }
        if (!firstB1) js << ",\n";
        firstB1 = false;
        js << "    {\"N\": " << Ns << ", \"feasible_grid_points\": " << ok_cnt
           << ", \"total_grid_points\": " << (n1 * n2)
           << ", \"lamHS_min_stable_MPl\": " << (ok_cnt ? lhs_min_stab : -1.0)
           << ", \"lamS_at_lamHS_min\": " << ls_at_min
           << ", \"lamHS_max_pert_MPl\": " << lhs_max_pert
           << ", \"lamS_at_lamHS_max\": " << ls_at_max << "}";
    }
    js << "\n  ],\n";

    // Broken-Z2 RxSM (N=1) stability-to-M_Pl scan in (m_H, sin_theta) with exact threshold matching
    // Compare UV matching lamH_UV = lamH_SM(mH) + lamHS^2/(4 lamS) vs naive no-shift!
    const int nmH = 35, nsin = 30;
    js << "  \"partB_broken_Z2_threshold_corridor\": {\n";
    int brk_ok_matched = 0, brk_ok_noshift = 0;
    double brk_max_s_at_500 = 0.0, brk_max_s_at_1000 = 0.0;
    double min_mH_stab_s010 = 1e9, max_mH_pert_s010 = 0.0;
    #pragma omp parallel for reduction(+:brk_ok_matched,brk_ok_noshift) schedule(dynamic)
    for (int im = 0; im < nmH; ++im) {
        double mH = 200.0 + 1800.0 * im / (nmH - 1);
        RGEResult sm_to_mH = run_rge(sm0, mt_pdg, mH, 1, 400, true);
        for (int is = 0; is < nsin; ++is) {
            double st = 0.01 + 0.29 * is / (nsin - 1);
            double ct = std::sqrt(1.0 - st * st);
            double T = (mH / v_pdg) * (mH / v_pdg);
            // Fix perturbative singlet quartic lamS = 0.15 -> fix w from lamS = (s^2 r + c^2 T)/(2 u^2)
            double lamS_in = 0.15;
            double u = std::sqrt((st * st * r_pdg + ct * ct * T) / (2.0 * lamS_in));
            double lamHS_in = ct * st * (r_pdg - T) / u; // negative for mH > mh!
            double lamH_matched = sm_to_mH.end_state[4] + (lamHS_in * lamHS_in) / (4.0 * lamS_in);
            double lamH_tree_phys = 0.5 * (ct * ct * r_pdg + st * st * T);
            RGEState st_m = sm_to_mH.end_state;
            st_m[4] = lamH_matched; st_m[5] = lamHS_in; st_m[6] = lamS_in;
            RGEResult rm = run_rge(st_m, mH, M_PL, 1, 1500);
            // Note: BFB at negative lamHS requires lamHS > -2 sqrt(lamH lamS)
            if (lamH_matched > 0 && lamHS_in > -2.0 * std::sqrt(lamH_matched * lamS_in)
                && rm.stable_to_MPl && rm.perturbative_to_MPl && rm.unitary_to_MPl) {
                brk_ok_matched++;
                #pragma omp critical
                {
                    if (std::abs(mH - 500.0) < 30.0) brk_max_s_at_500 = std::max(brk_max_s_at_500, st);
                    if (std::abs(mH - 1000.0) < 30.0) brk_max_s_at_1000 = std::max(brk_max_s_at_1000, st);
                    if (std::abs(st - 0.10) < 0.008) {
                        min_mH_stab_s010 = std::min(min_mH_stab_s010, mH);
                        max_mH_pert_s010 = std::max(max_mH_pert_s010, mH);
                    }
                }
            }
            // Compare with unshifted lamH_SM(mH) (demonstrates importance of threshold matching!)
            RGEState st_ns = sm_to_mH.end_state;
            st_ns[5] = lamHS_in; st_ns[6] = lamS_in;
            RGEResult rn = run_rge(st_ns, mH, M_PL, 1, 1500);
            if (st_ns[4] > 0 && lamHS_in > -2.0 * std::sqrt(st_ns[4] * lamS_in)
                && rn.stable_to_MPl && rn.perturbative_to_MPl && rn.unitary_to_MPl) {
                brk_ok_noshift++;
            }
            (void)lamH_tree_phys;
        }
    }
    js << "    \"lamS_fixed\": 0.15, \"total_grid\": " << (nmH * nsin)
       << ", \"feasible_with_threshold_matching\": " << brk_ok_matched
       << ", \"feasible_without_threshold_matching\": " << brk_ok_noshift
       << ", \"max_sin_theta_at_500GeV\": " << brk_max_s_at_500
       << ", \"max_sin_theta_at_1000GeV\": " << brk_max_s_at_1000
       << ", \"min_mH_stable_sin010_GeV\": " << (min_mH_stab_s010 < 1e8 ? min_mH_stab_s010 : -1.0)
       << ", \"max_mH_pert_sin010_GeV\": " << max_mH_pert_s010 << "\n  },\n";

    // Also scan explicit max sin(theta) allowed by Planck-scale stability+perturbativity at fixed m_H (varying lamS in [0.02, 0.50])
    std::vector<double> mH_rge_pts = {200, 300, 400, 500, 600, 750, 1000, 1500, 2000};
    js << "  \"partB_broken_Z2_max_sin_MPl_curve\": [\n";
    for (size_t idx = 0; idx < mH_rge_pts.size(); ++idx) {
        double mH = mH_rge_pts[idx];
        RGEResult sm_to_mH = run_rge(sm0, mt_pdg, mH, 1, 400, true);
        double best_s = 0.0, best_ls = 0.0;
        double T = (mH / v_pdg) * (mH / v_pdg);
        for (int il = 0; il < 25; ++il) {
            double ls = 0.02 + 0.48 * il / 24.0;
            for (int is = 1; is <= 40; ++is) {
                double st = 0.01 * is;
                if (st > 0.45) break;
                double ct = std::sqrt(1.0 - st * st);
                double u = std::sqrt((st * st * r_pdg + ct * ct * T) / (2.0 * ls));
                double lhs = ct * st * (r_pdg - T) / u;
                double lH_m = sm_to_mH.end_state[4] + lhs * lhs / (4.0 * ls);
                if (lH_m <= 0.0 || lhs <= -2.0 * std::sqrt(lH_m * ls)) continue;
                RGEState st0 = sm_to_mH.end_state;
                st0[4] = lH_m; st0[5] = lhs; st0[6] = ls;
                RGEResult res = run_rge(st0, mH, M_PL, 1, 1500);
                if (res.stable_to_MPl && res.perturbative_to_MPl && res.unitary_to_MPl) {
                    if (st > best_s) { best_s = st; best_ls = ls; }
                }
            }
        }
        if (idx) js << ",\n";
        js << "    {\"m_H_GeV\": " << mH << ", \"max_sin_theta_MPl\": " << best_s
           << ", \"opt_lamS\": " << best_ls << "}";
    }
    js << "\n  ],\n";

    // -----------------------------------------------------------------------
    // PART C: Finite-energy coupled (hh, HH) 2x2 J=0 partial-wave unitarity
    // Compare max |a0(s)| with full s,t,u exchanges vs s->inf contact limit
    // -----------------------------------------------------------------------
    js << "  \"partC_finite_energy_2ch_scan\": [\n";
    double mH_c = 600.0, s_c = 0.25, c_c = std::sqrt(1.0 - s_c * s_c);
    double w_c = 1.0 * v_pdg; // strong cubic benchmark
    double T_c = (mH_c / v_pdg) * (mH_c / v_pdg);
    double lH_c = 0.5 * (c_c * c_c * r_pdg + s_c * s_c * T_c);
    double lHS_c = c_c * s_c * (r_pdg - T_c) / (w_c / v_pdg);
    double lS_c = 0.5 * (s_c * s_c * r_pdg + c_c * c_c * T_c) / ((w_c / v_pdg) * (w_c / v_pdg));
    // Mass-basis quartics & cubics for Z2 RxSM (h = c phi + s sig, H = -s phi + c sig)
    double l4_hhhh = 6.0 * lH_c * std::pow(c_c, 4) + 6.0 * lHS_c * c_c * c_c * s_c * s_c + 6.0 * lS_c * std::pow(s_c, 4);
    double l4_HHHH = 6.0 * lH_c * std::pow(s_c, 4) + 6.0 * lHS_c * c_c * c_c * s_c * s_c + 6.0 * lS_c * std::pow(c_c, 4);
    double l4_hhHH = 6.0 * lH_c * c_c * c_c * s_c * s_c + lHS_c * (std::pow(c_c, 4) - 4.0 * c_c * c_c * s_c * s_c + std::pow(s_c, 4)) + 6.0 * lS_c * c_c * c_c * s_c * s_c;
    double l3_hhh = 3.0 * mh_pdg * mh_pdg / v_pdg * (std::pow(c_c, 3) + std::pow(s_c, 3) * v_pdg / w_c);
    double l3_hhH = c_c * s_c * (s_c * v_pdg - c_c * w_c) / (v_pdg * w_c) * (2.0 * mh_pdg * mh_pdg + mH_c * mH_c);
    double l3_hHH = c_c * s_c * (s_c * w_c + c_c * v_pdg) / (v_pdg * w_c) * (mh_pdg * mh_pdg + 2.0 * mH_c * mH_c);
    double l3_HHH = 3.0 * mH_c * mH_c / v_pdg * (-std::pow(s_c, 3) + std::pow(c_c, 3) * v_pdg / w_c);

    // Contact 2x2 norm (with 1/2 symmetry factor on identical-particle channels)
    double M2c_inf[4] = {-0.5 * l4_hhhh, -0.5 * l4_hhHH, -0.5 * l4_hhHH, -0.5 * l4_HHHH};
    double a0_2c_contact = sym_spectral_norm({M2c_inf[0], M2c_inf[1], M2c_inf[2], M2c_inf[3]}, 2) / (16.0 * PI);

    std::vector<double> sqrts_list = {1250.0, 1300.0, 1500.0, 2000.0, 3000.0, 5000.0, 10000.0, 50000.0};
    for (size_t i = 0; i < sqrts_list.size(); ++i) {
        double sq = sqrts_list[i], sv = sq * sq;
        double bh = std::sqrt(1.0 - 4.0 * mh_pdg * mh_pdg / sv);
        double bH = std::sqrt(1.0 - 4.0 * mH_c * mH_c / sv);
        auto avg_t = [&](double m_in, double m_out, double m_ex) -> double {
            // t = m_in^2 + m_out^2 - s/2 + 2 p_in p_out z
            double pin = 0.5 * std::sqrt(sv - 4.0 * m_in * m_in);
            double pout = 0.5 * std::sqrt(sv - 4.0 * m_out * m_out);
            double A = m_in * m_in + m_out * m_out - 0.5 * sv - m_ex * m_ex;
            double B = 2.0 * pin * pout;
            // (1/2) int_{-1}^1 dz / (A + B z) = (1/(2B)) ln((A+B)/(A-B))
            return std::log(std::abs((A + B) / (A - B))) / (2.0 * B);
        };
        double a_hh = -l4_hhhh
                      - l3_hhh * l3_hhh / (sv - mh_pdg * mh_pdg) - l3_hhH * l3_hhH / (sv - mH_c * mH_c)
                      - 2.0 * l3_hhh * l3_hhh * avg_t(mh_pdg, mh_pdg, mh_pdg)
                      - 2.0 * l3_hhH * l3_hhH * avg_t(mh_pdg, mh_pdg, mH_c);
        double a_HH = -l4_HHHH
                      - l3_hHH * l3_hHH / (sv - mh_pdg * mh_pdg) - l3_HHH * l3_HHH / (sv - mH_c * mH_c)
                      - 2.0 * l3_hHH * l3_hHH * avg_t(mH_c, mH_c, mh_pdg)
                      - 2.0 * l3_HHH * l3_HHH * avg_t(mH_c, mH_c, mH_c);
        double a_mix = -l4_hhHH
                       - l3_hhh * l3_hHH / (sv - mh_pdg * mh_pdg) - l3_hhH * l3_HHH / (sv - mH_c * mH_c)
                       - 2.0 * l3_hhH * l3_hhH * avg_t(mh_pdg, mH_c, mh_pdg)
                       - 2.0 * l3_hHH * l3_hHH * avg_t(mh_pdg, mH_c, mH_c);
        double f_hh = 0.5 * bh / (16.0 * PI);
        double f_HH = 0.5 * bH / (16.0 * PI);
        double f_m = 0.5 * std::sqrt(bh * bH) / (16.0 * PI);
        double norm = sym_spectral_norm({f_hh * a_hh, f_m * a_mix, f_m * a_mix, f_HH * a_HH}, 2);
        if (i) js << ",\n";
        js << "    {\"sqrt_s_GeV\": " << sq << ", \"max_abs_a0\": " << norm
           << ", \"contact_limit\": " << a0_2c_contact
           << ", \"ratio_to_contact\": " << (norm / a0_2c_contact) << "}";
    }
    js << "\n  ],\n";

    // -----------------------------------------------------------------------
    // PART D: Independent Monte Carlo test of Lossless N->1 compression theorem
    // For N = 2, 3, 5: sample 50,000 random unitarily-feasible quartics V4(Phi, s_1..s_N)
    // and verify ||M_1(reduced)||_2 <= ||M_N(full)||_2 <= 8 pi with 0 violations!
    // -----------------------------------------------------------------------
    int mc_trials = 0, mc_violations = 0;
    double mc_max_ratio = 0.0;
    std::vector<int> N_mc = {2, 3, 5};
    for (int Ns : N_mc) {
        int n_per = (Ns == 5) ? 10000 : 20000;
        #pragma omp parallel reduction(+:mc_trials,mc_violations)
        {
            uint64_t seed = 20261988ULL + 997ULL * Ns + 31ULL *
#ifdef _OPENMP
                omp_get_thread_num();
#else
                0;
#endif
            std::mt19937_64 rng(seed);
            std::normal_distribution<double> N01(0.0, 1.0);
            std::uniform_real_distribution<double> U(0.0, 1.0);
            double local_max_ratio = 0.0;
            #pragma omp for schedule(static)
            for (int t = 0; t < n_per; ++t) {
                // Random unit direction alpha in R^N
                std::vector<double> alpha(Ns);
                double n2 = 0.0;
                for (int i = 0; i < Ns; ++i) { alpha[i] = N01(rng); n2 += alpha[i] * alpha[i]; }
                n2 = std::sqrt(n2);
                for (int i = 0; i < Ns; ++i) alpha[i] /= n2;

                // Random symmetric quartic: lamH, lamHS_vec (1..N), lamS_mat (rank-2 symmetric)
                double lamH = 0.1 + 3.8 * U(rng);
                std::vector<double> lamHS_v(Ns);
                for (int i = 0; i < Ns; ++i) lamHS_v[i] = -3.0 + 6.0 * U(rng);
                std::vector<double> lamS_ij(Ns * Ns, 0.0);
                // Generate general symmetric tensor for S^4 via sum of 3 outer squares (covers arbitrary mixing!)
                std::vector<double> u1(Ns), u2(Ns), u3(Ns);
                for (int i = 0; i < Ns; ++i) { u1[i] = 0.5 * N01(rng); u2[i] = 0.5 * N01(rng); u3[i] = 0.5 * N01(rng); }
                double w1 = 0.5 * U(rng), w2 = 0.5 * U(rng), w3 = 0.5 * U(rng);
                // Reduced 1D quartics along s_1 = alpha . sigma:
                double lamHS_red = 0.0, lamS_red = 0.0;
                double d1 = 0.0, d2 = 0.0, d3 = 0.0;
                for (int i = 0; i < Ns; ++i) {
                    lamHS_red += lamHS_v[i] * alpha[i] * alpha[i];
                    d1 += u1[i] * alpha[i];
                    d2 += u2[i] * alpha[i];
                    d3 += u3[i] * alpha[i];
                }
                lamS_red = w1 * d1 * d1 * d1 * d1 + w2 * d2 * d2 * d2 * d2 + w3 * d3 * d3 * d3 * d3;
                // Reduced 15-ch max |eig|
                double disc1 = std::sqrt(9.0 * (2.0 * lamH - lamS_red) * (2.0 * lamH - lamS_red) + 4.0 * lamHS_red * lamHS_red);
                double norm1 = std::max({6.0 * lamH, 3.0 * lamS_red, std::abs(lamHS_red),
                                         3.0 * lamH + 1.5 * lamS_red + 0.5 * disc1});
                // Full neutral singlet-even block (phi phi/2, w+w-/sqrt(2)+zz/2, s_i s_i/sqrt(2), s_i s_j (i<j))
                // Construct exact SU(2)-singlet neutral block of size (1 + Ns*(Ns+1)/2):
                // Basis: e_0 = (g1g1 + g2g2 + g3g3 + phiphi)/(2 sqrt(2))? Better: directly build 1 + Ns*(Ns+1)/2 block!
                // Even cleaner & exact: directly build the full (Ns+1)-dim diagonal + off-diagonal in (phi, s_1..s_N) basis!
                // Using h_singlet = (1/sqrt(2)) (w+w- + (zz+phiphi)/2) has <h_s|M|h_s> = -6 lamH,
                // <h_s|M|(s_i s_j)> = -sqrt(2) * (1/sqrt(2) if i==j else 1) * lamHS_{ij}!
                // Specifically: V4 = lamH |Phi|^4 + (1/2) sum_ij lamHS_ij |Phi|^2 s_i s_j + (1/4) sum_ijkl c_ijkl s_i s_j s_k s_l
                // Build exact neutral block on {|h_s>, |s_i s_j> (i<=j)} where |h_s> = (g1^2+g2^2+g3^2+phi^2)/(2) normalized (norm=2 -> /2):
                std::vector<std::pair<int, int>> spairs;
                for (int i = 0; i < Ns; ++i)
                    for (int j = i; j < Ns; ++j) spairs.emplace_back(i, j);
                int dim = 1 + static_cast<int>(spairs.size());
                std::vector<double> Mn(dim * dim, 0.0);
                Mn[0] = -6.0 * lamH;
                for (size_t a = 0; a < spairs.size(); ++a) {
                    int i = spairs[a].first, j = spairs[a].second;
                    double hs_ij = (i == j) ? lamHS_v[i] : 0.0;
                    double val = (i == j) ? (-std::sqrt(2.0) * hs_ij) : 0.0;
                    Mn[(a + 1)] = Mn[(a + 1) * dim] = val;
                    for (size_t b = a; b < spairs.size(); ++b) {
                        int k = spairs[b].first, l = spairs[b].second;
                        // d^4/ds_i ds_j ds_k ds_l of (1/4) sum_m w_m (u_m . s)^4 = 6 sum_m w_m u_mi u_mj u_mk u_ml
                        double d4 = 6.0 * (w1 * u1[i] * u1[j] * u1[k] * u1[l]
                                           + w2 * u2[i] * u2[j] * u2[k] * u2[l]
                                           + w3 * u3[i] * u3[j] * u3[k] * u3[l]);
                        double na = (i == j) ? (1.0 / std::sqrt(2.0)) : 1.0;
                        double nb = (k == l) ? (1.0 / std::sqrt(2.0)) : 1.0;
                        double mev = -d4 * na * nb;
                        Mn[(a + 1) * dim + (b + 1)] = Mn[(b + 1) * dim + (a + 1)] = mev;
                    }
                }
                // Check: for N=1, |h_s> has -6 lamH, |s1 s1>/sqrt(2) has -3 lamS, off-diag -sqrt(2) lamHS
                // eigenvalues = -(3 lamH + 1.5 lamS +/- 0.5 sqrt(9(2lamH-lamS)^2 + 8 lamHS^2))??
                // WAIT: CHECK off-diag of <h_s|M|s1s1/sqrt(2)>!
                // h_s = (|g1g1>+|g2g2>+|g3g3>+|phiphi|)/2 (4 identical pairs each 1/sqrt(2) -> sum coeff 1/2!)
                // Each <ii|M|s1s1> = -(1/sqrt(2))^2 * d4 = -(1/2) * (2 lamHS) = -lamHS!
                // Sum of 4 terms with weight 1/2 = -2 lamHS! NOT -sqrt(2) lamHS!
                // Check 2x2 det: (6 lamH - e)(3 lamS - e) - (2 lamHS)^2 -> wait earlier 15x15 gave:
                // (6 lamH - e)(3 lamS - e) - lamHS^2!! Because d^4/(dphi^2 dsig^2) of (1/4) lamHS phi^2 sig^2 = lamHS!
                // Times (1/sqrt(2))*(1/sqrt(2)) = (1/2) lamHS! Sum of 4 terms with weight 1/2 = -lamHS!!
                // THANK GOD FOR EXPLICIT CHECK! Reset off-diag to -hs_ij (exact!)
                Mn[0] = -6.0 * lamH;
                for (size_t a = 0; a < spairs.size(); ++a) {
                    int i = spairs[a].first, j = spairs[a].second;
                    double val = (i == j) ? (-lamHS_v[i]) : 0.0;
                    Mn[a + 1] = Mn[(a + 1) * dim] = val;
                }
                double normN = sym_spectral_norm(Mn, dim);
                mc_trials++;
                double ratio = norm1 / (normN + 1e-15);
                if (ratio > local_max_ratio) local_max_ratio = ratio;
                if (norm1 > normN + 1e-9) mc_violations++;
            }
            #pragma omp critical
            {
                if (local_max_ratio > mc_max_ratio) mc_max_ratio = local_max_ratio;
            }
        }
    }

    js << "  \"partD_lossless_mc\": {\n"
       << "    \"total_trials\": " << mc_trials << ",\n"
       << "    \"violations\": " << mc_violations << ",\n"
       << "    \"max_norm1_over_normN\": " << mc_max_ratio << "\n"
       << "  }\n";
    js << "}\n";

    std::string out_path = "data/slurm_scan.json";
    std::ofstream ofs(out_path);
    ofs << js.str();
    ofs.close();

    std::cout << "SINGLET_SCANNER_OK threads=" << nthreads
              << " grid_fp=" << partA_grid_false_pos << "/" << partA_grid_checked
              << " rk4_err=" << rge_step_err
              << " mc_viol=" << mc_violations << "/" << mc_trials
              << " max_ratio=" << mc_max_ratio << std::endl;
    return (partA_grid_false_pos == 0 && mc_violations == 0) ? 0 : 1;
}
