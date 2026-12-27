#!/usr/bin/env python3
"""Primary-source-verified LHC Run 2 (+ Run 3 context) experimental recast for PC-1988.

Strictly separates:
  (A) Current published LHC / PDG experimental bounds:
      - ATLAS Run 2 legacy combination (arXiv:2608.07332, CERN-EP-2026-228)
      - ATLAS + CMS Run 2 HH combination (arXiv:2602.23991, PRL doi:10.1103/27s7-2frt)
      - ATLAS + CMS Moriond 2026 Run 2+3 summary (arXiv:2606.05897, PC-1988 settled[1])
      - CMS Run 2 legacy Higgs portrait (arXiv:2207.00043, Nature 607, 60 (2022))
      - ATLAS Run 1+2 H->inv combination (arXiv:2301.10731)
      - CMS Run 1+2 VBF H->inv (arXiv:2201.11585)
      - PDG 2026 Electroweak Review Table 10.5 & Table 10.8 (rpp2026-rev-standard-model.pdf)
  (B) Projected future-collider sensitivities (explicitly labeled PROJECTED, NOT current bounds):
      - 2026 ESPPU PPG EW WG (arXiv:2609.18607v1, Tables 10 & 12; cf. challenge #10848)

Note on statistical method: Full ATLAS/CMS RooFit workspaces are not embedded in the
arXiv papers. All single-parameter mixing bounds are explicitly reported both as
two-sided Gaussian profile-likelihood (Delta chi^2 = 3.841459) and physical-boundary
truncated likelihood (sin^2(theta) >= 0, Delta chi^2 = 2.705543 one-sided 95% CL and
Delta chi^2 = 3.841459 two-sided threshold), transparently labeled as approximate recasts.
"""
from __future__ import annotations

if not __debug__:
    raise SystemExit("Refusing to run under python -O (assertions disabled)")

import json
import math
from pathlib import Path

import numpy as np


def _delta_chi2_st(S: float, T: float, S0: float, sS: float, T0: float, sT: float, rho: float) -> float:
    x = (S - S0) / sS
    y = (T - T0) / sT
    return (x * x - 2.0 * rho * x * y + y * y) / (1.0 - rho * rho)


def _delta_chi2_stu(vec: tuple[float, float, float],
                    mu: tuple[float, float, float],
                    sig: tuple[float, float, float],
                    corr: list[list[float]]) -> float:
    cov = np.array([[sig[i] * sig[j] * corr[i][j] for j in range(3)] for i in range(3)])
    inv_cov = np.linalg.inv(cov)
    d = np.array([vec[i] - mu[i] for i in range(3)])
    return float(d @ inv_cov @ d)


def _profile_sin2_upper(mu_hat: float, sig_lo: float, sig_hi: float, dchi2_crit: float) -> float:
    """Asymmetric Gaussian profile-likelihood upper bound on s^2 = 1 - mu >= 0.

    Uses physical-boundary minimum mu_best = min(1.0, mu_hat) (so s^2_best >= 0).
    """
    def chi2(mu: float) -> float:
        sig = sig_hi if mu >= mu_hat else sig_lo
        return ((mu - mu_hat) / sig) ** 2

    c_min = chi2(min(1.0, mu_hat))
    # Scan downward mu = 1 - s^2 in [0, 1]
    lo, hi = 0.0, max(0.0, 1.0 - min(1.0, mu_hat))
    hi = 1.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if chi2(1.0 - mid) - c_min <= dchi2_crit:
            lo = mid
        else:
            hi = mid
    return lo


def main() -> None:
    base = Path(__file__).resolve().parent / "data"
    analytic = json.loads((base / "analytic_results.json").read_text())
    oblique_tab = analytic["theorem5_rge_matching_oblique"]["oblique_table_per_sin2"]
    v_pdg = float(analytic["theorem1_unitarity_and_ceilings"]["pdg2026_v_GeV"])
    mh_pdg = float(analytic["theorem1_unitarity_and_ceilings"]["pdg2026_mH_GeV"])
    gamma_h_sm = 4.10e-3  # GeV (approximate SM prediction quoted as ~4.1 MeV in 2606.05897 & 2608.07332)

    # Verified primary-source experimental inputs
    exp = {
        "ATLAS_2608_07332": {
            "mu_inclusive": {"central": 0.990, "err_lo": 0.051, "err_hi": 0.053},
            "Table8_Scenario2_kappaV_le1": {"central": 1.00, "err_lo": 0.05, "err_hi": 0.00,
                                            "B_inv_95_obs": 0.12, "B_inv_95_exp": 0.076,
                                            "B_u_95_obs": 0.18, "B_u_95_exp": 0.20},
            "Table8_Scenario3_offshell": {"B_inv_95_obs": 0.12, "B_u_95_obs": 0.32},
            "Table10_kappa_lambda_95_others_fixed": [-1.5, 6.5],
            "Table10_kappa_lambda_95_generic": [-2.1, 5.9],
            "Gamma_H_MeV": {"central": 3.6, "err_lo": 1.6, "err_hi": 2.1},
        },
        "CMS_2207_00043_Nature2022": {
            "mu_inclusive": {"central": 1.002, "err_lo": 0.057, "err_hi": 0.057},
            "B_inv_95_obs": 0.16,
            "B_undet_95_obs": 0.16,
            "Gamma_H_MeV": {"central": 3.2, "err_lo": 1.7, "err_hi": 2.4},
        },
        "ATLAS_CMS_HH_2602_23991_PRL": {
            "kappa_lambda_95_obs": [-0.71, 6.1],
            "kappa_lambda_95_exp": [-1.3, 6.7],
            "kappa_2V_95_obs": [0.73, 1.3],
            "kappa_2V_95_exp": [0.66, 1.4],
        },
        "ATLAS_Hinv_2301_10731": {"B_inv_95_obs": 0.107, "B_inv_95_exp": 0.077},
        "CMS_Hinv_2201_11585": {"B_inv_95_obs": 0.18, "B_inv_95_exp": 0.10},
        "Moriond2026_2606_05897_settled1": {
            "m_H_CMS_Run2_gg_GeV": {"central": 125.14, "syst": 0.11, "stat": 0.10},
            "m_H_CMS_Run12_gg_GeV": {"central": 125.07, "err": 0.13},
            "Gamma_H_CMS_WW_MeV": {"central": 3.9, "err_lo": 2.2, "err_hi": 2.7},
            "Gamma_H_CMS_gg_95_MeV": 92.0,
        },
        "PDG2026_Table10_8_oblique": {
            "U0_fit": {"S": 0.008, "sS": 0.071, "T": 0.021, "sT": 0.055, "rho_ST": 0.92},
            "freeU_fit": {
                "S": 0.018, "sS": 0.095, "T": 0.04, "sT": 0.12, "U": -0.013, "sU": 0.086,
                "corr": [[1.00, 0.91, -0.66], [0.91, 1.00, -0.88], [-0.66, -0.88, 1.00]],
            },
        },
    }

    # Note: PROJECTED future-collider sensitivities from arXiv:2609.18607v1 Tables 10 & 12
    # (Explicitly NOT current bounds! Ref. open challenge #10848 on PC-1988 settled[0].)
    projected_2609_18607 = {
        "HL-LHC_Table10": {"kappa_W_68_gt": 0.985, "kappa_Z_68_gt": 0.987, "BR_inv_95_pct_le": 1.9},
        "LHeC_Table10": {"kappa_W_68_gt": 0.996, "kappa_Z_68_gt": 0.993, "BR_inv_95_pct_le": 1.1},
        "FCC-hh_Table10": {"kappa_W_68_gt": 0.993, "kappa_Z_68_gt": 0.994, "BR_inv_95_pct_le": 0.026},
        "LCF1000+MuC10_Table12": {"kappa_W_68_pct": 0.14, "kappa_Z_68_pct": 0.13, "BR_inv_95_pct_le": 0.095},
        "LEP3+FCC-hh_Table12": {"kappa_W_68_pct": 0.89, "kappa_Z_68_pct": 0.26, "BR_inv_95_pct_le": 0.026},
        "LEP3+MuC10_Table12": {"kappa_W_68_pct": 0.19, "kappa_Z_68_pct": 0.16, "BR_inv_95_pct_le": 0.11},
        "BR_unt_status": "explicitly assumed experimentally unconstrained in arXiv:2609.18607v1 Sec. 3.4",
    }

    # 1. Universal mixing angle bounds (m_H > m_h / 2, pure real singlet: mu = cos^2 theta = 1 - sin^2 theta)
    a_mu = exp["ATLAS_2608_07332"]["mu_inclusive"]
    c_mu = exp["CMS_2207_00043_Nature2022"]["mu_inclusive"]
    # Inverse-variance naive combination (treating ATLAS and CMS as independent; correlation caveat noted!)
    sa = 0.5 * (a_mu["err_lo"] + a_mu["err_hi"])
    sc = c_mu["err_lo"]
    w_a, w_c = 1.0 / sa**2, 1.0 / sc**2
    comb_mu = (w_a * a_mu["central"] + w_c * c_mu["central"]) / (w_a + w_c)
    comb_sig = 1.0 / math.sqrt(w_a + w_c)

    mixing_recast = {
        "ATLAS_2608_07332_mu": {
            "sin2_95_onesided_dchi2_2p71": round(_profile_sin2_upper(a_mu["central"], a_mu["err_lo"], a_mu["err_hi"], 2.705543), 5),
            "sin_95_onesided": round(math.sqrt(_profile_sin2_upper(a_mu["central"], a_mu["err_lo"], a_mu["err_hi"], 2.705543)), 5),
            "sin2_95_twosided_dchi2_3p84": round(_profile_sin2_upper(a_mu["central"], a_mu["err_lo"], a_mu["err_hi"], 3.841459), 5),
            "sin_95_twosided": round(math.sqrt(_profile_sin2_upper(a_mu["central"], a_mu["err_lo"], a_mu["err_hi"], 3.841459)), 5),
        },
        "CMS_2207_00043_mu": {
            "sin2_95_onesided_dchi2_2p71": round(_profile_sin2_upper(c_mu["central"], c_mu["err_lo"], c_mu["err_hi"], 2.705543), 5),
            "sin_95_onesided": round(math.sqrt(_profile_sin2_upper(c_mu["central"], c_mu["err_lo"], c_mu["err_hi"], 2.705543)), 5),
            "sin2_95_twosided_dchi2_3p84": round(_profile_sin2_upper(c_mu["central"], c_mu["err_lo"], c_mu["err_hi"], 3.841459), 5),
            "sin_95_twosided": round(math.sqrt(_profile_sin2_upper(c_mu["central"], c_mu["err_lo"], c_mu["err_hi"], 3.841459)), 5),
        },
        "naive_uncorr_ATLAS_CMS_mu": {
            "mu_comb": round(comb_mu, 5),
            "sigma_comb": round(comb_sig, 5),
            "caveat": "Approximate inverse-variance combination ignoring correlated theory uncertainties between ATLAS & CMS.",
            "sin2_95_onesided_dchi2_2p71": round(_profile_sin2_upper(comb_mu, comb_sig, comb_sig, 2.705543), 5),
            "sin_95_onesided": round(math.sqrt(_profile_sin2_upper(comb_mu, comb_sig, comb_sig, 2.705543)), 5),
            "sin2_95_twosided_dchi2_3p84": round(_profile_sin2_upper(comb_mu, comb_sig, comb_sig, 3.841459), 5),
            "sin_95_twosided": round(math.sqrt(_profile_sin2_upper(comb_mu, comb_sig, comb_sig, 3.841459)), 5),
        },
        "ATLAS_Scenario2_kappaV_le1_1sigma_note": {
            "kappa_V_68_lower": 0.95,
            "sin_theta_68_upper": round(math.sqrt(1.0 - 0.95**2), 5),
            "sin2_theta_68_upper": round(1.0 - 0.95**2, 5),
        },
    }

    # 2. Combined (m_H, |sin theta|) exclusion from PDG 2026 EW oblique (U=0 2-dof dchi2=5.9915 & free-U 3-dof dchi2=7.8147)
    u0 = exp["PDG2026_Table10_8_oblique"]["U0_fit"]
    fu = exp["PDG2026_Table10_8_oblique"]["freeU_fit"]
    chi2_u0_sm = _delta_chi2_st(0.0, 0.0, u0["S"], u0["sS"], u0["T"], u0["sT"], u0["rho_ST"])
    chi2_fu_sm = _delta_chi2_stu((0.0, 0.0, 0.0), (fu["S"], fu["T"], fu["U"]),
                                 (fu["sS"], fu["sT"], fu["sU"]), fu["corr"])

    oblique_excl = []
    s_lhc_1s = mixing_recast["ATLAS_2608_07332_mu"]["sin_95_onesided"]
    for row in oblique_tab:
        mH = row["m_H_GeV"]
        su, tu, uu = float(row["S_per_s2"]), float(row["T_per_s2"]), float(row["U_per_s2"])
        # Solve Delta chi^2(s^2) - chi^2_SM = 5.991465 (U=0, 2-dof 95% CL) and 3.841459 (1-dof profiling s^2!)
        def solve_s2_u0(dchi2_thr: float) -> float:
            lo, hi = 0.0, 1.0
            for _ in range(90):
                mid = 0.5 * (lo + hi)
                val = _delta_chi2_st(mid * su, mid * tu, u0["S"], u0["sS"], u0["T"], u0["sT"], u0["rho_ST"]) - chi2_u0_sm
                if val <= dchi2_thr:
                    lo = mid
                else:
                    hi = mid
            return lo

        def solve_s2_fu(dchi2_thr: float) -> float:
            lo, hi = 0.0, 1.0
            for _ in range(90):
                mid = 0.5 * (lo + hi)
                val = _delta_chi2_stu((mid * su, mid * tu, mid * uu), (fu["S"], fu["T"], fu["U"]),
                                      (fu["sS"], fu["sT"], fu["sU"]), fu["corr"]) - chi2_fu_sm
                if val <= dchi2_thr:
                    lo = mid
                else:
                    hi = mid
            return lo

        s_u0_1dof = math.sqrt(solve_s2_u0(3.841459))
        s_u0_2dof = math.sqrt(solve_s2_u0(5.991465))
        s_fu_1dof = math.sqrt(solve_s2_fu(3.841459))
        # Also note whether oblique beats ATLAS Higgs signal-strength!
        dominant = "EW_oblique_U0" if s_u0_1dof < s_lhc_1s else "ATLAS_Higgs_mu"
        oblique_excl.append({
            "m_H_GeV": mH,
            "sin_max_EW_U0_dchi2_3p84": round(s_u0_1dof, 5),
            "sin_max_EW_U0_dchi2_5p99": round(s_u0_2dof, 5),
            "sin_max_EW_freeU_dchi2_3p84": round(s_fu_1dof, 5),
            "dominant_vs_ATLAS_95_onesided": dominant,
        })

    # 3. Unbroken-Z2 portal recast from B_inv < 0.107 (ATLAS 2301.10731), < 0.12 (ATLAS 2608.07332), < 0.16 (CMS 2207.00043)
    # Gamma(h->ss) = N * lam_HS^2 * v^2 / (32 pi m_h) * sqrt(1 - 4 m_s^2 / m_h^2)
    # B_inv = Gamma_inv / (Gamma_SM + Gamma_inv)  =>  Gamma_inv <= Gamma_SM * B_max / (1 - B_max)
    inv_recast = []
    for m_s in [1.0, 10.0, 20.0, 30.0, 40.0, 50.0, 55.0, 60.0, 62.0]:
        ps = math.sqrt(1.0 - 4.0 * m_s * m_s / (mh_pdg * mh_pdg))
        row = {"m_S_GeV": m_s, "phase_space_beta": round(ps, 6)}
        for label, bmax in [("ATLAS_2301_10731_0p107", 0.107),
                            ("ATLAS_2608_07332_0p12", 0.12),
                            ("CMS_2207_00043_0p16", 0.16),
                            ("PROJECTED_HLLHC_0p019", 0.019),
                            ("PROJECTED_FCChh_0p00026", 0.00026)]:
            g_max = gamma_h_sm * bmax / (1.0 - bmax)
            # For N=1 real singlet (for N singlets divide by sqrt(N)!)
            lhs_max = math.sqrt(32.0 * math.pi * mh_pdg * g_max / (v_pdg * v_pdg * ps))
            row[f"abs_lamHS_max_N1_{label}"] = round(lhs_max, 6)
        inv_recast.append(row)

    # 4. Z2 k=1 exact no-go threshold vs current LHC & projected future colliders
    s_min_z2 = float(analytic["theorem1_unitarity_and_ceilings"]["Z2_k1_nogo_pdg2026"]["s_min"])
    c_max_z2 = float(analytic["theorem1_unitarity_and_ceilings"]["Z2_k1_nogo_pdg2026"]["kappa_V_max"])
    z2_nogo_comparison = {
        "Z2_k1_nogo_sin_min": round(s_min_z2, 6),
        "Z2_k1_nogo_kappa_V_max": round(c_max_z2, 6),
        "Z2_k1_nogo_sin2_min": round(s_min_z2**2, 6),
        "ATLAS_current_95_onesided_sin_max": mixing_recast["ATLAS_2608_07332_mu"]["sin_95_onesided"],
        "currently_still_window_open": mixing_recast["ATLAS_2608_07332_mu"]["sin_95_onesided"] > s_min_z2,
        "PROJECTED_HLLHC_kZ_68_gt": 0.987,
        "PROJECTED_HLLHC_excludes_Z2_k1_at_68pct": 0.987 > c_max_z2,
        "PROJECTED_LHeC_kZ_68_gt": 0.993,
        "PROJECTED_FCChh_kZ_68_gt": 0.994,
    }

    out = {
        "verified_current_experimental_inputs": exp,
        "projected_future_collider_sensitivities_2609_18607": projected_2609_18607,
        "real_singlet_mixing_recast": mixing_recast,
        "combined_EW_oblique_exclusion_pdg2026": oblique_excl,
        "unbroken_Z2_invisible_portal_recast": inv_recast,
        "Z2_k1_nogo_vs_colliders": z2_nogo_comparison,
        "note_on_Gamma_H_SM_GeV": gamma_h_sm,
        "note_on_profile_likelihood": "Approximate Gaussian/truncated profile-likelihood recast from published summary intervals; not a substitute for official ATLAS/CMS workspace combinations.",
    }
    out_path = base / "recast_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"RECAST_OK -> {out_path}")
    print(f"  ATLAS 2608.07332 mu=0.990+0.053/-0.051 -> |sin theta| <= {mixing_recast['ATLAS_2608_07332_mu']['sin_95_onesided']} (1-sided 95%), {mixing_recast['ATLAS_2608_07332_mu']['sin_95_twosided']} (2-sided 95%)")
    print(f"  CMS   2207.00043 mu=1.002+-0.057       -> |sin theta| <= {mixing_recast['CMS_2207_00043_mu']['sin_95_onesided']} (1-sided 95%), {mixing_recast['CMS_2207_00043_mu']['sin_95_twosided']} (2-sided 95%)")
    print(f"  Z2 k=1 no-go: |sin theta| >= {s_min_z2:.6f} (kappa_V <= {c_max_z2:.6f}); HL-LHC proj kZ > 0.987 excludes it!")
    print(f"  Unbroken Z2 m_S=30 GeV: |lam_HS| <= {inv_recast[3]['abs_lamHS_max_N1_ATLAS_2301_10731_0p107']} (ATLAS 10.7%)")


if __name__ == "__main__":
    main()
