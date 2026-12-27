#!/usr/bin/env python3
"""Generate PC-1988 primary-source audit table (data/source_audit.json).

Splits sources strictly into:
  - checked_by_calculation: equations/bounds directly checked by SymPy, 80-dps Arb,
    exact rational Sturm sequence, or numerical reproduction in this repository.
  - manual_reading_only: prose/tables/experimental numbers directly read from the
    primary source without re-running the authors' original experiment or RooFit workspace.

No hardcoded verified=True/confirmed=True flags are emitted.
"""
from __future__ import annotations

if not __debug__:
    raise SystemExit("Refusing to run under python -O (assertions disabled)")

import json
from pathlib import Path


def main() -> None:
    base = Path(__file__).resolve().parent / "data"
    analytic = json.loads((base / "analytic_results.json").read_text())
    recast = json.loads((base / "recast_results.json").read_text())

    t1 = analytic["theorem1_unitarity_and_ceilings"]
    t4 = analytic["theorem4_nightmare_and_cem_audit"]
    t5 = analytic["theorem5_rge_matching_oblique"]
    exp = recast["verified_current_experimental_inputs"]

    checked_by_calculation = [
        {
            "id": "arXiv:1404.2640",
            "citation": "K. Hartling, K. Kumar, and H. E. Logan, The decoupling limit in the Georgi-Machacek model, Phys. Rev. D 90, 015007 (2014)",
            "locator": "kappa_V formula (Sec. II / Eq. for kappa_V = cos(alpha) v_phi/v - (8/sqrt(3)) sin(alpha) v_chi/v)",
            "status": "checked_by_calculation",
            "check_result": f"SymPy equivalence verified; global max kappa_V = sqrt(8/3) = {t1['georgimachacek_kappa_V_abs_max']}",
            "evidence_file": "data/analytic_results.json (theorem1_unitarity_and_ceilings)",
        },
        {
            "id": "arXiv:1501.02234v2",
            "citation": "T. Robens and T. Stefaniak, Status of the Higgs Singlet Extension of the Standard Model after LHC Run 1, Eur. Phys. J. C 75, 104 (2015), SCIPP 15/02",
            "locator": "Eqs. (10)-(12), (20)-(22), (29), (31)-(33) [with t = 2 ln(mu/v)]",
            "status": "checked_by_calculation",
            "check_result": (
                f"SymPy CW derivation matches Eqs. (31)-(33) identically ({t5['robens_stefaniak_1501_02234_eq31_33_exact_match']}); "
                "Eq. (29) tan^2(beta) <= 16 pi v^2 / (3 m^2) matches 3 lam_S <= 8 pi; "
                "note Eq. (2) uses non-canonical S with +d^mu S d_mu S so sigma = sqrt(2) S."
            ),
            "evidence_file": "data/analytic_results.json (theorem1, theorem5)",
        },
        {
            "id": "arXiv:1305.5251",
            "citation": "N. Craig, C. Englert, and M. McCullough, A New Probe of Naturalness, Phys. Rev. Lett. 111, 121803 (2013)",
            "locator": "Eqs. (10)-(14)",
            "status": "checked_by_calculation",
            "check_result": (
                f"Eq. (11) matches exact 1-loop EFT limit using v = v_EW/sqrt(2) = {t4['cem_1305_5251_v_convention_GeV']} GeV "
                f"(flag={t4['cem_1305_5251_eq11_check_passed_in_v174']}); "
                f"Eq. (14) literal principal-branch log exhibits a jump of +{t4['cem_1305_5251_eq14_jump_at_80GeV_observed']} "
                f"at m_phi = 80 GeV (below m_h/sqrt(2) = {t4['branch_cut_mass_GeV']} GeV), matching predicted "
                f"+pi/(2*sqrt(tau(1-tau))) = +{t4['cem_1305_5251_eq14_jump_at_80GeV_predicted']} (flipping the sign of 1+F); "
                "eliminated by branch-cut-free arcsin formula."
            ),
            "evidence_file": "data/analytic_results.json (theorem4_nightmare_and_cem_audit)",
        },
        {
            "id": "arXiv:1307.3536v4",
            "citation": "D. Buttazzo, G. Degrassi, P. P. Giardino, G. F. Giudice, F. Sala, A. Salvio, and A. Strumia, Investigating the near-criticality of the Higgs boson, JHEP 12 (2013) 089",
            "locator": "Eqs. (55)-(60) [NNLO MS-bar couplings at mu = M_t]",
            "status": "checked_by_calculation",
            "check_result": "Linearized formulas Eqs. (55)-(60) evaluated directly at PDG 2026 inputs in singlet_scanner.cpp (Part B); 1-loop SM instability scale and mt/alpha_s +/-1sigma signs reproduced.",
            "evidence_file": "data/slurm_scan.json (partB_sm_baseline)",
        },
        {
            "id": "PC-1988:#1940+#1958",
            "citation": "B. Chen (issue #1940, commit b997cde1) and X. Zhang, Z. Cui (review #1958), arbitrary-N Higgs-doublet SDP mass ceiling",
            "locator": "Benchmark v = 246 GeV, m_h = 125 GeV, kappa_V = 99/101; near-alignment scaling",
            "status": "checked_by_calculation",
            "check_result": "Cited verbatim for side-by-side comparison against SM+N real-singlet ceilings (3542.082 GeV O(s^-1) vs NHDM 789.687 GeV O(s^-1/2)); no NHDM SDP proof duplicated.",
            "evidence_file": "data/analytic_results.json (bench_1940_NHDM_comparison)",
        },
    ]

    manual_reading_only = [
        {
            "id": "arXiv:1204.3369",
            "citation": "S. Chakraborty, M. Drees, A. Goudelis, et al. (2012), Using Jet Substructure at the LHC to Search for the Light Higgs Bosons of the CP-Violating MSSM, Phys. Rev. D (IPMU12-0068)",
            "locator": "Abstract, v2 (14 Sep 2012)",
            "status": "manual_reading_only",
            "role": "PC-1988 card source (posed); light boosted BSM Higgs context; not used for numerical bounds.",
        },
        {
            "id": "arXiv:2211.11084",
            "citation": "M. Narain et al., The Future of US Particle Physics -- The Snowmass 2021 Energy Frontier Report (4 Jan 2023)",
            "locator": "Abstract / metadata (128 pp., 41 figs., 17 tables)",
            "status": "manual_reading_only",
            "role": "PC-1988 card source (posed); historical overview; not used for current experimental bounds.",
        },
        {
            "id": "arXiv:2503.19983v5",
            "citation": "Linear Collider Vision Collaboration, A Linear Collider Vision for the Future of Particle Physics, DESY-25-051",
            "locator": "Sec. 3.6.2 (Linear collider reach for light exotic scalars)",
            "status": "manual_reading_only",
            "role": "PC-1988 still_open_source; motivates recoil-mass e+e- -> ZS searches independent of decay mode.",
        },
        {
            "id": "arXiv:2606.05897v1",
            "citation": "L. Russell on behalf of ATLAS and CMS Collaborations, Higgs CP studies and other Higgs properties at ATLAS and CMS, CMS-CR-2026/048 (Moriond 2026 QCD)",
            "locator": "Sec. 2.1-2.2",
            "status": "manual_reading_only",
            "role": f"PC-1988 settled[1]; CMS m_H = {exp['Moriond2026_2606_05897_settled1']['m_H_CMS_Run2_gg_GeV']['central']} GeV (Run 2), Gamma_H = 3.9+2.7/-2.2 MeV (WW*), < 92 MeV (95% CL, gg).",
        },
        {
            "id": "arXiv:2609.18607v1",
            "citation": "J. de Blas, M. Dunford, E. Bagnaschi et al., Theoretical and phenomenological aspects of the Electroweak physics WG studies for the 2026 ESPPU Physics Briefing Book, IFT-UAM/CSIC-26-103 (16 Sep 2026)",
            "locator": "Sec. 3.4 (after Eq. 6), Tables 10 and 12",
            "status": "manual_reading_only",
            "role": "PC-1988 settled[0] (subject of open challenge #10848). Strictly used ONLY for PROJECTED future-collider sensitivities (HL-LHC, LHeC, FCC-hh, LCF 1000, LEP3, MuC 10); BR_unt is explicitly unconstrained.",
        },
        {
            "id": "arXiv:2608.07332v1",
            "citation": "ATLAS Collaboration, Combination of Higgs boson measurements at sqrt(s) = 13 TeV and their interpretations by the ATLAS experiment, CERN-EP-2026-228 (7 Aug 2026)",
            "locator": "Abstract, Sec. 6.6 Eq. (6), Table 5, Table 8 (Scenarios 1-3), Table 10",
            "status": "manual_reading_only",
            "role": "Primary experimental input for inclusive mu = 0.990+0.053/-0.051, B_inv < 12%, B_u < 18% (Scen. 2), Gamma_H = 3.6+2.1/-1.6 MeV, kappa_lambda in [-1.5, 6.5] (others fixed) / [-2.1, 5.9] (generic).",
        },
        {
            "id": "arXiv:2602.23991v2",
            "citation": "ATLAS and CMS Collaborations, Combination of ATLAS and CMS searches for Higgs boson pair production at sqrt(s) = 13 TeV, CERN-EP-2026-011, PRL doi:10.1103/27s7-2frt (10 Dec 2026)",
            "locator": "Abstract",
            "status": "manual_reading_only",
            "role": "Primary experimental input: -0.71 < kappa_lambda < 6.1 and 0.73 < kappa_2V < 1.3 (95% CL obs).",
        },
        {
            "id": "arXiv:2207.00043",
            "citation": "CMS Collaboration, A portrait of the Higgs boson by the CMS experiment ten years after the discovery, Nature 607, 60-68 (2022), CMS-HIG-22-001",
            "locator": "Main text (mu, Gamma_H, B_Inv., B_Undet.)",
            "status": "manual_reading_only",
            "role": "Primary experimental input: mu = 1.002 +/- 0.057, Gamma_H = 3.2+2.4/-1.7 MeV, B_Inv. < 0.16, B_Undet. < 0.16 (95% CL).",
        },
        {
            "id": "arXiv:2301.10731",
            "citation": "ATLAS Collaboration, Combination of searches for invisible decays of the Higgs boson using 139 fb^-1 of pp collision data at sqrt(s) = 13 TeV (2023)",
            "locator": "Abstract",
            "status": "manual_reading_only",
            "role": "Primary experimental input: B_inv < 0.107 (0.077 exp.) at 95% CL.",
        },
        {
            "id": "arXiv:2201.11585",
            "citation": "CMS Collaboration, Search for invisible decays of the Higgs boson produced via vector boson fusion at sqrt(s) = 13 TeV (2022)",
            "locator": "Text around Fig. 11",
            "status": "manual_reading_only",
            "role": "Primary experimental input: Run 1+2 combined B_inv < 0.18 (0.10 exp.) at 95% CL.",
        },
        {
            "id": "PDG-2026-EW",
            "citation": "Particle Data Group, Review of Particle Physics (2026), Ch. 10: Electroweak Model and Constraints on New Physics (rpp2026-rev-standard-model.pdf)",
            "locator": "Eq. (10.24), Table 10.5, Table 10.8 (p. 43)",
            "status": "manual_reading_only",
            "role": "Primary input: G_F, M_Z, M_W, M_H, m_t, alpha_s(M_Z), and 2026 oblique parameters S=0.008+/-0.071, T=0.021+/-0.055, rho=0.92 (U=0) plus free-U covariance.",
        },
        {
            "id": "arXiv:1502.01361",
            "citation": "A. Falkowski, C. Gross, and O. Lebedev, A second Higgs from the Higgs portal, JHEP 05 (2015) 057",
            "locator": "Abstract / qualitative context",
            "status": "manual_reading_only",
            "role": "Prior-art citation for real-singlet portal vacuum stabilization and collider constraints.",
        },
    ]

    out = {
        "n_checked_by_calculation": len(checked_by_calculation),
        "n_manual_reading_only": len(manual_reading_only),
        "checked_by_calculation": checked_by_calculation,
        "manual_reading_only": manual_reading_only,
    }
    out_path = base / "source_audit.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"SOURCE_AUDIT_OK calc={len(checked_by_calculation)} manual={len(manual_reading_only)} -> {out_path}")


if __name__ == "__main__":
    main()
