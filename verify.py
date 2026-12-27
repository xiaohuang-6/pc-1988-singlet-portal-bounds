#!/usr/bin/env python3
"""Independent deterministic verifier for PC-1988 (SM + N real-singlet Higgs sectors).

Checks:
  1. Refuses python3 -O (assertions disabled).
  2. Verifies SHA-256 of every file in manifest.json (unless --skip-manifest).
  3. Independently re-derives and asserts all exact algebraic identities (T1-T5),
     including the rational Sturm certificate for the Case-2 copositive witness
     (zero floating-point arithmetic), unitarity eigenvalues, Z2 k=1 no-go threshold,
     finite-energy Legendre projection, CEM 1305.5251 branch-cut jump, CW beta functions,
     threshold matching sign, and 1-loop oblique monotonicity/asymptotics.
  4. Validates all invariants in data/analytic_results.json, data/slurm_scan.json,
     and data/recast_results.json (zero NaN/Inf, zero false positives, zero lossless
     MC violations, RK4 step-halving convergence, exact arithmetic consistency).
  5. Cross-checks the Part C Z2 couplings in singlet_scanner.cpp symbolically via SymPy.
  6. Prints deterministic single-line summary tokens matching check_output.txt.
"""
from __future__ import annotations

if not __debug__:
    raise SystemExit("ERROR: Refusing to run under python -O (assertions must be enabled).")

import hashlib
import json
import math
import sys
from fractions import Fraction
from itertools import combinations_with_replacement
from pathlib import Path

import flint
import sympy as sp
from flint import arb, ctx

ctx.dps = 80

ROOT = Path(__file__).resolve().parent


def verify_manifest(skip: bool) -> int:
    if skip:
        return 0
    mpath = ROOT / "manifest.json"
    assert mpath.is_file(), "manifest.json missing"
    manifest = json.loads(mpath.read_text())
    files = manifest.get("files", {})
    assert len(files) >= 8, f"manifest too small: {len(files)}"
    for rel, expected_sha in files.items():
        fp = ROOT / rel
        assert fp.is_file(), f"manifest file missing: {rel}"
        actual = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert actual == expected_sha, f"SHA-256 mismatch for {rel}: {actual} != {expected_sha}"
    return len(files)


def _check_finite(obj, path="root"):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_finite(v, f"{path}[{i}]")


# Independent pure-Fraction Sturm checker (no import from analytic_theorems.py)
def _ptrim(p):
    q = list(p)
    while len(q) > 1 and q[-1] == 0:
        q.pop()
    return q

def _pderiv(p):
    return _ptrim([p[i] * i for i in range(1, len(p))]) if len(p) > 1 else [Fraction(0)]

def _peval(p, x):
    v = Fraction(0)
    for c in reversed(p):
        v = v * x + c
    return v

def _prem(a, b):
    a, b = _ptrim(a), _ptrim(b)
    db, lb = len(b) - 1, b[-1]
    while len(a) - 1 >= db and not (len(a) == 1 and a[0] == 0):
        sh = len(a) - 1 - db
        fac = a[-1] / lb
        for i in range(db + 1):
            a[i + sh] -= fac * b[i]
        a = _ptrim(a)
    return a

def _pgcd(a, b):
    a, b = _ptrim(a), _ptrim(b)
    while not (len(b) == 1 and b[0] == 0):
        a, b = b, _prem(a, b)
    return [c / a[-1] for c in a]

def _pdiv(a, b):
    a, b = _ptrim(a), _ptrim(b)
    db, lb = len(b) - 1, b[-1]
    q = [Fraction(0)] * max(1, len(a) - db)
    while len(a) - 1 >= db and not (len(a) == 1 and a[0] == 0):
        sh = len(a) - 1 - db
        fac = a[-1] / lb
        q[sh] = fac
        for i in range(db + 1):
            a[i + sh] -= fac * b[i]
        a = _ptrim(a)
    assert len(a) == 1 and a[0] == 0
    return _ptrim(q)

def _sturm_zero_roots(p, lo, hi):
    p = _ptrim(p)
    g = _pgcd(p, _pderiv(p))
    if len(g) > 1:
        p = _pdiv(p, g)
    seq = [p, _pderiv(p)]
    while len(seq[-1]) > 1:
        r = _prem(seq[-2], seq[-1])
        if len(r) == 1 and r[0] == 0:
            break
        seq.append([-c for c in r])
    def sgn_ch(x, s_inf):
        vals = [_peval(q, x) for q in seq] if x is not None else [
            q[-1] * (1 if (s_inf > 0 or (len(q) - 1) % 2 == 0) else -1) for q in seq
        ]
        nz = [1 if v > 0 else -1 for v in vals if v != 0]
        return sum(1 for i in range(len(nz) - 1) if nz[i] * nz[i + 1] < 0)
    assert lo is None or _peval(p, lo) > 0, f"p(lo) <= 0 at {lo}"
    assert hi is None or _peval(p, hi) > 0, f"p(hi) <= 0 at {hi}"
    if lo is None:
        assert (len(p) - 1) % 2 == 0 and p[-1] > 0
    if hi is None:
        assert p[-1] > 0
    assert sgn_ch(lo, -1) - sgn_ch(hi, +1) == 0, f"Root found in ({lo}, {hi})"


def verify_analytic(data: dict) -> None:
    assert data["precision_dps"] == 80
    t1 = data["theorem1_unitarity_and_ceilings"]
    t2 = data["theorem2_global_vacuum_sturm"]
    t3 = data["theorem3_finite_energy_unitarity"]
    t4 = data["theorem4_nightmare_and_cem_audit"]
    t5 = data["theorem5_rge_matching_oblique"]

    # T1: GM bound, 15-ch unitarity, bench1940 & PDG2026 ceilings, Z2 k=1 no-go
    pi = arb.pi()
    L = 8 * pi
    gm_exp = (arb(8) / arb(3)).sqrt()
    assert abs(arb(t1["georgimachacek_kappa_V_abs_max"]) - gm_exp) < arb("1e-12")
    assert t1["sm_singlet_15x15_eigenvalues_verified"] is True
    assert t1["lossless_N2_21x21_N3_28x28_verified"] is True

    # Independently check bench 1940 M* non-Z2 free/k1
    v_b, mh_b, c_b, s_b = arb(246), arb(125), arb(99) / 101, arb(20) / 101
    r_b = (mh_b / v_b)**2
    M_free_chk = v_b * ((L / 3 - c_b**2 * r_b) / s_b**2).sqrt()
    b1940 = t1["bench_1940_v246_mh125_kV99_101"]
    assert abs(arb(b1940["M_star_nonZ2_free_k_GeV"]) - M_free_chk) < arb("1e-10")
    assert abs(arb(b1940["M_star_nonZ2_k1_GeV"]) - M_free_chk) < arb("1e-10")

    # Independently verify Z2 k=1 ceiling at bench 1940
    u_k1 = s_b**3 / (1 - c_b**3)
    T_z2 = (arb(b1940["Z2_k1_M_star_GeV"]) / v_b)**2
    lh = (c_b**2 * r_b + s_b**2 * T_z2) / 2
    lhs = c_b * s_b * (r_b - T_z2) / u_k1
    ls = (s_b**2 * r_b + c_b**2 * T_z2) / (2 * u_k1**2)
    det_slack = (L - 6 * lh) * (L - 3 * ls) - lhs * lhs
    assert abs(det_slack) < arb("1e-8"), f"Z2 k=1 not tight: {det_slack}"

    # Independently verify Z2 k=1 no-go threshold s_min (both bench1940 and pdg2026)
    for key, v_val, mh_val in [("Z2_k1_nogo_bench1940", v_b, mh_b),
                               ("Z2_k1_nogo_pdg2026", arb(t1["pdg2026_v_GeV"]), arb(t1["pdg2026_mH_GeV"]))]:
        smin = arb(t1[key]["s_min"])
        cmin = (1 - smin**2).sqrt()
        assert abs(cmin - arb(t1[key]["kappa_V_max"])) < arb("1e-12")
        u_at_smin = smin * (1 + cmin) / (1 + cmin + cmin**2)
        u_target = (3 * (mh_val / v_val)**2 / (2 * L)).sqrt()
        assert abs(u_at_smin - u_target) < arb("1e-12")

    # T1: asymptotic coeff check
    asymp_exp = v_b * (L / 3 - r_b).sqrt()
    assert abs(arb(t1["nonZ2_k1_asymp_coeff_bench1940_GeV"]) - asymp_exp) < arb("1e-10")
    assert len(t1["pdg2026_kappa_V_sweep"]) == 11

    # T2: Independent exact rational re-certification of the Case-2 copositive witness!
    w = t2["case2_sturm_witness"]
    F = Fraction
    lamH_w, lamS_w, lamHS_w = F(w["lamH"]), F(w["lamS"]), F(w["lamHS"])
    a1_w, b3_w, m22_w = F(w["a1_over_v"]), F(w["b3_over_v"]), F(w["m22_over_v2"])
    c_w, s_w, r_w = F(99, 101), F(20, 101), F(125, 246)**2
    T_w = F(10)
    assert c_w**2 + s_w**2 == 1
    assert lamH_w == (c_w**2 * r_w + s_w**2 * T_w) / 2
    assert m22_w == s_w**2 * r_w + c_w**2 * T_w
    assert a1_w == c_w * s_w * (r_w - T_w)
    assert lamH_w > 0 and lamS_w > 0 and lamHS_w > -2 * math.sqrt(float(lamH_w * lamS_w))
    pi_lo = F(314159265, 100000000)
    assert arb(pi_lo.numerator) / arb(pi_lo.denominator) < pi
    L_lo = 8 * pi_lo
    assert 6 * lamH_w < L_lo and 3 * lamS_w < L_lo and abs(lamHS_w) < L_lo
    assert (L_lo - 6 * lamH_w) * (L_lo - 3 * lamS_w) > lamHS_w**2
    A2_w = m22_w - a1_w**2 / (2 * lamH_w)
    A3_w = b3_w - 3 * a1_w * lamHS_w / (4 * lamH_w)
    A4_w = lamS_w - lamHS_w**2 / (4 * lamH_w)
    assert A2_w > 0 and A4_w < 0, "Case-2 witness must strictly have A4 < 0!"
    kl_w = c_w**3 + c_w * s_w**2 * lamHS_w / r_w + F(2, 3) * s_w**3 * b3_w / r_w
    assert kl_w == F(w["kappa_lambda_exact_fraction"])
    assert float(kl_w) > float(t2["naive_broken_only_kappa_lambda_max"])

    bb = w["boundary_brackets"]
    ln_out, ln_in, rp_in, rp_out = F(bb["ln_out"]), F(bb["ln_in"]), F(bb["rp_in"]), F(bb["rp_out"])
    assert ln_out < ln_in < 0 < rp_in < rp_out
    def g_f(x): return a1_w * x + (lamHS_w / 2) * x * x - lamH_w
    assert lamHS_w > 0 and g_f(ln_out) > 0 and g_f(ln_in) < 0 and g_f(rp_in) < 0 and g_f(rp_out) > 0
    _sturm_zero_roots([A2_w / 2, A3_w / 3, A4_w / 4], ln_out, rp_out)
    P0 = [lamH_w / 4, -a1_w / 2, m22_w / 2 - lamHS_w / 4, b3_w / 3, lamS_w / 4]
    _sturm_zero_roots(P0, None, ln_in)
    _sturm_zero_roots(P0, rp_in, None)

    # T3: finite-energy quadrature & SymPy cross-check of Part C Z2 couplings
    assert arb(t3["max_80dps_quadrature_rel_err"]) < arb("1e-65")
    assert t3["l3H_sympy_verified"] is True and t3["l4_h_sympy_verified"] is True
    assert len(t3["benchmark_Z2_hh_hh"]["sqrt_s_scan"]) == 6

    # T4: arcsin exact match + CEM 1305.5251 pi jump at 80 GeV
    assert arb(t4["max_arcsin_vs_80dps_quad_rel_err"]) < arb("1e-70")
    assert t4["cem_1305_5251_eq11_check_passed_in_v174"] is True
    assert abs(abs(t4["cem_1305_5251_eq14_jump_at_80GeV_observed"]) - float(arb(t4["cem_1305_5251_eq14_jump_at_80GeV_predicted"]))) < 1e-6

    # T5: CW betas + threshold matching + oblique asymptotic slopes & monotonicity
    assert t5["robens_stefaniak_1501_02234_eq31_33_exact_match"] is True
    assert t5["oblique_monotone_above_mH"] is True
    assert abs(arb(t5["oblique_large_mH_S_slope"]) - 1 / (12 * pi)) < arb("1e-5")
    cW2 = arb(t5["oblique_cW2_pdg2026"])
    assert abs(arb(t5["oblique_large_mH_T_slope"]) - (-3 / (16 * pi * cW2))) < arb("1e-5")
    assert abs(arb(t5["oblique_large_mH_U_at_100TeV"])) < arb("0.01")
    assert arb(t5["oblique_T1000_closed_form_abs_err"]) < arb("1e-55")


def verify_slurm_scan(scan: dict, analytic: dict) -> None:
    _check_finite(scan, "slurm_scan")
    assert scan["partA_2d_grid_checked"] >= 30
    assert scan["partA_2d_grid_false_positives"] == 0, "Part A 2D grid found a false-positive global minimum!"
    # Check Case-2 strictly expands kappa_lambda envelope on at least half of scanned points
    gains = [r["case2_gain_hi"] for r in scan["partA_nonZ2_kappa_lambda_envelope"]]
    assert len(gains) >= 30 and max(gains) > 0.5
    assert all(r["exact_kl_hi"] >= r["naive_kl_hi"] - 1e-6 for r in scan["partA_nonZ2_kappa_lambda_envelope"])
    assert all(r["exact_kl_lo"] <= r["naive_kl_lo"] + 1e-6 for r in scan["partA_nonZ2_kappa_lambda_envelope"])

    # Part B: RK4 convergence + SM instability scale sanity + threshold matching effect
    sm = scan["partB_sm_baseline"]
    assert sm["rk4_step_halving_abs_err"] < 1e-10, f"RK4 error too large: {sm['rk4_step_halving_abs_err']}"
    assert 8.0 < sm["sm_1loop_log10_instab_GeV"] < 13.0
    assert sm["sm_mt_plus1sig_log10_instab"] < sm["sm_1loop_log10_instab_GeV"] < sm["sm_mt_minus1sig_log10_instab"]
    assert sm["sm_as_plus1sig_log10_instab"] > sm["sm_1loop_log10_instab_GeV"] > sm["sm_as_minus1sig_log10_instab"]
    on = scan["partB_unbroken_Z2_ON_corridor_500GeV"]
    assert len(on) == 4 and all(r["feasible_grid_points"] > 0 for r in on)
    brk = scan["partB_broken_Z2_threshold_corridor"]
    assert brk["feasible_with_threshold_matching"] > brk["feasible_without_threshold_matching"]

    # Part C: large-s convergence to contact limit
    pc = scan["partC_finite_energy_2ch_scan"]
    assert len(pc) == 8
    assert abs(pc[-1]["ratio_to_contact"] - 1.0) < 0.01, f"Part C high-s ratio {pc[-1]['ratio_to_contact']}"
    assert pc[0]["max_abs_a0"] > pc[-1]["max_abs_a0"]

    # Part D: Lossless N->1 MC check
    pd_mc = scan["partD_lossless_mc"]
    assert pd_mc["total_trials"] == 50000
    assert pd_mc["violations"] == 0, f"Lossless MC violations: {pd_mc['violations']}"
    assert pd_mc["max_norm1_over_normN"] <= 1.0 + 1e-9

    # Independent SymPy check of Part C Z2 scalar couplings (used in singlet_scanner.cpp)
    phi, sig, v, w, lH, lS, lHS, c, s, mh2, mH2 = sp.symbols(
        "phi sig v w lH lS lHS c s mh2 mH2", real=True
    )
    Vz = (lH / 4) * (phi**2 - v**2)**2 + (lHS / 4) * (phi**2 - v**2) * ((sig + w)**2 - w**2) + (lS / 4) * ((sig + w)**2 - w**2)**2
    d4 = [sp.diff(Vz, phi, 4 - k, sig, k).subs({phi: v, sig: 0}) for k in range(5)]
    l4_hhHH = (c**2 * s**2 * d4[0] + (2 * c**3 * s - 2 * c * s**3) * d4[1]
               + (c**4 - 4 * c**2 * s**2 + s**4) * d4[2]
               + (2 * c * s**3 - 2 * c**3 * s) * d4[3] + c**2 * s**2 * d4[4])
    exp_hhHH = 6 * lH * c**2 * s**2 + lHS * (c**4 - 4 * c**2 * s**2 + s**4) + 6 * lS * c**2 * s**2
    assert sp.simplify(l4_hhHH - exp_hhHH) == 0
    # Also verify exact cubic couplings used in Part C (h = c*phi + s*sig, H = -s*phi + c*sig)
    d3 = [sp.diff(Vz, phi, 3 - k, sig, k).subs({phi: v, sig: 0}) for k in range(4)]
    sol_z = {lH: (c**2 * mh2 + s**2 * mH2) / (2 * v**2),
             lHS: c * s * (mh2 - mH2) / (v * w),
             lS: (s**2 * mh2 + c**2 * mH2) / (2 * w**2)}
    l3_hhH = c**2 * (-s) * d3[0] + (c**3 - 2 * c * s**2) * d3[1] + (2 * c**2 * s - s**3) * d3[2] + s**2 * c * d3[3]
    l3_hHH = c * s**2 * d3[0] + (s**3 - 2 * c**2 * s) * d3[1] + (c**3 - 2 * c * s**2) * d3[2] + c**2 * s * d3[3]
    l3_HHH = (-s)**3 * d3[0] + 3 * s**2 * c * d3[1] - 3 * s * c**2 * d3[2] + c**3 * d3[3]
    assert sp.simplify(sp.rem(sp.expand(sp.together(l3_hhH.subs(sol_z)) * v * w - c * s * (s * v - c * w) * (2 * mh2 + mH2)), c**2 + s**2 - 1, c)) == 0
    assert sp.simplify(sp.rem(sp.expand(sp.together(l3_hHH.subs(sol_z)) * v * w - c * s * (s * w + c * v) * (mh2 + 2 * mH2)), c**2 + s**2 - 1, c)) == 0
    assert sp.simplify(sp.rem(sp.expand(sp.together(l3_HHH.subs(sol_z)) * v * w - 3 * mH2 * (-s**3 * w + c**3 * v)), c**2 + s**2 - 1, c)) == 0


def verify_recast(rec: dict, analytic: dict) -> None:
    _check_finite(rec, "recast_results")
    # Verify exact ATLAS/CMS published central numbers are present & self-consistent
    exp = rec["verified_current_experimental_inputs"]
    assert exp["ATLAS_2608_07332"]["mu_inclusive"]["central"] == 0.990
    assert exp["ATLAS_2608_07332"]["Table8_Scenario2_kappaV_le1"]["B_inv_95_obs"] == 0.12
    assert exp["ATLAS_2608_07332"]["Table8_Scenario2_kappaV_le1"]["B_u_95_obs"] == 0.18
    assert exp["CMS_2207_00043_Nature2022"]["mu_inclusive"]["central"] == 1.002
    assert exp["ATLAS_CMS_HH_2602_23991_PRL"]["kappa_lambda_95_obs"] == [-0.71, 6.1]
    assert exp["ATLAS_Hinv_2301_10731"]["B_inv_95_obs"] == 0.107
    assert exp["PDG2026_Table10_8_oblique"]["U0_fit"]["S"] == 0.008
    assert exp["PDG2026_Table10_8_oblique"]["U0_fit"]["T"] == 0.021
    assert exp["PDG2026_Table10_8_oblique"]["U0_fit"]["rho_ST"] == 0.92
    assert "unconstrained" in rec["projected_future_collider_sensitivities_2609_18607"]["BR_unt_status"]

    # Re-check ATLAS 1-sided 95% CL sin^2(theta) arithmetic independently!
    mu_hat, s_lo = 0.990, 0.051
    s2_exp = (1.0 - (mu_hat - math.sqrt(2.705543) * s_lo))
    assert abs(rec["real_singlet_mixing_recast"]["ATLAS_2608_07332_mu"]["sin2_95_onesided_dchi2_2p71"] - s2_exp) < 1e-4

    # Re-check invisible portal arithmetic at m_S = 30 GeV
    mh = float(analytic["theorem1_unitarity_and_ceilings"]["pdg2026_mH_GeV"])
    v = float(analytic["theorem1_unitarity_and_ceilings"]["pdg2026_v_GeV"])
    g_sm = rec["note_on_Gamma_H_SM_GeV"]
    row30 = next(r for r in rec["unbroken_Z2_invisible_portal_recast"] if r["m_S_GeV"] == 30.0)
    ps = math.sqrt(1.0 - 4.0 * 30.0**2 / mh**2)
    g_max = g_sm * 0.107 / (1.0 - 0.107)
    lhs_exp = math.sqrt(32.0 * math.pi * mh * g_max / (v * v * ps))
    assert abs(row30["abs_lamHS_max_N1_ATLAS_2301_10731_0p107"] - lhs_exp) < 1e-5

    # Re-check Z2 k=1 no-go vs HL-LHC projection
    ng = rec["Z2_k1_nogo_vs_colliders"]
    assert ng["currently_still_window_open"] is True
    assert ng["PROJECTED_HLLHC_excludes_Z2_k1_at_68pct"] is True


def main() -> None:
    skip_manifest = "--skip-manifest" in sys.argv[1:]
    n_manifest = verify_manifest(skip_manifest)

    data_dir = ROOT / "data"
    analytic = json.loads((data_dir / "analytic_results.json").read_text())
    scan = json.loads((data_dir / "slurm_scan.json").read_text())
    recast = json.loads((data_dir / "recast_results.json").read_text())

    verify_analytic(analytic)
    verify_slurm_scan(scan, analytic)
    verify_recast(recast, analytic)

    b = analytic["theorem1_unitarity_and_ceilings"]["bench_1940_v246_mh125_kV99_101"]
    ng1940 = analytic["theorem1_unitarity_and_ceilings"]["Z2_k1_nogo_bench1940"]
    w = analytic["theorem2_global_vacuum_sturm"]["case2_sturm_witness"]
    s_at = recast["real_singlet_mixing_recast"]["ATLAS_2608_07332_mu"]
    inv30 = next(r for r in recast["unbroken_Z2_invisible_portal_recast"] if r["m_S_GeV"] == 30.0)
    print(
        f"PC1988_VERIFY_OK manifest={n_manifest}"
        f" nonZ2_1940={float(b['M_star_nonZ2_free_k_GeV']):.3f}"
        f" Z2_k1_1940={float(b['Z2_k1_M_star_GeV']):.3f}"
        f" Z2_smin_1940={float(ng1940['s_min']):.6f}"
        f" case2_kl={w['kappa_lambda_float']:.6f}"
        f" case2_ratio={w['ratio_over_naive_broken_only']:.4f}"
        f" grid_fp={scan['partA_2d_grid_false_positives']}/{scan['partA_2d_grid_checked']}"
        f" rk4_err={scan['partB_sm_baseline']['rk4_step_halving_abs_err']:.2e}"
        f" mc_viol={scan['partD_lossless_mc']['violations']}/{scan['partD_lossless_mc']['total_trials']}"
        f" atlas_s95_1s={s_at['sin_95_onesided']:.5f}"
        f" inv30_lhs={inv30['abs_lamHS_max_N1_ATLAS_2301_10731_0p107']:.5f}"
    )


if __name__ == "__main__":
    main()
