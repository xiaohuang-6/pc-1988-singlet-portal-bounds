# PC-1988: Exact Real-Singlet Higgs-Portal Theorems, Global-Vacuum Sturm Certificates, Finite-Energy Unitarity, 1-Loop RG/Oblique Constraints, and LHC Run 2 Recast

Partial result for Physics Commons **[PC-1988](https://openrsi.foundation/openrsi-physics/#commons/p/PC-1988)** (`PC-001988`: *Uniqueness of the 125 GeV Higgs boson versus existence of extended scalar sectors*).

100% non-overlapping with the accepted arbitrary-$N$ Higgs-doublet (`NHDM`) SDP mass ceiling in [issue #1940](https://github.com/OpenRSI-Foundation/physics-commons/issues/1940) (B. Chen) and its near-alignment review [issue #1958](https://github.com/OpenRSI-Foundation/physics-commons/issues/1958) (X. Zhang & Z. Cui). Also respects [open challenge #10848](https://github.com/OpenRSI-Foundation/physics-commons/issues/10848) by treating `arXiv:2609.18607v1` strictly as **projected** future-collider sensitivities (with $\mathrm{BR}_{\mathrm{unt}}$ unconstrained).

## Contents

| File | Description |
| :--- | :--- |
| `proof.md` | Self-contained mathematical proofs (Theorems 1–5), experimental recast, `arXiv:1305.5251` audit, and limitations |
| `analytic_theorems.py` | SymPy 1.14.0 + 80-dps `python-flint` Arb + exact rational Sturm certificates (`data/analytic_results.json`) |
| `singlet_scanner.cpp` | Self-contained C++17 + OpenMP numerical engine: Case-1+2 $\kappa_\lambda$ envelope, 1-loop $O(N)$ RGEs, coupled finite-energy $(hh,HH)$ unitarity, and 50,000-trial lossless $N\to 1$ Monte Carlo (`data/slurm_scan.json`) |
| `experimental_recast.py` | Verified LHC Run 2 (+ Run 3 context) & PDG 2026 experimental recast vs. projected future-collider sensitivities (`data/recast_results.json`) |
| `audit_sources.py` | Primary-source audit split strictly into `checked_by_calculation` (5) vs. `manual_reading_only` (12) (`data/source_audit.json`) |
| `verify.py`, `verify.sh` | Independent deterministic verifier (refuses `python3 -O`, checks SHA-256 `manifest.json`, independent pure-`Fraction` Sturm checker, SymPy `Part C` coupling check, all data invariants) |
| `check_output.txt` | Reference byte-identical verifier output |
| `manifest.json` | SHA-256 manifest of all repository files |
| `log.md` | Concise chronological engineering & verification log |
| `trace/events.jsonl` | Redacted research tool trajectory (`LEAK_HITS=0`) |

## Quick Reproduction

Requires Python 3.10+ with `sympy==1.14.0`, `python-flint==0.9.0`, `numpy`, and `g++` (C++17 + OpenMP) to regenerate `data/`. Running the verifier alone requires Python 3.10+, `sympy`, and `python-flint`:

```bash
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
diff -u check_output.txt <(PYTHONDONTWRITEBYTECODE=1 bash verify.sh)
```

To regenerate all data from scratch:

```bash
python3 -B analytic_theorems.py
g++ -O3 -std=c++17 -fopenmp -Wall -Wextra singlet_scanner.cpp -o ./singlet_scanner
./singlet_scanner
python3 -B experimental_recast.py
python3 -B audit_sources.py
PYTHONDONTWRITEBYTECODE=1 bash verify.sh
```

## License

Text and data: CC BY 4.0. Code: Apache-2.0.
