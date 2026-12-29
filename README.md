# Global Count of Growing Massive Scalar Modes Above Kerr Synchronization, Sharp Dipole Ceiling, and Validated Near-Extremal Growth Laws

**Zenodo Preprint:** DOI [10.5281/zenodo.25634815](https://doi.org/10.5281/zenodo.25634815) — [Zenodo Record 25634815](https://zenodo.org/record/25634815)

**Author:** Yitzchak Shmalo (Einstein Institute of Mathematics and the Rachel and Selim Benin School of Computer Science and Engineering, The Hebrew University of Jerusalem; in research partnership with Axia through the BRAG Research Partnership)

## Summary

This repository contains the LaTeX manuscript, independent `python-flint` ARB ball-arithmetic certifications, primary astrophysical catalog extracts, and publication-grade vector figures for:

> *Global Count of Growing Massive Scalar Modes Above Kerr Synchronization, Sharp Dipole Ceiling, and Validated Near-Extremal Growth Laws*

Key results established in the paper:
1. **Global crossing count and persistence (Theorem 1.1):** A holomorphic contour product over angular eigenvalues proves that for every subextremal spin $0 < a < 1$, azimuthal integer $m \ge 1$, and mass $\mu > m\Omega_H$, the total multiplicity of growing separated massive scalar modes equals the number of real synchronized scalar clouds at strictly higher mass, confirming global persistence down to synchronization without assuming simple angular eigenvalues.
2. **Explicit two-order windows and sharp all-spin ceilings (Theorems 1.2–1.3, Corollary 1.4):** Closed-form trial and square-completion bounds $[L_\mu, U_\mu]$ resolve two orders in the small-spin width, and all-spin monotonicity identifies the sharp uniform ceiling $\sqrt{H_m + T_m}$, certified for the dipole ($m=1$) in exact rational arithmetic as $0.525508789 < \sup_{0<a<1} M\mu < 0.525508791$ ($768$-bit ARB refinement $0.525508790021474\dots$).
3. **Near-extremal dipole growth and convergent three-variable expansion (Theorem 1.5, Corollary 1.6, Theorem 1.7):** Uniform relative growth asymptotics down to the cloud slope, fractional and logarithmic corrections, and a convergent real-analytic expansion in $(d^\nu, d\log(1/d), d)$.
4. **Effective $<0.9\%$ bound, sharp single-mode uniqueness threshold, and $768$-bit validated $1\%$ crossing (Theorems 1.8, 1.9, 1.11, Corollary 1.10):** Certified $396$-disk circular ball bound $|E(d,s)| < 0.009$ for $0 < d \le 2\times 10^{-6}$ ($0 \le s \le 1$), sharp uniform one-node uniqueness threshold $T^{(2)} \in (0.0102, 0.0103)$, fixed-spin single-mode bands $[S_\mu, L_\mu]$, and a $768$-bit ARB validated one-percent shortfall crossing uniquely inside $[d_-, d_+]$ (width $10^{-25}$) near $d \simeq 1.3121808344307127\times 10^{-4}$.
5. **Astrophysical catalog confrontation (Section 5):** Primary verbatim tables from GWTC-3 (Table IV), McClintock–Narayan–Steiner (Table 1), Zhao et al. (2021), and Zdziarski et al. (2024, Table 3) quantify model dependence in Cyg X-1 and resolution relative to the near-extremal regime.

## Repository layout

- `tex/main.tex`, [`tex/main.pdf`](tex/main.pdf): Full LaTeX manuscript and compiled PDF (including linked Notation table).
- `tex/figures/`: All 8 vector PDF figures.
- `code/certify_superradiance.py`: Independent exact rational + $768$-bit `python-flint` ARB certification of Theorems 1.2–1.11 and Corollaries 1.4, 1.6, 1.10.
- `code/plot_figures.py`: Reproduces all 8 figures from `code/certification_summary.json` and `data/primary_catalogs.json`.
- `code/certification_summary.json`: Machine-readable certification outputs.
- `data/local_disks.csv`, `data/targets.csv`, `data/certified.csv`: Certified $396$-disk bounds and $768$-bit one-percent crossing enclosures.
- `data/primary_catalogs.json`, `data/verified_arxiv_refs.json`: Verbatim primary catalog tables and live-verified arXiv reference metadata.

## Reproduction

```bash
python code/certify_superradiance.py
python code/plot_figures.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

## License

CC-BY-4.0.
