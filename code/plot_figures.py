#!/usr/bin/env python3
"""
Generate all 8 pure-black-text vector PDF figures for:
"Global Count of Growing Massive Scalar Modes Above Kerr Synchronization,
 Sharp Dipole Ceiling, Near-Extremal Growth Expansion, and Validated One-Percent Crossing"
"""
import csv
import json
import math
import pathlib
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CODE_DIR = ROOT / "code"
FIG_DIR = ROOT / "tex" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR = None

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "CMU Serif"],
    "mathtext.fontset": "cm",
    "font.size": 9.3,
    "axes.titlesize": 10.0,
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.4,
    "legend.fontsize": 7.6,
    "axes.edgecolor": "black",
    "axes.labelcolor": "black",
    "text.color": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

NAVY = "#1B365D"
CRIMSON = "#B22222"
TEAL = "#0E7C7B"
AMBER = "#D97706"
SLATE = "#556270"
LIGHT_NAVY = "#DCE6F2"
LIGHT_RED = "#FADADD"
LIGHT_TEAL = "#D5F0EF"

sys.path.insert(0, str(CODE_DIR))
from certify_superradiance import thm2_bounds, inner_gamma_alpha_chi
import flint
from flint import arb, acb


def save_fig(fig, stem: str, write_png: bool = False):
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    if write_png and PNG_DIR is not None:
        fig.savefig(PNG_DIR / f"{stem}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def main():
    cert = json.loads((CODE_DIR / "certification_summary.json").read_text(encoding="utf-8"))
    cats = json.loads((DATA_DIR / "primary_catalogs.json").read_text(encoding="utf-8"))
    p1 = cert["part1_ceilings"]
    p2 = cert["part2_benchmarks"]
    p3 = cert["part3_near_extremal"]
    p4 = cert["part4_thm10_disks"]
    p5 = cert["part5_thm12_crossing"]

    # ------------------------------------------------------------------
    # FIG 1: Explicit Thm 1.2 bounds vs spin & Thm 1.3 all-spin ceilings
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    a_grid = np.concatenate([np.linspace(0.10, 0.95, 120), np.linspace(0.951, 0.9999, 100)])
    k_arr, L_arr, U_arr, S_arr, lead_arr = [], [], [], [], []
    for av in a_grid:
        kv, Lv, Uv, Sv = thm2_bounds(float(av), m=1)
        k_arr.append(kv); L_arr.append(Lv); U_arr.append(Uv); S_arr.append(Sv)
        h = kv * kv
        # Leading + 2nd order small-spin formula Eq. (7): t_* = h^2/4 + (18/(3*16)) h^3 = h^2/4 + (3/8) h^3
        lead_arr.append(math.sqrt(h + h * h / 4.0))
    k_arr, L_arr, U_arr, lead_arr = map(np.array, (k_arr, L_arr, U_arr, lead_arr))
    ax1.fill_between(a_grid, L_arr - k_arr, U_arr - k_arr, color=LIGHT_NAVY, alpha=0.85, label=r"Explicit bracket $[L_\mu, U_\mu]$ (Thm. 1.2)")
    ax1.plot(a_grid, U_arr - k_arr, color=CRIMSON, ls="--", lw=1.6, label=r"Upper bound $U_\mu - M\Omega_H$")
    ax1.plot(a_grid, L_arr - k_arr, color=NAVY, lw=1.8, label=r"Lower bound $L_\mu - M\Omega_H$")
    ax1.plot(a_grid, lead_arr - k_arr, color=SLATE, ls=":", lw=1.4, label=r"Leading small-spin $\sqrt{h+h^2/4}-k$")
    for row in p2["spin_table"]:
        ax1.scatter([row["a"]], [row["cloud_mu"] - row["k"]], color="black", s=28, zorder=6)
    ax1.scatter([], [], color="black", s=28, label=r"Exact CF clouds ($a=0.70,0.95,0.999$)")
    ax1.axhline(p1["M_mu_sup"] - 0.5, color=TEAL, ls="-.", lw=1.5, label=r"Sharp ceiling $M\mu_{\sup}-1/2 \approx 0.02551$ (Thm. 1.3)")
    ax1.set_xlim(0.1, 1.01)
    ax1.set_ylim(0.0, 0.036)
    ax1.set_xlabel(r"Dimensionless Kerr spin $a$")
    ax1.set_ylabel(r"Top cloud mass excess $M\mu - M\Omega_H$")
    ax1.set_title(r"(a) Dipole superradiant window $[L_\mu, U_\mu]$ (Thms. 1.2, 1.3)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=7.3)
    ax1.grid(alpha=0.22)

    # Panel (b): Sharp uniform all-spin ceilings m=1..4 (Thm 1.3) & relative bracket width
    ms = [1, 2, 3, 4]
    sup_vals = [p1["ceilings_m"][str(m)]["M_mu_sup"] for m in ms]
    sync_vals = [0.5 * m for m in ms]
    x_pos = np.arange(len(ms))
    w_bar = 0.34
    ax2.bar(x_pos - w_bar / 2, sync_vals, width=w_bar, color=LIGHT_NAVY, edgecolor=NAVY, lw=1.2, label=r"Extremal sync $m/2$")
    ax2.bar(x_pos + w_bar / 2, sup_vals, width=w_bar, color=LIGHT_TEAL, edgecolor=TEAL, lw=1.2, label=r"Sharp ceiling $\sqrt{H_m+T_m}$ (Thm. 1.3)")
    for xi, sv, hv in zip(x_pos, sup_vals, sync_vals):
        ax2.text(xi + w_bar / 2, sv + 0.05, f"{sv:.4f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"$m={m}$" for m in ms])
    ax2.set_ylim(0.0, 3.15)
    ax2.set_xlabel(r"Azimuthal number $m$")
    ax2.set_ylabel(r"Dimensionless mass $M\mu$")
    ax2.set_title(r"(b) Sharp uniform all-spin ceilings $m=1\dots 4$ (Thm. 1.3)")
    ax2.legend(loc="upper left", frameon=True, framealpha=0.95, fontsize=8.0)
    ax2.grid(axis="y", alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig1_bounds_and_ceilings")

    # ------------------------------------------------------------------
    # FIG 2: Global crossing count, 3 modes at a=0.95, & single-mode band
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    # Panel (a): Staircase N(M*mu) at a=0.95 showing 3 resolved clouds above M*mu=0.3633
    c3 = p2["multimode_a095"]["clouds"]  # descending [0.36924, 0.36505, 0.36365]
    k95, L95, U95, S95 = thm2_bounds(0.95, m=1)
    # Staircase x from 0.3625 to 0.3705
    xs_step = [0.3625, c3[2], c3[2], c3[1], c3[1], c3[0], c3[0], 0.3705]
    ys_step = [3, 3, 2, 2, 1, 1, 0, 0]
    ax1.step(xs_step, ys_step, where="post", color=NAVY, lw=2.2, label=r"Exact growing-mode count $N(\mu^2)$ (Thm. 1.1)")
    ax1.axvspan(S95, L95, color=LIGHT_TEAL, alpha=0.65, label=r"Guaranteed single-mode band $[S_\mu, L_\mu]$ (Cor. 1.10)")
    ax1.axvline(0.3633, color=CRIMSON, ls="--", lw=1.6, label=r"Test $M\mu=0.3633$ ($3$ resolved modes)")
    ax1.scatter(c3, [0.5, 1.5, 2.5], color="black", s=26, zorder=6)
    ax1.annotate(
        r"$\mathrm{Im}\,\omega = 2.42\times 10^{-8},$" + "\n" + r"$3.12\times 10^{-9},\,2.92\times 10^{-10}$",
        xy=(0.3633, 2.55), xytext=(0.36345, 0.32),
        arrowprops=dict(arrowstyle="->", color="black", lw=0.9),
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", alpha=0.95),
        fontsize=7.3,
    )
    ax1.set_xlim(0.3625, 0.3705)
    ax1.set_ylim(-0.15, 3.65)
    ax1.set_yticks([0, 1, 2, 3])
    ax1.set_xlabel(r"Dimensionless scalar mass $M\mu$ (at spin $a = 0.95$)")
    ax1.set_ylabel(r"Growing mode count $N(\mu^2)$")
    ax1.set_title(r"(a) Global crossing count & three modes at $a=0.95$ (Thm. 1.1)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.3)
    ax1.grid(alpha=0.22)

    # Panel (b): Fixed-spin sufficient single-mode band share (L_mu - S_mu)/(L_mu - k) & T^(2)
    a_u = np.linspace(0.15, 0.999, 180)
    shares = []
    for av in a_u:
        kv, Lv, Uv, Sv = thm2_bounds(float(av), m=1)
        shares.append(100.0 * (Lv - Sv) / (Lv - kv))
    ax2.plot(a_u, shares, color=NAVY, lw=2.2, label=r"Single-mode share $(L_\mu - S_\mu)/(L_\mu - M\Omega_H)$")
    ax2.axhspan(54.43, 55.55, color=LIGHT_NAVY, alpha=0.65, label="Catalog range (54.4%–55.6%, 49 positive-spin rows)")
    ax2.axhline(50.0, color=SLATE, ls=":", lw=1.2)
    ax2.set_xlim(0.15, 1.0)
    ax2.set_ylim(51.0, 58.0)
    ax2.set_xlabel(r"Dimensionless Kerr spin $a$")
    ax2.set_ylabel("Single-frequency share of sufficient band (%)")
    ax2.set_title(r"(b) Guaranteed single-mode share (Thm. 1.9, Cor. 1.10)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.7)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig2_multimode_and_uniqueness")

    # ------------------------------------------------------------------
    # FIG 3: Near-extremal dipole growth profile & decade convergence
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    flint.ctx.dps = 35
    b_a = acb(str(p1["b"]))
    l_a = acb(str(p1["l"]))
    B0_a = acb(str(p1["B0"]))
    s_grid = np.linspace(0.0, 1.0, 120)
    P_lead = []
    for sv in s_grid:
        al, _, _ = inner_gamma_alpha_chi(-l_a * acb(str(sv)), b_a)
        P_lead.append(float((acb(2) * l_a / (B0_a * (abs(al) ** 2))).real.mid()) * 1e4)
    ax1.plot(s_grid, P_lead, color=NAVY, lw=2.2, label=r"Leading universal profile $2l/[B_0|\alpha(-ls)|^2]$ (Thm. 1.5)")
    # Overlay exact shooting at d=2e-6 and d=d_- (scaled by 1+E)
    s_ep = [r["s"] for r in p4["d2e6_samples"]]
    y_ep = []
    for r in p4["d2e6_samples"]:
        al, _, _ = inner_gamma_alpha_chi(-l_a * acb(str(r["s"])), b_a)
        Ps = float((acb(2) * l_a / (B0_a * (abs(al) ** 2))).real.mid()) * 1e4
        y_ep.append(Ps * (1.0 + r["E"]))
    ax1.scatter(s_ep, y_ep, color=TEAL, marker="o", s=26, zorder=5, label=r"Exact shooting at $d=2\times 10^{-6}$ ($|E|\leq 2.1\times 10^{-4}$)")
    s_dm = [r["s"] for r in p5["profile_d_minus"][::2]]
    y_dm = []
    for r in p5["profile_d_minus"][::2]:
        al, _, _ = inner_gamma_alpha_chi(-l_a * acb(str(r["s"])), b_a)
        Ps = float((acb(2) * l_a / (B0_a * (abs(al) ** 2))).real.mid()) * 1e4
        y_dm.append(Ps * (1.0 + r["E"]))
    ax1.scatter(s_dm, y_dm, color=CRIMSON, marker="x", s=28, zorder=6, label=r"Exact shooting at $d_- \approx 1.312\times 10^{-4}$ ($1\%$ shortfall)")
    ax1.set_xlim(-0.02, 1.03)
    ax1.set_ylim(1.4, 3.85)
    ax1.set_xlabel(r"Scaled mass detuning $s = (v_c - v)/d$")
    ax1.set_ylabel(r"Scaled rate $10^4\,\mathrm{Im}\,\omega / [(v_c - v)d^\nu]$")
    ax1.set_title(r"(a) Near-extremal dipole growth profile (Thm. 1.5)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.4)
    ax1.grid(alpha=0.22)

    # Panel (b): Decade convergence of |E(d,1)| and cloud shift across d=1e-2..1e-10
    dec = p3["decade_rows"]
    ds_dec = [r["d"] for r in dec]
    absE_dec = [abs(r["E_s1"]) for r in dec]
    cld_err = [abs(r["cloud_scaled"] - p3["cloud_frac_coeff"]) for r in dec]
    ax2.loglog(ds_dec, absE_dec, color=NAVY, marker="o", lw=2.0, label=r"Unit-detuning shortfall $|E(d,1)|$")
    ax2.loglog(ds_dec, cld_err, color=CRIMSON, marker="s", ls="--", lw=1.9, label=r"Cloud residual $|(v_c-v_0+\frac{d}{4l})/d^{1+\nu} + \frac{G_1(0)}{U_0}|$")
    d_ref = np.geomspace(1e-10, 1e-2, 50)
    ax2.loglog(d_ref, 8.35 * d_ref * np.log(1.0 / d_ref), color=TEAL, ls=":", lw=1.5, label=r"$|C_2(1)|\,d\log(1/d)$ scaling (Cor. 1.6)")
    ax2.invert_xaxis()
    ax2.set_ylim(1e-10, 2.0)
    ax2.set_xlabel(r"Horizon gap $d = 2\sqrt{1 - a^2}$")
    ax2.set_ylabel(r"Relative error / cloud residual")
    ax2.set_title(r"(b) Decade convergence as $d\downarrow 0$ (Thm. 1.5, Cor. 1.6)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.4)
    ax2.grid(True, which="both", alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig3_near_extremal_growth")

    # ------------------------------------------------------------------
    # FIG 4: Three-variable expansion coefficients & Cyg X-1 breakdown
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    # Panel (a): C1(s), C2(s) across s in [0, 1]
    s_c = np.linspace(0.02, 1.0, 50)
    C1_arr, C2_arr = [], []
    j_a = acb(str(p1["j"]))
    beta_a = acb(str(p1["beta"]))
    nu_a = acb(str(p1["nu"]))
    eta_star = -acb(1) / (acb(4) * l_a)
    _, _, G1_0 = inner_gamma_alpha_chi(acb(0), b_a)
    hs = acb("1e-12")
    for sv in s_c:
        sc = acb(str(sv))
        z0 = -l_a * sc
        eta0 = eta_star - sc
        g0 = inner_gamma_alpha_chi(z0, b_a)[2]
        gp = (inner_gamma_alpha_chi(z0 + hs, b_a)[2] - inner_gamma_alpha_chi(z0 - hs, b_a)[2]) / (acb(2) * hs)
        Ag = g0 - G1_0
        C1_arr.append(float(((gp.real * g0.imag + Ag.real * gp.imag) / (B0_a * g0.imag)).real.mid()))
        a1 = (b_a * b_a - acb(1) + acb(4) * z0) / (acb(2) * b_a)
        K0 = acb(2) * beta_a * a1 - beta_a * (acb(1) + acb(2) * b_a) - (eta0 * (acb(1) + j_a) - (z0 - acb("0.25")) * (acb(7) + j_a) - beta_a * (b_a + acb(1)))
        C2_arr.append(float((acb(2) * K0 / (acb(1) + nu_a)).real.mid()))
    ax1.plot(s_c, C1_arr, color=TEAL, lw=2.1, label=r"Fractional coeff. $C_1(s) > 0$ (coeff. of $d^\nu$)")
    ax1.plot(s_c, C2_arr, color=CRIMSON, ls="--", lw=2.1, label=r"Logarithmic coeff. $C_2(s) < 0$ (coeff. of $d\log(1/d)$)")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(-9.2, 1.8)
    ax1.set_xlabel(r"Scaled mass detuning $s = (v_c - v)/d$")
    ax1.set_ylabel(r"Expansion coefficient value")
    ax1.set_title(r"(a) Three-variable expansion coefficients (Thm. 1.7)")
    ax1.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.6)
    ax1.grid(alpha=0.22)

    # Panel (b): Breakdown of truncated expansion at 2021 Cyg X-1 (d=0.1095, s=0.1532)
    # Ratios of partial sums to exact shooting rate (4.054, 4.189, 1.216, -1.282, -1.278)
    labels_ps = ["Lead\n($1$)", r"$+C_1 d^\nu$", r"$+C_2 d\ln\frac{1}{d}$", r"$+C_3 d$", r"$+C_4 d^{2\nu}$"]
    ratios_ps = [4.054, 4.189, 1.216, -1.282, -1.278]
    cols_ps = [NAVY, NAVY, TEAL, CRIMSON, CRIMSON]
    ax2.bar(np.arange(len(labels_ps)), ratios_ps, width=0.55, color=cols_ps, edgecolor="black", lw=0.9, alpha=0.85)
    ax2.axhline(1.0, color="black", ls="--", lw=1.4, label=r"Exact shooting rate ($1.000$)")
    ax2.axhline(0.0, color="black", lw=0.8)
    for idx_b, rv in enumerate(ratios_ps):
        va = "bottom" if rv > 0 else "top"
        off = 0.14 if rv > 0 else -0.14
        ax2.text(idx_b, rv + off, f"{rv:+.2f}", ha="center", va=va, fontsize=8.0)
    ax2.set_xticks(np.arange(len(labels_ps)))
    ax2.set_xticklabels(labels_ps, fontsize=7.8)
    ax2.set_ylim(-2.1, 5.1)
    ax2.set_ylabel(r"Partial sum / exact ODE growth rate")
    ax2.set_title(r"(b) Extrapolation failure at Cyg X-1 ($d=0.110$, Sec. 5)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.8)
    ax2.grid(axis="y", alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig4_threevar_expansion_and_cygx1")

    # ------------------------------------------------------------------
    # FIG 5: Theorem 1.8 (396-disk circular ball bounds & d=2e-6 profile)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    zc_d, minF_d, minReL_d, maxLmb_d, maxdL_d = [], [], [], [], []
    with open(DATA_DIR / "local_disks.csv", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            zc_d.append(float(row["z_center"]))
            minF_d.append(float(row["min_abs_F0"]))
            minReL_d.append(float(row["min_Re_L0"]))
            maxLmb_d.append(float(row["max_abs_L0_minus_b"]))
            maxdL_d.append(float(row["max_abs_dz_L0"]))
    ax1.plot(zc_d, minF_d, color=NAVY, lw=2.0, label=r"Certified $\min|F_0| > 1.56$")
    ax1.plot(zc_d, maxdL_d, color=CRIMSON, ls="--", lw=1.8, label=r"Certified $\max|\partial_z L_0| < 0.88$")
    ax1.plot(zc_d, minReL_d, color=TEAL, ls="-.", lw=1.8, label=r"Certified $\min\mathrm{Re}\,L_0 > 0.46$")
    ax1.plot(zc_d, maxLmb_d, color=AMBER, ls=":", lw=1.8, label=r"Certified $\max|L_0 - b| < 0.31$")
    ax1.axhline(1.56, color=NAVY, lw=0.8, alpha=0.5)
    ax1.axhline(0.88, color=CRIMSON, lw=0.8, alpha=0.5)
    ax1.axhline(0.46, color=TEAL, lw=0.8, alpha=0.5)
    ax1.set_xlim(-0.80, 0.02)
    ax1.set_ylim(0.0, 2.95)
    ax1.set_xlabel(r"Complex disk center $z_c \in [-0.79, 0]$ (396 disks, radius $0.004$)")
    ax1.set_ylabel(r"Rigorous circular-disk bound")
    ax1.set_title(r"(a) Certified 396-disk horizon bounds (Thm. 1.8)")
    ax1.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.95, fontsize=7.0, columnspacing=0.9)
    ax1.grid(alpha=0.22)

    # Panel (b): Exact relative error |E(d, s)| at d=2e-6 vs certified 0.9% bound
    s2 = [r["s"] for r in p4["d2e6_samples"]]
    E2 = [100.0 * abs(r["E"]) for r in p4["d2e6_samples"]]
    ax2.plot(s2, E2, color=NAVY, marker="o", lw=2.1, label=r"Exact $|E(2\times 10^{-6}, s)|$ (%)")
    ax2.axhline(0.9, color=CRIMSON, ls="--", lw=1.8, label=r"Certified uniform bound $0.9\%$ (Thm. 1.8)")
    ax2.fill_between([0.0, 1.0], 0.0, 0.9, color=LIGHT_TEAL, alpha=0.35)
    ax2.set_xlim(0.0, 1.03)
    ax2.set_ylim(0.0, 1.08)
    ax2.set_xlabel(r"Scaled mass detuning $s = (v_c - v)/d$")
    ax2.set_ylabel(r"Absolute relative error $|E|$ (%)")
    ax2.set_title(r"(b) Certified $<0.9\%$ margin at $d=2\times 10^{-6}$ (Thm. 1.8)")
    ax2.legend(loc="center right", frameon=True, framealpha=0.95, fontsize=7.8)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig5_thm10_396_disks")

    # ------------------------------------------------------------------
    # FIG 6: Theorem 1.11 (768-bit ARB 1% crossing bracket & s-profile)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    # Panel (a): Tight bracket tau in [0, 1] showing certified E(d,1) + 0.01 envelope
    cr = {r["label"]: r for r in p5["certified_rows"]}
    tau_g = np.linspace(0.0, 1.0, 100)
    # Propagate d_- enclosure with certified derivative bounds [-69, -68] * 1e-25 in units of 1e-24
    lo_0 = cr["d_minus"]["E_plus_01_lo"] * 1e24
    hi_0 = cr["d_minus"]["E_plus_01_hi"] * 1e24
    lo_line = lo_0 + (p5["Ed_lo"] * 0.1) * tau_g
    hi_line = hi_0 + (p5["Ed_hi"] * 0.1) * tau_g
    ax1.fill_between(tau_g, lo_line, hi_line, color=LIGHT_NAVY, alpha=0.8, label=r"Certified slope band ($-69 < \partial_d E < -68$)")
    ax1.plot(tau_g, lo_line, color=NAVY, lw=1.6)
    ax1.plot(tau_g, hi_line, color=NAVY, lw=1.6)
    ax1.scatter([0.0, 1.0], [0.5 * (lo_0 + hi_0), 0.5 * (cr["d_plus"]["E_plus_01_lo"] + cr["d_plus"]["E_plus_01_hi"]) * 1e24],
                color=CRIMSON, s=36, zorder=6, label=r"768-bit ARB endpoint balls ($d_-, d_+$)")
    ax1.axhline(0.0, color="black", ls="--", lw=1.3, label=r"Exact $1\%$ crossing $E(d_\times, 1) = -0.01$")
    ax1.set_xlim(-0.05, 1.05)
    ax1.set_ylim(-5.2, 4.2)
    ax1.set_xlabel(r"Bracket coordinate $\tau = (d - d_-)/10^{-25}$")
    ax1.set_ylabel(r"Scaled margin $10^{24}[E(d, 1) + 0.01]$")
    ax1.set_title(r"(a) 768-bit ARB crossing in $[d_-, d_+]$ (Thm. 1.11)")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.95, fontsize=7.4)
    ax1.grid(alpha=0.22)

    # Panel (b): Detuning profile E(d_-, s) across s in [0, 1]
    sp = [r["s"] for r in p5["profile_d_minus"]]
    Ep = [100.0 * r["E"] for r in p5["profile_d_minus"]]
    ax2.plot(sp, Ep, color=NAVY, marker="o", ms=3.5, lw=2.0, label=r"Signed error $E(d_-, s)$ (%)")
    ax2.axhline(-1.0, color=CRIMSON, ls="--", lw=1.6, label=r"One-percent shortfall ($E = -1.00\%$)")
    ax2.annotate(r"Certified $\partial_s E(d,1)\in(-0.007,-0.006)$",
                 xy=(0.98, -0.99), xytext=(0.30, -0.92),
                 arrowprops=dict(arrowstyle="->", color="black", lw=1.0), fontsize=7.8)
    ax2.set_xlim(0.0, 1.03)
    ax2.set_ylim(-1.08, -0.20)
    ax2.set_xlabel(r"Scaled mass detuning $s = (v_c - v)/d$")
    ax2.set_ylabel(r"Signed relative discrepancy $E(d_-, s)$ (%)")
    ax2.set_title(r"(b) Monotone shortfall to $s=1$ at $d_-$ (Thm. 1.11)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.8)
    ax2.grid(alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig6_thm12_one_percent_crossing")

    # ------------------------------------------------------------------
    # FIG 7: Observational GWTC-3 + MNS catalog ceilings & gap resolution
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.95))
    sel_gw = sorted([r for r in cats["gwtc3_confident"] if r["flag"] == "selected_bbh"], key=lambda x: x["E_U_peV"])
    sel_mns = sorted([r for r in cats["mns_table1"] if r["selected_two_sided"]], key=lambda x: x["E_U_peV"])
    y_gw = np.arange(len(sel_gw))
    ax1.hlines(y_gw, [r["E_U_peV"] for r in sel_gw], [r["E_U_box_peV"] for r in sel_gw], color=NAVY, lw=1.5, alpha=0.8)
    ax1.scatter([r["E_U_peV"] for r in sel_gw], y_gw, color=NAVY, s=16, label=r"30 GWTC-3 BBHs (central $E_U$ & box bar)")
    y_mns = np.arange(len(sel_gw) + 2, len(sel_gw) + 2 + len(sel_mns))
    ax1.hlines(y_mns, [r["E_U_peV"] for r in sel_mns], [r["E_U_box_peV"] for r in sel_mns], color=CRIMSON, lw=2.0)
    ax1.scatter([r["E_U_peV"] for r in sel_mns], y_mns, color=CRIMSON, marker="s", s=24, label=r"6 MNS X-ray binaries (two-sided fits)")
    ax1.axvline(1.990, color=NAVY, ls=":", lw=1.2, label=r"Max GWTC-3 box ceiling ($1.990\,\mathrm{peV}$)")
    ax1.set_yticks([0, 14, 29, 32, 37])
    ax1.set_yticklabels(["GW200220", "Median BBH", "GW191129", "A0620-00", "LMC X-1"], fontsize=7.6)
    ax1.set_xlim(0.0, 6.2)
    ax1.set_xlabel(r"Dipole $m=1$ exclusion ceiling $E_U$ ($\mathrm{peV}$)")
    ax1.set_title(r"(a) GWTC-3 & X-ray binary $m=1$ ceilings (Sec. 5)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.2)
    ax1.grid(axis="x", alpha=0.22)

    # Panel (b): Resolution test — gap ratio d / d_+ vs mass-shift ratio (48 positive-spin rows with mass errors)
    d_cross = 0.0001312180834430712739302
    g_gw = [r["d_central"] / d_cross for r in cats["gwtc3_confident"]]
    m_gw = [r["mass_shift_frac"] / 0.0002377 for r in cats["gwtc3_confident"]]
    g_mns = [r["d_central"] / d_cross for r in cats["mns_table1"] if r["mass_shift_frac"] is not None]
    m_mns = [r["mass_shift_frac"] / 0.0002377 for r in cats["mns_table1"] if r["mass_shift_frac"] is not None]
    g_cyg = [r["d_central"] / d_cross for r in cats["cygx1_models"] if r["a"] > 0]
    m_cyg = [r["mass_shift_frac"] / 0.0002377 for r in cats["cygx1_models"] if r["a"] > 0]
    ax2.loglog(g_gw, m_gw, "o", color=NAVY, ms=4.5, alpha=0.85, label=r"GWTC-3 confident ($35$ events)")
    ax2.loglog(g_mns, m_mns, "s", color=TEAL, ms=5.5, label=r"MNS X-ray binaries ($9$ with $\Delta M$)")
    ax2.loglog(g_cyg, m_cyg, "^", color=CRIMSON, ms=6.5, label=r"Cyg X-1 2021 / 2024 models ($4$ spinning)")
    ax2.axvline(1.0, color="black", ls="--", lw=1.2, label=r"Crossing gap $d = d_+$ (Thm. 1.11)")
    ax2.axhline(1.0, color=SLATE, ls=":", lw=1.2, label=r"Unit detuning width ($0.0238\%$)")
    ax2.set_xlim(0.5, 4e4)
    ax2.set_ylim(0.5, 6e3)
    ax2.set_xlabel(r"Central / boundary horizon-gap ratio $d / d_+$")
    ax2.set_ylabel(r"Upper mass shift / Thm. 1.11 band width")
    ax2.set_title(r"(b) Observational resolution vs near-extremal regime")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=7.2)
    ax2.grid(True, which="both", alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig7_catalog_gwtc3_mns")

    # ------------------------------------------------------------------
    # FIG 8: Cyg X-1 5-model dependence & conditional 90-e-fold benchmark
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.85))
    cy = cats["cygx1_models"]
    y_c = np.arange(len(cy))
    lbls_c = ["2021 limit\n($a>0.9985$)", "2024 Mod. 1\n($a=0.87$)", "2024 Mod. 2\n($a=0.90$)", "2024 Mod. 3\n($a=0.986$)", "2024 Mod. 4\n($a=0.00$)"]
    ax1.hlines(y_c, [r["E_U_peV"] for r in cy], [r["E_U_box_peV"] for r in cy], color=CRIMSON, lw=2.4, label=r"Conservative box ceiling (high $a$, low $M$)")
    ax1.hlines(y_c - 0.14, [r["E_k_peV"] for r in cy], [r["E_L_peV"] for r in cy], color=TEAL, lw=3.2, label=r"Guaranteed growth band $(E_k, E_L]$")
    ax1.scatter([r["E_U_peV"] for r in cy], y_c, color=NAVY, s=36, zorder=6, label=r"Central $m=1$ ceiling $E_U$")
    ax1.axvline(3.0, color="black", ls="--", lw=1.4, label=r"Diagnostic $E_b = 3.0\,\mathrm{peV}$")
    ax1.set_yticks(y_c)
    ax1.set_yticklabels(lbls_c, fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.1, 4.0)
    ax1.set_ylim(5.45, -0.55)
    ax1.set_xlabel(r"Scalar rest energy $E_b$ ($\mathrm{peV}$, at $M = 21.2 \pm 2.2\,M_\odot$)")
    ax1.set_title(r"(a) Same source (Cyg X-1), five spin inferences (Sec. 5)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=7.0)
    ax1.grid(axis="x", alpha=0.22)

    # Panel (b): Conditional 90-e-fold timescale tau_90(E_b) for historical Cyg X-1 (14.8 M_sun, a=0.95)
    # Computed via exact Nollert-tailed Leaver continued fraction across [0.217, 3.334] peV in flint!
    flint.ctx.dps = 40
    from certify_superradiance import angular_A0_arb, secant_solve_acb
    C_peV = cats["constants"]["C_peV"]
    T_sun = cats["constants"]["T_sun_s"]
    a95 = acb("0.95")
    k95_f, L95_f, U95_f, _ = thm2_bounds(0.95, m=1)
    r_plus_95 = 1.0 + math.sqrt(1.0 - 0.95 * 0.95)

    def leaver_nollert(a, v, w, m=1, N_rad=4000, ang_levels=12):
        e = (acb(1) - a * a).sqrt()
        p = acb(1) + e
        d = acb(2) * e
        k = acb(m) * a / (acb(2) * p)
        A = angular_A0_arb(a * a * (v - w * w), m=m, max_levels=ang_levels, passes=40, rigorous_tail=False)
        lam = (v - w * w).sqrt()
        if float(lam.real.mid()) < 0:
            lam = -lam
        rho = acb(0, -2) * p * (w - k) / d
        sigma = (acb(2) * w * w - v) / lam - acb(1)
        u0 = acb(1) + acb(2) * rho
        u1 = acb(-2) * (acb(1) + acb(2) * rho) + acb(2) * sigma - acb(2) * lam * d
        u2 = (acb(1) + acb(2) * rho) - acb(2) * sigma
        def eval_cpoly(Z):
            omz = acb(1) - Z
            x = d * Z / omz
            r = p + x
            Delta = x * (x + d)
            B = r * r + a * a
            Q = A + v * r * r + a * a * w * w - acb(2 * m) * a * w - (B * w - acb(m) * a) ** 2 / Delta
            g = rho / Z + sigma / omz - lam * d / (omz * omz)
            gp = -rho / (Z * Z) + sigma / (omz * omz) - acb(2) * lam * d / (omz ** 3)
            return (omz * omz) * (Z * (gp + g * g) + g) - Q
        y1 = eval_cpoly(acb(1) / acb(4))
        y2 = eval_cpoly(acb(3) / acb(4))
        c1 = acb(2) * (y2 - y1)
        c0 = y1 - c1 / acb(4)
        ratio = acb(1) - (acb(2) * lam * d / acb(N_rad)).sqrt()
        for j in range(N_rad, 0, -1):
            aj = acb(j + 1) * (acb(j) + u0)
            bj = acb(-2 * j * (j - 1)) + u1 * acb(j) + c0
            gj = acb(j - 1) * (acb(j - 2) + u2) + c1
            ratio = -gj / (bj + aj * ratio)
        return c0 + u0 * ratio

    mu_pts = [0.024, 0.025, 0.030, 0.040, 0.055, 0.080, 0.120, 0.170, 0.230, 0.290, 0.335, 0.355, 0.365, 0.369, 0.36924]
    Eb_pts, tau_pts = [], []
    for mu_f in mu_pts:
        vt = acb(str(mu_f)) ** 2
        detw = (1.0 / 48.0) * (0.95 - 2.0 * r_plus_95 * mu_f) * (mu_f ** 9)
        w_re0 = mu_f * (1.0 - mu_f * mu_f / 8.0) if mu_f < 0.34 else min(mu_f * (1.0 - mu_f * mu_f / 8.0), k95_f - 1e-4)
        w_im0 = max(1e-22, abs(detw)) if mu_f < 0.34 else (1e-11 if mu_f > 0.369 else 1e-8)
        N_r = 12000 if mu_f < 0.035 else (4000 if mu_f < 0.08 else 1500)
        ws, _ = secant_solve_acb(
            lambda ww: leaver_nollert(a95, vt, ww, m=1, N_rad=N_r, ang_levels=12),
            acb(str(w_re0), str(w_im0)), acb(str(w_re0 * (1.0 + 1e-8)), str(w_im0 * 1.02)), tol=1e-24, max_it=30
        )
        wim = float(ws.imag.mid())
        if wim > 0:
            tau_yr = 90.0 * T_sun * 14.8 / (365.25 * 86400.0 * wim)
            Eb_pts.append(C_peV * mu_f / 14.8)
            tau_pts.append(tau_yr / 1e6)  # Myr
    ax2.semilogy(Eb_pts, tau_pts, color=NAVY, marker="o", ms=3.8, lw=2.0, label=r"Conditional $\tau_{90}(E_b)$ ($14.8\,M_\odot$, $a=0.95$)")
    ax2.axhline(4.8, color=CRIMSON, ls="--", lw=1.6, label=r"Lower age benchmark $4.8\,\mathrm{Myr}$")
    ax2.axvspan(C_peV * k95_f / 14.8, C_peV * L95_f / 14.8, color=LIGHT_TEAL, alpha=0.65, label=r"Guaranteed growth $(E_k, E_L]$")
    ax2.axvline(C_peV * U95_f / 14.8, color=AMBER, ls=":", lw=1.5, label=r"Analytic $m=1$ ceiling ($3.335\,\mathrm{peV}$)")
    ax2.set_xlim(0.0, 3.6)
    ax2.set_ylim(1e-10, 1e2)
    ax2.set_xlabel(r"Scalar rest energy $E_b$ ($\mathrm{peV}$)")
    ax2.set_ylabel(r"Conditional 90-$e$-fold time $\tau_{90}$ ($\mathrm{Myr}$)")
    ax2.set_title(r"(b) Conditional timescale test (historical Cyg X-1)")
    ax2.legend(loc="center", bbox_to_anchor=(0.60, 0.68), frameon=True, framealpha=0.95, fontsize=7.0)
    ax2.grid(True, which="both", alpha=0.22)
    fig.tight_layout(w_pad=2.2)
    save_fig(fig, "fig8_cygx1_model_dependence")
    print("GENERATED ALL 8 PURE-BLACK VECTOR PDF FIGURES FOR Q06!")


if __name__ == "__main__":
    main()
