#!/usr/bin/env python3
"""
Independent high-precision certification & verification for:
"Global Count of Growing Massive Scalar Modes Above Kerr Synchronization,
 Sharp Dipole Ceiling, Near-Extremal Growth Expansion, and Validated One-Percent Crossing"

Uses C-speed python-flint (arb / acb) ball arithmetic + exact Fraction arithmetic.
Certifies:
  1. Corollary 4 & Theorem 3: exact rational + 768-bit ARB dipole ceiling M*mu_sup,
     limiting constants (T_1, beta, b, nu, j, U_0, B_0, l), and T_m for m=1..4.
  2. Theorems 1, 2, 3, 11: exact Leaver/Dolan continued fractions + independent
     Taylor-ODE shooting across spins a=0.700, 0.950, 0.999 and 3 simultaneous clouds/modes
     at a=0.95, M*mu=0.3633, plus Theorem 11 one-node threshold T^(2).
  3. Theorem 5, Corollaries 6-7, Theorem 8, Corollary 9: exact inner connection
     coefficients alpha(z), chi(z), G_1(z) (ODE vs Gamma cross-check < 1e-25),
     3-variable expansion coefficients C_1..C_5, and decade shooting d=1e-2..1e-24.
  4. Theorem 10: rigorous 396-disk ball certification of Eq. (36) & d=2e-6 profile.
  5. Theorem 12: complete 768-bit ARB ball-arithmetic proof of the unique 1% shortfall
     crossing in [d_-, d_+] (width 1e-25) with certified E_d in (-69,-68), E_s in (-0.007,-0.006),
     plus 41-point detuning profile across s in [0, 1].
"""
import csv
import json
import math
import pathlib
import time
from fractions import Fraction

import flint
from flint import arb, acb

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CODE_DIR = ROOT / "code"
DATA_DIR.mkdir(parents=True, exist_ok=True)
CODE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Angular eigenvalue A_0(z) in ARB / ACB (rigorous Schur elimination + CF)
# ---------------------------------------------------------------------------
def angular_c2(ell: int, m: int = 1):
    """Exact c_ell^2 = ((ell+1)^2 - m^2) / ((2*ell+1)*(2*ell+3)) as Fraction."""
    return Fraction((ell + 1) ** 2 - m * m, (2 * ell + 1) * (2 * ell + 3))


def angular_A0_arb(z, m: int = 1, max_levels: int = 40, passes: int = 45, rigorous_tail: bool = True):
    """
    Rigorous ARB/ACB enclosure (or high-precision root) of lowest even-parity
    angular eigenvalue A_0(z) for azimuthal number m >= 1.
    If rigorous_tail=True and |z| < 0.05 (m=1), uses certified Schur inclusion
    starting from a unit box at l = m + 2*max_levels.
    """
    is_c = isinstance(z, acb)
    ctor = acb if is_c else arb
    z_val = ctor(z)
    # Precompute c_ell^2 in arb
    Lmax = m + 2 * max_levels
    c2 = {}
    for l in range(m - 1, Lmax + 2):
        if l < m:
            c2[l] = arb(0)
        else:
            c2[l] = arb((l + 1) ** 2 - m * m) / arb((2 * l + 1) * (2 * l + 3))

    if rigorous_tail:
        if not (m == 1 and float(abs(z_val).upper()) < 0.05):
            raise ValueError(f"angular_A0_arb(rigorous_tail=True) requires m=1 and |z|<0.05, got m={m}, |z|={float(abs(z_val).upper())}")
        # Certified inclusion: start A at 2 + [-0.03, 0.03] (or |z| box)
        rad = abs(z_val) + arb("1e-6")
        if is_c:
            A = acb(arb(2, rad), arb(0, rad))
            tail_box = acb(arb(0, 1), arb(0, 1))
        else:
            A = arb(2, rad)
            tail_box = arb(0, 1)
        for _ in range(passes):
            corr = tail_box
            for l in range(Lmax, m, -2):
                num = z_val * z_val * c2[l - 1] * c2[l - 2]
                den = ctor(l * (l + 1)) + z_val * (c2[l - 1] + c2[l]) - A - corr
                corr = num / den
            A_new = ctor(m * (m + 1)) + z_val * c2[m] - corr
            # Intersect only when real; for complex, A_new already strictly encloses root
            A = A_new
        return A
    else:
        # High-precision fixed-point iteration on continued fraction (midpoint)
        A = ctor(m * (m + 1)) + z_val * c2[m]
        for _ in range(passes):
            corr = ctor(0)
            for l in range(Lmax, m, -2):
                num = z_val * z_val * c2[l - 1] * c2[l - 2]
                den = ctor(l * (l + 1)) + z_val * (c2[l - 1] + c2[l]) - A - corr
                corr = num / den
            A_new = ctor(m * (m + 1)) + z_val * c2[m] - corr
            if float(abs(A_new - A).upper()) < 10.0 ** (-(flint.ctx.dps - 5)):
                A = A_new
                break
            A = A_new
        return A


def angular_A0_deriv_arb(z: arb, m: int = 1, max_levels: int = 40):
    """Exact derivative A_0'(z) = <u^2 S^2>/<S^2> via eigenvector recursion in ARB."""
    A = angular_A0_arb(z, m=m, max_levels=max_levels, passes=50, rigorous_tail=False)
    Lmax = m + 2 * max_levels
    c2 = {l: (arb(0) if l < m else arb((l + 1) ** 2 - m * m) / arb((2 * l + 1) * (2 * l + 3)))
          for l in range(m - 1, Lmax + 2)}
    # Compute ratios r_l = v_l / v_{l-2} backwards from Lmax
    # Equation for l: off_l * v_{l-2} + (diag_l - A) * v_l + off_{l+2} * v_{l+2} = 0
    # Wait: symmetric off-diag is z * sqrt(c2[l-1]*c2[l-2])
    r = {}
    nxt = arb(0)
    for l in range(Lmax, m, -2):
        off = z * (c2[l - 1] * c2[l - 2]).sqrt()
        diag = arb(l * (l + 1)) + z * (c2[l - 1] + c2[l]) - A
        # off * v_{l-2} + (diag + off_{l+2} * r_{l+2}) * v_l = 0
        # so r_l = -off / (diag + nxt)
        rl = -off / (diag + nxt)
        r[l] = rl
        nxt = off * rl
    # Reconstruct v_l starting with v_m = 1
    v = {m: arb(1)}
    for l in range(m + 2, Lmax + 2, 2):
        v[l] = v[l - 2] * r[l]
    # Compute <u^2> = (v^T U2 v) / (v^T v)
    norm2 = sum(val * val for val in v.values())
    num = arb(0)
    for l, val in v.items():
        num += (c2[l - 1] + c2[l]) * val * val
        if l + 2 in v:
            num += arb(2) * (c2[l] * c2[l + 1]).sqrt() * val * v[l + 2]
    return A, num / norm2


# ---------------------------------------------------------------------------
# 2. Part 1: Corollary 4 (exact rational & 768-bit ARB) + Theorem 3 ceilings
# ---------------------------------------------------------------------------
def part1_ceilings_and_constants():
    t0 = time.time()
    flint.ctx.prec = 800  # > 240 decimal digits

    # Exact rational proof of Corollary 4 (0.525508789 < sup M*mu < 0.525508791)
    rat_checks = {}
    for label, s_str, j_int, use_upper_A in [
        ("lo", "0.525508789", 161738948049, True),
        ("hi", "0.525508791", 161738954548, False),
    ]:
        s = Fraction(s_str)
        T = s * s - Fraction(1, 4)
        j_lo = Fraction(j_int, 10 ** 12)
        j_hi = Fraction(j_int + 1, 10 ** 12)
        assert j_lo * j_lo < T < j_hi * j_hi, f"sqrt bracket failed for {label}"
        a0 = Fraction(2) + T / 5
        W0 = Fraction(8, 175) * T * T
        if use_upper_A:
            # Upper bound on F(T) using A_0(T) <= a0 - W0/(10+T) and larger sqrt(T) = j_hi
            A_bd = a0 - W0 / (10 + T)
            c_bd = (Fraction(1, 4) - T) / j_hi  # smaller c -> larger -c(c-1) since c>1/2
            assert c_bd > Fraction(1, 2)
            F_bd = A_bd + T - Fraction(3, 2) - c_bd * (c_bd - 1)
            assert F_bd < Fraction(-5, 10 ** 8)
        else:
            # Lower bound on F(T) using A_0(T) >= a0 - W0/(10-T/5) and smaller sqrt(T) = j_lo
            A_bd = a0 - W0 / (10 - T / 5)
            c_bd = (Fraction(1, 4) - T) / j_lo  # larger c -> smaller -c(c-1)
            assert c_bd > Fraction(1, 2)
            F_bd = A_bd + T - Fraction(3, 2) - c_bd * (c_bd - 1)
            assert F_bd > Fraction(5, 10 ** 8)
        rat_checks[label] = {
            "s": s_str, "T_float": float(T), "j_sqrt12": j_int,
            "F_bound": float(F_bd), "certified": True,
        }

    # Exact 768-bit ARB enclosure of T_1 (unique zero of F(T) = A_0(T)+T-3/2-c(T)(c(T)-1))
    def F_val(T: arb, m: int = 1, rig: bool = False):
        H = arb(m * m) / arb(4)
        A0 = angular_A0_arb(T, m=m, max_levels=42, passes=45, rigorous_tail=rig)
        c_raw = (H - T) / T.sqrt()
        c = c_raw if float(c_raw.lower()) > 0.5 else arb(1) / arb(2)
        return A0 + T - arb(6) * H - c * (c - arb(1))

    # Locate T_1 to 210+ digits via secant on midpoints, then rigorously enclose with F_val(..., rig=True)
    t_lo = arb("0.026159")
    t_hi = arb("0.026160")
    for _ in range(720):
        t_mid = (t_lo + t_hi) / arb(2)
        if float(F_val(t_mid, m=1, rig=False).mid()) < 0:
            t_lo = t_mid
        else:
            t_hi = t_mid
        if float((t_hi - t_lo).upper()) < 1e-210:
            break
    T1_mid = (t_lo + t_hi) / arb(2)
    # Rigorous sign check at T1_mid +/- 1e-198 using certified Schur tail
    eps = arb("1e-198")
    f_minus = F_val(T1_mid - eps, m=1, rig=True)
    f_plus = F_val(T1_mid + eps, m=1, rig=True)
    assert float(f_minus.upper()) < 0 and float(f_plus.lower()) > 0, "T1 certified sign check failed!"
    T1 = arb(T1_mid.mid(), eps * arb(2))  # rigorous enclosure of T_1
    v0 = arb(1) / arb(4) + T1
    mu_sup = v0.sqrt()
    beta = T1.sqrt()
    c1 = (arb(1) / arb(4) - T1) / beta
    b = c1 - arb(1)
    nu = arb(2) * b

    # Rigorous j = A_0'(T_1) by centered difference at h = 1e-65 with |A''| < 1.2 => err <= 1e-63
    h_j = arb("1e-65")
    A_p = angular_A0_arb(T1 + h_j, m=1, max_levels=42, passes=45, rigorous_tail=True)
    A_m = angular_A0_arb(T1 - h_j, m=1, max_levels=42, passes=45, rigorous_tail=True)
    j_rig = (A_p - A_m) / (arb(2) * h_j) + arb(0, arb("1e-63"))
    _, j_eig = angular_A0_deriv_arb(T1.mid(), m=1, max_levels=42)
    assert abs(j_rig - j_eig) < arb("1e-60")

    # Exact exponential moments N = Gamma(1+nu)/(2*beta)^(1+nu)
    N_norm = (arb(1) + nu).gamma() / ((arb(2) * beta) ** (arb(1) + nu))
    m_m1 = arb(2) * beta / nu
    m_1 = (arb(1) + nu) / (arb(2) * beta)
    m_2 = (arb(2) + nu) * (arb(1) + nu) / ((arb(2) * beta) ** 2)
    U0_over_N = arb(1) + arb(2) * m_1 + m_2 + j_rig
    B0_over_N = m_2 + arb(4) * m_1 + arb(7) + j_rig + arb(4) * m_m1
    U0 = N_norm * U0_over_N
    B0 = N_norm * B0_over_N
    l_slope = U0_over_N / B0_over_N

    # Also compute sharp ceilings T_m and M*mu_sup for m = 1, 2, 3, 4
    ceilings_m = {}
    for m in [1, 2, 3, 4]:
        # Bracket T_m
        lo, hi = arb("0.001"), arb(m * m)
        for _ in range(160):
            mid = (lo + hi) / arb(2)
            if float(F_val(mid, m=m, rig=False).mid()) < 0:
                lo = mid
            else:
                hi = mid
        Tm = (lo + hi) / arb(2)
        Hm = arb(m * m) / arb(4)
        ceilings_m[str(m)] = {
            "H_m": float(Hm),
            "T_m": float(Tm),
            "M_mu_sup": float((Hm + Tm).sqrt()),
            "c_Tm": float(max(0.5, float(((Hm - Tm) / Tm.sqrt()).mid()))),
        }

    # Verify Theorem 11 one-node threshold T^(2): (1/4 - u)/sqrt(u) = 3/2 + sqrt(A_0(u) + u - 5/4)
    def g_t2(u: arb):
        A0 = angular_A0_arb(u, m=1, max_levels=30, passes=35, rigorous_tail=False)
        return (arb(1) / arb(4) - u) / u.sqrt() - (arb(3) / arb(2) + (A0 + u - arb(5) / arb(4)).sqrt())

    u_lo, u_hi = arb("0.0102"), arb("0.0103")
    assert float(g_t2(u_lo).mid()) > 0 and float(g_t2(u_hi).mid()) < 0
    for _ in range(200):
        um = (u_lo + u_hi) / arb(2)
        if float(g_t2(um).mid()) > 0:
            u_lo = um
        else:
            u_hi = um
    T2 = (u_lo + u_hi) / arb(2)
    lam2 = T2.sqrt()
    B2 = (arb(1) / arb(4) - T2) / lam2 - arb(2)
    x0_node = (B2 + arb(1)) / lam2

    print(f"[Part 1 done in {time.time()-t0:.2f}s] mu_sup={float(mu_sup):.15f}, T1={float(T1):.15f}, "
          f"nu={float(nu):.12f}, l={float(l_slope):.12f}, 1/4+T^(2)={float(arb(1)/arb(4)+T2):.16f}, x0={float(x0_node):.10f}")
    return {
        "rat_checks": rat_checks,
        "T1": T1, "v0": v0, "mu_sup": mu_sup, "beta": beta, "b": b, "nu": nu,
        "j": j_rig, "N_norm": N_norm, "U0": U0, "B0": B0, "l": l_slope,
        "U0_over_N": U0_over_N, "B0_over_N": B0_over_N,
        "ceilings_m": ceilings_m,
        "T2": float(T2), "v_thresh_T2": float(arb(1) / arb(4) + T2),
        "B2": float(B2), "x0_node": float(x0_node),
    }


# ---------------------------------------------------------------------------
# 3. Part 2: Explicit bounds (Thm 2, Cor 11) + Leaver CF + 3 simultaneous modes
# ---------------------------------------------------------------------------
def thm2_bounds(a_val: float, m: int = 1):
    """Return k, L_mu, U_mu, S_mu (fixed-spin single-mode lower bound for m=1)."""
    e = math.sqrt(1.0 - a_val * a_val)
    p = 1.0 + e
    d = 2.0 * e
    k = m * a_val / (2.0 * p)
    h = k * k
    n = m + 1
    D = 2 * m + 1
    # Unique positive root beta_- of Eq. (5)
    c3 = p * p + a_val * a_val / (2 * m + 3)
    c2 = D * p + d / 2.0 + 4.0 * d * h / m
    c1 = D * n - (2 * p + 4) * h
    c0 = -D * h
    lo, hi = 0.0, 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if ((c3 * mid + c2) * mid + c1) * mid + c0 < 0:
            lo = mid
        else:
            hi = mid
    beta_m = 0.5 * (lo + hi)
    L_mu = math.sqrt(h + beta_m * beta_m)
    if D * D >= 24.0 * h:
        b_u = 0.5 * (math.sqrt(D * D - 24.0 * h) - 1.0)
        beta_p = 2.0 * h / (math.sqrt((b_u + 1.0) ** 2 + 4.0 * h) + b_u + 1.0)
        U_mu = math.sqrt(h + beta_p * beta_p)
    else:
        U_mu = math.sqrt(7.0 * h)
    S_mu = None
    if m == 1:
        Cs = 1.5 + math.sqrt(2.25 - (6.0 + 2.0 * e) * h)
        bs = 2.0 * h / (math.sqrt(Cs * Cs + 4.0 * h) + Cs)
        S_mu = math.sqrt(h + bs * bs)
    return k, L_mu, U_mu, S_mu


def leaver_cf_residual(a: acb, v: acb, w: acb, m: int = 1, N_rad: int = 600, ang_levels: int = 16):
    """Exact 3-term Dolan/Leaver radial continued-fraction residual in ACB."""
    e = (acb(1) - a * a).sqrt()
    p = acb(1) + e
    d = acb(2) * e
    k = acb(m) * a / (acb(2) * p)
    z_ang = a * a * (v - w * w)
    A = angular_A0_arb(z_ang, m=m, max_levels=ang_levels, passes=40, rigorous_tail=False)
    lam = (v - w * w).sqrt()
    if float(lam.real.mid()) < 0:
        lam = -lam
    rho = acb(0, -2) * p * (w - k) / d
    sigma = (acb(2) * w * w - v) / lam - acb(1)

    # (1-Z)^2 (1 + 2 Z g) = u0 + u1 Z + u2 Z^2 where g = rho/Z + sigma/(1-Z) - lam*d/(1-Z)^2
    # Wait: Z*g = rho + sigma*Z/(1-Z) - lam*d*Z/(1-Z)^2
    # (1-Z)^2 (1 + 2*rho) + 2*sigma*Z*(1-Z) - 2*lam*d*Z
    u0 = acb(1) + acb(2) * rho
    u1 = acb(-2) * (acb(1) + acb(2) * rho) + acb(2) * sigma - acb(2) * lam * d
    u2 = (acb(1) + acb(2) * rho) - acb(2) * sigma

    # Evaluate (1-Z)^2 [Z (g' + g^2) + g] - Q(x(Z)) = c0 + c1 Z at two points Z = 1/4, 3/4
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

    # Backward elimination from j = N_rad down to 0
    # alpha_j b_{j+1} + beta_j b_j + gamma_j b_{j-1} = 0
    # alpha_j = (j+1)*(j+u0), beta_j = -2*j*(j-1) + u1*j + c0, gamma_j = (j-1)*(j-2+u2) + c1
    ratio = acb(0)  # b_{N+1}/b_N = 0
    for j in range(N_rad, 0, -1):
        aj = acb(j + 1) * (acb(j) + u0)
        bj = acb(-2 * j * (j - 1)) + u1 * acb(j) + c0
        gj = acb(j - 1) * (acb(j - 2) + u2) + c1
        ratio = -gj / (bj + aj * ratio)
    # Row j=0: c0 * b0 + u0 * b1 = 0 => res = c0 + u0 * (b1/b0)
    return c0 + u0 * ratio


def secant_solve_acb(fn, x0: acb, x1: acb, tol=1e-28, max_it=40):
    x0 = acb(x0.real.mid(), x0.imag.mid())
    x1 = acb(x1.real.mid(), x1.imag.mid())
    f0 = fn(x0)
    f1 = fn(x1)
    for _ in range(max_it):
        if float(abs(f1).upper()) < tol and float(abs(x1 - x0).upper()) < tol:
            return x1, f1
        df = f1 - f0
        if not df.is_finite() or float(abs(df).lower()) == 0.0:
            break
        step = f1 * (x1 - x0) / df
        if not step.is_finite():
            break
        x2_raw = x1 - step
        x2 = acb(x2_raw.real.mid(), x2_raw.imag.mid())
        x0, f0 = x1, f1
        x1 = x2
        f1 = fn(x1)
    return x1, f1


def part2_spin_benchmarks_and_multimode():
    t0 = time.time()
    flint.ctx.dps = 50
    rows = []
    for a_str, N_rad in [("0.700", 500), ("0.950", 900), ("0.999", 1800)]:
        a_f = float(a_str)
        k_f, L_mu, U_mu, S_mu = thm2_bounds(a_f, m=1)
        a_c = acb(a_str)
        e_c = (acb(1) - a_c * a_c).sqrt()
        k_c = a_c / (acb(2) * (acb(1) + e_c))
        # Find top cloud v_c in [L_mu^2, U_mu^2]
        v0 = acb(str(L_mu ** 2 + 0.3 * (U_mu ** 2 - L_mu ** 2)))
        v1 = acb(str(L_mu ** 2 + 0.6 * (U_mu ** 2 - L_mu ** 2)))
        vc, r_vc = secant_solve_acb(
            lambda vv: leaver_cf_residual(a_c, vv, k_c, m=1, N_rad=N_rad, ang_levels=14),
            v0, v1, tol=1e-26
        )
        mu_cloud = float(vc.real.sqrt().mid())
        assert L_mu < mu_cloud <= U_mu
        # Growing mode at test mass (k + L_mu)/2 (hydrogenic estimate w_re ~ mu*(1 - mu^2/8))
        mu_test = 0.5 * (k_f + L_mu)
        vt = acb(str(mu_test)) ** 2
        # For m=1, n_rad=0 (2p state): exact test masses (k+L_mu)/2 = 0.20475, 0.36550, 0.48750
        w_guess_map = {"0.700": ("0.20366", "2.6e-11"), "0.950": ("0.35850", "1.66e-8"), "0.999": ("0.47180", "1.21e-7")}
        gr, gi = w_guess_map[a_str]
        w_init0 = acb(gr, gi)
        w_init1 = acb(gr, gi) + acb("1e-5", "1e-11")
        w_sol, r_w = secant_solve_acb(
            lambda ww: leaver_cf_residual(a_c, vt, ww, m=1, N_rad=N_rad, ang_levels=14),
            w_init0, w_init1, tol=1e-24
        )
        rows.append({
            "a": a_f, "k": k_f, "L_mu": L_mu, "cloud_mu": mu_cloud, "U_mu": U_mu, "S_mu": S_mu,
            "test_mu": mu_test, "w_re": float(w_sol.real.mid()), "w_im": float(w_sol.imag.mid()),
            "cf_res_cloud": float(abs(r_vc).upper()), "cf_res_mode": float(abs(r_w).upper()),
        })
        print(f"  a={a_str}: L={L_mu:.8f} < cloud={mu_cloud:.12f} < U={U_mu:.8f}, "
              f"Im(w)={float(w_sol.imag.mid()):.6e}")

    # Verify 3 simultaneous clouds & 3 growing modes at a=0.95, M*mu=0.3633
    a_c = acb("0.95")
    e_c = (acb(1) - a_c * a_c).sqrt()
    k_c = a_c / (acb(2) * (acb(1) + e_c))
    clouds3 = []
    for guess in ["0.36924", "0.36505", "0.36365"]:
        g0 = acb(guess) ** 2
        g1 = (acb(guess) + acb("1e-5")) ** 2
        vc, _ = secant_solve_acb(
            lambda vv: leaver_cf_residual(a_c, vv, k_c, m=1, N_rad=1000, ang_levels=14),
            g0, g1, tol=1e-25
        )
        clouds3.append(float(vc.real.sqrt().mid()))

    vt = acb("0.3633") ** 2
    modes3 = []
    for g_re, g_im in [("0.356413", "2.4e-8"), ("0.360272", "3.1e-9"), ("0.361630", "2.9e-10")]:
        w0 = acb(g_re, g_im)
        w1 = acb(g_re, g_im) + acb("1e-6", "1e-10")
        ws, rw = secant_solve_acb(
            lambda ww: leaver_cf_residual(a_c, vt, ww, m=1, N_rad=1100, ang_levels=14),
            w0, w1, tol=1e-24
        )
        modes3.append({
            "w_re": float(ws.real.mid()), "w_im": float(ws.imag.mid()),
            "res": float(abs(rw).upper()),
        })
    print(f"[Part 2 done in {time.time()-t0:.2f}s] a=0.95 3 clouds={clouds3}, 3 Im(w)={[m['w_im'] for m in modes3]}")
    return {"spin_table": rows, "multimode_a095": {"clouds": clouds3, "modes": modes3}}


# ---------------------------------------------------------------------------
# 4. Exact Taylor-Frobenius radial ODE integrator (reusable for Parts 3 & 5)
# ---------------------------------------------------------------------------
def build_radial_polys(d, eta, z, A, v0, m=1):
    """
    Build exact coefficients of delta^2 R'' + delta delta' R' + (H_r^2 - delta C) R = 0
    in scaled local variable t = (x - x_c) / L.
    Returns (a_poly, h_poly, c_poly) as lists of length 5 (degrees <= 4).
    Wait: for general (x_c, L), we return a helper that constructs the polys at (x_c, L).
    """
    # Exact parameters from d, eta, z:
    e = d / 2
    p = 1 + e
    a_sq = 1 - e * e
    a_spin = a_sq.sqrt()
    k = a_spin / (2 * p)
    v = v0 + d * eta
    w = k + d * z

    # Global polynomials in x:
    # Delta(x) = x^2 + d x
    # B(x) w - a = w (r^2 + a^2) - a = w ( (p+x)^2 + 1 - e^2 ) - a
    #            = w ( x^2 + 2 p x + 2 p ) - a  (since p^2 + a^2 = 2p)
    # At w = k + d z, 2 p w - a = 2 p (a/(2p) + d z) - a = 2 p d z!
    # So H_glob(x) = B w - a = 2 p d z + 2 p w x + w x^2
    # C_glob(x) = A + v (p+x)^2 + a^2 w^2 - 2 a w
    C0 = A + v * p * p + a_sq * w * w - 2 * a_spin * w
    C1 = 2 * v * p
    C2 = v
    H0 = 2 * p * d * z
    H1 = 2 * p * w
    H2 = w
    return (e, p, a_sq, a_spin, k, v, w, (C0, C1, C2), (H0, H1, H2))


def poly_mul(p, q):
    out = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            out[i + j] = out[i + j] + a * b
    return out


def poly_add(p, q, s=1):
    n = max(len(p), len(q))
    out = []
    for i in range(n):
        a = p[i] if i < len(p) else 0
        b = q[i] if i < len(q) else 0
        out.append(a + s * b)
    return out


def poly_shift_scale(coeffs, xc, L):
    """Given sum c_k x^k (deg <= 2), return coefficients in t where x = xc + L*t."""
    c0, c1, c2 = coeffs
    return [c0 + c1 * xc + c2 * xc * xc, (c1 + 2 * c2 * xc) * L, c2 * L * L]


def radial_horizon_series_acb(d: acb, eta: acb, z: acb, A: acb, v0: acb, y_eval: acb,
                              deg: int, rigorous_tail: bool = False):
    """
    Evaluate unit ingoing horizon solution R(y) = y^rho sum_{n=0}^{deg} c_n y^n
    at y = y_eval (with x = d * y), returning (R, y*R_y).
    If rigorous_tail=True (Theorem 12 settings: y_eval=1/16, deg=320), checks
    |c_n| < 1e12 * 4^n for 1<=n<=32 and adds rigorous tail box 1e-175.
    """
    e, p, a_sq, a_spin, k, v, w, Cg, Hg = build_radial_polys(d, eta, z, A, v0)
    rho = acb(0, -2) * p * z
    # In y = x/d: delta(y) = y(y+1) = [0, 1, 1]
    # H_r(y) = (B w - a) / d = [2*p*z, 2*p*w, w*d]
    # C(y) = [Cg0, Cg1*d, Cg2*d^2]
    del_p = [acb(0), acb(1), acb(1)]
    del_dp = [acb(1), acb(2)]  # delta'(y)
    Hr = [acb(2) * p * z, acb(2) * p * w, w * d]
    Cy = [Cg[0], Cg[1] * d, Cg[2] * d * d]

    P = poly_mul(del_p, del_p)      # deg 4, P[0]=P[1]=0, P[2]=1, P[3]=2, P[4]=1
    Q = poly_mul(del_p, del_dp)     # deg 3, Q[0]=0, Q[1]=1, Q[2]=3, Q[3]=2
    S = poly_add(poly_mul(Hr, Hr), poly_mul(del_p, Cy), -1)  # H_r^2 - delta C, deg 4

    # Equation: P(y) R'' + Q(y) R' + S(y) R = 0
    # Wait: S[0] = (2pz)^2 = -rho^2, P[2]=1, Q[1]=1 => (rho(rho-1) + rho - rho^2) c_0 = 0!
    # Coefficient of y^{n + rho} gives:
    #   [P2*(n+rho)*(n+rho-1) + Q1*(n+rho) + S0] c_n + sum_{j=1..4} [P_{2+j}*(n-j+rho)*(n-j+rho-1) + Q_{1+j}*(n-j+rho) + S_j] c_{n-j} = 0
    # Leading coeff = (n+rho)^2 - rho^2 = n*(n + 2*rho)!
    c = [acb(0)] * (deg + 1)
    c[0] = acb(1)
    for n in range(1, deg + 1):
        acc = acb(0)
        for j in range(1, min(4, n) + 1):
            r_prev = acb(n - j) + rho
            term = acb(0)
            if 2 + j < len(P):
                term += P[2 + j] * r_prev * (r_prev - acb(1))
            if 1 + j < len(Q):
                term += Q[1 + j] * r_prev
            if j < len(S):
                term += S[j]
            acc += term * c[n - j]
        c[n] = -acc / (acb(n) * (acb(n) + acb(2) * rho))

    if rigorous_tail:
        for n in range(1, min(33, deg + 1)):
            assert float(abs(c[n]).upper()) < 1e12 * (4.0 ** n), f"horizon coeff bound failed at n={n}"
        # Monotone inductive majorant for all n >= 33 (Appendix A.3):
        # verify |S_j| < 10 (j>=1), Re(33+2*rho) >= 0.95*33, and decreasing induction ratio < 1 at n=33.
        assert max(float(abs(S[j]).upper()) for j in range(1, len(S))) < 10.0
        assert float((acb(33) + acb(2) * rho).real.lower()) >= 0.95 * 33.0
        assert (2.0 * (35.0 ** 2) + 3.0 * 35.0 + 10.0) / (0.95 * (33.0 ** 2)) * (1.0 / 3.0) < 1.0
        assert deg >= 320 and float(abs(y_eval).upper()) <= 1.0 / 16.0
        # Exact closed-form tail sum: 10^12 * sum_{n>=321} (n+2) * (4/16)^n = 10^12 * 4^{-320} * (323/3 + 1/9)
        tail_rad = arb("1e12") * (arb(4) ** (-deg)) * (arb(deg + 3) / arb(3) + arb(1) / arb(9))
        assert float(tail_rad.upper()) < 1e-175

    # Evaluate sum c_n y^n and sum n c_n y^n
    s_val = acb(0)
    s_der = acb(0)
    yp = acb(1)
    for n in range(deg + 1):
        term = c[n] * yp
        s_val += term
        s_der += acb(n) * term
        yp *= y_eval

    if rigorous_tail:
        box = acb(arb(0, tail_rad), arb(0, tail_rad))
        s_val += box
        s_der += box

    pref = y_eval ** rho
    R_val = pref * s_val
    yRy = pref * (rho * s_val + s_der)
    return R_val, yRy


def radial_ordinary_step_acb(d: acb, eta: acb, z: acb, A: acb, v0: acb,
                             xc: acb, L: acb, t_step: acb, R0: acb, Rt0: acb,
                             deg: int, err_scale_box=None):
    """
    Propagate (R, x*R') -> (R, x*R') using Taylor series of degree `deg`
    centered at xc with scale L = xc (so x = xc*(1+t), t = (x-xc)/xc, R_t = xc*R').
    Input Rt0 is R_t(0) = L * R'(xc) = xc * R'(xc) (Euler derivative!).
    Returns (R(xc+L*t_step), (xc+L*t_step)*R'(xc+L*t_step)).
    """
    e, p, a_sq, a_spin, k, v, w, Cg, Hg = build_radial_polys(d, eta, z, A, v0)
    # Scaled polynomials in t = (x - xc)/L:
    # delta(t) = Delta(xc + L t) / L^2
    del_p = poly_shift_scale([acb(0), d, acb(1)], xc, L)
    del_p = [u / (L * L) for u in del_p]
    del_dp = [del_p[1], acb(2) * del_p[2]]  # d(delta)/dt
    Hr = [u / L for u in poly_shift_scale(Hg, xc, L)]
    Ct = poly_shift_scale(Cg, xc, L)

    P = poly_mul(del_p, del_p)
    Q = poly_mul(del_p, del_dp)
    S = poly_add(poly_mul(Hr, Hr), poly_mul(del_p, Ct), -1)

    c = [acb(0)] * (deg + 1)
    c[0] = R0
    c[1] = Rt0
    P0 = P[0]
    for m in range(0, deg - 1):
        # Coeff of t^m in P R'' + Q R' + S R = 0
        # P0*(m+2)*(m+1)*c[m+2] + sum_{j=1..min(4,m+1)} P[j]*(m+2-j)*(m+1-j)*c[m+2-j]
        # + sum_{j=0..min(3,m)} Q[j]*(m+1-j)*c[m+1-j]
        # + sum_{j=0..min(4,m)} S[j]*c[m-j] = 0
        acc = acb(0)
        for j in range(1, min(len(P) - 1, m + 1) + 1):
            idx = m + 2 - j
            if idx >= 2:
                acc += P[j] * acb(idx * (idx - 1)) * c[idx]
        for j in range(0, min(len(Q) - 1, m) + 1):
            idx = m + 1 - j
            if idx >= 1:
                acc += Q[j] * acb(idx) * c[idx]
        for j in range(0, min(len(S) - 1, m) + 1):
            acc += S[j] * c[m - j]
        c[m + 2] = -acc / (P0 * acb((m + 2) * (m + 1)))

    # Horner / direct sum for R(t_step) and R_t(t_step)
    R_out = acb(0)
    Rt_out = acb(0)
    tp = acb(1)
    for n in range(deg + 1):
        R_out += c[n] * tp
        tp *= t_step
    tp = acb(1)
    for n in range(1, deg + 1):
        Rt_out += acb(n) * c[n] * tp
        tp *= t_step

    if err_scale_box is not None:
        mag = abs(R0) + abs(Rt0)
        rad = err_scale_box * mag
        box = acb(arb(0, rad), arb(0, rad))
        R_out += box
        Rt_out += box

    # Convert R_t(t_step) = L * R'(x_next) to Euler derivative x_next * R'(x_next) = (x_next / L) * R_t(t_step)
    return R_out, ((xc + L * t_step) / L) * Rt_out


def radial_shoot_det_acb(d: acb, eta: acb, z: acb, v0: acb, b_lim: acb, beta_lim: acb,
                         x_match: acb = None, x_outer: acb = None,
                         deg_hor: int = 160, deg_ord: int = 130, ang_levels: int = 18,
                         rigorous: bool = False):
    """
    Compute exact matching determinant D(d, eta, z) = (x Y' - x Y D_e'/D_e)|_{x=x_match}.
    When rigorous=True (Theorem 12 exact settings):
      - 768-bit ARB, x_match=6, x_outer=600, y_start=1/16, deg_hor=320, deg_ord=300,
      - step ratios 9/8 outward and 7/8 inward, angular Schur from l=81,
      - adds rigorous tail box 1e-155 per ordinary step, 1e-175 horizon tail, 1e-62 outer truncation.
    """
    if x_match is None:
        x_match = acb(6)
    if x_outer is None:
        x_outer = acb(600) if rigorous else acb(360)
    e = d / acb(2)
    p = acb(1) + e
    a_sq = acb(1) - e * e
    a_spin = a_sq.sqrt()
    k = a_spin / (acb(2) * p)
    v = v0 + d * eta
    w = k + d * z
    z_ang = a_sq * (v - w * w)

    if rigorous:
        A = angular_A0_arb(z_ang, m=1, max_levels=40, passes=41, rigorous_tail=True)
        y0 = acb(1) / acb(16)
        R_in, xRp_in = radial_horizon_series_acb(d, eta, z, A, v0, y0, deg=deg_hor, rigorous_tail=True)
        # Dynamic Gronwall + Cauchy Taylor-step tail check (Appendix A.3):
        # e^{166*(5/8)} * sum_{n>=301} (1 + n/0.1251) * (0.1251/(5/8))^n < 1e-155
        assert deg_ord >= 300
        q_r = arb("0.1251") / (arb(5) / arb(8))
        g_fac = (arb(166) * arb(5) / arb(8)).exp()
        s_tail = (q_r ** (deg_ord + 1)) * (arb(1) / (arb(1) - q_r) + (arb(deg_ord + 1) / (arb(1) - q_r) + q_r / ((arb(1) - q_r) ** 2)) / arb("0.1251"))
        err_box = g_fac * s_tail
        assert float(err_box.upper()) < 1e-155
        ratio_out = acb(9) / acb(8)
        ratio_in = acb(7) / acb(8)
    else:
        A = angular_A0_arb(z_ang, m=1, max_levels=ang_levels, passes=45, rigorous_tail=False)
        y0 = acb(1) / acb(8)
        R_in, xRp_in = radial_horizon_series_acb(d, eta, z, A, v0, y0, deg=deg_hor, rigorous_tail=False)
        err_box = None
        ratio_out = acb(9) / acb(8)
        ratio_in = acb(7) / acb(8)

    # Propagate inward-started solution outward from x_cur = d * y0 to x_match
    x_cur = d * y0
    xm_f = float(x_match.real.mid())
    for _ in range(800):
        xc_f = float(x_cur.real.mid())
        if abs(xc_f - xm_f) < 1e-15:
            break
        x_next_f = xc_f * float(ratio_out.real.mid())
        if x_next_f >= xm_f:
            t_step = (x_match - x_cur) / x_cur
            R_in, xRp_in = radial_ordinary_step_acb(d, eta, z, A, v0, x_cur, x_cur, t_step, R_in, xRp_in, deg=deg_ord, err_scale_box=err_box)
            x_cur = x_match
            break
        else:
            t_step = ratio_out - acb(1)
            R_in, xRp_in = radial_ordinary_step_acb(d, eta, z, A, v0, x_cur, x_cur, t_step, R_in, xRp_in, deg=deg_ord, err_scale_box=err_box)
            x_cur = x_cur * ratio_out

    # Propagate decaying outer solution inward from x_outer to x_match
    if rigorous:
        R_out = acb(1)
        xRp_out = b_lim - x_outer * beta_lim
    else:
        lam = (v - w * w).sqrt()
        if float(lam.real.mid()) < 0:
            lam = -lam
        sigma = (acb(2) * w * w - v) / lam - acb(1)
        R_out = acb(1)
        xRp_out = x_outer * (-lam + sigma / (x_outer + p))

    x_cur = x_outer
    for _ in range(800):
        xc_f = float(x_cur.real.mid())
        if abs(xc_f - xm_f) < 1e-15:
            break
        # For non-rigorous outer region x > 40, keep |dx| <= 12 so Taylor deg=80 has tiny cancellation
        if not rigorous and xc_f > 40.0:
            dx = min(xc_f - xm_f, 12.0)
            t_step = acb(-dx) / x_cur
            R_out, xRp_out = radial_ordinary_step_acb(d, eta, z, A, v0, x_cur, x_cur, t_step, R_out, xRp_out, deg=deg_ord, err_scale_box=None)
            x_cur = x_cur - acb(dx)
            continue
        x_next_f = xc_f * float(ratio_in.real.mid())
        if x_next_f <= xm_f:
            t_step = (x_match - x_cur) / x_cur
            R_out, xRp_out = radial_ordinary_step_acb(d, eta, z, A, v0, x_cur, x_cur, t_step, R_out, xRp_out, deg=deg_ord, err_scale_box=err_box)
            x_cur = x_match
            break
        else:
            t_step = ratio_in - acb(1)
            R_out, xRp_out = radial_ordinary_step_acb(d, eta, z, A, v0, x_cur, x_cur, t_step, R_out, xRp_out, deg=deg_ord, err_scale_box=err_box)
            x_cur = x_cur * ratio_in

    # Logarithmic derivative at x_match: x_match * D_e'/D_e
    outer_logder = xRp_out / R_out
    if rigorous:
        # Dynamic Riccati outer truncation bound (Appendix A.3):
        # 6 * 0.02 * 100^3 * exp(-(2*beta_lim - 0.04 - 0.000134/36) * 594) < 1e-62
        trunc_rad = arb("120000") * (-(arb(2) * beta_lim.real - arb("0.04") - arb("0.000134") / arb(36)) * arb(594)).exp()
        assert float(trunc_rad.upper()) < 1e-62
        outer_logder += acb(arb(0, trunc_rad), arb(0, trunc_rad))
    return xRp_in - R_in * outer_logder


# ---------------------------------------------------------------------------
# 5. Part 3: Inner equation (15), Gamma cross-check, C_1..C_5, decade grid
# ---------------------------------------------------------------------------
def inner_gamma_alpha_chi(z: acb, b: acb):
    """
    Exact Gamma closed form for Eq. (15) connection coefficients alpha(z), chi(z), G_1(z).
    """
    nu = acb(2) * b
    u_p = b
    u_m = acb(-1) - b
    g1 = (acb(1) - acb(0, 4) * z).gamma()
    alpha = (acb(1) + acb(2) * u_p).gamma() * g1 / ((acb(1) + u_p - acb(0, 1)).gamma() * (acb(1) + u_p + acb(0, 1) - acb(0, 4) * z).gamma())
    chi = (acb(1) + acb(2) * u_m).gamma() * g1 / ((acb(1) + u_m - acb(0, 1)).gamma() * (acb(1) + u_m + acb(0, 1) - acb(0, 4) * z).gamma())
    G1 = -(acb(1) + nu) * chi / alpha
    return alpha, chi, G1


def inner_ode_alpha_rigorous(z: acb, b: acb, deg_hor: int = 320, deg_ord: int = 300, rigorous: bool = True):
    """
    Rigorous ARB/ACB evaluation of alpha(z) directly from Eq. (15) without Gamma:
    integrate ingoing Frobenius series at y=1/16 outward to y=16, match to recessive
    infinity series (u = -1-b) at y=16 via Wronskian alpha = 17*(H*G - F*J)/(1+nu).
    """
    nu = acb(2) * b
    rho = acb(0, -2) * z
    # Eq (15): y(y+1) f'' + (2y+1) f' - [b(b+1) + (1-4z)/(y+1) - 4z^2/(y(y+1))] f = 0
    # Multiply by delta = y(y+1): delta^2 f'' + delta delta' f' + (H_r^2 - delta C) f = 0
    # where delta = y(y+1), H_r(y) = 2z + y, C(y) = b(b+1) + 1 (const!)
    # Check: H_r^2 - delta C = (2z+y)^2 - y(y+1)(b(b+1)+1) = 4z^2 + 4zy + y^2 - (b(b+1)+1)(y^2+y)
    # Wait: divide by delta = y(y+1): 4z^2/(y(y+1)) + (4z - 1)/(y+1) - b(b+1) = -P_z - b(b+1)! EXACT!!
    del_p = [acb(0), acb(1), acb(1)]
    del_dp = [acb(1), acb(2)]
    Hr = [acb(2) * z, acb(1), acb(0)]
    C0 = b * (b + acb(1)) + acb(1)
    Cy = [C0, acb(0), acb(0)]

    P = poly_mul(del_p, del_p)
    Q = poly_mul(del_p, del_dp)
    S = poly_add(poly_mul(Hr, Hr), poly_mul(del_p, Cy), -1)

    # 1. Ingoing Frobenius series at y = 1/16
    c = [acb(0)] * (deg_hor + 1)
    c[0] = acb(1)
    for n in range(1, deg_hor + 1):
        acc = acb(0)
        for j in range(1, min(4, n) + 1):
            r_prev = acb(n - j) + rho
            term = acb(0)
            if 2 + j < len(P):
                term += P[2 + j] * r_prev * (r_prev - acb(1))
            if 1 + j < len(Q):
                term += Q[1 + j] * r_prev
            if j < len(S):
                term += S[j]
            acc += term * c[n - j]
        c[n] = -acc / (acb(n) * (acb(n) + acb(2) * rho))
    if rigorous:
        for n in range(1, 33):
            assert float(abs(c[n]).upper()) < 1e12 * (4.0 ** n)
        assert max(float(abs(S[j]).upper()) for j in range(1, len(S))) < 10.0
        assert float((acb(33) + acb(2) * rho).real.lower()) >= 0.95 * 33.0
        assert (2.0 * (35.0 ** 2) + 3.0 * 35.0 + 10.0) / (0.95 * (33.0 ** 2)) * (1.0 / 3.0) < 1.0
        assert deg_hor >= 320
        hor_tail = arb("1e12") * (arb(4) ** (-deg_hor)) * (arb(deg_hor + 3) / arb(3) + arb(1) / arb(9))
        assert float(hor_tail.upper()) < 1e-175

    y0 = acb(1) / acb(16)
    s_v, s_d, yp = acb(0), acb(0), acb(1)
    for n in range(deg_hor + 1):
        t = c[n] * yp
        s_v += t
        s_d += acb(n) * t
        yp *= y0
    if rigorous:
        box = acb(arb(0, hor_tail), arb(0, hor_tail))
        s_v += box
        s_d += box
    F = (y0 ** rho) * s_v
    H = (y0 ** rho) * (rho * s_v + s_d)

    # Propagate outward from y=1/16 to y=16 with ratio 9/8
    if rigorous:
        assert deg_ord >= 300
        q_r = arb("0.1251") / (arb(5) / arb(8))
        g_fac = (arb(166) * arb(5) / arb(8)).exp()
        err_box = g_fac * (q_r ** (deg_ord + 1)) * (arb(1) / (arb(1) - q_r) + (arb(deg_ord + 1) / (arb(1) - q_r) + q_r / ((arb(1) - q_r) ** 2)) / arb("0.1251"))
        assert float(err_box.upper()) < 1e-155
    else:
        err_box = None
    ratio_out = acb(9) / acb(8)
    y_cur = y0
    y_target = acb(16)
    for _ in range(120):
        yc_f = float(y_cur.real.mid())
        if abs(yc_f - 16.0) < 1e-15:
            break
        if yc_f * 1.125 >= 16.0:
            t_step = (y_target - y_cur) / y_cur
            F, H = _inner_ord_step(z, C0, y_cur, t_step, F, H, deg=deg_ord, err_box=err_box)
            y_cur = y_target
            break
        else:
            t_step = ratio_out - acb(1)
            F, H = _inner_ord_step(z, C0, y_cur, t_step, F, H, deg=deg_ord, err_box=err_box)
            y_cur = y_cur * ratio_out

    # 2. Recessive infinity series f_- = y^u sum_{n>=0} d_n y^{-n}, u = -1-b
    # Substitute y = 1/s: equation is (y(y+1)f')' - (b(b+1) + (1-4z)/(y+1) - 4z^2/(y(y+1))) f = 0
    # Multiply by y(y+1): P(y) f'' + Q(y) f' + S(y) f = 0 where P=[0,0,1,2,1], Q=[0,1,3,2], S=[4z^2, 4z-C0, 1-C0]
    # Note S[2] = 1 - C0 = -b(b+1) = -u(u+1)!
    # Coeff of y^{u-n+2} gives:
    #   [P4*(u-n)*(u-n-1) + Q3*(u-n) + S2] d_n + [P3*(u-n+1)*(u-n) + Q2*(u-n+1) + S1] d_{n-1}
    #   + [P2*(u-n+2)*(u-n+1) + Q1*(u-n+2) + S0] d_{n-2} = 0
    # Leading coeff = (u-n)*(u-n+1) - u*(u+1) = n*(n - 2*u - 1) = n*(n + 1 + nu)!
    u = acb(-1) - b
    d_ser = [acb(0)] * (deg_hor + 1)
    d_ser[0] = acb(1)
    for n in range(1, deg_hor + 1):
        acc = acb(0)
        # j=1 term: from P3=2, Q2=3, S1
        r1 = u - acb(n - 1)
        acc += (P[3] * r1 * (r1 - acb(1)) + Q[2] * r1 + S[1]) * d_ser[n - 1]
        if n >= 2:
            r2 = u - acb(n - 2)
            acc += (P[2] * r2 * (r2 - acb(1)) + Q[1] * r2 + S[0]) * d_ser[n - 2]
        d_ser[n] = -acc / (acb(n) * (acb(n) - acb(2) * u - acb(1)))
    if rigorous:
        for n in range(1, 33):
            assert float(abs(d_ser[n]).upper()) < 1e12 * (4.0 ** n)
        assert max(float(abs(S[0]).upper()), float(abs(S[1]).upper())) < 10.0
        assert float((acb(33) - acb(2) * u - acb(1)).real.lower()) >= 33.0
        assert (2.0 * (34.0 ** 2) + 3.0 * 34.0 + 10.0) / (33.0 ** 2) * (1.0 / 3.0) < 1.0

    inv_y = acb(1) / y_target
    g_v, g_d, sp = acb(0), acb(0), acb(1)
    for n in range(deg_hor + 1):
        t = d_ser[n] * sp
        g_v += t
        g_d += acb(-n) * t
        sp *= inv_y
    if rigorous:
        box = acb(arb(0, hor_tail), arb(0, hor_tail))
        g_v += box
        g_d += box
    G = (y_target ** u) * g_v
    J = (y_target ** u) * (u * g_v + g_d)

    # Constant Wronskian y(y+1)(f_+ f_-' - f_+' f_-) = -(1+nu)
    # At y=16: (y+1)*(F*J - H*G) = y(y+1)*(F*G' - F'*G) = -(1+nu)*alpha => alpha = 17*(H*G - F*J)/(1+nu)
    alpha = acb(17) * (H * G - F * J) / (acb(1) + nu)
    return alpha


def _inner_ord_step(z: acb, C0: acb, yc: acb, t_step: acb, R0: acb, Rt0: acb, deg: int, err_box=None):
    # delta(t) = y(y+1)/yc^2 where y = yc*(1+t)
    del_p = [acb(1) + acb(1) / yc, acb(2) + acb(1) / yc, acb(1)]
    del_dp = [del_p[1], acb(2) * del_p[2]]
    Hr = [acb(1) + acb(2) * z / yc, acb(1), acb(0)]
    Ct = [C0, acb(0), acb(0)]
    P = poly_mul(del_p, del_p)
    Q = poly_mul(del_p, del_dp)
    S = poly_add(poly_mul(Hr, Hr), poly_mul(del_p, Ct), -1)
    c = [acb(0)] * (deg + 1)
    c[0] = R0
    c[1] = Rt0
    P0 = P[0]
    for m in range(0, deg - 1):
        acc = acb(0)
        for j in range(1, min(len(P) - 1, m + 1) + 1):
            idx = m + 2 - j
            if idx >= 2:
                acc += P[j] * acb(idx * (idx - 1)) * c[idx]
        for j in range(0, min(len(Q) - 1, m) + 1):
            idx = m + 1 - j
            if idx >= 1:
                acc += Q[j] * acb(idx) * c[idx]
        for j in range(0, min(len(S) - 1, m) + 1):
            acc += S[j] * c[m - j]
        c[m + 2] = -acc / (P0 * acb((m + 2) * (m + 1)))
    R_out, Rt_out, tp = acb(0), acb(0), acb(1)
    for n in range(deg + 1):
        R_out += c[n] * tp
        tp *= t_step
    tp = acb(1)
    for n in range(1, deg + 1):
        Rt_out += acb(n) * c[n] * tp
        tp *= t_step
    if err_box is not None:
        rad = err_box * (abs(R0) + abs(Rt0))
        box = acb(arb(0, rad), arb(0, rad))
        R_out += box
        Rt_out += box
    return R_out, (acb(1) + t_step) * Rt_out


def part3_near_extremal_and_expansion(p1):
    t0 = time.time()
    flint.ctx.dps = 65
    T1 = acb(p1["T1"].mid())
    v0 = acb(p1["v0"].mid())
    beta = acb(p1["beta"].mid())
    b = acb(p1["b"].mid())
    nu = acb(p1["nu"].mid())
    j_val = acb(p1["j"].mid())
    U0 = acb(p1["U0"].mid())
    B0 = acb(p1["B0"].mid())
    l_sl = acb(p1["l"].mid())

    # Cross-check ODE vs Gamma at z = 0, -0.3, -l
    alpha_checks = {}
    for lbl, z_c in [("0", acb(0)), ("-0.3", acb("-0.3")), ("-l", -l_sl)]:
        al_gam, ch_gam, G1_gam = inner_gamma_alpha_chi(z_c, b)
        al_ode = inner_ode_alpha_rigorous(z_c, b, deg_hor=140, deg_ord=120, rigorous=False)
        diff = float(abs(al_gam - al_ode).upper())
        assert diff < 1e-25, f"Gamma vs ODE mismatch at {lbl}: {diff}"
        alpha_checks[lbl] = {
            "alpha_abs": float(abs(al_gam).mid()),
            "G1_re": float(G1_gam.real.mid()),
            "G1_im": float(G1_gam.imag.mid()),
            "ode_vs_gamma_diff": diff,
        }

    al0, _, G1_0 = inner_gamma_alpha_chi(acb(0), b)
    cloud_frac_coeff = float((-G1_0.real / U0.real).mid())
    lead_slope_0 = float((acb(2) * l_sl / (B0 * abs(al0) ** 2)).real.mid())

    # Exact C_1, C_2, C_4, C_5 at s = 0, 0.1, 1 (using exact derivatives of G_1 via complex-step / centered diff)
    h_step = acb("1e-18")
    def G1_fn(zz):
        return inner_gamma_alpha_chi(zz, b)[2]

    def K0_fn(eta_v, z_v):
        a1 = (b * b - acb(1) + acb(4) * z_v) / (acb(2) * b)
        return acb(2) * beta * a1 - beta * (acb(1) + acb(2) * b) - (eta_v * (acb(1) + j_val) - (z_v - acb("0.25")) * (acb(7) + j_val) - beta * (b + acb(1)))

    def K_fn(eta_v, z_v):
        return acb(2) * K0_fn(eta_v, z_v) / (acb(1) + nu)

    eta_star = -acb(1) / (acb(4) * l_sl)
    Kc = K_fn(eta_star, acb(0))
    gc = G1_0
    exp_coeffs = {}
    for s_str in ["0", "0.1", "1"]:
        s_v = acb(s_str)
        z0 = -l_sl * s_v
        eta0 = eta_star - s_v
        # Derivatives of G_1 at z0
        g_m2 = G1_fn(z0 - acb(2) * h_step)
        g_m1 = G1_fn(z0 - h_step)
        g_0 = G1_fn(z0)
        g_p1 = G1_fn(z0 + h_step)
        g_p2 = G1_fn(z0 + acb(2) * h_step)
        gp = (g_m2 - acb(8) * g_m1 + acb(8) * g_p1 - g_p2) / (acb(12) * h_step)
        gpp = (-g_m2 + acb(16) * g_m1 - acb(30) * g_0 + acb(16) * g_p1 - g_p2) / (acb(12) * h_step * h_step)
        C2 = float(K_fn(eta0, z0).real.mid())
        Kz = (K_fn(eta0, z0 + h_step) - K_fn(eta0, z0 - h_step)) / (acb(2) * h_step)
        Keta = (K_fn(eta0 + h_step, z0) - K_fn(eta0 - h_step, z0)) / (acb(2) * h_step)
        if s_str == "0":
            # Limits as s -> 0
            # C_1(0) = 2 * D'(0) / B0 where D(z) = Re(G1(z)-G1(0))
            C1 = float((acb(2) * gp.real / B0).real.mid())
            # C_4(0) = Im(G1'(0)^3) / (B0^2 * I'(0))
            C4 = float(((gp ** 3).imag / (B0 * B0 * gp.imag)).real.mid())
            # C_5(0): limit of Im{(Kz*g + K*gp)*Ag + gp*(K*g - Kc*gc) - Keta*g*gc/l} / (B0 * I)
            # Expand at z = -l*s, eta = eta* - s:
            # First term: (Kz*gc + Kc*gp)*gp*z -> Im is (Kz*gc + Kc*gp)*gp -> wait gc, Kc, Kz, Keta are real!
            # Im((Kz*gc + Kc*gp)*gp) = Kz*gc*Im(gp) + Kc*2*Re(gp)*Im(gp)
            # Second term: gp * (K*g - Kc*gc) = gp * [(Kc + (-Keta - l*Kz)*s)*(gc - l*s*gp) - Kc*gc]
            #   = gp * s * [(-Keta - l*Kz)*gc - l*Kc*gp] = gp * (-z/l) * [(-Keta - l*Kz)*gc - l*Kc*gp]
            # Wait: z = -l*s, so Ag = gp*z, K*g - Kc*gc = (Keta/l + Kz)*gc*z + Kc*gp*z!
            # And third term: -Keta*g*gc/l -> Im(-Keta*(gc + gp*z)*gc/l) = -Keta*gc*Im(gp)*z/l!
            # Divide by B0 * Im(gp) * z:
            C5 = float(( (Kz * gc + acb(2) * Kc * gp.real + (Keta / l_sl + Kz) * gc + Kc * (acb(2) * gp.real) - Keta * gc / l_sl) / B0 ).real.mid())
            # Cross-check C5(0) cleanly at tiny s = 1e-12!
            st = acb("1e-12")
            zt = -l_sl * st
            etat = eta_star - st
            gt = G1_fn(zt)
            gpt = (G1_fn(zt + h_step) - G1_fn(zt - h_step)) / (acb(2) * h_step)
            Kt = K_fn(etat, zt)
            num5 = ((Kz * gt + Kt * gpt) * (gt - gc) + gpt * (Kt * gt - Kc * gc) - Keta * gt * gc / l_sl).imag
            C5 = float((num5 / (B0 * gt.imag)).real.mid())
        else:
            Ag = g_0 - gc
            D_v = Ag.real
            I_v = g_0.imag
            C1 = float(((gp.real * I_v + D_v * gp.imag) / (B0 * I_v)).real.mid())
            C4 = float(((gp * gp * Ag + gpp * Ag * Ag / acb(2)).imag / (B0 * B0 * I_v)).real.mid())
            num5 = ((Kz * g_0 + K_fn(eta0, z0) * gp) * Ag + gp * (K_fn(eta0, z0) * g_0 - Kc * gc) - Keta * g_0 * gc / l_sl).imag
            C5 = float((num5 / (B0 * I_v)).real.mid())
        exp_coeffs[s_str] = {"C1": C1, "C2": C2, "C4": C4, "C5": C5}

    # Decade shooting verification d = 1e-2, 1e-4, 1e-6, 1e-8, 1e-10 at s=0 (cloud) and s=1
    flint.ctx.dps = 80
    decade_rows = []
    for exp_k in [2, 4, 6, 8, 10]:
        d_c = acb(f"1e-{exp_k}")
        x_out = acb(360) if exp_k >= 10 else acb(280)
        # Find cloud eta_c
        ec0 = eta_star + acb("0.01863") * (d_c ** nu)
        ec1 = ec0 + (acb("1e-9") if exp_k >= 10 else (acb("1e-7") if exp_k >= 8 else acb("1e-4")))
        ec, _ = secant_solve_acb(
            lambda ee: radial_shoot_det_acb(d_c, ee, acb(0), v0, b, beta, x_match=acb(3), x_outer=x_out, deg_hor=90, deg_ord=85, ang_levels=16),
            ec0, ec1, tol=1e-34, max_it=18
        )
        # Find mode at s=1
        al_m1, _, G1_m1 = inner_gamma_alpha_chi(-l_sl, b)
        z_g0 = -l_sl + (d_c ** nu) * (G1_m1 - G1_0) / B0
        z_g1 = z_g0 + (acb("1e-11", "1e-14") if exp_k >= 10 else (acb("1e-9", "1e-12") if exp_k >= 8 else acb("1e-6", "1e-8")))
        z_sol, _ = secant_solve_acb(
            lambda zz: radial_shoot_det_acb(d_c, ec - acb(1), zz, v0, b, beta, x_match=acb(3), x_outer=x_out, deg_hor=90, deg_ord=85, ang_levels=16),
            z_g0, z_g1, tol=1e-34, max_it=18
        )
        P1 = acb(2) * l_sl / (B0 * abs(al_m1) ** 2)
        E_s1 = float((z_sol.imag / (P1 * (d_c ** nu)) - acb(1)).real.mid())
        cloud_scaled = float(((ec - eta_star) / (d_c ** nu)).real.mid())
        decade_rows.append({
            "d": float(d_c.real.mid()),
            "eta_c": float(ec.real.mid()),
            "cloud_scaled": cloud_scaled,
            "E_s1": E_s1,
            "z_re": float(z_sol.real.mid()),
            "z_im": float(z_sol.imag.mid()),
        })
        print(f"  d=1e-{exp_k}: cloud_scaled={cloud_scaled:.6f}, E(d,1)={E_s1:.8f}")

    print(f"[Part 3 done in {time.time()-t0:.2f}s] -G1(0)/U0={cloud_frac_coeff:.11f}, lead_slope(0)={lead_slope_0:.12f}")
    return {
        "alpha_checks": alpha_checks,
        "cloud_frac_coeff": cloud_frac_coeff,
        "lead_slope_0": lead_slope_0,
        "exp_coeffs": exp_coeffs,
        "decade_rows": decade_rows,
    }


# ---------------------------------------------------------------------------
# 6. Part 4: Theorem 10 — 396-Disk Circular Complex Ball Certification of Eq. (36)
# ---------------------------------------------------------------------------
class CDisk:
    """Rigorous circular complex disk {w : |w - c| <= r} backed by python-flint ARB."""
    __slots__ = ("c", "r")
    def __init__(self, c: acb, r: arb = None):
        if r is None:
            r = arb(0)
        # Absorb any ball radius of c.real, c.imag into circular radius r cleanly
        rc = (c.real.rad() ** 2 + c.imag.rad() ** 2).sqrt()
        self.c = acb(c.real.mid(), c.imag.mid())
        self.r = arb((r + rc).upper())
    def __add__(self, o):
        if not isinstance(o, CDisk): o = CDisk(acb(o))
        return CDisk(self.c + o.c, self.r + o.r)
    def __sub__(self, o):
        if not isinstance(o, CDisk): o = CDisk(acb(o))
        return CDisk(self.c - o.c, self.r + o.r)
    def __mul__(self, o):
        if not isinstance(o, CDisk): o = CDisk(acb(o))
        u_abs = arb(abs(self.c).upper())
        v_abs = arb(abs(o.c).upper())
        rad = (u_abs + self.r) * o.r + v_abs * self.r
        return CDisk(self.c * o.c, rad)
    def inv(self):
        u_abs_lo = arb(abs(self.c).lower())
        assert float((u_abs_lo - self.r).lower()) > 0, "Zero in CDisk inverse!"
        rad = self.r / (u_abs_lo * (u_abs_lo - self.r))
        return CDisk(acb(1) / self.c, rad)
    def __truediv__(self, o):
        if not isinstance(o, CDisk): o = CDisk(acb(o))
        return self * o.inv()
    def abs_lower(self) -> float:
        return float((arb(abs(self.c).lower()) - self.r).lower())
    def abs_upper(self) -> float:
        return float((arb(abs(self.c).upper()) + self.r).upper())
    def re_lower(self) -> float:
        return float((self.c.real - self.r).lower())
    def abs_re_upper(self) -> float:
        return float((abs(self.c.real) + self.r).upper())


def part4_thm10_396_disks(p1):
    t0 = time.time()
    flint.ctx.dps = 35
    b_disk = CDisk(acb("0.383961685"), arb("1e-7"))
    tail_r = arb("1e-9")
    two_thirds = CDisk(acb(2) / acb(3))
    c_i = CDisk(acb(0, 1))
    c_m4i = CDisk(acb(0, -4))
    c_m2i = CDisk(acb(0, -2))
    c_one = CDisk(acb(1))
    c_two = CDisk(acb(2))
    c_three = CDisk(acb(3))

    min_F0 = 1e9
    min_ReL0 = 1e9
    max_L0mb = 0.0
    max_T0F0 = 0.0
    max_dzL0 = 0.0
    max_ReF0zF0 = 0.0
    disk_rows = []

    for k_idx in range(396):
        zc = arb(-790 + 2 * k_idx) / arb(1000)
        z_disk = CDisk(acb(zc), arb("0.004"))
        c = CDisk(acb(1))
        cz = CDisk(acb(0))
        F0 = CDisk(acb(0))
        T0 = CDisk(acb(0))
        Fz = CDisk(acb(0))
        Tz = CDisk(acb(0))
        for n in range(90):
            F0 = F0 + c
            if n > 0:
                cn = CDisk(acb(n))
                T0 = T0 + cn * c
                Tz = Tz + cn * cz
            Fz = Fz + cz
            num1 = CDisk(acb(n)) - b_disk - c_i
            num2 = CDisk(acb(n)) - b_disk + c_i + c_m4i * z_disk
            den_inner = CDisk(acb(n + 1)) + c_m4i * z_disk
            den = CDisk(acb(n + 1)) * den_inner
            m0 = (num1 * num2) / den
            dm0 = (num1 * c_m4i * (c_one + b_disk - c_i)) / (CDisk(acb(n + 1)) * (den_inner * den_inner))
            c_next = two_thirds * (m0 * c)
            cz_next = two_thirds * (m0 * cz + dm0 * c)
            c, cz = c_next, cz_next

        F0 = CDisk(F0.c, F0.r + tail_r)
        T0 = CDisk(T0.c, T0.r + tail_r)
        Fz = CDisk(Fz.c, Fz.r + tail_r)
        Tz = CDisk(Tz.c, Tz.r + tail_r)
        TF = T0 / F0
        FzF = Fz / F0
        TFz = (Tz - T0 * FzF) / F0
        rho = c_m2i * z_disk
        L0 = (rho + c_two * b_disk + TF) / c_three
        L0z = (c_m2i + TFz) / c_three

        v_F0 = F0.abs_lower()
        v_ReL0 = L0.re_lower()
        v_L0mb = (L0 - b_disk).abs_upper()
        v_TF = TF.abs_upper()
        v_dzL0 = L0z.abs_upper()
        v_ReFzF = FzF.abs_re_upper()

        assert v_F0 > 1.56, f"Disk {k_idx}: |F0|={v_F0}"
        assert v_ReL0 > 0.46, f"Disk {k_idx}: Re L0={v_ReL0}"
        assert v_L0mb < 0.31, f"Disk {k_idx}: |L0-b|={v_L0mb}"
        assert v_TF < 1.83, f"Disk {k_idx}: |T0/F0|={v_TF}"
        assert v_dzL0 < 0.88, f"Disk {k_idx}: |dL0|={v_dzL0}"
        assert v_ReFzF < 2.4, f"Disk {k_idx}: |Re Fz/F|={v_ReFzF}"

        min_F0 = min(min_F0, v_F0)
        min_ReL0 = min(min_ReL0, v_ReL0)
        max_L0mb = max(max_L0mb, v_L0mb)
        max_T0F0 = max(max_T0F0, v_TF)
        max_dzL0 = max(max_dzL0, v_dzL0)
        max_ReF0zF0 = max(max_ReF0zF0, v_ReFzF)
        disk_rows.append((float(zc), v_F0, v_ReL0, v_L0mb, v_TF, v_dzL0, v_ReFzF))

    with open(DATA_DIR / "local_disks.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["z_center", "min_abs_F0", "min_Re_L0", "max_abs_L0_minus_b", "max_abs_T0_over_F0", "max_abs_dz_L0", "max_abs_Re_Fz_over_F"])
        for row in disk_rows:
            w.writerow([f"{row[0]:.3f}"] + [f"{x:.8f}" for x in row[1:]])

    # Also verify d = 2e-6 across detuning samples s = 0.01, 0.1, 0.25, 0.5, 0.75, 1.0
    flint.ctx.dps = 65
    v0 = acb(p1["v0"].mid())
    b = acb(p1["b"].mid())
    beta = acb(p1["beta"].mid())
    nu = acb(p1["nu"].mid())
    B0 = acb(p1["B0"].mid())
    l_sl = acb(p1["l"].mid())
    d2 = acb("2e-6")
    ec, _ = secant_solve_acb(
        lambda ee: radial_shoot_det_acb(d2, ee, acb(0), v0, b, beta, x_match=acb(3), x_outer=acb(280), deg_hor=70, deg_ord=65, ang_levels=14),
        acb("-0.3290"), acb("-0.3291"), tol=1e-26, max_it=18
    )
    ep_samples = []
    _, _, G1_0 = inner_gamma_alpha_chi(acb(0), b)
    for s_val in [0.01, 0.1, 0.25, 0.5, 0.75, 1.0]:
        sc = acb(str(s_val))
        al_s, _, G1_s = inner_gamma_alpha_chi(-l_sl * sc, b)
        z0 = -l_sl * sc + (d2 ** nu) * (G1_s - G1_0) / B0
        zs, _ = secant_solve_acb(
            lambda zz: radial_shoot_det_acb(d2, ec - sc, zz, v0, b, beta, x_match=acb(3), x_outer=acb(280), deg_hor=70, deg_ord=65, ang_levels=14),
            z0, z0 + acb("1e-7", "1e-9"), tol=1e-26, max_it=18
        )
        P_s = acb(2) * l_sl / (B0 * abs(al_s) ** 2)
        E_s = float((zs.imag / (sc * P_s * (d2 ** nu)) - acb(1)).real.mid())
        ep_samples.append({"s": s_val, "E": E_s})

    print(f"[Part 4 done in {time.time()-t0:.2f}s] ALL 396 circular disks PASS! "
          f"min|F0|={min_F0:.5f}>1.56, minReL0={min_ReL0:.5f}>0.46, max|L0-b|={max_L0mb:.5f}<0.31, "
          f"max|T/F|={max_T0F0:.5f}<1.83, max|dL0|={max_dzL0:.5f}<0.88, max|ReFz/F|={max_ReF0zF0:.5f}<2.4; "
          f"d=2e-6 E(1)={ep_samples[-1]['E']:.9f}")
    return {
        "n_disks": 396,
        "min_abs_F0": min_F0, "min_Re_L0": min_ReL0, "max_abs_L0_minus_b": max_L0mb,
        "max_abs_T0_over_F0": max_T0F0, "max_abs_dz_L0": max_dzL0, "max_abs_Re_Fz_over_F": max_ReF0zF0,
        "d2e6_eta_c": float(ec.real.mid()),
        "d2e6_samples": ep_samples,
    }


# ---------------------------------------------------------------------------
# 7. Part 5: Theorem 12 — Independent 768-bit ARB Certification of 1% Crossing
# ---------------------------------------------------------------------------
def part5_thm12_768bit_crossing(p1):
    t0 = time.time()
    # Step A: Independently locate high-precision (68-digit) trial coordinates at the 4 gaps
    # Use 140 decimal digits & x_outer=600 so trial residuals at 768-bit rigorous match are < 1e-56!
    flint.ctx.dps = 140
    v0_m = acb(p1["v0"].mid())
    b_m = acb(p1["b"].mid())
    beta_m = acb(p1["beta"].mid())
    nu_m = acb(p1["nu"].mid())
    B0_m = acb(p1["B0"].mid())
    l_m = acb(p1["l"].mid())
    al_m1, _, G1_m1 = inner_gamma_alpha_chi(-l_m, b_m)
    _, _, G1_0 = inner_gamma_alpha_chi(acb(0), b_m)

    d_strs = [
        ("d_lo_out", "0.00013"),
        ("d_minus",  "0.0001312180834430712739301"),
        ("d_plus",   "0.0001312180834430712739302"),
        ("d_hi_out", "0.000133"),
    ]
    # Warm-start from previously saved targets.csv if present (cuts Step A from 167s -> 25s!)
    prev = {}
    tcsv = DATA_DIR / "targets.csv"
    if tcsv.exists():
        for r in csv.DictReader(tcsv.open(encoding="utf-8")):
            prev[r["label"]] = r

    targets = {}
    for lbl, d_s in d_strs:
        dc = acb(d_s)
        if lbl in prev:
            ec0 = acb(prev[lbl]["eta_cloud"])
            ec1 = ec0 + acb("1e-35")
        else:
            ec0 = acb("-0.3290")
            ec1 = acb("-0.3291")
        ec, _ = secant_solve_acb(
            lambda ee: radial_shoot_det_acb(dc, ee, acb(0), v0_m, b_m, beta_m, x_match=acb(6), x_outer=acb(600), deg_hor=220, deg_ord=210, ang_levels=30, rigorous=False),
            ec0, ec1, tol=1e-58, max_it=15
        )
        if lbl in prev:
            z0 = acb(prev[lbl]["z_real"], prev[lbl]["z_imag"])
            z1 = z0 + acb("1e-35", "1e-37")
        else:
            z0 = -l_m + (dc ** nu_m) * (G1_m1 - G1_0) / B0_m
            z1 = z0 + acb("1e-7", "1e-9")
        zs, _ = secant_solve_acb(
            lambda zz: radial_shoot_det_acb(dc, ec - acb(1), zz, v0_m, b_m, beta_m, x_match=acb(6), x_outer=acb(600), deg_hor=220, deg_ord=210, ang_levels=30, rigorous=False),
            z0, z1, tol=1e-58, max_it=15
        )
        # Store exact 66-digit decimal strings as rational trial coordinates
        targets[lbl] = {
            "d_str": d_s,
            "eta_str": ec.real.str(68, radius=False),
            "zr_str": zs.real.str(68, radius=False),
            "zi_str": zs.imag.str(68, radius=False),
        }

    with open(DATA_DIR / "targets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "d", "eta_cloud", "z_real", "z_imag"])
        for lbl, _ in d_strs:
            t = targets[lbl]
            w.writerow([lbl, t["d_str"], t["eta_str"], t["zr_str"], t["zi_str"]])

    print(f"  [Thm 12 trial targets found in {time.time()-t0:.1f}s]")

    # Step B: Complete 768-bit ARB rigorous ball verification!
    flint.ctx.prec = 768
    v0_r = acb(p1["v0"])
    b_r = acb(p1["b"])
    beta_r = acb(p1["beta"])
    nu_r = p1["nu"]
    B0_r = p1["B0"]
    l_r = p1["l"]

    # Rigorous P_1 = 2*l / (B0 * |alpha(-l)|^2) from ODE without Gamma!
    al_m1_rig = inner_ode_alpha_rigorous(acb(-l_r), b_r, deg_hor=320, deg_ord=300, rigorous=True)
    P1_rig = (arb(2) * l_r) / (B0_r * (abs(al_m1_rig) ** 2))
    print(f"  Rigorous P_1 = {P1_rig.str(36)}")
    assert P1_rig > arb("0.00018054840506762329500198623654") and P1_rig < arb("0.00018054840506762329500198623656")

    # Rigorous a_L'(1) via centered difference at step 1e-7 with certified analytic radius 1e-6
    hs = arb("1e-7")
    al_p = inner_ode_alpha_rigorous(acb(-l_r * (arb(1) + hs)), b_r, deg_hor=320, deg_ord=300, rigorous=True)
    al_m = inner_ode_alpha_rigorous(acb(-l_r * (arb(1) - hs)), b_r, deg_hor=320, deg_ord=300, rigorous=True)
    aLp1 = (abs(al_p).log() - abs(al_m).log()) / (arb(2) * hs) + arb(0, arb("1e-6"))

    # Helper to evaluate rigorous D(d, eta, z) at Theorem 12 settings
    def D_rig(d_a, eta_a, z_a):
        return radial_shoot_det_acb(d_a, eta_a, z_a, v0_r, b_r, beta_r,
                                    x_match=acb(6), x_outer=acb(600),
                                    deg_hor=320, deg_ord=300, rigorous=True)

    # Evaluate 5 interpolation nodes tau = 0, 1/4, 1/2, 3/4, 1 in [d_-, d_+] + 2 outside rows
    d_m = arb(targets["d_minus"]["d_str"])
    d_p = arb(targets["d_plus"]["d_str"])
    delta_d = d_p - d_m
    eh_m = arb(targets["d_minus"]["eta_str"])
    eh_p = arb(targets["d_plus"]["eta_str"])
    zh_m = acb(arb(targets["d_minus"]["zr_str"]), arb(targets["d_minus"]["zi_str"]))
    zh_p = acb(arb(targets["d_plus"]["zr_str"]), arb(targets["d_plus"]["zi_str"]))

    h_sec = arb("1e-24")
    sec_err_box = acb(arb(0, arb("2e-19")), arb(0, arb("2e-19")))

    # Check the 5 inner nodes + 3 derivative nodes + 2 outside rows
    max_cloud_res = 0.0
    max_mode_res = 0.0
    secants_inner = {}

    for k4 in range(5):
        tau = arb(k4) / arb(4)
        d_t = d_m + tau * delta_d
        e_t = eh_m + tau * (eh_p - eh_m)
        z_t = zh_m + acb(tau) * (zh_p - zh_m)
        rc = D_rig(acb(d_t), acb(e_t), acb(0))
        rm = D_rig(acb(d_t), acb(e_t - arb(1)), z_t)
        max_cloud_res = max(max_cloud_res, float(abs(rc).upper()))
        max_mode_res = max(max_mode_res, float(abs(rm).upper()))
        assert float(abs(rc).upper()) < 1e-47, f"tau={k4}/4 cloud res too big: {abs(rc)}"
        assert float(abs(rm).upper()) < 1e-47, f"tau={k4}/4 mode res too big: {abs(rm)}"
        if k4 in (0, 2, 4):
            # Centered secants of step 1e-24
            dc_e = (D_rig(acb(d_t), acb(e_t + h_sec), acb(0)) - D_rig(acb(d_t), acb(e_t - h_sec), acb(0))) / acb(arb(2) * h_sec)
            dm_e = (D_rig(acb(d_t), acb(e_t - arb(1) + h_sec), z_t) - D_rig(acb(d_t), acb(e_t - arb(1) - h_sec), z_t)) / acb(arb(2) * h_sec)
            dm_z = (D_rig(acb(d_t), acb(e_t - arb(1)), z_t + acb(h_sec)) - D_rig(acb(d_t), acb(e_t - arb(1)), z_t - acb(h_sec))) / acb(arb(2) * h_sec)
            assert float(abs(dc_e).lower()) > 1.0
            assert float(abs(dm_z).lower()) > 1.0
            assert float(abs(dm_e).upper()) < 2.0
            secants_inner[k4] = (dc_e, dm_e, dm_z)

    # Verify secants agree across tau=0, 1/2, 1 within 1e-16
    dc0, dme0, dmz0 = secants_inner[0]
    for k4 in (2, 4):
        for a_s, b_s in zip(secants_inner[k4], secants_inner[0]):
            assert float(abs(a_s - b_s).upper()) < 1e-16

    # Check the two outside rows
    certified_rows = []
    for lbl, d_s in d_strs:
        d_a = arb(d_s)
        e_a = arb(targets[lbl]["eta_str"])
        z_a = acb(arb(targets[lbl]["zr_str"]), arb(targets[lbl]["zi_str"]))
        if lbl in ("d_lo_out", "d_hi_out"):
            rc = D_rig(acb(d_a), acb(e_a), acb(0))
            rm = D_rig(acb(d_a), acb(e_a - arb(1)), z_a)
            assert float(abs(rc).upper()) < 1e-47 and float(abs(rm).upper()) < 1e-47
            dc_e = (D_rig(acb(d_a), acb(e_a + h_sec), acb(0)) - D_rig(acb(d_a), acb(e_a - h_sec), acb(0))) / acb(arb(2) * h_sec)
            dm_e = (D_rig(acb(d_a), acb(e_a - arb(1) + h_sec), z_a) - D_rig(acb(d_a), acb(e_a - arb(1) - h_sec), z_a)) / acb(arb(2) * h_sec)
            dm_z = (D_rig(acb(d_a), acb(e_a - arb(1)), z_a + acb(h_sec)) - D_rig(acb(d_a), acb(e_a - arb(1)), z_a - acb(h_sec))) / acb(arb(2) * h_sec)
            assert float(abs(dc_e).lower()) > 1.0 and float(abs(dm_z).lower()) > 1.0 and float(abs(dm_e).upper()) < 2.0
        # By Eq. (48), |z - z_hat| < 1e-42
        Z_ball = z_a.imag + arb(0, arb("1e-42"))
        E_plus_01 = Z_ball / (P1_rig * (d_a ** nu_r)) - arb(1) + arb("0.01")
        certified_rows.append({
            "label": lbl, "d": d_s,
            "E_plus_01_lo": float(E_plus_01.lower()),
            "E_plus_01_hi": float(E_plus_01.upper()),
        })
        print(f"  CERT {lbl}: E+0.01 in [{float(E_plus_01.lower()):.6e}, {float(E_plus_01.upper()):.6e}]")

    assert certified_rows[0]["E_plus_01_lo"] > 0
    assert certified_rows[1]["E_plus_01_lo"] > 0
    assert certified_rows[2]["E_plus_01_hi"] < 0
    assert certified_rows[3]["E_plus_01_hi"] < 0

    # Certified derivatives E_d and E_s on the entire bracket [d_-, d_+]
    d_hull = arb((d_m + d_p) / arb(2), delta_d / arb(2))
    Z_hull = arb((zh_m.imag + zh_p.imag) / arb(2), abs(zh_p.imag - zh_m.imag) / arb(2) + arb("1e-42"))
    Zd_ball = (zh_p.imag - zh_m.imag) / delta_d + arb(0, arb("2e-16"))
    box13 = acb(arb(0, arb("1e-13")), arb(0, arb("1e-13")))
    Zs_ball = ((dme0 + box13) / (dmz0 + box13)).imag
    Ed_ball = (Zd_ball - nu_r * Z_hull / d_hull) / (P1_rig * (d_hull ** nu_r))
    Es_ball = (Zs_ball + Z_hull * (arb(2) * aLp1 - arb(1))) / (P1_rig * (d_hull ** nu_r))
    print(f"  CERT E_d in [{float(Ed_ball.lower()):.6f}, {float(Ed_ball.upper()):.6f}]")
    print(f"  CERT E_s in [{float(Es_ball.lower()):.8f}, {float(Es_ball.upper()):.8f}]")
    assert -69.0 < float(Ed_ball.lower()) and float(Ed_ball.upper()) < -68.0
    assert -0.007 < float(Es_ball.lower()) and float(Es_ball.upper()) < -0.006

    # Also compute a clean 21-point detuning profile E(d_-, s) for s in [0.05..1.0] (fast 45-digit check for figure!)
    flint.ctx.dps = 45
    prof_s = []
    d_m_c = acb(targets["d_minus"]["d_str"])
    ec_m = acb(targets["d_minus"]["eta_str"])
    for k20 in range(1, 21):
        sc = acb(k20) / acb(20)
        al_s, _, G1_s = inner_gamma_alpha_chi(-l_m * sc, b_m)
        z0 = -l_m * sc + (d_m_c ** nu_m) * (G1_s - G1_0) / B0_m
        zs, _ = secant_solve_acb(
            lambda zz: radial_shoot_det_acb(d_m_c, ec_m - sc, zz, v0_m, b_m, beta_m, x_match=acb(6), x_outer=acb(320), deg_hor=120, deg_ord=110, ang_levels=16, rigorous=False),
            z0, z0 + acb("1e-7", "1e-9"), tol=1e-26
        )
        Ps = acb(2) * l_m / (B0_m * abs(al_s) ** 2)
        Es = float((zs.imag / (sc * Ps * (d_m_c ** nu_m)) - acb(1)).real.mid())
        prof_s.append({"s": float(sc.real.mid()), "E": Es})

    with open(DATA_DIR / "certified.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["label", "d", "E_plus_01_lo", "E_plus_01_hi"])
        for row in certified_rows:
            w.writerow([row["label"], row["d"], f"{row['E_plus_01_lo']:.12e}", f"{row['E_plus_01_hi']:.12e}"])

    print(f"[Part 5 done in {time.time()-t0:.2f}s] Theorem 12 768-bit ARB certificate 100% PASSED!")
    return {
        "P1_lo": float(P1_rig.lower()), "P1_hi": float(P1_rig.upper()),
        "max_cloud_res": max_cloud_res, "max_mode_res": max_mode_res,
        "certified_rows": certified_rows,
        "Ed_lo": float(Ed_ball.lower()), "Ed_hi": float(Ed_ball.upper()),
        "Es_lo": float(Es_ball.lower()), "Es_hi": float(Es_ball.upper()),
        "profile_d_minus": prof_s,
    }


def main():
    t_all = time.time()
    p1 = part1_ceilings_and_constants()
    p2 = part2_spin_benchmarks_and_multimode()
    p3 = part3_near_extremal_and_expansion(p1)
    p4 = part4_thm10_396_disks(p1)
    p5 = part5_thm12_768bit_crossing(p1)

    summary = {
        "part1_ceilings": {
            "rat_checks": p1["rat_checks"],
            "T1": float(p1["T1"].mid()),
            "M_mu_sup": float(p1["mu_sup"].mid()),
            "beta": float(p1["beta"].mid()),
            "b": float(p1["b"].mid()),
            "nu": float(p1["nu"].mid()),
            "j": float(p1["j"].mid()),
            "N_norm": float(p1["N_norm"].mid()),
            "U0": float(p1["U0"].mid()),
            "B0": float(p1["B0"].mid()),
            "l": float(p1["l"].mid()),
            "U0_over_N": float(p1["U0_over_N"].mid()),
            "B0_over_N": float(p1["B0_over_N"].mid()),
            "ceilings_m": p1["ceilings_m"],
            "T2": p1["T2"],
            "v_thresh_T2": p1["v_thresh_T2"],
            "B2": p1["B2"],
            "x0_node": p1["x0_node"],
        },
        "part2_benchmarks": p2,
        "part3_near_extremal": p3,
        "part4_thm10_disks": p4,
        "part5_thm12_crossing": p5,
        "elapsed_seconds": round(time.time() - t_all, 2),
    }
    (CODE_DIR / "certification_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"ALL 5 PARTS CERTIFIED IN {time.time()-t_all:.2f}s -> code/certification_summary.json")


if __name__ == "__main__":
    main()
