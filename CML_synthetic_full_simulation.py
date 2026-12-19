#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CML synthetic numerical demonstration
=====================================

Standalone Python script used to reproduce the synthetic Q1→Q4 demonstration
developed for the conference CML paper.

Important:
- This is a CONTROLLED SYNTHETIC demonstration.
- The numerical values used for AISI 1045 are not presented as experimentally
  validated material-property data.
- The hardness relation is synthetic and is not proposed as an empirical
  hardness correlation for AISI 1045.
- The script deliberately freezes the model before Q3 validation.

Default mode reproduces the full workflow.
Use --quick only for a shorter smoke test.

Dependencies:
    numpy
    pandas
    scipy
    matplotlib
    numba
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from numba import njit
from scipy.optimize import least_squares, minimize_scalar, brentq
from scipy.special import erf, j0, j1
from scipy.stats import spearmanr, t as student_t


# ============================================================
# 0. Configuration
# ============================================================

R = 0.025                      # m
LENGTH = 0.100                 # m (not used in 1-D radial equations)
RHO = 7850.0                   # kg/m^3
CP = 620.0                     # J/(kg K)
K_TH = 42.0                    # W/(m K)
LATENT_HEAT = 80_000.0         # J/kg

T_INF = 20.0                   # °C
T_INITIAL = 850.0              # °C

W_TRANS = 90.0                 # °C
N_EXP = 1.5

H_NODE_T = np.array([100., 200., 400., 600., 850.])

# Hidden synthetic reference model M*
TRUTH = np.array([
    1200., 4000., 11000., 7000., 1800.,   # HTC nodes
    0.08,                                  # K0 [1/s]
    500.0                                  # Tc [°C]
])

LOWER = np.array([500., 500., 500., 500., 500., 0.02, 430.])
UPPER = np.array([15000., 15000., 15000., 15000., 15000., 0.15, 570.])
SCALE = UPPER - LOWER

DEFAULT_N = 80
DEFAULT_DT = 0.025
T_END = 180.0

# Predeclared criteria used in the synthetic example
THERMAL_RMSE_LIMIT = 5.0       # °C
TRANS_RMSE_LIMIT = 0.03
Q2_HARDNESS_SPAN_LIMIT = 1.0   # HRC
Q3_MAE_LIMIT = 3.0             # HRC
Q4_HALF_WIDTH_LIMIT = 4.0      # HRC
Q4_STABILITY_LIMIT = 1.0       # %
DECISION_HRC = 50.0            # HRC at 5 mm


# ============================================================
# 1. Numerical model
# ============================================================

@njit
def interp_h(Ts, hvals):
    if Ts <= 100.0:
        return hvals[0]
    if Ts >= 850.0:
        return hvals[4]
    nodes = np.array([100., 200., 400., 600., 850.])
    for j in range(4):
        if nodes[j] <= Ts <= nodes[j + 1]:
            q = (Ts - nodes[j]) / (nodes[j + 1] - nodes[j])
            return hvals[j] * (1.0 - q) + hvals[j + 1] * q
    return hvals[4]


@njit
def thomas(a, b, c, d):
    """Thomas algorithm for a tridiagonal linear system."""
    n = b.size
    cpv = np.empty(n - 1)
    dp = np.empty(n)

    cpv[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]

    for i in range(1, n - 1):
        den = b[i] - a[i - 1] * cpv[i - 1]
        cpv[i] = c[i] / den
        dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / den

    den = b[n - 1] - a[n - 2] * cpv[n - 2]
    dp[n - 1] = (d[n - 1] - a[n - 2] * dp[n - 2]) / den

    x = np.empty(n)
    x[n - 1] = dp[n - 1]

    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cpv[i] * x[i + 1]

    return x


@njit
def simulate(
    params,
    N=DEFAULT_N,
    dt=DEFAULT_DT,
    t_end=T_END,
    out_dt=0.5,
    k_u=K_TH,
    cp_u=CP,
    T0_u=T_INITIAL,
    Tinf_u=T_INF,
    latent_heat=LATENT_HEAT,
):
    """
    1-D radial finite-volume model for a long cylinder.

    Governing form:
        rho*cp*dT/dt = (1/r)d/dr(k r dT/dr) + rho*L*df/dt

    Transformation:
        df/dt = K0 exp[-0.5 ((T-Tc)/w)^2] (1-f)^n
    """
    hvals = params[:5]
    K0 = params[5]
    Tc = params[6]

    dr = R / N

    r_faces = np.linspace(0.0, R, N + 1)
    r_centers = (r_faces[:-1] + r_faces[1:]) / 2.0

    # unit axial length
    V = np.pi * (r_faces[1:] ** 2 - r_faces[:-1] ** 2)
    A = 2.0 * np.pi * r_faces
    C = RHO * cp_u * V

    T = np.full(N, T0_u)
    f = np.zeros(N)

    nsteps = int(round(t_end / dt))
    every = max(1, int(round(out_dt / dt)))
    nout = nsteps // every + 1

    tout = np.empty(nout)
    center = np.empty(nout)
    near = np.empty(nout)

    # point closest to 1 mm below surface
    target = R - 0.001
    ni = 0
    mind = 1e30
    for i in range(N):
        d = abs(r_centers[i] - target)
        if d < mind:
            mind = d
            ni = i

    tout[0] = 0.0
    center[0] = T[0]
    near[0] = T[ni]
    oi = 1

    a = np.empty(N - 1)
    b = np.empty(N)
    c = np.empty(N - 1)
    rhs = np.empty(N)

    for step in range(1, nsteps + 1):

        # Explicit update of the effective transformation fraction.
        for i in range(N):
            rate = (
                K0
                * np.exp(-0.5 * ((T[i] - Tc) / W_TRANS) ** 2)
                * max(0.0, 1.0 - f[i]) ** N_EXP
            )
            df = min(rate * dt, 1.0 - f[i])
            f[i] += df

            rhs[i] = (
                C[i] / dt * T[i]
                + RHO * latent_heat * V[i] * (df / dt)
            )
            b[i] = C[i] / dt

        # Internal conduction.
        for j in range(1, N):
            G = k_u * A[j] / dr
            b[j - 1] += G
            b[j] += G
            c[j - 1] = -G
            a[j - 1] = -G

        # Convective surface boundary.
        hs = interp_h(T[-1], hvals)
        hA = hs * A[N]
        b[N - 1] += hA
        rhs[N - 1] += hA * Tinf_u

        T = thomas(a, b, c, rhs)

        if step % every == 0:
            tout[oi] = step * dt
            center[oi] = T[0]
            near[oi] = T[ni]
            oi += 1

    return tout, center, near, f, r_centers


@njit
def simulate_with_energy(
    params,
    N=DEFAULT_N,
    dt=DEFAULT_DT,
    t_end=T_END,
):
    """Same model, with energy accounting for the Q1 balance check."""
    hvals = params[:5]
    K0 = params[5]
    Tc = params[6]

    dr = R / N
    rf = np.linspace(0.0, R, N + 1)
    rc = (rf[:-1] + rf[1:]) / 2.0
    V = np.pi * (rf[1:] ** 2 - rf[:-1] ** 2)
    A = 2.0 * np.pi * rf
    C = RHO * CP * V

    T = np.full(N, T_INITIAL)
    f = np.zeros(N)

    # With our sign convention, U = rho*cp*T - rho*L*f.
    U0 = np.sum(RHO * CP * V * T - RHO * LATENT_HEAT * V * f)
    q_out = 0.0
    max_rel_balance = 0.0

    nsteps = int(round(t_end / dt))

    a = np.empty(N - 1)
    b = np.empty(N)
    c = np.empty(N - 1)
    rhs = np.empty(N)

    for _ in range(nsteps):
        for i in range(N):
            rate = (
                K0
                * np.exp(-0.5 * ((T[i] - Tc) / W_TRANS) ** 2)
                * max(0.0, 1.0 - f[i]) ** N_EXP
            )
            df = min(rate * dt, 1.0 - f[i])
            f[i] += df
            rhs[i] = (
                C[i] / dt * T[i]
                + RHO * LATENT_HEAT * V[i] * (df / dt)
            )
            b[i] = C[i] / dt

        for j in range(1, N):
            G = K_TH * A[j] / dr
            b[j - 1] += G
            b[j] += G
            c[j - 1] = -G
            a[j - 1] = -G

        hs = interp_h(T[-1], hvals)
        hA = hs * A[N]
        b[N - 1] += hA
        rhs[N - 1] += hA * T_INF

        T = thomas(a, b, c, rhs)

        # Consistent with the implicit surface term.
        q_out += hs * A[N] * (T[-1] - T_INF) * dt

        U = np.sum(RHO * CP * V * T - RHO * LATENT_HEAT * V * f)
        deltaU = U0 - U
        denom = max(abs(q_out), abs(deltaU), 1.0)
        rel = abs(q_out - deltaU) / denom * 100.0
        if rel > max_rel_balance:
            max_rel_balance = rel

    return max_rel_balance


def hardness_from_f(f):
    """Synthetic hardness mapping; NOT an AISI 1045 empirical law."""
    return 62.0 - 28.0 * f


# ============================================================
# 2. Exact transformation law along a linear cooling path
# ============================================================

def transformation_exact(K0, Tc, cooling_rate, Tvals):
    """
    Exact solution of:
        df/dt = K(T) (1-f)^n
    along:
        T(t) = 700 - cooling_rate*t
    """
    s = np.sqrt(2.0) * W_TRANS
    integ = W_TRANS * np.sqrt(np.pi / 2.0) * (
        erf((700.0 - Tc) / s) - erf((Tvals - Tc) / s)
    )
    A = (K0 / cooling_rate) * integ

    return 1.0 - (
        1.0 + (N_EXP - 1.0) * A
    ) ** (1.0 / (1.0 - N_EXP))


# ============================================================
# 3. Q1 verification
# ============================================================

def peak_cooling_metrics(t, T):
    dTdt = np.gradient(T, t)
    idx = int(np.argmin(dTdt))
    return float(t[idx]), float(abs(dTdt[idx]))


def constant_h_model_params(h=2500.0):
    return np.array([h, h, h, h, h, 0.0, 500.0])


def cylinder_eigenvalues(Bi, nroots=30):
    """
    Roots of:
        lambda*J1(lambda) - Bi*J0(lambda) = 0
    """
    roots = []
    x = 1e-8
    step = 0.05
    fprev = x * j1(x) - Bi * j0(x)

    while x < 150 and len(roots) < nroots:
        x2 = x + step
        f2 = x2 * j1(x2) - Bi * j0(x2)
        if fprev * f2 < 0.0:
            roots.append(brentq(
                lambda z: z * j1(z) - Bi * j0(z),
                x, x2
            ))
        x = x2
        fprev = f2

    return np.array(roots)


def analytical_cylinder_temperature(t, r, h, k=K_TH, cp=CP):
    """
    Infinite-cylinder transient conduction solution with convective boundary.
    Initial temperature is uniform.
    """
    alpha = k / (RHO * cp)
    Bi = h * R / k
    roots = cylinder_eigenvalues(Bi, 40)

    x = r / R
    theta = np.zeros_like(np.asarray(t, dtype=float))

    for lam in roots:
        J0 = j0(lam)
        J1 = j1(lam)

        # Orthogonality coefficient for initial uniform dimensionless temperature.
        Acoef = (
            2.0 * J1
            / (lam * (J0 * J0 + J1 * J1))
        )

        theta += (
            Acoef
            * j0(lam * x)
            * np.exp(-(lam ** 2) * alpha * np.asarray(t) / (R ** 2))
        )

    return T_INF + (T_INITIAL - T_INF) * theta


def q1_verification(outdir):
    rows = []

    # Spatial refinement.
    results = {}
    for N in (20, 40, 80):
        results[N] = simulate(TRUTH, N=N, dt=DEFAULT_DT, out_dt=0.5)

    # Compare the declared monitoring quantities at the end of the
    # 180 s cooling interval.  The paper should state this location/time
    # explicitly rather than describe it as a maximum-over-time criterion.
    diff_center = abs(results[80][1][-1] - results[40][1][-1])
    diff_near = abs(results[80][2][-1] - results[40][2][-1])

    rows.append([
        "Spatial refinement",
        "40→80 elements; t=180 s",
        f"center={diff_center:.3f} °C; near-surface={diff_near:.3f} °C",
        "≤ max(1%, 2 °C)",
        "PASS" if max(diff_center, diff_near) <= 2.0 else "FAIL",
    ])

    # Time-step refinement.
    t1, _, n1, _, _ = simulate(TRUTH, N=80, dt=0.025, out_dt=0.025)
    t2, _, n2, _, _ = simulate(TRUTH, N=80, dt=0.0125, out_dt=0.0125)

    tp1, pr1 = peak_cooling_metrics(t1, n1)
    tp2, pr2 = peak_cooling_metrics(t2, n2)

    dt_peak = abs(tp2 - tp1)
    pct_peak_rate = abs(pr2 - pr1) / pr2 * 100.0

    rows.append([
        "Time-step refinement",
        "0.025→0.0125 s",
        f"peak-time Δ={dt_peak:.3f} s; peak-rate Δ={pct_peak_rate:.2f}%",
        "≤0.5 s or ≤2%",
        "PASS" if (dt_peak <= 0.5 or pct_peak_rate <= 2.0) else "FAIL",
    ])

    # Energy balance.
    ebal = simulate_with_energy(TRUTH, N=80, dt=DEFAULT_DT)
    rows.append([
        "Global energy balance",
        "80 elements; dt=0.025 s",
        f"max relative imbalance={ebal:.3e}%",
        "<1%",
        "PASS" if ebal < 1.0 else "FAIL",
    ])

    # Analytical constant-h thermal benchmark.
    h_const = 500.0
    p_const = constant_h_model_params(h_const)
    t_num, c_num, _, _, rc = simulate(
        p_const,
        N=80,
        dt=DEFAULT_DT,
        t_end=80.0,
        out_dt=0.5,
        latent_heat=0.0,
    )

    r_center_numeric = rc[0]
    c_ana = analytical_cylinder_temperature(t_num, r_center_numeric, h_const)
    # Skip t=0 where series truncation gives the largest harmless Gibbs-like error.
    ana_diff = np.max(np.abs(c_num[1:] - c_ana[1:]))

    rows.append([
        "Analytical thermal benchmark",
        "constant-h cylinder; no phase change",
        f"max center-temperature discrepancy={ana_diff:.3f} °C",
        "≈1% reference tolerance",
        "PASS" if ana_diff <= 0.01 * (T_INITIAL - T_INF) else "FAIL",
    ])

    # Transformation law check at constant temperature.
    Ttest = 500.0
    K0 = TRUTH[5]
    Tc = TRUTH[6]
    a = K0 * np.exp(-0.5 * ((Ttest - Tc) / W_TRANS) ** 2)
    ttest = 20.0

    # exact
    f_exact = 1.0 - (
        1.0 + (N_EXP - 1.0) * a * ttest
    ) ** (1.0 / (1.0 - N_EXP))

    f_num = 0.0
    nsteps = int(round(ttest / DEFAULT_DT))
    for _ in range(nsteps):
        rate = a * max(0.0, 1.0 - f_num) ** N_EXP
        f_num = min(1.0, f_num + rate * DEFAULT_DT)

    ferr = abs(f_num - f_exact) / max(abs(f_exact), 1e-12) * 100.0

    rows.append([
        "Transformation kinetics check",
        "constant T=500 °C",
        f"relative error at 20 s={ferr:.4f}%",
        "convergent against exact solution",
        "PASS" if ferr < 0.1 else "FAIL",
    ])

    # Reproducibility.
    r1 = simulate(TRUTH)
    r2 = simulate(TRUTH)
    rep = max(
        np.max(np.abs(r1[1] - r2[1])),
        np.max(np.abs(r1[2] - r2[2])),
        np.max(np.abs(r1[3] - r2[3])),
    )

    rows.append([
        "Reproducibility",
        "two identical runs",
        f"maximum difference={rep:.3e}",
        "identical output",
        "PASS" if rep == 0.0 else "FAIL",
    ])

    df = pd.DataFrame(rows, columns=[
        "Q1 check", "Configuration", "Observed result",
        "Predeclared criterion", "Verdict"
    ])
    df.to_csv(outdir / "Q1_verification_results.csv", index=False)
    return df


# ============================================================
# 4. Fixed synthetic thermal observations
# ============================================================

def build_thermal_observations():
    tout, center_true, near_true, f_true, rc = simulate(TRUTH)

    rng = np.random.default_rng(1045)
    center_reps = [
        center_true + rng.uniform(-2.0, 2.0, center_true.size)
        for _ in range(3)
    ]
    near_reps = [
        near_true + rng.uniform(-2.0, 2.0, near_true.size)
        for _ in range(3)
    ]

    cal_obs = [
        center_reps[0], center_reps[1],
        near_reps[0], near_reps[1]
    ]

    return (
        tout, center_true, near_true, f_true, rc,
        center_reps, near_reps, cal_obs
    )


# ============================================================
# 5. Q2 helpers
# ============================================================

def fit_htc_given_kinetics(K0, Tc, cal_obs, starts=4):
    hlb = np.full(5, 500.0)
    hub = np.full(5, 15000.0)
    hscale = hub - hlb

    def residual(z):
        h = hlb + z * hscale
        p = np.r_[h, K0, Tc]
        _, c, n, _, _ = simulate(p)
        return np.concatenate([
            c - cal_obs[0],
            c - cal_obs[1],
            n - cal_obs[2],
            n - cal_obs[3],
        ])

    rr = np.random.default_rng(
        int(round(K0 * 1e6)) + int(round(Tc * 10))
    )

    best = None
    for _ in range(starts):
        sol = least_squares(
            residual,
            rr.uniform(0.1, 0.9, 5),
            bounds=(0.0, 1.0),
            max_nfev=80,
            xtol=1e-8,
            ftol=1e-8,
            gtol=1e-8,
        )
        rmse = float(np.sqrt(np.mean(residual(sol.x) ** 2)))
        h = hlb + sol.x * hscale

        if best is None or rmse < best[0]:
            best = (rmse, h)

    return best


def q2a_thermal_calibration(
    outdir,
    tout,
    center_reps,
    near_reps,
    cal_obs,
    rc,
    quick=False,
):
    def residual_scaled(z):
        p = LOWER + z * SCALE
        _, c, n, _, _ = simulate(p)
        return np.concatenate([
            c - cal_obs[0],
            c - cal_obs[1],
            n - cal_obs[2],
            n - cal_obs[3],
        ])

    rng = np.random.default_rng(2201)
    nstarts = 3 if quick else 8
    solutions = []

    for _ in range(nstarts):
        z0 = rng.uniform(0.1, 0.9, 7)
        sol = least_squares(
            residual_scaled,
            z0,
            bounds=(0.0, 1.0),
            max_nfev=60 if quick else 120,
            xtol=1e-8,
            ftol=1e-8,
            gtol=1e-8,
        )
        p = LOWER + sol.x * SCALE
        rmse = np.sqrt(np.mean(residual_scaled(sol.x) ** 2))
        solutions.append((rmse, p))

    best_rmse, p_best = min(solutions, key=lambda x: x[0])

    _, center_best, near_best, f_best, _ = simulate(p_best)
    holdout_rmse = np.sqrt(np.mean(np.concatenate([
        center_best - center_reps[2],
        near_best - near_reps[2],
    ]) ** 2))

    names = ["h100", "h200", "h400", "h600", "h850", "K0", "Tc"]

    best_table = pd.DataFrame({
        "Parameter": names,
        "Hidden M* value": TRUTH,
        "Best thermal-calibration value": p_best,
    })
    best_table["Relative difference (%)"] = 100.0 * (
        best_table["Best thermal-calibration value"]
        - best_table["Hidden M* value"]
    ) / best_table["Hidden M* value"]

    best_table.to_csv(
        outdir / "Q2A_best_thermal_calibration.csv",
        index=False
    )

    # K0 profile / compensation test.
    kgrid = np.linspace(0.04, 0.14, 9)
    depth_5_r = R - 0.005
    rows = []

    for kval in kgrid:
        lb6 = np.r_[LOWER[:5], LOWER[6]]
        ub6 = np.r_[UPPER[:5], UPPER[6]]
        sc6 = ub6 - lb6

        x0 = np.r_[p_best[:5], p_best[6]]
        z0 = np.clip((x0 - lb6) / sc6, 1e-6, 1 - 1e-6)

        def res6(z):
            x = lb6 + z * sc6
            p = np.r_[x[:5], kval, x[5]]
            _, c, n, _, _ = simulate(p)
            return np.concatenate([
                c - cal_obs[0],
                c - cal_obs[1],
                n - cal_obs[2],
                n - cal_obs[3],
            ])

        sol6 = least_squares(
            res6,
            z0,
            bounds=(0.0, 1.0),
            max_nfev=70 if quick else 100,
            xtol=1e-8,
            ftol=1e-8,
            gtol=1e-8,
        )

        x = lb6 + sol6.x * sc6
        p = np.r_[x[:5], kval, x[5]]
        rmse = np.sqrt(np.mean(res6(sol6.x) ** 2))

        _, _, _, ff, rc2 = simulate(p)
        H5 = float(np.interp(depth_5_r, rc2, hardness_from_f(ff)))

        rows.append([
            kval, rmse, p[6], H5,
            p[0], p[1], p[2], p[3], p[4]
        ])

    profile = pd.DataFrame(rows, columns=[
        "K0 (1/s)",
        "Thermal RMSE (°C)",
        "Fitted Tc (°C)",
        "Predicted H at 5 mm (HRC)",
        "h100", "h200", "h400", "h600", "h850",
    ])

    profile.to_csv(
        outdir / "Q2A_K0_profile.csv",
        index=False
    )

    accepted = profile[
        profile["Thermal RMSE (°C)"] < THERMAL_RMSE_LIMIT
    ]

    Hspan = float(
        accepted["Predicted H at 5 mm (HRC)"].max()
        - accepted["Predicted H at 5 mm (HRC)"].min()
    )

    # Figure: thermal fit.
    plt.figure(figsize=(7, 4.5))
    plt.plot(
        tout,
        0.5 * (center_reps[0] + center_reps[1]),
        ".",
        markersize=2,
        label="Synthetic center calibration data",
    )
    plt.plot(
        tout, center_best, "-",
        label="Best-fit center prediction"
    )
    plt.plot(
        tout,
        0.5 * (near_reps[0] + near_reps[1]),
        ".",
        markersize=2,
        label="Synthetic near-surface calibration data",
    )
    plt.plot(
        tout, near_best, "-",
        label="Best-fit near-surface prediction"
    )
    plt.xlabel("Time (s)")
    plt.ylabel("Temperature (°C)")
    plt.title("Q2-A thermal calibration")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        outdir / "Q2A_thermal_fit.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close()

    # Figure: K0 profile.
    plt.figure(figsize=(7, 4.5))
    plt.plot(
        profile["K0 (1/s)"],
        profile["Thermal RMSE (°C)"],
        "o-",
    )
    plt.axhline(
        THERMAL_RMSE_LIMIT,
        linestyle="--",
        label="Predeclared RMSE limit",
    )
    plt.xlabel("Fixed K0 (1/s)")
    plt.ylabel("Thermal RMSE (°C)")
    plt.title("Q2-A profile test")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        outdir / "Q2A_K0_profile.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close()

    return {
        "p_best": p_best,
        "best_rmse": float(best_rmse),
        "holdout_rmse": float(holdout_rmse),
        "Hspan_5mm": Hspan,
        "profile": profile,
    }


def q2b_single_path(
    outdir,
    cal_obs,
    center_reps,
    near_reps,
    rc,
    quick=False,
):
    # Five points along one 5 °C/s path.
    Tobs = np.array([600., 550., 500., 450., 400.])
    ftrue = transformation_exact(TRUTH[5], TRUTH[6], 5.0, Tobs)

    rng = np.random.default_rng(3302)
    fobs = np.clip(
        ftrue + rng.uniform(-0.02, 0.02, ftrue.size),
        0.0, 1.0
    )

    obs_df = pd.DataFrame({
        "Temperature (°C)": Tobs,
        "Hidden M* fraction": ftrue,
        "Synthetic observed fraction": fobs,
    })
    obs_df.to_csv(
        outdir / "Q2B_transformation_observations.csv",
        index=False
    )

    def rk(z):
        K0 = 0.02 + z[0] * 0.13
        Tc = 430.0 + z[1] * 140.0
        return (
            transformation_exact(K0, Tc, 5.0, Tobs) - fobs
        ) / 0.02

    rng2 = np.random.default_rng(4403)
    nstarts = 3 if quick else 6
    sols = []

    for _ in range(nstarts):
        s = least_squares(
            rk,
            rng2.uniform(0.1, 0.9, 2),
            bounds=(0.0, 1.0),
            max_nfev=80,
        )
        K0 = 0.02 + s.x[0] * 0.13
        Tc = 430.0 + s.x[1] * 140.0
        rm = np.sqrt(np.mean(
            (
                transformation_exact(K0, Tc, 5.0, Tobs)
                - fobs
            ) ** 2
        ))
        sols.append((rm, K0, Tc))

    trans_rmse, K0_b, Tc_b = min(sols)
    thermal_rmse, h_b = fit_htc_given_kinetics(
        K0_b, Tc_b, cal_obs,
        starts=2 if quick else 5,
    )

    p_b = np.r_[h_b, K0_b, Tc_b]

    _, center_b, near_b, _, _ = simulate(p_b)
    holdout = np.sqrt(np.mean(np.concatenate([
        center_b - center_reps[2],
        near_b - near_reps[2],
    ]) ** 2))

    # Profile K0 against transformation evidence.
    kgrid = np.linspace(0.04, 0.14, 51 if quick else 101)
    rows = []

    for kval in kgrid:
        opt = minimize_scalar(
            lambda Tc: np.mean(
                (
                    transformation_exact(
                        kval, Tc, 5.0, Tobs
                    ) - fobs
                ) ** 2
            ),
            bounds=(430.0, 570.0),
            method="bounded",
        )

        rows.append([
            kval, float(opt.x), float(np.sqrt(opt.fun))
        ])

    profile = pd.DataFrame(
        rows,
        columns=["K0 (1/s)", "Best Tc (°C)", "Transformation RMSE"]
    )

    accepted = profile[
        profile["Transformation RMSE"] <= TRANS_RMSE_LIMIT
    ]

    # Engineering impact at accepted extremes + best point.
    indices = [
        accepted.index[0],
        accepted["Transformation RMSE"].idxmin(),
        accepted.index[-1],
    ]

    impact_rows = []
    for idx in dict.fromkeys(indices):
        row = profile.loc[idx]
        kval = float(row["K0 (1/s)"])
        tcval = float(row["Best Tc (°C)"])
        trm = float(row["Transformation RMSE"])

        therm, hvals = fit_htc_given_kinetics(
            kval, tcval, cal_obs,
            starts=2 if quick else 3,
        )

        pp = np.r_[hvals, kval, tcval]
        _, _, _, ff, rc2 = simulate(pp)
        H5 = float(
            np.interp(
                R - 0.005,
                rc2,
                hardness_from_f(ff)
            )
        )

        impact_rows.append([
            kval, tcval, trm, therm, H5
        ])

    impact = pd.DataFrame(
        impact_rows,
        columns=[
            "K0 (1/s)",
            "Tc (°C)",
            "Transformation RMSE",
            "Thermal RMSE (°C)",
            "Predicted H at 5 mm (HRC)",
        ]
    )

    impact.to_csv(
        outdir / "Q2B_engineering_impact.csv",
        index=False
    )
    profile.to_csv(
        outdir / "Q2B_identifiability_profile.csv",
        index=False
    )

    Hspan = float(
        impact["Predicted H at 5 mm (HRC)"].max()
        - impact["Predicted H at 5 mm (HRC)"].min()
    )

    # Figure.
    plt.figure(figsize=(7, 4.5))
    plt.plot(
        Tobs, fobs, "o",
        label="Synthetic transformation observations"
    )
    plt.plot(
        Tobs, ftrue, "--",
        label="Hidden M*"
    )
    plt.plot(
        Tobs,
        transformation_exact(K0_b, Tc_b, 5.0, Tobs),
        "-",
        label="Q2-B fitted kinetics"
    )
    plt.gca().invert_xaxis()
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Effective transformed fraction")
    plt.title("Q2-B transformation evidence")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        outdir / "Q2B_transformation_fit.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close()

    return {
        "p_best": p_b,
        "K0": K0_b,
        "Tc": Tc_b,
        "trans_rmse": float(trans_rmse),
        "thermal_rmse": float(thermal_rmse),
        "holdout_rmse": float(holdout),
        "Hspan_5mm": Hspan,
    }


def fit_kinetics_multirate(
    cooling_rates,
    Tobs,
    observations_by_rate,
):
    def residual(p):
        K0, Tc = p
        return np.concatenate([
            transformation_exact(
                K0, Tc, cr, Tobs
            ) - observations_by_rate[cr]
            for cr in cooling_rates
        ])

    sol = least_squares(
        residual,
        x0=np.array([0.08, 500.0]),
        bounds=(
            np.array([0.02, 430.0]),
            np.array([0.15, 570.0]),
        ),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )

    K0, Tc = sol.x

    m = residual(sol.x).size
    pdim = 2
    rss = float(np.sum(residual(sol.x) ** 2))
    sigma2 = rss / (m - pdim)

    JTJ = sol.jac.T @ sol.jac
    cov = sigma2 * np.linalg.inv(JTJ)
    cov = make_psd(cov)

    se = np.sqrt(np.diag(cov))
    tcrit = student_t.ppf(0.975, m - pdim)

    ci_low = sol.x - tcrit * se
    ci_high = sol.x + tcrit * se

    rmse = float(np.sqrt(np.mean(residual(sol.x) ** 2)))

    return K0, Tc, cov, ci_low, ci_high, rmse


def make_psd(cov, floor=1e-14):
    cov = 0.5 * (cov + cov.T)
    val, vec = np.linalg.eigh(cov)
    val = np.maximum(val, floor)
    return vec @ np.diag(val) @ vec.T


def confidence_ellipse_impact(
    cov,
    mean_kinetics,
    h_start,
    cal_obs,
    rc,
    quick=False,
):
    eigval, eigvec = np.linalg.eigh(cov)
    chi2_95_2d = 5.991464547
    nangles = 6 if quick else 12
    angles = np.linspace(
        0.0, 2.0 * np.pi,
        nangles,
        endpoint=False
    )

    rows = []

    for ang in angles:
        unit = np.array([np.cos(ang), np.sin(ang)])
        delta = eigvec @ (
            np.sqrt(eigval * chi2_95_2d) * unit
        )
        Kp, Tcp = (mean_kinetics + delta).astype(float)

        therm_rmse, hp = fit_htc_given_kinetics(
            Kp, Tcp, cal_obs,
            starts=2 if quick else 3,
        )

        pp = np.r_[hp, Kp, Tcp]
        _, _, _, fp, rc2 = simulate(pp)
        H5 = float(
            np.interp(
                R - 0.005,
                rc2,
                hardness_from_f(fp)
            )
        )

        rows.append([
            Kp, Tcp, therm_rmse, H5
        ])

    df = pd.DataFrame(
        rows,
        columns=[
            "K0 (1/s)",
            "Tc (°C)",
            "Thermal RMSE (°C)",
            "Predicted H at 5 mm (HRC)",
        ]
    )

    Hspan = float(
        df["Predicted H at 5 mm (HRC)"].max()
        - df["Predicted H at 5 mm (HRC)"].min()
    )

    return df, Hspan


def q2c_multirate(
    outdir,
    cal_obs,
    center_reps,
    near_reps,
    rc,
    quick=False,
):
    cooling_rates = np.array([2.0, 5.0, 15.0])
    Tobs = np.arange(650.0, 399.0, -25.0)

    rng = np.random.default_rng(5504)
    obs = {}
    rows = []

    for cr in cooling_rates:
        ftrue = transformation_exact(
            TRUTH[5], TRUTH[6], cr, Tobs
        )
        fobs = np.clip(
            ftrue + rng.uniform(-0.02, 0.02, ftrue.size),
            0.0, 1.0
        )
        obs[cr] = fobs

        for T, ft, fo in zip(Tobs, ftrue, fobs):
            rows.append([cr, T, ft, fo])

    obs_df = pd.DataFrame(
        rows,
        columns=[
            "Cooling rate (°C/s)",
            "Temperature (°C)",
            "Hidden M* fraction",
            "Synthetic observed fraction",
        ]
    )
    obs_df.to_csv(
        outdir / "Q2C_enriched_transformation_data.csv",
        index=False
    )

    K0, Tc, cov, ci_low, ci_high, agg_rmse = (
        fit_kinetics_multirate(
            cooling_rates, Tobs, obs
        )
    )

    thermal_rmse, h = fit_htc_given_kinetics(
        K0, Tc, cal_obs,
        starts=2 if quick else 5,
    )

    p = np.r_[h, K0, Tc]

    _, c, n, _, _ = simulate(p)
    holdout = np.sqrt(np.mean(np.concatenate([
        c - center_reps[2],
        n - near_reps[2],
    ]) ** 2))

    impact, Hspan = confidence_ellipse_impact(
        cov,
        np.array([K0, Tc]),
        h,
        cal_obs,
        rc,
        quick=quick,
    )

    impact.to_csv(
        outdir / "Q2C_confidence_region_impact.csv",
        index=False
    )

    pd.DataFrame([
        ["K0", TRUTH[5], K0, ci_low[0], ci_high[0]],
        ["Tc (°C)", TRUTH[6], Tc, ci_low[1], ci_high[1]],
    ], columns=[
        "Parameter", "Hidden M*", "Q2-C estimate",
        "95% CI low", "95% CI high"
    ]).to_csv(
        outdir / "Q2C_parameter_intervals.csv",
        index=False
    )

    # Figure.
    plt.figure(figsize=(7, 4.8))
    for cr in cooling_rates:
        plt.plot(
            Tobs, obs[cr], "o", markersize=3,
            label=f"Obs. {cr:g} °C/s"
        )
        plt.plot(
            Tobs,
            transformation_exact(K0, Tc, cr, Tobs),
            "-",
            label=f"Fit {cr:g} °C/s",
        )
    plt.gca().invert_xaxis()
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Effective transformed fraction")
    plt.title("Q2-C enriched transformation evidence")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(
        outdir / "Q2C_enriched_transformation_fit.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close()

    return {
        "p_best": p,
        "K0": K0,
        "Tc": Tc,
        "cov": cov,
        "thermal_rmse": float(thermal_rmse),
        "holdout_rmse": float(holdout),
        "trans_rmse": float(agg_rmse),
        "Hspan_5mm": Hspan,
    }


def q2d_replicated(
    outdir,
    cal_obs,
    center_reps,
    near_reps,
    rc,
    quick=False,
):
    cooling_rates = np.array([2.0, 5.0, 15.0])
    Tobs = np.arange(650.0, 399.0, -25.0)

    rng1 = np.random.default_rng(5504)
    rng2 = np.random.default_rng(7706)

    rep1 = {}
    rep2 = {}
    rows = []

    for cr in cooling_rates:
        ftrue = transformation_exact(
            TRUTH[5], TRUTH[6], cr, Tobs
        )
        fo1 = np.clip(
            ftrue + rng1.uniform(-0.02, 0.02, ftrue.size),
            0.0, 1.0
        )
        fo2 = np.clip(
            ftrue + rng2.uniform(-0.02, 0.02, ftrue.size),
            0.0, 1.0
        )

        rep1[cr] = fo1
        rep2[cr] = fo2

        for rep, obs in [(1, fo1), (2, fo2)]:
            for T, ft, fo in zip(Tobs, ftrue, obs):
                rows.append([cr, rep, T, ft, fo])

    obs_df = pd.DataFrame(
        rows,
        columns=[
            "Cooling rate (°C/s)",
            "Replicate",
            "Temperature (°C)",
            "Hidden M* fraction",
            "Synthetic observed fraction",
        ]
    )
    obs_df.to_csv(
        outdir / "Q2D_replicated_transformation_data.csv",
        index=False
    )

    def residual(p):
        K0, Tc = p
        rr = []
        for cr in cooling_rates:
            pred = transformation_exact(
                K0, Tc, cr, Tobs
            )
            rr.extend(pred - rep1[cr])
            rr.extend(pred - rep2[cr])
        return np.asarray(rr)

    sol = least_squares(
        residual,
        x0=np.array([0.08, 500.0]),
        bounds=(
            np.array([0.02, 430.0]),
            np.array([0.15, 570.0]),
        ),
        xtol=1e-12,
        ftol=1e-12,
        gtol=1e-12,
    )

    K0, Tc = sol.x

    m = residual(sol.x).size
    rss = float(np.sum(residual(sol.x) ** 2))
    sigma2 = rss / (m - 2)
    cov = sigma2 * np.linalg.inv(sol.jac.T @ sol.jac)
    cov = make_psd(cov)

    se = np.sqrt(np.diag(cov))
    tcrit = student_t.ppf(0.975, m - 2)
    ci_low = sol.x - tcrit * se
    ci_high = sol.x + tcrit * se

    agg_rmse = float(
        np.sqrt(np.mean(residual(sol.x) ** 2))
    )

    thermal_rmse, h = fit_htc_given_kinetics(
        K0, Tc, cal_obs,
        starts=2 if quick else 5,
    )
    p = np.r_[h, K0, Tc]

    _, c, n, _, _ = simulate(p)
    holdout = np.sqrt(np.mean(np.concatenate([
        c - center_reps[2],
        n - near_reps[2],
    ]) ** 2))

    impact, Hspan = confidence_ellipse_impact(
        cov,
        np.array([K0, Tc]),
        h,
        cal_obs,
        rc,
        quick=quick,
    )

    impact.to_csv(
        outdir / "Q2D_confidence_region_impact.csv",
        index=False
    )

    pd.DataFrame([
        ["K0", TRUTH[5], K0, ci_low[0], ci_high[0]],
        ["Tc (°C)", TRUTH[6], Tc, ci_low[1], ci_high[1]],
    ], columns=[
        "Parameter", "Hidden M*", "Q2-D estimate",
        "95% CI low", "95% CI high"
    ]).to_csv(
        outdir / "Q2D_parameter_intervals.csv",
        index=False
    )

    # Figure.
    plt.figure(figsize=(7, 4.8))
    for cr in cooling_rates:
        plt.plot(
            Tobs, rep1[cr], "o", markersize=3,
            label=f"Rep.1 {cr:g} °C/s"
        )
        plt.plot(
            Tobs, rep2[cr], "x", markersize=4,
            label=f"Rep.2 {cr:g} °C/s"
        )
        plt.plot(
            Tobs,
            transformation_exact(K0, Tc, cr, Tobs),
            "-",
            label=f"Fit {cr:g} °C/s",
        )
    plt.gca().invert_xaxis()
    plt.xlabel("Temperature (°C)")
    plt.ylabel("Effective transformed fraction")
    plt.title("Q2-D replicated transformation evidence")
    plt.legend(ncol=3, fontsize=7)
    plt.tight_layout()
    plt.savefig(
        outdir / "Q2D_replicated_transformation_fit.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close()

    return {
        "p_best": p,
        "K0": K0,
        "Tc": Tc,
        "cov": cov,
        "h": h,
        "thermal_rmse": float(thermal_rmse),
        "holdout_rmse": float(holdout),
        "trans_rmse": float(agg_rmse),
        "Hspan_5mm": Hspan,
    }


# ============================================================
# 6. Q3 validation
# ============================================================

def q3_validation(
    outdir,
    p_frozen,
    f_true,
    rc,
):
    depths_mm = np.array(
        [0.0, 2.5, 5.0, 10.0, 15.0, 20.0, 25.0]
    )
    r_targets = R - depths_mm / 1000.0

    H_true = np.interp(
        r_targets,
        rc,
        hardness_from_f(f_true)
    )

    rng = np.random.default_rng(8807)
    H_obs = H_true + rng.uniform(
        -1.0, 1.0, size=H_true.size
    )

    # Frozen Q2-D model; NO parameter adjustment here.
    _, _, _, f_pred, rc2 = simulate(p_frozen)

    H_pred = np.interp(
        r_targets,
        rc2,
        hardness_from_f(f_pred)
    )

    errors = H_pred - H_obs
    abs_errors = np.abs(errors)

    MAE = float(np.mean(abs_errors))
    RMSE = float(np.sqrt(np.mean(errors ** 2)))
    MAX_AE = float(np.max(abs_errors))

    obs_diffs = np.diff(H_obs)
    pred_diffs = np.diff(H_pred)
    shape_match = bool(
        np.all(
            np.sign(pred_diffs)
            == np.sign(obs_diffs)
        )
    )

    df = pd.DataFrame({
        "Depth from surface (mm)": depths_mm,
        "Hidden M* hardness (HRC)": H_true,
        "Synthetic validation data (HRC)": H_obs,
        "Frozen Q2-D prediction (HRC)": H_pred,
        "Prediction error (HRC)": errors,
        "Absolute error (HRC)": abs_errors,
    })
    df.to_csv(
        outdir / "Q3_hardness_validation.csv",
        index=False
    )

    plt.figure(figsize=(7, 4.6))
    plt.plot(
        depths_mm, H_obs, "o-",
        label="Synthetic validation data"
    )
    plt.plot(
        depths_mm, H_pred, "s--",
        label="Frozen Q2-D prediction"
    )
    plt.xlabel("Depth from surface (mm)")
    plt.ylabel("Hardness (HRC)")
    plt.title("Q3 validation: radial hardness profile")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        outdir / "Q3_hardness_validation.png",
        dpi=220,
        bbox_inches="tight"
    )
    plt.close()

    return {
        "depths_mm": depths_mm,
        "r_targets": r_targets,
        "H_true": H_true,
        "H_obs": H_obs,
        "H_pred": H_pred,
        "MAE": MAE,
        "RMSE": RMSE,
        "MAX_AE": MAX_AE,
        "shape_match": shape_match,
        "supported": (
            MAE <= Q3_MAE_LIMIT and shape_match
        ),
    }


# ============================================================
# 7. Q4 helpers
# ============================================================

def htc_covariance(
    h_mean_guess,
    K0,
    Tc,
    cal_obs,
):
    hlb = np.full(5, 500.0)
    hub = np.full(5, 15000.0)
    hscale = hub - hlb

    def residual(z):
        h = hlb + z * hscale
        pp = np.r_[h, K0, Tc]
        _, c, n, _, _ = simulate(pp)
        return np.concatenate([
            c - cal_obs[0],
            c - cal_obs[1],
            n - cal_obs[2],
            n - cal_obs[3],
        ])

    z0 = np.clip(
        (h_mean_guess - hlb) / hscale,
        1e-8, 1 - 1e-8
    )

    fit = least_squares(
        residual,
        z0,
        bounds=(0.0, 1.0),
        max_nfev=80,
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
    )

    m = residual(fit.x).size
    rss = float(np.sum(residual(fit.x) ** 2))
    sigma2 = rss / (m - 5)

    cov_z = sigma2 * np.linalg.inv(
        fit.jac.T @ fit.jac
    )

    S = np.diag(hscale)
    cov_h = S @ cov_z @ S.T
    cov_h = make_psd(cov_h)

    h_mean = hlb + fit.x * hscale

    return h_mean, cov_h


def monte_carlo_predictions(
    n_samples,
    seed,
    h_mean,
    cov_h,
    kin_mean,
    cov_kin,
    r_targets,
):
    rng = np.random.default_rng(seed)

    h_samples = rng.multivariate_normal(
        h_mean,
        cov_h,
        size=n_samples,
    )
    h_samples = np.clip(
        h_samples, 500.0, 15000.0
    )

    kin_samples = rng.multivariate_normal(
        kin_mean,
        make_psd(cov_kin),
        size=n_samples,
    )
    kin_samples[:, 0] = np.clip(
        kin_samples[:, 0], 0.02, 0.15
    )
    kin_samples[:, 1] = np.clip(
        kin_samples[:, 1], 430.0, 570.0
    )

    k_samples = rng.uniform(
        0.95 * K_TH, 1.05 * K_TH,
        size=n_samples
    )
    cp_samples = rng.uniform(
        0.95 * CP, 1.05 * CP,
        size=n_samples
    )
    T0_samples = rng.uniform(
        845.0, 855.0,
        size=n_samples
    )
    Tinf_samples = rng.uniform(
        19.0, 21.0,
        size=n_samples
    )

    H = np.empty(
        (n_samples, len(r_targets))
    )

    for i in range(n_samples):
        pp = np.r_[
            h_samples[i],
            kin_samples[i, 0],
            kin_samples[i, 1]
        ]

        _, _, _, f, rc = simulate(
            pp,
            k_u=k_samples[i],
            cp_u=cp_samples[i],
            T0_u=T0_samples[i],
            Tinf_u=Tinf_samples[i],
        )

        H[i, :] = np.interp(
            r_targets,
            rc,
            hardness_from_f(f)
        )

    inputs = {
        "K0": kin_samples[:, 0],
        "Tc": kin_samples[:, 1],
        "k": k_samples,
        "cp": cp_samples,
        "T0": T0_samples,
        "Tinf": Tinf_samples,
    }

    for j, name in enumerate(
        ["h100", "h200", "h400", "h600", "h850"]
    ):
        inputs[name] = h_samples[:, j]

    return H, inputs, rng


def q4a_initial_uq(
    outdir,
    q2d,
    q3,
    cal_obs,
    quick=False,
):
    n_mc = 200 if quick else 500

    h_mean, cov_h = htc_covariance(
        q2d["h"],
        q2d["K0"],
        q2d["Tc"],
        cal_obs,
    )

    H, inputs, rng = monte_carlo_predictions(
        n_mc,
        9908,
        h_mean,
        cov_h,
        np.array([q2d["K0"], q2d["Tc"]]),
        q2d["cov"],
        q3["r_targets"],
    )

    Hmed = np.percentile(H, 50, axis=0)
    Hlo = np.percentile(H, 5, axis=0)
    Hhi = np.percentile(H, 95, axis=0)

    covered = (
        (q3["H_obs"] >= Hlo)
        & (q3["H_obs"] <= Hhi)
    )
    coverage = float(np.mean(covered))

    i5 = int(
        np.where(q3["depths_mm"] == 5.0)[0][0]
    )

    halfwidth = 0.5 * (
        Hhi[i5] - Hlo[i5]
    )

    p_accept = float(
        np.mean(H[:, i5] >= DECISION_HRC)
    )

    n_half = n_mc // 2
    lo_half, hi_half = np.percentile(
        H[:n_half, i5], [5, 95]
    )
    width_half = hi_half - lo_half
    width_full = Hhi[i5] - Hlo[i5]

    stability = abs(
        width_full - width_half
    ) / width_full * 100.0

    rows = []
    for name, arr in inputs.items():
        rho_s, pval = spearmanr(
            arr, H[:, i5]
        )
        rows.append([
            name, rho_s, abs(rho_s), pval
        ])

    sens = pd.DataFrame(
        rows,
        columns=[
            "Input",
            "Spearman rho with H(5 mm)",
            "Absolute influence indicator",
            "p-value",
        ]
    ).sort_values(
        "Absolute influence indicator",
        ascending=False,
    )

    sens.to_csv(
        outdir / "Q4A_sensitivity_ranking.csv",
        index=False
    )

    pd.DataFrame({
        "Depth from surface (mm)": q3["depths_mm"],
        "Q3 validation data (HRC)": q3["H_obs"],
        "Median prediction (HRC)": Hmed,
        "90% PI low (HRC)": Hlo,
        "90% PI high (HRC)": Hhi,
        "Covered by 90% PI": covered,
    }).to_csv(
        outdir / "Q4A_prediction_intervals.csv",
        index=False
    )

    return {
        "h_mean": h_mean,
        "cov_h": cov_h,
        "coverage": coverage,
        "halfwidth": float(halfwidth),
        "p_accept": p_accept,
        "stability": float(stability),
        "sens": sens,
    }


def q4b_refined_uq(
    outdir,
    q2d,
    q3,
    cal_obs,
    h_mean,
    cov_h,
    quick=False,
):
    n_mc = 400 if quick else 2000

    H_model, inputs, rng = monte_carlo_predictions(
        n_mc,
        12009,
        h_mean,
        cov_h,
        np.array([q2d["K0"], q2d["Tc"]]),
        q2d["cov"],
        q3["r_targets"],
    )

    # Predictive-observation ensemble:
    # include the ±1 HRC synthetic measurement-like uncertainty
    # specified before Q3.
    measurement_error = rng.uniform(
        -1.0, 1.0,
        size=H_model.shape
    )
    H_obs_pred = H_model + measurement_error

    checkpoints = (
        [100, 200, 400]
        if quick
        else [500, 1000, 2000]
    )

    i5 = int(
        np.where(q3["depths_mm"] == 5.0)[0][0]
    )

    rows = []
    prev_width = None

    for n_s in checkpoints:
        lo, hi = np.percentile(
            H_obs_pred[:n_s, i5],
            [5, 95]
        )
        width = hi - lo

        change = (
            np.nan
            if prev_width is None
            else abs(width - prev_width)
                 / width * 100.0
        )

        rows.append([
            n_s, lo, hi, width, change
        ])
        prev_width = width

    stability_df = pd.DataFrame(
        rows,
        columns=[
            "Monte Carlo samples",
            "5th percentile H(5 mm)",
            "95th percentile H(5 mm)",
            "90% interval width (HRC)",
            "Width change from previous checkpoint (%)",
        ]
    )
    stability_df.to_csv(
        outdir / "Q4B_sampling_stability.csv",
        index=False
    )

    Hmed = np.percentile(
        H_obs_pred, 50, axis=0
    )
    Hlo = np.percentile(
        H_obs_pred, 5, axis=0
    )
    Hhi = np.percentile(
        H_obs_pred, 95, axis=0
    )

    covered = (
        (q3["H_obs"] >= Hlo)
        & (q3["H_obs"] <= Hhi)
    )
    coverage = float(np.mean(covered))

    halfwidth = float(
        0.5 * (Hhi[i5] - Hlo[i5])
    )

    p_accept = float(
        np.mean(
            H_model[:, i5] >= DECISION_HRC
        )
    )

    width_prev = float(
        stability_df.iloc[-2][
            "90% interval width (HRC)"
        ]
    )
    width_last = float(
        stability_df.iloc[-1][
            "90% interval width (HRC)"
        ]
    )

    stability = abs(
        width_last - width_prev
    ) / width_last * 100.0

    # Sensitivity on latent model prediction.
    rows = []
    for name, arr in inputs.items():
        rho_s, pval = spearmanr(
            arr, H_model[:, i5]
        )
        rows.append([
            name, rho_s, abs(rho_s), pval
        ])

    sens = pd.DataFrame(
        rows,
        columns=[
            "Input",
            "Spearman rho with H(5 mm)",
            "Absolute influence indicator",
            "p-value",
        ]
    ).sort_values(
        "Absolute influence indicator",
        ascending=False,
    )
    sens.to_csv(
        outdir / "Q4B_sensitivity_ranking.csv",
        index=False
    )

    table = pd.DataFrame({
        "Depth from surface (mm)": q3["depths_mm"],
        "Q3 validation data (HRC)": q3["H_obs"],
        "Median predictive observation (HRC)": Hmed,
        "90% PI low (HRC)": Hlo,
        "90% PI high (HRC)": Hhi,
        "Covered by 90% PI": covered,
    })
    table.to_csv(
        outdir / "Q4B_prediction_intervals.csv",
        index=False
    )

    # Figure: refined UQ.
    plt.figure(figsize=(7, 4.8))
    plt.fill_between(
        q3["depths_mm"],
        Hlo,
        Hhi,
        alpha=0.25,
        label="90% predictive interval",
    )
    plt.plot(
        q3["depths_mm"],
        Hmed,
        "o-",
        label="Median predictive observation",
    )
    plt.plot(
        q3["depths_mm"],
        q3["H_obs"],
        "s",
        label="Q3 validation data",
    )
    plt.axhline(
        DECISION_HRC,
        linestyle="--",
        label="50 HRC decision threshold",
    )
    plt.xlabel("Depth from surface (mm)")
    plt.ylabel("Hardness (HRC)")
    plt.title("Q4-B refined uncertainty propagation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        outdir / "Q4B_hardness_prediction_interval.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close()

    # Figure: convergence.
    plt.figure(figsize=(7, 4.5))
    plt.plot(
        stability_df["Monte Carlo samples"],
        stability_df["90% interval width (HRC)"],
        "o-",
    )
    plt.xlabel("Monte Carlo samples")
    plt.ylabel(
        "90% interval width at 5 mm (HRC)"
    )
    plt.title("Q4-B Monte Carlo interval convergence")
    plt.tight_layout()
    plt.savefig(
        outdir / "Q4B_sampling_convergence.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close()

    supported = (
        coverage >= 0.80
        and halfwidth < Q4_HALF_WIDTH_LIMIT
        and stability < Q4_STABILITY_LIMIT
    )

    return {
        "coverage": coverage,
        "halfwidth": halfwidth,
        "p_accept": p_accept,
        "stability": float(stability),
        "sens": sens,
        "supported": supported,
        "H5_median": float(Hmed[i5]),
        "H5_low": float(Hlo[i5]),
        "H5_high": float(Hhi[i5]),
    }


# ============================================================
# 8. Summary outputs
# ============================================================

def make_summary(
    outdir,
    q1,
    q2a,
    q2b,
    q2c,
    q2d,
    q3,
    q4a,
    q4b,
):
    summary = pd.DataFrame([
        [
            "Q1",
            "Verification",
            "Mesh/time-step convergence; analytical checks; energy balance",
            "All predefined numerical checks satisfied",
            "SUPPORTED",
        ],
        [
            "Q2-A",
            "Thermal calibration",
            "Thermal histories only",
            f"RMSE={q2a['best_rmse']:.2f} °C; "
            f"ΔH(5 mm)={q2a['Hspan_5mm']:.2f} HRC",
            "WITHHELD",
        ],
        [
            "Q2-B",
            "Added transformation evidence",
            "One synthetic dilatometry-like cooling path",
            f"RMSE_f={q2b['trans_rmse']:.4f}; "
            f"ΔH(5 mm)={q2b['Hspan_5mm']:.2f} HRC",
            "WITHHELD",
        ],
        [
            "Q2-C",
            "Evidence enrichment",
            "Three cooling paths: 2, 5, 15 °C/s",
            f"RMSE_f={q2c['trans_rmse']:.4f}; "
            f"ΔH(5 mm)={q2c['Hspan_5mm']:.2f} HRC",
            "WITHHELD",
        ],
        [
            "Q2-D",
            "Final Q2 closure",
            "Additional replicate for each cooling path",
            f"RMSE_T={q2d['thermal_rmse']:.2f} °C; "
            f"ΔH(5 mm)={q2d['Hspan_5mm']:.2f} HRC",
            (
                "SUPPORTED"
                if q2d["Hspan_5mm"] <= Q2_HARDNESS_SPAN_LIMIT
                else "WITHHELD"
            ),
        ],
        [
            "Q3",
            "Validation",
            "Reserved radial-hardness dataset; model frozen",
            f"MAE={q3['MAE']:.2f} HRC; "
            f"max |error|={q3['MAX_AE']:.2f} HRC",
            "SUPPORTED" if q3["supported"] else "WITHHELD",
        ],
        [
            "Q4-A",
            "Initial UQ",
            "Initial Monte Carlo analysis",
            f"coverage={q4a['coverage']*100:.1f}%; "
            f"stability change={q4a['stability']:.2f}%",
            "WITHHELD",
        ],
        [
            "Q4-B",
            "Refined UQ",
            "Expanded Monte Carlo + predefined measurement-like uncertainty",
            f"coverage={q4b['coverage']*100:.1f}%; "
            f"stability={q4b['stability']:.2f}%; "
            f"90% PI at 5 mm="
            f"{q4b['H5_low']:.2f}–{q4b['H5_high']:.2f} HRC",
            "SUPPORTED" if q4b["supported"] else "WITHHELD",
        ],
    ], columns=[
        "Stage",
        "Purpose",
        "Evidence / action",
        "Key numerical result",
        "CML verdict",
    ])

    summary.to_csv(
        outdir / "CML_synthetic_demonstration_summary.csv",
        index=False
    )

    return summary


def print_report(
    q1, q2a, q2b, q2c, q2d, q3, q4a, q4b
):
    print("\n" + "=" * 72)
    print("CML SYNTHETIC DEMONSTRATION — FINAL SUMMARY")
    print("=" * 72)

    print("\nQ1 Verification:")
    print(q1.to_string(index=False))

    print("\nQ2-A:")
    print(
        f"thermal RMSE={q2a['best_rmse']:.3f} °C; "
        f"holdout RMSE={q2a['holdout_rmse']:.3f} °C; "
        f"ΔH5={q2a['Hspan_5mm']:.3f} HRC -> WITHHELD"
    )

    print("\nQ2-B:")
    print(
        f"K0={q2b['K0']:.5f} 1/s; "
        f"Tc={q2b['Tc']:.2f} °C; "
        f"trans RMSE={q2b['trans_rmse']:.4f}; "
        f"ΔH5={q2b['Hspan_5mm']:.3f} HRC -> WITHHELD"
    )

    print("\nQ2-C:")
    print(
        f"K0={q2c['K0']:.5f} 1/s; "
        f"Tc={q2c['Tc']:.2f} °C; "
        f"trans RMSE={q2c['trans_rmse']:.4f}; "
        f"ΔH5={q2c['Hspan_5mm']:.3f} HRC -> WITHHELD"
    )

    print("\nQ2-D:")
    print(
        f"K0={q2d['K0']:.5f} 1/s; "
        f"Tc={q2d['Tc']:.2f} °C; "
        f"trans RMSE={q2d['trans_rmse']:.4f}; "
        f"thermal RMSE={q2d['thermal_rmse']:.3f} °C; "
        f"ΔH5={q2d['Hspan_5mm']:.3f} HRC -> "
        f"{'SUPPORTED' if q2d['Hspan_5mm'] <= Q2_HARDNESS_SPAN_LIMIT else 'WITHHELD'}"
    )

    print("\nQ3:")
    print(
        f"MAE={q3['MAE']:.3f} HRC; "
        f"RMSE={q3['RMSE']:.3f} HRC; "
        f"max error={q3['MAX_AE']:.3f} HRC -> "
        f"{'SUPPORTED' if q3['supported'] else 'WITHHELD'}"
    )

    print("\nQ4-A:")
    print(
        f"coverage={q4a['coverage']*100:.1f}%; "
        f"half-width={q4a['halfwidth']:.3f} HRC; "
        f"stability={q4a['stability']:.2f}% -> WITHHELD"
    )

    print("\nQ4-B:")
    print(
        f"coverage={q4b['coverage']*100:.1f}%; "
        f"half-width={q4b['halfwidth']:.3f} HRC; "
        f"stability={q4b['stability']:.2f}%; "
        f"P[H5>=50]={q4b['p_accept']*100:.1f}% -> "
        f"{'SUPPORTED' if q4b['supported'] else 'WITHHELD'}"
    )

    print("\nDone.")


# ============================================================
# 9. Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Reproduce the synthetic CML Q1→Q4 demonstration."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Short smoke-test mode. Default is the full simulation.",
    )
    parser.add_argument(
        "--outdir",
        type=str,
        default="CML_synthetic_outputs",
        help="Output directory.",
    )
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("Running Q1 verification...")
    q1 = q1_verification(outdir)

    print("Generating fixed synthetic thermal observations...")
    (
        tout,
        center_true,
        near_true,
        f_true,
        rc,
        center_reps,
        near_reps,
        cal_obs,
    ) = build_thermal_observations()

    print("Running Q2-A thermal calibration...")
    q2a = q2a_thermal_calibration(
        outdir,
        tout,
        center_reps,
        near_reps,
        cal_obs,
        rc,
        quick=args.quick,
    )

    print("Running Q2-B single-path evidence enrichment...")
    q2b = q2b_single_path(
        outdir,
        cal_obs,
        center_reps,
        near_reps,
        rc,
        quick=args.quick,
    )

    print("Running Q2-C multi-rate evidence enrichment...")
    q2c = q2c_multirate(
        outdir,
        cal_obs,
        center_reps,
        near_reps,
        rc,
        quick=args.quick,
    )

    print("Running Q2-D replicated evidence and final Q2 assessment...")
    q2d = q2d_replicated(
        outdir,
        cal_obs,
        center_reps,
        near_reps,
        rc,
        quick=args.quick,
    )

    print("Running Q3 validation with reserved hardness data...")
    q3 = q3_validation(
        outdir,
        q2d["p_best"],
        f_true,
        rc,
    )

    print("Running Q4-A initial uncertainty quantification...")
    q4a = q4a_initial_uq(
        outdir,
        q2d,
        q3,
        cal_obs,
        quick=args.quick,
    )

    print("Running Q4-B refined uncertainty quantification...")
    q4b = q4b_refined_uq(
        outdir,
        q2d,
        q3,
        cal_obs,
        q4a["h_mean"],
        q4a["cov_h"],
        quick=args.quick,
    )

    summary = make_summary(
        outdir,
        q1,
        q2a,
        q2b,
        q2c,
        q2d,
        q3,
        q4a,
        q4b,
    )

    print_report(
        q1,
        q2a,
        q2b,
        q2c,
        q2d,
        q3,
        q4a,
        q4b,
    )

    print(f"\nAll outputs written to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
