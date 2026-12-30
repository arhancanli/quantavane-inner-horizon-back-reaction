#!/usr/bin/env python3
"""Checks of formulas in the paper "The quantum energy flux at the inner horizon of a charged black hole that settles down,
and its back-reaction". Needs numpy and mpmath. Run time: a few seconds.

Every check has a control: a changed formula or a changed situation for which the same test has to give the opposite answer.
The estimates of the paper are not checked by this program. Numbers of formulas refer to labels in paper/main.tex.
"""
import math
import random
import sys

import numpy as np
from mpmath import mp, mpf, diff, polyroots, exp, log, sin, cos, sqrt

mp.dps = 30
random.seed(20261231)
results = []


def report(name, ok, control, text):
    """ok: the formula passes. control: the changed version is rejected."""
    good = bool(ok) and bool(control)
    results.append(good)
    print(("ok      " if good else "WRONG   ") + name + ": " + text)


# ---------------------------------------------------------------------------------------------------------------------
# A metric Om2(u,v) du dv + r(u,v)^2 (dtheta^2 + sin(theta)^2 dphi^2), curvature and wave operator from the definitions.
# Coordinates 0: u, 1: v, 2: theta, 3: phi.  Derivatives of Om2 and r are taken numerically with 30 digits.
# ---------------------------------------------------------------------------------------------------------------------
def geometry(Om2, r, u, v, th):
    def jet(f):
        return {(i, j): (diff(f, (u, v), (i, j)) if i + j else f(u, v)) for i in range(3) for j in range(3) if i + j <= 2}
    O, R = jet(Om2), jet(r)
    st, ct = sin(th), cos(th)
    zero = lambda *shape: np.full(shape, mpf(0), dtype=object)
    g, dg, ddg = zero(4, 4), zero(4, 4, 4), zero(4, 4, 4, 4)      # dg[c,a,b] = d_c g_ab, ddg[c,d,a,b]
    g[0, 1] = g[1, 0] = O[0, 0] / 2
    r2 = {(0, 0): R[0, 0]**2, (1, 0): 2 * R[0, 0] * R[1, 0], (0, 1): 2 * R[0, 0] * R[0, 1],
          (2, 0): 2 * R[1, 0]**2 + 2 * R[0, 0] * R[2, 0], (0, 2): 2 * R[0, 1]**2 + 2 * R[0, 0] * R[0, 2],
          (1, 1): 2 * R[1, 0] * R[0, 1] + 2 * R[0, 0] * R[1, 1]}
    g[2, 2], g[3, 3] = r2[0, 0], r2[0, 0] * st**2
    e = [(1, 0), (0, 1)]
    for c in range(2):
        dg[c, 0, 1] = dg[c, 1, 0] = O[e[c]] / 2
        dg[c, 2, 2], dg[c, 3, 3] = r2[e[c]], r2[e[c]] * st**2
        ddg[c, 2, 3, 3] = ddg[2, c, 3, 3] = r2[e[c]] * 2 * st * ct
        for d in range(2):
            k = (e[c][0] + e[d][0], e[c][1] + e[d][1])
            ddg[c, d, 0, 1] = ddg[c, d, 1, 0] = O[k] / 2
            ddg[c, d, 2, 2], ddg[c, d, 3, 3] = r2[k], r2[k] * st**2
    dg[2, 3, 3] = r2[0, 0] * 2 * st * ct
    ddg[2, 2, 3, 3] = r2[0, 0] * 2 * (ct**2 - st**2)
    gi = zero(4, 4)
    gi[0, 1] = gi[1, 0] = 2 / O[0, 0]
    gi[2, 2], gi[3, 3] = 1 / g[2, 2], 1 / g[3, 3]
    low = zero(4, 4, 4)                                           # low[a,b,c] = Gamma_{a,bc}
    dlow = zero(4, 4, 4, 4)                                       # dlow[d,a,b,c] = d_d Gamma_{a,bc}
    for a in range(4):
        for b in range(4):
            for c in range(4):
                low[a, b, c] = (dg[b, a, c] + dg[c, a, b] - dg[a, b, c]) / 2
                for d in range(4):
                    dlow[d, a, b, c] = (ddg[d, b, a, c] + ddg[d, c, a, b] - ddg[d, a, b, c]) / 2
    G = np.einsum('ae,ebc->abc', gi, low)
    dgi = -np.einsum('ae,def,fb->dab', gi, dg, gi)
    dG = np.einsum('dae,ebc->dabc', dgi, low) + np.einsum('ae,debc->dabc', gi, dlow)
    Ric = (np.einsum('aabc->bc', dG) - np.einsum('caba->bc', dG)
           + np.einsum('aae,ebc->bc', G, G) - np.einsum('ace,eba->bc', G, G))
    return O, R, gi, G, Ric


def random_function(base):
    c = [mpf(random.uniform(-0.3, 0.3)) for _ in range(5)]
    return lambda u, v: base + c[0] * sin(u + 2 * v) + c[1] * cos(u * v) + c[2] * u * v + c[3] * exp(-v) + c[4] * u * u


# 1. Wave operator, formula (wave): Box psi = (4/(Om2 r)) [ (r psi)_uv - (r_uv/r) r psi ] + Delta_{S^2} psi / r^2.
worst, worst_control = mpf(0), mpf(10)
for _ in range(4):
    Om2, r, p = random_function(mpf(2)), random_function(mpf(3)), random_function(mpf(1))
    u, v, th = mpf(random.uniform(0.2, 0.9)), mpf(random.uniform(0.2, 0.9)), mpf(random.uniform(0.6, 1.4))
    O, R, gi, G, Ric = geometry(Om2, r, u, v, th)
    ang, dang, ddang = 3 * cos(th)**2 - 1, -6 * cos(th) * sin(th), -6 * (cos(th)**2 - sin(th)**2)     # l = 2
    P = {(i, j): (diff(p, (u, v), (i, j)) if i + j else p(u, v)) for i in range(3) for j in range(3) if i + j <= 2}
    d1 = [P[1, 0] * ang, P[0, 1] * ang, P[0, 0] * dang, mpf(0)]
    d2 = np.full((4, 4), mpf(0), dtype=object)
    d2[0, 0], d2[1, 1], d2[0, 1], d2[1, 0] = P[2, 0] * ang, P[0, 2] * ang, P[1, 1] * ang, P[1, 1] * ang
    d2[0, 2] = d2[2, 0] = P[1, 0] * dang
    d2[1, 2] = d2[2, 1] = P[0, 1] * dang
    d2[2, 2] = P[0, 0] * ddang
    box = sum(gi[a, b] * (d2[a, b] - sum(G[c, a, b] * d1[c] for c in range(4))) for a in range(4) for b in range(4))
    rp_uv = R[0, 0] * P[1, 1] + R[1, 0] * P[0, 1] + R[0, 1] * P[1, 0] + R[1, 1] * P[0, 0]
    right = 4 / (O[0, 0] * R[0, 0]) * (rp_uv - R[1, 1] * P[0, 0]) * ang - 6 * P[0, 0] * ang / R[0, 0]**2
    changed = 4 / (O[0, 0] * R[0, 0]) * rp_uv * ang - 6 * P[0, 0] * ang / R[0, 0]**2        # control: without r_uv/r
    worst, worst_control = max(worst, abs(box - right)), min(worst_control, abs(box - changed))
report("wave operator", worst < mpf(10)**-12, worst_control > mpf(10)**-6,
       "largest difference %s; control without r_uv/r differs by at least %s" % (mp.nstr(worst, 3), mp.nstr(worst_control, 3)))

# 2. R_vv, formula (Rvv).
worst, worst_control = mpf(0), mpf(10)
for _ in range(4):
    Om2, r = random_function(mpf(2)), random_function(mpf(3))
    u, v, th = mpf(random.uniform(0.2, 0.9)), mpf(random.uniform(0.2, 0.9)), mpf(random.uniform(0.6, 1.4))
    O, R, gi, G, Ric = geometry(Om2, r, u, v, th)
    right = -2 / R[0, 0] * (R[0, 2] - R[0, 1] * O[0, 1] / O[0, 0])
    changed = -2 / R[0, 0] * R[0, 2]                                                        # control: without Om2
    worst, worst_control = max(worst, abs(Ric[1, 1] - right)), min(worst_control, abs(Ric[1, 1] - changed))
report("R_vv", worst < mpf(10)**-12, worst_control > mpf(10)**-6,
       "largest difference %s; control without the conformal factor differs by at least %s" % (mp.nstr(worst, 3), mp.nstr(worst_control, 3)))

# 3. Static metrics, formula (Rstat): R_vv = -(a^2/4r)(b/a)'.
a = lambda x: -(x - 1) * (2 - x) * (1 + x / 7)
b = lambda x: -(x - 1) * (2 - x) * (1 + x**2 / 5)
worst, worst_control = mpf(0), mpf(10)
for x in (mpf('1.1'), mpf('1.35'), mpf('1.8')):
    root = sqrt(a(x) * b(x))
    r_v, r_vv = -root / 2, diff(lambda y: a(y) * b(y), x) / 8                               # r_s = -root, d_v = d_s/2
    ln_v = -root * diff(a, x) / a(x) / 2
    left = -2 / x * (r_vv - r_v * ln_v)
    right = -a(x)**2 / (4 * x) * diff(lambda y: b(y) / a(y), x)
    changed = -a(x)**2 / (4 * x) * diff(lambda y: a(y) / b(y), x)                           # control: a and b exchanged
    worst, worst_control = max(worst, abs(left - right)), min(worst_control, abs(left - changed))
near = [abs(a(1 + e)**2 / (4 * (1 + e)) * diff(lambda y: b(y) / a(y), 1 + e)) for e in (mpf('1e-2'), mpf('1e-3'))]
report("static R_vv", worst < mpf(10)**-12 and near[1] < near[0] / 50, worst_control > mpf(10)**-4,
       "largest difference %s; at distance 1e-3 from the horizon |R_vv| = %s; control with a, b exchanged differs by at least %s"
       % (mp.nstr(worst, 3), mp.nstr(near[1], 3), mp.nstr(worst_control, 3)))


# 4. Surface gravities of RNdS and formula (dkappa).
def horizons(M, Q, H):
    """positive roots of r^2 f = -H^2 r^4 + r^2 - 2 M r + Q^2, and the surface gravities"""
    roots = sorted(z.real for z in polyroots([-H * H, 0, 1, -2 * M, Q * Q], maxsteps=200, extraprec=200) if z.real > 0)
    fprime = lambda x: 2 * M / x**2 - 2 * Q * Q / x**3 - 2 * H * H * x
    return roots, [abs(fprime(x)) / 2 for x in roots]


rp, rc = mpf('0.2'), mpf('0.8')                        # |Q| = M: r_+ + r_c = 1/H, r_+ r_c = M/H
H = 1 / (rp + rc)
M = rp * rc * H
step = mpf(10)**-8
gap = lambda mass, charge: (lambda k: k[1] - k[2])(horizons(mass, charge, H)[1])
derivative = (gap(M + step, M) - gap(M - step, M)) / (2 * step)
formula = (rc**2 - rp**2)**2 / (rp * rc)**3
other = (gap(M + step, mpf('0.9') * M) - gap(M - step, mpf('0.9') * M)) / (2 * step)         # control: |Q| = 0.9 M
report("equal temperatures", abs(gap(M, M)) < mpf(10)**-15 and abs(derivative / formula - 1) < mpf(10)**-8,
       abs(gap(M, mpf('0.9') * M)) > mpf(10)**-3 and abs(other / formula - 1) > mpf(10)**-3,
       "derivative %s, formula %s; control |Q| = 0.9 M: difference of the surface gravities %s"
       % (mp.nstr(derivative, 10), mp.nstr(formula, 10), mp.nstr(gap(M, mpf('0.9') * M), 4)))


# 5. The sample hole, formula (tau2). K is the numerical value 2.19e-6/r_+^4 of the earlier paper, not computed here.
def sample(scale, use=0):
    rm, rpl, rcc = mpf('0.95') * scale, scale, 2 * scale
    lam3 = 1 / (rm**2 + rpl**2 + rcc**2 + rm * rpl + rm * rcc + rpl * rcc)                   # Lambda/3
    ro = -(rm + rpl + rcc)
    fp = lambda x, others: abs(lam3 / x**2 * math.prod([x - y for y in others]))
    kappa = [fp(rm, [ro, rpl, rcc]) / 2, fp(rpl, [ro, rm, rcc]) / 2][use]
    K = mpf('2.19e-6') / scale**4
    return kappa * scale, rm * sqrt(8 * mp.pi * K) / kappa


(k1, t1), (k2, t2), (k3, t3) = sample(mpf(1)), sample(mpf(10)**38), sample(mpf(1), 1)
report("sample hole", abs(k1 - mpf('0.0133')) < 1e-4 and abs(t1 - mpf('0.53')) < 5e-3 and abs(t2 / t1 - 1) < 1e-20,
       abs(t3 - t1) > 5e-3,
       "kappa r_+ = %s, tau_2 = %s Planck times, the same for a hole that is 10^38 times larger; control with the event horizon: %s"
       % (mp.nstr(k1, 5), mp.nstr(t1, 4), mp.nstr(t3, 4)))


# ---------------------------------------------------------------------------------------------------------------------
# A metric of the class. kappa = 1, X = exp(-(v-u)). Static part: r = R(X), Om2 = 2 X R'(X), which is R_vv = 0 (case a = b).
# ---------------------------------------------------------------------------------------------------------------------
def class_metric(beta, delta):
    X = lambda u, v: exp(-(v - u))
    radius = lambda u, v: 1 + X(u, v) + mpf('0.3') * X(u, v)**2 + delta(u) * (1 + cos(X(u, v)) / 2) + delta(u) * X(u, v)**beta
    omega2 = lambda u, v: (2 * X(u, v) * (1 + mpf('0.6') * X(u, v))
                           * (1 + delta(u) * sin(1 + X(u, v)) + delta(u) * X(u, v)**beta))
    return omega2, radius


# 6. Size of R_vv, formula (Rbound): the exponent is beta (for beta <= 2), and 2 for the smooth part alone.
decaying = lambda u: mpf('0.1') / (1 + u)**2


def exponent(beta, part):
    Om2, r = class_metric(beta, decaying)
    if part == "smooth":
        Om2_full, r_full = Om2, r
        Om2 = lambda u, v: Om2_full(u, v) / (1 + decaying(u) * sin(1 + exp(u - v)) + decaying(u) * exp(beta * (u - v))) * (1 + decaying(u) * sin(1 + exp(u - v)))
        r = lambda u, v: r_full(u, v) - decaying(u) * exp(beta * (u - v))

    def size(v):
        r_v, r_vv = diff(lambda y: r(mpf(1), y), v), diff(lambda y: r(mpf(1), y), v, 2)
        ln_v = diff(lambda y: log(Om2(mpf(1), y)), v)
        return abs(r_vv) if part == "control" else abs(r_vv - r_v * ln_v)
    return log(size(mpf(14)) / size(mpf(15)))


mp.dps = 40
found = {(beta, part): exponent(mpf(beta), part) for beta in ('1.3', '1.7') for part in ("all", "smooth", "control")}
mp.dps = 30
report("size of R_vv", all(abs(found[beta, "all"] - mpf(beta)) < 0.02 and abs(found[beta, "smooth"] - 2) < 0.02 for beta in ('1.3', '1.7')),
       all(abs(found[beta, "control"] - 1) < 0.05 for beta in ('1.3', '1.7')),
       "exponents %s for beta = 1.3, 1.7; smooth part alone %s; control r_vv alone %s"
       % tuple(", ".join(mp.nstr(found[beta, part], 4) for beta in ('1.3', '1.7')) for part in ("all", "smooth", "control")))

# 7. Two dimensions: with g = exp(2 nu) du dv the metric part (nu_v)^2 - nu_vv tends to kappa^2/4 on the class.
nu = lambda v, beta, delta: log(class_metric(beta, delta)[0](mpf(1), v)) / 2
part2d = lambda v, f: diff(f, v)**2 - diff(f, v, 2)
limit = part2d(mpf(25), lambda y: nu(y, mpf('1.3'), decaying))
control2d = part2d(mpf(25), lambda y: nu(y, mpf('1.3'), decaying) + y / 10)                  # control: other surface gravity
report("two dimensions", abs(limit - mpf(1) / 4) < 1e-8, abs(control2d - mpf(1) / 4) > 1e-2,
       "limit %s, expected 0.25; control %s" % (mp.nstr(limit, 10), mp.nstr(control2d, 6)))


# ---------------------------------------------------------------------------------------------------------------------
# 8. Model computation: one partial wave (l = 1, m = 1) between s = s_0 = 1 and the inner horizon, on a metric of the class and
# on the static metric, with the same stationary data exp(-i omega t) at s = s_0. At fixed u = 0 the derivative d_v phi has to
# approach the static one for v -> infinity if delta(u) tends to zero, and not if delta is constant (control).
# Scheme: phi(u,v+h) = phi(u+h,v+h) + phi(u,v) - phi(u+h,v) - h^2 Q phi, second order.
# ---------------------------------------------------------------------------------------------------------------------
def potential(u, v, beta, delta, ddelta):
    """Q = (Om2/4)(m^2 + l(l+1)/r^2) + r_uv/r for the metric class_metric, in floating point"""
    X, d, dd = np.exp(-(v - u)), delta(u), ddelta(u)
    r = 1 + X + 0.3 * X**2 + d * (1 + np.cos(X) / 2) + d * X**beta
    om = 2 * X * (1 + 0.6 * X) * (1 + d * np.sin(1 + X) + d * X**beta)
    # X_u = X, X_v = -X. For F(u, X): d_u d_v F = -X (F_{uX} + F_X + X F_XX)
    FX = 1 + 0.6 * X - d * np.sin(X) / 2 + d * beta * X**(beta - 1)
    FXX = 0.6 - d * np.cos(X) / 2 + d * beta * (beta - 1) * X**(beta - 2)
    FuX = -dd * np.sin(X) / 2 + dd * beta * X**(beta - 1)
    return om / 4 * (1 + 2 / r**2) - X * (FuX + FX + X * FXX) / r


def wave(h, vmax, beta, delta, ddelta, omega=0.7, s0=1.0):
    n = int(round((vmax - 2 * s0) / h))                         # levels, s = s0 + k h/2; nodes u_i = i h at each level
    u = np.arange(n + 2) * h
    Q = lambda i, k_half: potential(u[i] + h / 2, u[i] + 2 * s0 + k_half * h + h / 2, beta, delta, ddelta)
    t0 = u + s0
    old = np.exp(-1j * omega * t0)
    t1 = u + s0 + h / 2
    phi, phi_s = np.exp(-1j * omega * t1), 0.4j * np.exp(-1j * omega * t1)                   # stationary data: phi_s = 0.4 i phi
    Q0 = potential(t1 - s0, t1 + s0, beta, delta, ddelta)
    new = phi + phi_s * h / 2 + (-omega**2 - 4 * Q0) * phi * h**2 / 8
    out = []
    for k in range(1, n + 1):
        # the cell with corners (u_i, v), (u_{i+1}, v+h) on level k, v = u_i + 2 s0 + k h, and (u_{i+1}, v) on level k-1
        i = np.arange(len(new) - 1)
        nxt = new[1:] + new[:-1] - old[1:len(new)] - h * h * Q(i, k) * (new[1:] + new[:-1]) / 2
        out.append((2 * s0 + (k + 0.5) * h, (nxt[0] - new[0]) / h))                          # d_v phi at u = 0
        old, new = new, nxt
    return out


def distance(h, delta, ddelta, points=(6.0, 12.0, 24.0), beta=1.5):
    zero = lambda x: 0.0 * x
    changed, static = wave(h, 26.0, beta, delta, ddelta), wave(h, 26.0, beta, zero, zero)
    vs = np.array([row[0] for row in changed])
    size = abs(static[-1][1])
    return [abs(changed[k][1] - static[k][1]) / size for k in (int(np.argmin(abs(vs - x))) for x in points)]


dec, ddec = lambda x: 0.1 / (1 + x)**2, lambda x: -0.2 / (1 + x)**3
con, dcon = lambda x: 0.1 + 0.0 * x, lambda x: 0.0 * x
coarse, fine, control = distance(0.04, dec, ddec), distance(0.02, dec, ddec), distance(0.02, con, dcon)
report("one partial wave", fine[2] < 0.2 * fine[0] and fine[2] < 2e-3 and all(abs(x / y - 1) < 0.1 for x, y in zip(coarse, fine)),
       control[2] > 0.5 * control[0] and control[2] > 5e-3,
       "relative change of d_v phi at v = 6, 12, 24: %s; control with a change that does not decay: %s"
       % (", ".join("%.2e" % x for x in fine), ", ".join("%.2e" % x for x in control)))

print("%d of %d checks passed" % (sum(results), len(results)))
if all(results) and len(results) == 8:
    print("RESULT ALL CHECKS PASSED")
else:
    print("RESULT NOT ALL CHECKS PASSED")
    sys.exit(1)
