"""Reproduce all figures and the data of Table 2 of
"Structural Characterization of Least Feasible Controls in
 State-Constrained Positive Bilinear Systems".

Usage:  python reproduce.py [output_folder]
Needs:  numpy, scipy, matplotlib, pandas.  Runs in well under a minute.
"""
import sys, pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator, MultipleLocator
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

OUT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "figures")
OUT.mkdir(parents=True, exist_ok=True)
FIGS = {}
ODE = dict(method="DOP853", rtol=1e-11, atol=1e-13)
W = 6.2                                   # figure width in inches
BLUE, ORANGE, GRAY, LIGHT = "#0B5FA5", "#C44E00", "#666666", "#E3E6EA"
DASH = (0, (5, 2))
plt.rcParams.update({
    "font.family": "cmr10", "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
    "font.size": 9, "axes.labelsize": 9.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8.5, "legend.frameon": False, "axes.spines.top": False,
    "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
    "ytick.major.width": 0.7, "pdf.fonttype": 42, "savefig.dpi": 300})


def letter(ax, s):
    ax.set_title(f"({s})", loc="left", fontsize=9.5, pad=5)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    FIGS[name] = fig


# ----------------------------------------------------------------------
# Two-node example (Example 3.4): A=[[-1,1],[1,-1]], K=diag(1,0), c=(1,1),
# x0=(1,0), g0=0, Gmax=2, t=2.
# ----------------------------------------------------------------------
A2, T2, GM2 = np.array([[-1.0, 1.0], [1.0, -1.0]]), 2.0, 2.0
x1_free = lambda s: 0.5 * (1 + np.exp(-2 * s))          # effectiveness F_2(s)
m_level = 0.5 * (x1_free(0) + x1_free(T2))
t1 = -0.5 * np.log(2 * m_level - 1)


def two_node(t0, eta, n=801):
    """Pulse G=Gmax from time t0 until the excess equals eta. Returns t, total, final total."""
    ts, y, H = np.linspace(0, T2, n), np.array([1.0, 0.0]), np.empty(n)
    for a, b, G in ((0, t0, 0), (t0, t0 + eta / GM2, GM2), (t0 + eta / GM2, T2, 0)):
        if b <= a:
            continue
        s = solve_ivp(lambda t, y: A2 @ y - G * np.array([y[0], 0]), (a, b), y, dense_output=True, **ODE)
        y = s.y[:, -1]
        k = (ts >= a) & (ts <= b)
        H[k] = s.sol(ts[k]).sum(0)
    return ts, H, y.sum()


EPS2 = 0.1
ts, H_early, v_early = two_node(0, EPS2)
a_late = brentq(lambda a: two_node(t1, a)[2] - v_early, EPS2 / 2, 4 * EPS2, xtol=1e-13)
_, H_late, v_late = two_node(t1, a_late)
print(f"two nodes: m={m_level:.4f}  t1={t1:.4f}  a={a_late:.4f}  removed early={1-v_early:.4f}"
      f"  bound below both={m_level*EPS2:.4f}")
G_early = np.clip(GM2 * ts, 0, EPS2)
G_late = np.clip(GM2 * (ts - t1), 0, a_late)

# Figure 1 ----------------------------------------------------------------
t = np.linspace(0, 4, 1601)
beta = 0.9 * np.exp(-((t - 1.3) / 0.45) ** 2) + 1.7 / (1 + np.exp(-(t - 2.9) / 0.16))
beta -= beta[0]
SL = 1.6                                    # Gmax in panel (a); g0=0


def least_above(c):
    """Lowest curve with slopes in [0, SL] that stays above c."""
    return np.maximum.accumulate([np.max(c[i:] - SL * (t[i:] - t[i])) for i in range(len(t))])


star = np.maximum(least_above(beta), 0)
g1 = least_above(np.maximum(np.minimum(0.95 * t, 2.1), beta))
g2 = np.maximum(np.minimum(1.5 * np.clip(t - 0.35, 0, None), 1.12), beta)
g2 = least_above(np.maximum(g2, np.where(t > 2.2, np.minimum(1.12 + 1.3 * (t - 2.2), 2.25), 0)))
assert np.all(star <= np.minimum(g1, g2) + 1e-9)
fig, ax = plt.subplots(1, 2, figsize=(W, 2.45), layout="constrained")
a = ax[0]
a.fill_between(t, 0, np.clip(beta, 0, None), color=LIGHT, lw=0)
a.plot(t, g1, color=BLUE, lw=1.2)
a.plot(t, g2, color=ORANGE, lw=1.2, ls=DASH)
a.plot(t, star, color="k", lw=2)
a.set(xlabel="$t$", ylabel=r"$\Gamma(t)$", xlim=(0, 4), ylim=(0, 2.6))
a.text(3.42, 0.55, r"$\Gamma<\beta$", ha="center")
a.text(1.55, 1.82, r"$\Gamma_1$", color=BLUE)
a.text(3.35, 2.34, r"$\Gamma_2$", color=ORANGE)
a.text(1.75, 0.63, r"$\Gamma^*$")
a = ax[1]
a.fill_between(ts, 0, np.minimum(G_early, G_late), color=LIGHT, lw=0)
a.plot(ts, G_early, color=BLUE, lw=1.6)
a.plot(ts, G_late, color=ORANGE, lw=1.6, ls=DASH)
a.set(xlabel="$t$", ylabel=r"$\Gamma(t)$", xlim=(0, 2), ylim=(0, 0.17))
a.xaxis.set_major_locator(MultipleLocator(0.5)); a.yaxis.set_major_locator(MultipleLocator(0.05))
a.text(1.75, 0.105, r"$\Gamma_e$", color=BLUE); a.text(1.75, a_late + 0.005, r"$\Gamma_l$", color=ORANGE)
a.text(1.2, 0.05, r"$\Gamma\leq\min\{\Gamma_e,\Gamma_l\}$", ha="center", va="center")
for q, s in zip(ax, "ab"): letter(q, s)
save(fig, "fig1")

# Figure 2 ----------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(W, 2.25), layout="constrained", width_ratios=(0.85, 1, 1))
a = ax[0]
ar = dict(arrowstyle="-|>", mutation_scale=9, lw=1, shrinkA=0, shrinkB=0)
for x, lab in ((0, "$x_1$"), (1.6, "$x_2$")):
    a.add_patch(plt.Circle((x, 0), 0.36, fc=LIGHT if x else "#BCD3EA", ec="k", lw=0.9))
    a.text(x, 0, lab, ha="center", va="center", fontsize=10)
a.annotate("", xy=(1.22, 0.11), xytext=(0.38, 0.11), arrowprops=dict(color="k", **ar))
a.annotate("", xy=(0.38, -0.11), xytext=(1.22, -0.11), arrowprops=dict(color="k", **ar))
a.text(0.8, 0.2, "1", ha="center", va="bottom", fontsize=8.5); a.text(0.8, -0.2, "1", ha="center", va="top", fontsize=8.5)
a.annotate("", xy=(0, -1.15), xytext=(0, -0.38), arrowprops=dict(color=BLUE, **ar))
a.text(0.12, -0.8, r"$G\,x_1$", color=BLUE, va="center")
a.add_patch(plt.Rectangle((-0.52, -0.52), 2.64, 1.04, fill=False, ec=ORANGE, lw=1, ls=DASH))
a.text(0.8, 0.62, r"$x_1+x_2\leq b(t)$", color=ORANGE, ha="center", va="bottom")
a.set(xlim=(-0.6, 2.2), ylim=(-1.35, 1.2)); a.set_aspect("equal"); a.axis("off")
a = ax[1]
a.plot(ts, x1_free(ts), color="k", lw=1.6)
a.axhline(m_level, color=GRAY, lw=0.8, ls=":")
a.plot([0, t1, T2], [1, m_level, x1_free(T2)], "o", color="k", ms=3.5, clip_on=False)
a.set(xlabel="$s$", ylabel="$F_2(s)$", xlim=(-0.04, 2.04), ylim=(0.4, 1.05))
a.text(1.8, m_level + 0.013, "$m$", color=GRAY); a.text(t1 + 0.07, m_level + 0.035, "$t_1$")
a = ax[2]
a.plot(ts, np.maximum(H_early, H_late), color="#BDBDBD", lw=5, solid_capstyle="butt")
a.plot(ts, H_early, color=BLUE, lw=1.4); a.plot(ts, H_late, color=ORANGE, lw=1.4, ls=DASH)
a.set(xlabel="$t$", ylabel="$x_1+x_2$", xlim=(0, 2), ylim=(0.885, 1.012))
a.xaxis.set_major_locator(MultipleLocator(0.5))
a.text(0.1, 0.902, r"$\Gamma_e$", color=BLUE, va="top"); a.text(0.45, 0.955, r"$\Gamma_l$", color=ORANGE)
a.text(0.85, 0.985, "$b(t)$", color="#555555"); a.plot([0.36, 0.82], [0.9985, 0.989], color=GRAY, lw=0.6)
for q, s in zip(ax, "abc"): letter(q, s)
save(fig, "fig2")

# Figure 3 ----------------------------------------------------------------
pos = {1: (0, 0), 2: (1, 0.72), 3: (1, -0.72), 4: (2.05, 0)}
edges = [(1, 2), (1, 3), (2, 3), (2, 4), (3, 4)]
pats = [{1: 1, 2: .4, 3: .4, 4: .4}, {1: .4, 2: .4, 3: 1, 4: .4}, {1: 1, 2: .15, 3: .7, 4: .7}]
heads = [r"$\kappa_l=\kappa_0\ (l\neq i),\ \ \kappa_i\geq\kappa_0$", r"$\kappa_j>\kappa_i$ for some $j$",
         r"$\kappa_l$ not equal for $l\neq i$"]
fig, ax = plt.subplots(1, 3, figsize=(W, 1.95), layout="constrained")
for a, k, h in zip(ax, pats, heads):
    for u, v in edges:
        a.plot(*zip(pos[u], pos[v]), color=GRAY, lw=1.1, zorder=1)
    for n, (x, y) in pos.items():
        if n == 1:
            a.add_patch(plt.Circle((x, y), 0.38, fill=False, ec=ORANGE, lw=1.6, zorder=3))
        a.add_patch(plt.Circle((x, y), 0.29, fc=plt.cm.Blues(.08 + .8 * k[n]), ec="k", lw=.8, zorder=2))
        a.text(x, y, f"{k[n]:g}", ha="center", va="center", fontsize=8.5, color="w" if k[n] > .5 else "k", zorder=4)
    a.text(-0.42, 0.36, "$i$", color=ORANGE, ha="center", fontsize=10)
    a.text(1.02, -1.32, h, ha="center", va="top", fontsize=9)
    a.set(xlim=(-0.6, 2.6), ylim=(-1.75, 1.1)); a.set_aspect("equal"); a.axis("off")
for q, s in zip(ax, "abc"): letter(q, s)
save(fig, "fig3")

# ----------------------------------------------------------------------
# Three-node example (Section 6): limit x_1<=1, a12=a13=0.1, a23=1, g0=0,
# Gmax=1; zeta=0.9, sigma=Gbar=0.05, delta=2, fill length 0.5, T=60.
# ----------------------------------------------------------------------
A = np.array([[-.2, .1, .1], [.1, -1.1, 1.], [.1, 1., -1.1]])
ZETA, SIG, DELTA, FILL, GMAX, T = 0.9, 0.05, 2.0, 0.5, 1.0, 60.0
TF, ONE = DELTA + FILL, np.ones(3)
START = ONE - ZETA * np.eye(3)[1]


class Base:
    """Base trajectory with x_1=1 and the source that produces it. phase 0: hold
    interval [0,delta]; phase 1: fill; phase 2: constant state."""

    def __init__(self, kappa):
        self.k = np.array(kappa, float)
        s = solve_ivp(lambda t, x: np.r_[0, (A @ x - SIG * self.k * x)[1:]], (0, DELTA), START,
                      dense_output=True, **ODE)
        self.sol, self.xd = s.sol, s.y[:, -1]

    def x(self, t, ph):
        return self.sol(t) if ph == 0 else self.xd + (ONE - self.xd) * (t - DELTA) / FILL if ph == 1 else ONE

    def q(self, t, ph):
        if ph == 2:
            return SIG * self.k
        x = self.x(t, ph)
        q = (0 if ph == 0 else (ONE - self.xd) / FILL) - A @ x + SIG * self.k * x
        if ph == 0:
            q[1:] = 0
        q[0] = SIG - (A @ x)[0]
        return q


def pulse(B, eps):
    """Pulse, hold, release, ride. State y=(x, D) with D = Gamma - Gamma_ride.
    Returns D(T), largest x_1 - 1 after t=0, release times, record (t, x, D, G)."""
    def const(G):
        return lambda t, y: np.r_[A @ y[:3] - G * B.k * y[:3] + B.q(t, 0), G - SIG]

    def ride(ph):
        def f(t, y):
            q = B.q(t, ph); G = ((A @ y[:3])[0] + q[0]) / y[0]
            return np.r_[A @ y[:3] - G * B.k * y[:3] + q, G - SIG]
        return f
    hit = lambda t, y: y[0] - 1
    hit.terminal, hit.direction = True, 1
    y, tp, rec, over = np.r_[START, 0.0], eps / (GMAX - SIG), [], -np.inf
    for G, a, b, ev in ((GMAX, 0, tp, None), (SIG, tp, DELTA / 2, None), (0.0, DELTA / 2, DELTA, hit)):
        s = solve_ivp(const(G), (a, b), y, events=ev, dense_output=True, **ODE)
        y, b = s.y[:, -1], s.t[-1]
        g = np.linspace(a, b, 60); Y = s.sol(g)
        rec += [(u, *v, G) for u, v in zip(g, Y.T)]
        over = max(over, (Y[0] - 1)[1:].max())
    tr = b
    for ph, a, b in ((0, tr, DELTA), (1, DELTA, TF), (2, TF, T)):
        s = solve_ivp(ride(ph), (a, b), y, dense_output=True, **ODE)
        y = s.y[:, -1]; g = np.linspace(a, b, 400); Y = s.sol(g)
        rec += [(u, *v, ((A @ v[:3])[0] + B.q(u, ph)[0]) / v[0]) for u, v in zip(g, Y.T)]
        over = max(over, (Y[0] - 1).max())
    return y[3], over, tr, np.array(rec)


def linearized(B):
    """D_lin(T)/eps from equation (4.12)."""
    K, xi = np.diag(B.k), np.zeros(3)
    def f(ph, riding):
        return lambda t, xi: (A - SIG * K) @ xi + (xi[0] if riding else 1.0) * (
            (K @ A - A @ K) @ B.x(t, ph) + B.k * B.q(t, ph))
    for ph, a, b, r in ((0, 0, DELTA / 2, 0), (0, DELTA / 2, DELTA, 1), (1, DELTA, TF, 1), (2, TF, T, 1)):
        xi = solve_ivp(f(ph, r), (a, b), xi, **ODE).y[:, -1]
    return xi[0]


BU, BE = Base((1, .2, 1)), Base((1, .2, .2))
assert min(B.q(t_, ph).min() for B in (BU, BE) for ph, a, b in ((0, 0, DELTA), (1, DELTA, TF))
           for t_ in np.linspace(a, b, 200)) >= 0
EPS = np.array([.02, .01, .005, .0025, .00125])
rows, rem = [], {}
for name, B in (("unequal", BU), ("equal", BE)):
    L = linearized(B); rem[name] = []
    for e in EPS:
        D, over, tr, R = pulse(B, e)
        rows.append((name, e, D, D / e, L, (D - e * L) / e**2, over, tr, R[:, 5].min(), R[:, 5].max()))
        rem[name].append(abs(D - e * L))
tab = pd.DataFrame(rows, columns="damping eps D D_over_eps Dlin_over_eps remainder_over_eps2 "
                   "max_x1_minus_1 release_end Gmin Gmax".split())
tab.to_csv(OUT / "table2.csv", index=False)
print(tab.to_string())

# Figure 5 ----------------------------------------------------------------
E4 = 0.02
_, _, tr, RU = pulse(BU, E4); _, _, _, RE = pulse(BE, E4)
j = np.where((RU[:-1, 4] > 0) & (RU[1:, 4] <= 0))[0][0]
print(f"Figure 5: release ends at {tr:.3f}; Gamma falls below riding at t={RU[j+1,0]:.2f}")
fig, ax = plt.subplots(2, 2, figsize=(W, 4.1), layout="constrained"); ax = ax.ravel()
XM = 3.0
for q in ax[:3]:
    q.axvspan(E4 / (GMAX - SIG), DELTA / 2, color="#F3F3F3", lw=0); q.axvspan(DELTA / 2, tr, color="#DDE6F0", lw=0)
    top = q.get_xaxis_transform()
    for x, s in ((0.0, "P"), (0.5, "H"), ((DELTA / 2 + tr) / 2, "R"), ((tr + XM) / 2, "ride")):
        q.text(x, 1.01, s, transform=top, ha="center", va="bottom", fontsize=8, color=GRAY)
a = ax[0]
a.axhline(1, color="k", lw=1.6); a.plot(RU[:, 0], RU[:, 1], color=ORANGE, lw=1.4, ls=DASH)
a.set(xlim=(0, XM), ylim=(.977, 1.002), xlabel="$t$", ylabel="$x_1(t)$")
a = ax[1]
a.plot([0, XM], [SIG, SIG], color="k", lw=1.6); a.plot(RU[:, 0], RU[:, 5], color=ORANGE, lw=1.4, ls=DASH)
a.set(xlim=(0, XM), ylim=(-.004, .1), xlabel="$t$", ylabel="$G(t)$")
a.annotate(r"$G=G_{\max}=1$", xy=(.025, .0985), xytext=(.2, .088), color=ORANGE, arrowprops=dict(arrowstyle="-", color=ORANGE, lw=.7))
a = ax[2]
a.plot([0, XM], [0, SIG * XM], color="k", lw=1.6); a.plot(RU[:, 0], RU[:, 4] + SIG * RU[:, 0], color=ORANGE, lw=1.4, ls=DASH)
a.set(xlim=(0, XM), ylim=(0, .155), xlabel="$t$", ylabel=r"$\Gamma(t)$")
a.text(.38, .056, r"$\Gamma_\varepsilon$", color=ORANGE); a.text(.78, .017, r"$\bar\Gamma$")
a = ax[3]
a.axhline(0, color="k", lw=.8)
for R, c, ls in ((RU, ORANGE, DASH), (RE, BLUE, "-")):
    k = R[:, 0] > DELTA / 2; a.plot(R[k, 0], 1e3 * R[k, 4], color=c, lw=1.6, ls=ls)
a.set(xlim=(0, T), ylim=(-1.7, 3.2), xlabel="$t$", ylabel=r"$10^3\,(\Gamma_\varepsilon-\bar\Gamma)(t)$")
a.text(59, 2.02, r"$\kappa=(1,\,0.2,\,0.2)$", color=BLUE, ha="right"); a.text(59, -.58, r"$\kappa=(1,\,0.2,\,1)$", color=ORANGE, ha="right")
for q, s in zip(ax, "abcd"): letter(q, s)
for q in ax[:3]: q.set_title(q.get_title(loc="left"), loc="left", fontsize=9.5, pad=13)
save(fig, "fig5")

# Figure 6 ----------------------------------------------------------------
E2 = np.array([.08, .04, .02, .01, .005, .0025, .00125])
lin2 = lambda e: (lambda s: np.trapezoid(GM2 * x1_free(s), s))(np.linspace(0, e / GM2, 4001))
rem2 = np.array([abs(two_node(0, e)[2] - (1 - lin2(e))) for e in E2])
slope = lambda x, y: np.polyfit(np.log(x), np.log(y), 1)[0]
print("fitted slopes:", *(f"{slope(x, np.array(y)):.3f}" for x, y in ((E2, rem2), (EPS, rem["unequal"]), (EPS, rem["equal"]))))
series = ((E2, rem2, "k", "^", ":", "two nodes"), (EPS, np.array(rem["unequal"]), ORANGE, "s", "--", r"$\kappa=(1,\,0.2,\,1)$"),
          (EPS, np.array(rem["equal"]), BLUE, "o", "-", r"$\kappa=(1,\,0.2,\,0.2)$"))
fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), layout="constrained")
for x, y, c, mk, ls, lab in series:
    ax[0].loglog(x, y, mk, ls=ls, color=c, ms=4, lw=1, label=lab)
    ax[1].semilogx(x, y / x**2, mk, ls=ls, color=c, ms=4, lw=1, label=lab)
ref = np.array([.003, .03]); ax[0].loglog(ref, 3 * ref**2, color=GRAY, lw=1); ax[0].text(.0075, 3.6 * .0075**2 * 1.25, "slope 2", color=GRAY, ha="right")
ax[0].set(xlabel=r"$\varepsilon$", ylabel="remainder $r(\\varepsilon)$"); ax[1].set(xlabel=r"$\varepsilon$", ylabel=r"$r(\varepsilon)/\varepsilon^2$", ylim=(0, 1))
for q in ax:
    q.xaxis.set_major_locator(FixedLocator([.00125, .005, .02, .08])); q.xaxis.set_major_formatter(FixedFormatter(["0.00125", "0.005", "0.02", "0.08"])); q.xaxis.set_minor_locator(NullLocator())
ax[1].legend(loc="lower left")
for q, s in zip(ax, "ab"): letter(q, s)
save(fig, "fig6")

# Figure 4 ----------------------------------------------------------------
# kappa_1=1, a12=a13=a, a23=rho*a. For m=2: M_2/a = rho(k3-k2) - k2(3-k2-k3); m=3 by symmetry.
def margin(k2, k3, rho):
    f = lambda p, q: rho * (q - p) - p * (3 - p - q)
    return np.maximum(f(k2, k3), f(k3, k2))


g = np.linspace(0, 1, 401); K2, K3 = np.meshgrid(g, g)
import scipy
print("versions: python", sys.version.split()[0], "numpy", np.__version__, "scipy", scipy.__version__, "matplotlib", matplotlib.__version__)
print("margin/a at (0.2,1), (0.2,0.2):", margin(.2, 1., 10.), margin(.2, .2, 10.))
fig = plt.figure(figsize=(W, 2.95))
a = fig.add_axes([-0.02, 0.03, 0.55, 0.95], projection="3d", computed_zorder=False)
c = np.linspace(0, 1, 41); C2, C3 = np.meshgrid(c, c); Z = margin(C2, C3, 10.)
a.plot_surface(C2, C3, Z, cmap="Blues", vmin=-3, vmax=13, rstride=2, cstride=2, edgecolor="k", linewidth=.25, antialiased=True, zorder=1)
kk = np.linspace(0, 1, 300)
low = np.array([brentq(lambda p: 10 * (q - p) - p * (3 - p - q), 0, q) if q > 0 else 0. for q in kk])
a.plot(low, kk, 0 * kk + .05, color=ORANGE, lw=1.6, zorder=3); a.plot(kk, low, 0 * kk + .05, color=ORANGE, lw=1.6, zorder=3)
a.set(xlim=(0, 1), ylim=(0, 1), zlim=(-2, 10)); a.xaxis.set_rotate_label(False); a.yaxis.set_rotate_label(False); a.set_xlabel(r"$\kappa_2$", labelpad=-3, rotation=0); a.set_ylabel(r"$\kappa_3$", labelpad=-3, rotation=0)
fig.text(.012, .5, r"$\mathcal{M}/a$", rotation=90, va="center", fontsize=9.5)
a.set_xticks([0, .5, 1], ["0", "0.5", "1"]); a.set_yticks([.5, 1], ["0.5", "1"]); a.set_zticks([0, 5, 10]); a.tick_params(pad=-2, labelsize=8)
for x in (a.xaxis, a.yaxis, a.zaxis): x.pane.set_facecolor("w"); x.pane.set_edgecolor("#CCCCCC"); x._axinfo["grid"].update(color="#E2E2E2", linewidth=.5)
a.view_init(28, -128); a.set_box_aspect((1, 1, .72), zoom=1.0)
fig.text(.02, .93, "(a)", fontsize=9.5)
b = fig.add_axes([0.62, 0.15, 0.36, 0.757])
b.contourf(K2, K3, margin(K2, K3, 10.), levels=[0, 100], colors=["#C9DCEF"])
for rho, ls in ((2., ":"), (10., "-"), (50., "--")):
    b.contour(K2, K3, margin(K2, K3, rho), levels=[0], colors=[ORANGE], linestyles=[ls], linewidths=1.2)
    b.plot([], [], color=ORANGE, ls=ls, lw=1.2, label=rf"$\rho={rho:g}$")
b.plot([0, 1], [0, 1], color="k", lw=1.8); b.plot([.2], [1], "s", color="k", ms=5, clip_on=False, zorder=5); b.plot([.2], [.2], "o", color="k", ms=5, zorder=5)
b.text(.05, .82, r"$\mathcal{M}>0$", color="#0B3C6B"); b.text(.47, .06, r"$\mathcal{M}>0$", color="#0B3C6B")
b.set(xlabel=r"$\kappa_2$", ylabel=r"$\kappa_3$", xlim=(0, 1), ylim=(0, 1)); b.set_aspect("equal"); b.spines[["top", "right"]].set_visible(True)
b.legend(loc="lower right", handlelength=1.8, borderaxespad=.2, labelspacing=.25, fontsize=8)
b.set_xticks([0, .5, 1]); b.set_yticks([0, .5, 1]); fig.text(.62, .945, "(b)", fontsize=9.5)
save(fig, "fig4")
