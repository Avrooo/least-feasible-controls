"""Computer-algebra check of the identities in Lemma 4.4, equation (4.13) and
the jump relation. Needs sympy. Node i has index 0, node m has index 1."""
import sympy as sp

n = 4
a = lambda i, j: sp.Symbol(f"a{min(i,j)}{max(i,j)}")
off = sp.Matrix(n, n, lambda i, j: a(i, j) if i != j else 0)
one = sp.ones(n, 1)

# Lemma 4.4: symmetric A with losses d >= 0
d = sp.symbols("d0:4")
A = off - sp.diag(*[sum(off.row(j)) + d[j] for j in range(n)])
z, q, p = (sp.Matrix(sp.symbols(f"{s}0:4")) for s in "zqp")
E, dE, v, y, k0, k1 = sp.symbols("E dE v y k0 k1", positive=True)
nu, Q, H = k1 / k0, (q.T * p)[0], -(A * p)[0]
dz = A * z + q * E
dz[0] -= k1 * v
sig, dsig, dp = E - z[0], dE - dz[0], -A * p
rest = sum(dp[l] * z[l] + p[l] * dz[l] for l in range(1, n)) + (H - Q) * E + y * dE
offA = rest - H * sig - p[0] * dsig
onA = (rest - (H - Q) / (1 + nu) * sig - p[0] * dsig).subs(y, (1 + nu) * p[0])
pi = y - (1 + nu) * p[0]
print("(4.5):", sp.simplify(onA - ((nu * H + Q) / (1 + nu) * sig + k1 * p[0] * (dE / k0 - v))) == 0)
print("(4.6):", sp.simplify(offA - (pi * dE + k1 * p[0] * (dE / k0 - v))) == 0)

# (4.13): conservative A, kappa_i = 1
A = off - sp.diag(*[sum(off.row(j)) for j in range(n)])
k = [1, *sp.symbols("k1:4")]
K = sp.diag(*k)
ze, s = sp.symbols("zeta sigma")
em, ei = sp.eye(n)[:, 1], sp.eye(n)[:, 0]
r0 = (K * A - A * K) * (one - ze * em) + (a(0, 1) * ze + s) * ei
rho = sum(a(0, l) * (1 - k[l]) for l in range(1, n))
S = sum(a(1, j) * (k[j] - k[1]) for j in (2, 3))
lhs = (one.T * (r0 + k[1] * ze * r0[0] * em))[0]
rhs = ze * (-S + k[1] * (a(0, 1) + rho) + k[1]**2 * a(0, 1) * ze) + s * (1 + k[1] * ze)
print("(4.13):", sp.expand(lhs - rhs) == 0)
print("r_i:", sp.expand(r0[0] - (rho + k[1] * a(0, 1) * ze + s)) == 0)
