"""Example in Remark 4.6: under the assumptions of Theorem 4.2 the feasible set
need not be closed under pointwise minimum, although riding is least."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

A = np.array([[-1.0, 1.0], [1.0, -1.0]])
KAPPA, GMAX, T = np.array([1.0, 0.2]), 2.0, 2.0
ODE = dict(method="DOP853", rtol=1e-12, atol=1e-14)


def run(start, size):
    """One pulse G=GMAX of the given size. Returns x_1(T) and max x_1."""
    stop = start + size / GMAX
    cuts, x, top = sorted({0.0, 1.0, T, start, stop}), np.array([1.0, 0.0]), 1.0
    for a, b in zip(cuts[:-1], cuts[1:]):
        G = GMAX if start <= a and b <= stop else 0.0
        q = np.array([1.5 if a >= 1 else 0.0, 0.0])
        s = solve_ivp(lambda t, x: A @ x - G * KAPPA * x + q, (a, b), x, dense_output=True, **ODE)
        x, top = s.y[:, -1], max(top, s.sol(np.linspace(a, b, 400))[0].max())
    return x[0], top


early = run(0.0, 0.2)
a = brentq(lambda a: run(0.5, a)[0] - early[0], 0.2, 0.8)
late, low = run(0.5, a), run(0.5, 0.2)
print(f"limit = {early[0]:.4f}")
print(f"early pulse 0.2      : x1(T) = {early[0]:.4f}, max = {early[1]:.4f}")
print(f"late pulse {a:.5f}   : x1(T) = {late[0]:.4f}, max = {late[1]:.4f}")
print(f"minimum of the two   : x1(T) = {low[0]:.4f}  -> infeasible: {low[1] > early[0]}")

# riding control for the same limit L
L = early[0]
hit = lambda t, x: x[0] - L
hit.terminal, hit.direction = True, 1
s = solve_ivp(lambda t, x: A @ x, (0, 1), [1.0, 0.0], **ODE)
s = solve_ivp(lambda t, x: A @ x + [1.5, 0], (1, T), s.y[:, -1], events=hit, **ODE)
g = lambda x2: (x2 - L + 1.5) / L
r = solve_ivp(lambda t, y: [L - y[0] - 0.2 * g(y[0]) * y[0], g(y[0])], (s.t[-1], T), [s.y[1, -1], 0.0], **ODE)
print(f"riding starts at t = {s.t[-1]:.4f}, Gamma*(T) = {r.y[1, -1]:.4f}")
