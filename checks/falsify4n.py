"""Adversarial local search for (m,n) = (4,n) (default n = 6) with analytic gradients (heuristic falsification test).

Objective (to MINIMISE): f(B) = lambda_min( p(s A) ) = s^4 lambda_min(p(A)),  A_i = B_i B_i^T,  s = n / lambda_max(sum A_i),
so every iterate is feasible (A_i >= 0, sum A_i <= n I) and -f is the lower-side constant achieved.
Gradient (simple eigenvalues): with v the unit eigenvector of lambda_min(p(A)), u that of lambda_max(sum A):
  d lambda_min(p(A)) = sum_words sum_j  l_j^T dA_{w_j} r_j,  l_j = A_{w_{j-1}}..A_{w_1} v,  r_j = A_{w_{j+1}}..A_{w_4} v
  d s = -(s / lambda_max) u^T (sum dA_i) u,     df = 4 s^3 lambda_min(p(A)) ds + s^4 d lambda_min(p(A)),
  dA_i = dB_i B_i^T + B_i dB_i^T   =>   grad_{B_i} = 2 sym(G_i) B_i  for the symmetric-matrix gradient G_i.
"""
import itertools, time
import numpy as np
from scipy.optimize import minimize

import sys
from fractions import Fraction
rng = np.random.default_rng(7)
n = int(sys.argv[1]) if len(sys.argv) > 1 else 6
LAM2 = float(Fraction(n**4 * (n-3) * (3*n-4)**3, 108 * (n-1)**3 * (n-2)))
LAM1 = float(n*(n-1)*(n-2)*(n-3))
perms = list(itertools.permutations(range(n), 4))


def f_and_grad(x, dim):
    B = x.reshape(n, dim, dim)
    A = [b @ b.T for b in B]
    S = sum(A); ws, Us = np.linalg.eigh(S); lmax, u = ws[-1], Us[:, -1]
    P = sum(A[a] @ A[b] @ A[c] @ A[d] for a, b, c, d in perms); P = (P + P.T) / 2
    wp, Vp = np.linalg.eigh(P); lmin, v = wp[0], Vp[:, 0]
    s = n / lmax
    f = s ** 4 * lmin
    # gradient of lmin(p(A)) w.r.t. each A_i
    G = [np.zeros((dim, dim)) for _ in range(n)]
    for w in perms:
        Ls = [v]
        for j in range(3):
            Ls.append(A[w[j]].T @ Ls[-1])          # l_{j+1} = A_{w_j}^T l_j  (A symmetric)
        Rs = [v]
        for j in range(3, 0, -1):
            Rs.append(A[w[j]] @ Rs[-1])
        Rs = Rs[::-1]                               # Rs[j] = A_{w_{j+1}} .. A_{w_4} v
        for j in range(4):
            G[w[j]] += np.outer(Ls[j], Rs[j])
    G = [(g + g.T) / 2 for g in G]
    dsdA = -(s / lmax) * np.outer(u, u)             # same for every A_i
    GA = [4 * s ** 3 * lmin * dsdA + s ** 4 * g for g in G]
    grad = np.concatenate([(2 * (ga + ga.T) / 2 @ b).ravel() for ga, b in zip(GA, B)])
    return f, grad


def check_grad(dim=4):
    x = rng.normal(size=n * dim * dim); f0, g = f_and_grad(x, dim)
    d = rng.normal(size=x.shape); h = 1e-6
    fd = (f_and_grad(x + h * d, dim)[0] - f_and_grad(x - h * d, dim)[0]) / (2 * h)
    return fd, g @ d


t0 = time.time()
fd, an = check_grad()
print(f"gradient check: finite difference {fd:.8f} vs analytic {an:.8f}")
best = 0.0
for dim in (7, 11, 16, 22) if n == 6 else (8, 12, 16, 22):
    for start in range(4):
        x0 = rng.normal(size=n * dim * dim)
        r = minimize(f_and_grad, x0, args=(dim,), jac=True, method='L-BFGS-B', options={'maxiter': 4000})
        best = max(best, -r.fun)
        print(f"   dim {dim:2d} start {start}: -lambda_min = {-r.fun:.8f}  ({r.nit} it)   exceeds {LAM2:.6f}: {-r.fun > LAM2 + 1e-7}", flush=True)
print(f"best: {best:.10f}  vs proven sharp value {LAM2}  ({time.time()-t0:.0f}s)")
# upper side: maximise lambda_max(p(sA)) as well (sharp value n!/(n-4)! at A_i = I)
def g_and_grad(x, dim):
    B = x.reshape(n, dim, dim); A = [b @ b.T for b in B]
    S = sum(A); ws, Us = np.linalg.eigh(S); lmax, u = ws[-1], Us[:, -1]
    P = sum(A[a] @ A[b] @ A[c] @ A[d] for a, b, c, d in perms); P = (P + P.T) / 2
    wp, Vp = np.linalg.eigh(P); lt, v = wp[-1], Vp[:, -1]
    s = n / lmax
    G = [np.zeros((dim, dim)) for _ in range(n)]
    for w in perms:
        Ls = [v]
        for j in range(3):
            Ls.append(A[w[j]].T @ Ls[-1])
        Rs = [v]
        for j in range(3, 0, -1):
            Rs.append(A[w[j]] @ Rs[-1])
        Rs = Rs[::-1]
        for j in range(4):
            G[w[j]] += np.outer(Ls[j], Rs[j])
    G = [(g + g.T) / 2 for g in G]
    dsdA = -(s / lmax) * np.outer(u, u)
    GA = [-(4 * s ** 3 * lt * dsdA + s ** 4 * g) for g in G]
    return -s ** 4 * lt, np.concatenate([(2 * (ga + ga.T) / 2 @ b).ravel() for ga, b in zip(GA, B)])
bestu = 0.0
for dim in (3, 7, 12):
    for start in range(3):
        r = minimize(g_and_grad, rng.normal(size=n * dim * dim), args=(dim,), jac=True, method='L-BFGS-B', options={'maxiter': 3000})
        bestu = max(bestu, -r.fun)
        print(f"   upper side dim {dim:2d} start {start}: lambda_max = {-r.fun:.8f}   exceeds {LAM1:.0f}: {-r.fun > LAM1 + 1e-7}", flush=True)
print(f"upper side best: {bestu:.10f} vs proven sharp value {LAM1}")
