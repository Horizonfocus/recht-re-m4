"""Rigorous LOWER bound for lambda2(m,n) from explicit rational matrices (generic n, m = 4).
Usage: python explicit_mn.py m n tol  (needs sol{m}{n}.pkl from run_mn.py)"""
import sys, pickle, itertools, json
from fractions import Fraction as F
import numpy as np
from ncsos import Structure, gns, eval_p
from certlib import ldl_pd, to_frac_sym

m, n, tol = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
S = Structure(m, n)
res = pickle.load(open(f'sol{m}{n}.pkl', 'rb'))
Xs, v0, mu = gns(S, res['lambda2']['L'], tol=tol)
dim = Xs[0].shape[0]
Xs = [(X + X.T) / 2 for X in Xs]
print(f"(m,n)=({m},{n}) GNS dimension {dim}; float lambda_min(p(X)) = {np.linalg.eigvalsh(eval_p(S, Xs))[0]:.10f}")
Xr = [to_frac_sym(X, 52) for X in Xs]
pd = [ldl_pd(X) for X in Xr]
if not all(ok for ok, _ in pd):
    eps = F(1, 1 << 34)
    Xr = [[[x + (eps if i == j else 0) for j, x in enumerate(row)] for i, row in enumerate(X)] for X in Xr]
    pd = [ldl_pd(X) for X in Xr]
print("X_i exactly positive definite:", [ok for ok, _ in pd])
Ssum = [[sum(X[i][j] for X in Xr) for j in range(dim)] for i in range(dim)]
lmax = np.linalg.eigvalsh(np.array([[float(x) for x in r] for r in Ssum]))[-1]
s = F(n) / F(lmax) * (1 - F(1, 10**12))
while True:
    G = [[(n if i == j else 0) - s * Ssum[i][j] for j in range(dim)] for i in range(dim)]
    ok, pmin = ldl_pd(G)
    if ok:
        break
    s *= (1 - F(1, 10**11))
print(f"scale s = {float(s):.15f}; {n}I - s*sum X_i exactly positive definite: {ok}")
Xf = [[[s * x for x in row] for row in X] for X in Xr]
Pf = eval_p(S, [np.array([[float(x) for x in r] for r in X]) for X in Xf])
w, V = np.linalg.eigh(Pf)
v = [F(int(round(x * (1 << 52))), 1 << 52) for x in V[:, 0]]
def matvec(X, u):
    return [sum(X[i][j] * u[j] for j in range(dim)) for i in range(dim)]
# v^T X_j1 ... X_jm v for every ordered tuple of distinct indices, via cached half-products
half = {}
def right(w):      # X_w v  (w applied right-to-left)
    if w not in half:
        half[w] = v if not w else matvec(Xf[w[0]], right(w[1:]))
    return half[w]
num = F(0)
h = m // 2
for wd in itertools.permutations(range(n), m):
    L = right(tuple(reversed(wd[:h])))     # X_{j_h} ... X_{j_1} v = (v^T X_{j1} ... X_{jh})^T
    R = right(wd[h:])                      # X_{j_{h+1}} ... X_{j_m} v
    num += sum(a * b for a, b in zip(L, R))
den = sum(a * a for a in v)
rq = num / den
print(f"exact Rayleigh quotient = {float(rq):.12f}  =>  RIGOROUS lambda2({m},{n}) >= {float(-rq):.12f}")
json.dump({'m': m, 'n': n, 'dim': dim, 'X': [[[str(x) for x in r] for r in X] for X in Xf], 'v': [str(x) for x in v],
           'rayleigh_quotient': str(rq)}, open(f'extremal{m}{n}_dim{dim}.json', 'w'))
