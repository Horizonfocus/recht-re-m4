"""Rigorous LOWER bound for lambda2 at (4,4) from explicit rational matrices.
Take the truncated-GNS matrices, round to rationals, verify EXACTLY that every X_i is PSD and that
4I - sum X_i is PSD (after an exact rational rescaling s), then evaluate the Rayleigh quotient of
p(X) = sum_{sigma in S_4} X_s1 X_s2 X_s3 X_s4 at a rational vector v exactly.
Since lambda_min(p(X)) <= v^T p(X) v / v^T v, this gives lambda2 >= -RQ with no floating point."""
import pickle, itertools, sys
from fractions import Fraction as F
import numpy as np
from ncsos import Structure, gns, eval_p
from rigorous import ldl_pd, to_frac_sym

S = Structure(4, 4)
res = pickle.load(open('sol44.pkl', 'rb'))
tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-8
Xs, v0, mu = gns(S, res['lambda2']['L'], tol=tol)
dim = Xs[0].shape[0]
Xs = [(X + X.T) / 2 for X in Xs]
print(f"GNS dimension {dim}; float check: lambda_min(p(X)) = {np.linalg.eigvalsh(eval_p(S, Xs))[0]:.10f}")

# exact rationals
Xr = [to_frac_sym(X, 52) for X in Xs]
pd = [ldl_pd(X) for X in Xr]
if not all(ok for ok, _ in pd):
    eps = F(1, 1 << 34)
    print("  some X_i not exactly PD after rounding; adding", float(eps), "* I")
    Xr = [[[x + (eps if i == j else 0) for j, x in enumerate(row)] for i, row in enumerate(X)] for X in Xr]
    pd = [ldl_pd(X) for X in Xr]
print("X_i exactly positive definite:", [ok for ok, _ in pd], " smallest pivots", [f"{float(p):.2e}" for _, p in pd])

Ssum = [[sum(X[i][j] for X in Xr) for j in range(dim)] for i in range(dim)]
lmax = np.linalg.eigvalsh(np.array([[float(x) for x in r] for r in Ssum]))[-1]
s = F(4) / F(lmax) * (1 - F(1, 10**12))
while True:
    G = [[(4 if i == j else 0) - s * Ssum[i][j] for j in range(dim)] for i in range(dim)]
    ok, pmin = ldl_pd(G)
    if ok:
        break
    s *= (1 - F(1, 10**11))
print(f"scale s = {float(s):.15f}; 4I - s*sum X_i exactly positive definite: {ok} (smallest pivot {float(pmin):.2e})")
Xf = [[[s * x for x in row] for row in X] for X in Xr]

# rational test vector: the float bottom eigenvector of p(X)
Pf = eval_p(S, [np.array([[float(x) for x in r] for r in X]) for X in Xf])
w, V = np.linalg.eigh(Pf)
v = [F(int(round(x * (1 << 52))), 1 << 52) for x in V[:, 0]]

def matvec(X, u):
    return [sum(X[i][j] * u[j] for j in range(dim)) for i in range(dim)]

num = F(0)
for sg in itertools.permutations(range(4)):
    right = matvec(Xf[sg[2]], matvec(Xf[sg[3]], v))   # X_s3 X_s4 v
    left = matvec(Xf[sg[1]], matvec(Xf[sg[0]], v))    # X_s2 X_s1 v   so  v^T X_s1 X_s2 = left^T
    num += sum(a * b for a, b in zip(left, right))
den = sum(a * a for a in v)
rq = num / den
print(f"exact Rayleigh quotient v^T p(X) v / v^T v = {float(rq):.12f}")
print(f"RIGOROUS: lambda2 >= {float(-rq):.12f}   (exact value of the bound: a rational with "
      f"{len(str(rq.numerator))}-digit numerator)")
pickle.dump({'X': [[[str(x) for x in r] for r in X] for X in Xf], 'v': [str(x) for x in v], 'rq': str(rq)},
            open(f'explicit44_dim{dim}.pkl', 'wb'))
