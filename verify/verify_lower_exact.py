"""Independent check of an exact LOWER bound file extremal4{n}_exact_dim{r}.json (no code shared with the builder).

Data: a PD rational r x r matrix G (inner product on Q^r) and n symmetric rational matrices M_i.  Put X_i = G^{-1} M_i.
Then G X_i = M_i is symmetric, so X_i is self-adjoint for <u,v>_G = u^T G v, and
    X_i >= 0 (G-sense)  <=>  M_i >= 0,        sum X_i <= n (G-sense)  <=>  n G - sum M_i >= 0.
The real symmetric matrices A_i = G^{1/2} X_i G^{-1/2} therefore satisfy A_i >= 0, sum A_i <= n I, and with the unit
vector xi = G^{1/2} e (e = first basis vector, <e,e>_G = 1):  xi^T p(A) xi = <p(X) e, e>_G.
Checks (exact):  (a) G symmetric PD (Sylvester);  (b) each M_i and n G - sum M_i PSD via a PD principal submatrix of
full rank (Sylvester) plus vanishing Schur complement;  (c) <e,e>_G = 1;  (d) rho = <p(X) e, e>_G computed with
Python Fractions;  conclusion  lambda_min(p(A)) <= rho,  i.e.  lambda2 >= -rho.
"""
import json, sys, itertools, time
from fractions import Fraction as F
import numpy as np

d = json.load(open(sys.argv[1]))
n, lam = d['n'], F(d['lambda_star'])
G = [[F(x) for x in row] for row in d['G']]
M = [[[F(x) for x in row] for row in Mk] for Mk in d['M']]
r = len(G)
t0 = time.time()


def det(A):
    A = [row[:] for row in A]; N = len(A); s = F(1)
    for j in range(N):
        p = next((i for i in range(j, N) if A[i][j] != 0), None)
        if p is None:
            return F(0)
        if p != j:
            A[j], A[p] = A[p], A[j]; s = -s
        s *= A[j][j]
        for i in range(j + 1, N):
            if A[i][j] != 0:
                f = A[i][j] / A[j][j]
                A[i] = [a - f * b for a, b in zip(A[i], A[j])]
    return s


def solve(A, B):
    """A^{-1} B (Gauss-Jordan, Fractions)"""
    N = len(A); m = len(B[0])
    W = [A[i][:] + B[i][:] for i in range(N)]
    for j in range(N):
        p = next(i for i in range(j, N) if W[i][j] != 0)
        W[j], W[p] = W[p], W[j]
        pv = W[j][j]; W[j] = [x / pv for x in W[j]]
        for i in range(N):
            if i != j and W[i][j] != 0:
                f = W[i][j]; W[i] = [a - f * b for a, b in zip(W[i], W[j])]
    return [row[N:] for row in W]


def sym(A):
    return all(A[i][j] == A[j][i] for i in range(len(A)) for j in range(len(A)))


def sylvester_pd(A):
    return all(det([row[:k] for row in A[:k]]) > 0 for k in range(1, len(A) + 1))


def psd_by_schur(A):
    """PSD iff for a maximal set J with A_JJ nonsingular: A_JJ PD (Sylvester in the chosen order) and
    A = A_{:,J} A_JJ^{-1} A_{J,:}  (then A = W^T A_JJ W)."""
    N = len(A); J = []
    for a in range(N):
        cand = J + [a]
        if det([[A[i][j] for j in cand] for i in cand]) != 0:
            J = cand
    AJJ = [[A[i][j] for j in J] for i in J]
    if not J:
        return all(x == 0 for row in A for x in row), 0
    if not sylvester_pd(AJJ):
        return False, len(J)
    W = solve(AJJ, [[A[i][j] for j in range(N)] for i in J])          # A_JJ^{-1} A_{J,:}
    for a in range(N):
        for b in range(N):
            if sum(A[a][J[t]] * W[t][b] for t in range(len(J))) != A[a][b]:
                return False, len(J)
    return True, len(J)


ok_sym = sym(G) and all(sym(Mk) for Mk in M)
ok_G = sylvester_pd(G)
psdM = [psd_by_schur(Mk) for Mk in M]
slack = [[n * G[i][j] - sum(Mk[i][j] for Mk in M) for j in range(r)] for i in range(r)]
psdS = psd_by_schur(slack)
ok_e = d['basis_B'][0] == [] and G[0][0] == 1
print(f"(a) G symmetric PD: {ok_G} (all matrices symmetric: {ok_sym});  (c) first basis vector is the empty word, <e,e>_G = 1: {ok_e}")
print(f"(b) M_i PSD: {[o for o, _ in psdM]} ranks {[k for _, k in psdM]};  nG - sum M_i PSD: {psdS[0]} rank {psdS[1]}  ({time.time()-t0:.1f}s)")
X = [solve(G, Mk) for Mk in M]
e = [F(1)] + [F(0)] * (r - 1)
cache = {(): e}
def right(w):
    if w not in cache:
        u = right(w[1:]); Xk = X[w[0]]
        cache[w] = [sum(Xk[i][j] * u[j] for j in range(r)) for i in range(r)]
    return cache[w]
pv = [F(0)] * r
for w in itertools.permutations(range(n), 4):
    u = right(w); pv = [a + b for a, b in zip(pv, u)]
rho = sum(e[i] * sum(G[i][j] * pv[j] for j in range(r)) for i in range(r))
print(f"(d) rho = <p(X)e,e>_G = {rho} = {float(rho):.12f};  -rho == lambda* ({lam}): {-rho == lam}  ({time.time()-t0:.1f}s)")
# numerical illustration: the real symmetric matrices A_i = G^{1/2} X_i G^{-1/2}
Gf = np.array([[float(x) for x in row] for row in G]); w_, V_ = np.linalg.eigh(Gf)
Gh = V_ @ np.diag(np.sqrt(w_)) @ V_.T; Ghi = V_ @ np.diag(1 / np.sqrt(w_)) @ V_.T
A = [Gh @ np.array([[float(x) for x in row] for row in Xk]) @ Ghi for Xk in X]
A = [(Ai + Ai.T) / 2 for Ai in A]
Pn = sum(np.linalg.multi_dot([A[i] for i in w]) for w in itertools.permutations(range(n), 4)); Pn = (Pn + Pn.T) / 2
print(f"    numerically: min eig A_i = {min(np.linalg.eigvalsh(Ai)[0] for Ai in A):.2e}, max eig sum A_i = {np.linalg.eigvalsh(sum(A))[-1]:.12f}, "
      f"lambda_min p(A) = {np.linalg.eigvalsh(Pn)[0]:.12f}")
print(f"    spectrum of A_0: {np.round(np.linalg.eigvalsh(A[0]), 6)}")
allok = ok_sym and ok_G and all(o for o, _ in psdM) and psdS[0] and ok_e and -rho == lam
print(f"VERIFIED: lambda2(4,{n}) >= {lam}" if allok else "FAILED")
