"""Exact rational certificate for the UPPER side at (4,4):  24 - p = sum_k tr([w_a^* l_k w_b] Y_k),
with Y_k = P Z_k P^T (k < 4, so Y_k e = 0 where e = evaluation vector at X = I) and Y_4 free.
Z_k, Y_4 rational and exactly positive definite  =>  p(X) <= 24 I on B_L (all sizes)."""
import pickle, itertools, time
from fractions import Fraction as F
import numpy as np
from flint import fmpq_mat, fmpq, fmpz_mat
from ncsos import Structure, canon, rev
from rigorous import ldl_pd, to_frac_sym, full_poly, target

t0 = time.time()
S = Structure(4, 4); q = S.q; n = 4
dat = pickle.load(open('face1.pkl', 'rb'))
Pf = dat['P']
Pint = [[int(Pf[i, j]) for j in range(q - 1)] for i in range(q)]
# parameters: upper-triangular entries of Z_0..Z_3 (20x20) and Y_4 (21x21)
params = []
for k in range(4):
    for i in range(q - 1):
        for j in range(i, q - 1):
            params.append(('Z', k, i, j))
for i in range(q):
    for j in range(i, q):
        params.append(('Y', 4, i, j))
npar = len(params)

# T: vec(blocks) <- params  (exact small integers)
rows, cols, vals = [], [], []
for c, (kind, k, i, j) in enumerate(params):
    if kind == 'Z':
        E = np.zeros((q - 1, q - 1)); E[i, j] = 1; E[j, i] = 1
        B = Pf @ E @ Pf.T
        off = k * q * q
    else:
        B = np.zeros((q, q)); B[i, j] = 1; B[j, i] = 1
        off = 4 * q * q
    nz = np.nonzero(B)
    for a, b in zip(*nz):
        rows.append(off + a + b * q); cols.append(c); vals.append(B[a, b])
import scipy.sparse as sp
T = sp.csr_matrix((vals, (rows, cols)), shape=(S.nblk * q * q, npar))
Ar = (S.A @ T).tocoo()
assert np.allclose(Ar.data, np.round(Ar.data))
neq = Ar.shape[0]
print(f"reduced system: {neq} equations x {npar} parameters ({time.time()-t0:.1f}s)")

# rational parameter vector from the float solution
theta = []
for (kind, k, i, j) in params:
    M = dat['Z'][k] if kind == 'Z' else dat['Y4']
    x = (M[i, j] + M[j, i]) / 2
    theta.append(F(int(round(x * (1 << 52))), 1 << 52))
# exact residual  r = b - A_r theta
b = [F(0)] * neq
b[S.cidx[()]] = F(24)
for w, cval in S.p.items():
    b[S.cidx[w]] -= F(int(cval))
Ad = {}
for r_, c_, v_ in zip(Ar.row, Ar.col, Ar.data):
    Ad.setdefault(r_, []).append((c_, int(round(v_))))
res = [b[u] - sum(v * theta[c] for c, v in Ad.get(u, [])) for u in range(neq)]
print(f"rounded residual: max |r| = {float(max(abs(x) for x in res)):.2e}")

# exact minimal-norm correction on an independent row set
Aint = fmpz_mat(neq, npar)
for r_, c_, v_ in zip(Ar.row, Ar.col, Ar.data):
    Aint[int(r_), int(c_)] = int(round(v_))
rank = Aint.rank()
print(f"rank of reduced system = {rank} ({time.time()-t0:.1f}s)")
# independent rows: rref of A^T over Q, pivot columns
AT = fmpq_mat(Aint.transpose())
R, rk = AT.rref()
piv = []
r_i = 0
for c in range(R.ncols()):
    if r_i < rk and R[r_i, c] != 0:
        piv.append(c); r_i += 1
print(f"independent equations selected: {len(piv)} ({time.time()-t0:.1f}s)")
AR = fmpq_mat(len(piv), npar)
for ii, u in enumerate(piv):
    for c, v in Ad.get(u, []):
        AR[ii, c] = v
rR = fmpq_mat(len(piv), 1, [fmpq(x.numerator, x.denominator) for x in (res[u] for u in piv)])
G = AR * AR.transpose()
y = G.solve(rR)
delta = AR.transpose() * y
theta2 = [theta[c] + F(int(delta[c, 0].p), int(delta[c, 0].q)) for c in range(npar)]
print(f"exact correction: max |delta| = {float(max(abs(F(int(delta[c,0].p), int(delta[c,0].q))) for c in range(npar))):.2e} ({time.time()-t0:.1f}s)")
res2 = [b[u] - sum(v * theta2[c] for c, v in Ad.get(u, [])) for u in range(neq)]
print("all canonical equations exact after correction:", all(x == 0 for x in res2))

# rebuild exact blocks and verify independently
Z = [[[F(0)] * (q - 1) for _ in range(q - 1)] for _ in range(4)]
Y4 = [[F(0)] * q for _ in range(q)]
for c, (kind, k, i, j) in enumerate(params):
    if kind == 'Z':
        Z[k][i][j] = Z[k][j][i] = theta2[c]
    else:
        Y4[i][j] = Y4[j][i] = theta2[c]
def PZPt(Zk):
    PZ = [[sum(Pint[a][i] * Zk[i][j] for i in range(q - 1) if Pint[a][i]) for j in range(q - 1)] for a in range(q)]
    return [[sum(PZ[a][j] * Pint[bb][j] for j in range(q - 1) if Pint[bb][j]) for bb in range(q)] for a in range(q)]
Ys = [PZPt(Z[k]) for k in range(4)] + [Y4]
Pol = full_poly(Ys); Tg = target(F(24))
# target(24) is 24 + p; we need 24 - p
Tg = {u: (F(24) if u == () else F(0)) - (F(1) if (len(u) == 4 and len(set(u)) == 4) else F(0)) for u in set(Pol) | set(Tg)}
ok_id = all(Pol.get(u, F(0)) == Tg.get(u, F(0)) for u in set(Pol) | set(Tg))
pdZ = [ldl_pd(Zk) for Zk in Z]; pdY = ldl_pd(Y4)
print(f"exact identity 24 - p = sum_k tr(...) over all words: {ok_id}")
print(f"Z_0..Z_3 exactly PD: {[ok for ok, _ in pdZ]} (min pivots {[f'{float(p):.2e}' for _, p in pdZ]}); "
      f"Y_4 exactly PD: {pdY[0]} (min pivot {float(pdY[1]):.2e})")
print(f"CERTIFIED lambda1 <= 24: {ok_id and all(ok for ok, _ in pdZ) and pdY[0]}   ({time.time()-t0:.1f}s)")
pickle.dump({'Z': [[[str(x) for x in r] for r in Zk] for Zk in Z], 'Y4': [[str(x) for x in r] for r in Y4], 'P': Pint},
            open('certificate44_upper.pkl', 'wb'))
