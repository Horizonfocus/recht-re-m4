"""Independent re-verification of the (m,n) certificates, sharing no algebra code with the builders.
(1) PD: Sylvester's criterion (all leading principal minors > 0) with FLINT exact determinants;
(1c) second PSD proof from the stored R R^T + diagonally-dominant-E decomposition (integers/Fractions only).
(2) Identity: sympy noncommutative algebra, expand(RHS - LHS) == 0 exactly.
(3) Sanity: evaluate both sides at random exact-rational 3x3 symmetric matrix tuples."""
import json, sys, random, itertools, time
from fractions import Fraction as F
import sympy as sp
from flint import fmpq_mat, fmpq

cert = json.load(open(sys.argv[1]))
n = cert['n']; lam = F(cert['lambda']); side = cert['side']   # side +1: lam - p ; -1: lam + p
basis = [tuple(w) for w in cert['basis']]
Ys = [[[F(x) for x in row] for row in Y] for Y in cert['Y']]
q = len(basis)
t0 = time.time()

# (1) Sylvester (for PSD-with-known-kernel blocks we check the stored Z = P^T-reduced Gram instead)
def sylvester_pd(M):
    N = len(M)
    for k in range(1, N + 1):
        A = fmpq_mat(k, k, [fmpq(M[i][j].numerator, M[i][j].denominator) for i in range(k) for j in range(k)])
        if A.det() <= 0:
            return False
    return True
pd_blocks = cert.get('Z_reduced')
extra_ok = []                     # results of (1b) and (1c); (1) lists only the Sylvester verdicts
if pd_blocks is None:
    pd_ok = [sylvester_pd(Y) for Y in Ys]
else:
    Zs = [[[F(x) for x in row] for row in Z] for Z in pd_blocks]
    pd_ok = [sylvester_pd(Z) for Z in Zs] + [sylvester_pd(Ys[k]) for k in cert['full_blocks']]
    # check Y_k = P_k Z_k P_k^T exactly for the reduced blocks (one shared integer P, or one P per reduced block)
    face_ok = True
    for t, (k, Z) in enumerate(zip(cert['reduced_blocks'], Zs)):
        P = cert['P_list'][t] if 'P_list' in cert else cert['P']
        r = len(P[0])
        if len(P) != q or len(Z) != r or any(len(row) != r for row in Z):
            face_ok = False; continue
        T = [[sum(P[a][i] * Z[i][j] for i in range(r) if P[a][i]) for j in range(r)] for a in range(q)]
        for a in range(q):
            for b in range(q):
                if sum(T[a][j] * P[b][j] for j in range(r) if P[b][j]) != Ys[k][a][b]:
                    face_ok = False
    print(f"(1b) Y_k == P Z_k P^T exactly for the reduced blocks: {face_ok}")
    extra_ok.append(face_ok)
print(f"(1) positive definiteness via Sylvester minors: {pd_ok}  ({time.time()-t0:.1f}s)", flush=True)

# (1c) second, factorization-free PSD proof: M = R R^T / 4^b + E with E diagonally dominant, E_ii >= 0
#      (x^T E x >= sum_i x_i^2 (E_ii - sum_{j!=i} |E_ij|) >= 0).  Python integers / Fractions only.
if 'psd' in cert:
    def get_matrix(name):                                   # 'Y[k]' or 'Z_reduced[k]'
        key, k = name[:-1].split('[')
        return [[F(x) for x in row] for row in cert[key][int(k)]]
    def rrt_dd(M, b, R):
        N = len(M); den = 4 ** b
        R = [[int(v) for v in row] + [0] * (N - len(row)) for row in R]
        if len(R) != N:
            return False, None
        E = [[F(0)] * N for _ in range(N)]
        for i in range(N):
            for j in range(i, N):
                E[i][j] = E[j][i] = M[i][j] - F(sum(R[i][t] * R[j][t] for t in range(N)), den)
        sym = all(M[i][j] == M[j][i] for i in range(N) for j in range(N))
        slack = min(E[i][i] - sum(abs(E[i][j]) for j in range(N) if j != i) for i in range(N))
        return sym and slack >= 0, slack
    names = cert['psd_matrices']
    expected = ([f'Z_reduced[{k}]' for k in cert['reduced_blocks']] + [f'Y[{k}]' for k in cert['full_blocks']]) \
        if 'Z_reduced' in cert else [f'Y[{k}]' for k in range(n + 1)]
    cover_ok = sorted(names) == sorted(expected)              # every PSD-constrained matrix is covered
    res = [rrt_dd(get_matrix(nm), int(c['bits']), c['R']) for nm, c in zip(names, cert['psd'])]
    rr_ok = cover_ok and all(o for o, _ in res)
    print(f"(1c) R R^T + diagonally dominant E for {names}: {[o for o, _ in res]}; covers all PSD blocks: {cover_ok}; "
          f"min slack {float(min(s for _, s in res)):.2e}; bits {[c['bits'] for c in cert['psd']]}  ({time.time()-t0:.1f}s)", flush=True)
    extra_ok.append(rr_ok)

# (2) sympy noncommutative identity
xs = sp.symbols(f'x0:{n}', commutative=False)
def word(w):
    return sp.Mul(*[xs[i] for i in w]) if w else sp.Integer(1)
ell = [xs[k] for k in range(n)] + [n - sum(xs)]
rhs = 0
for k in range(n + 1):
    terms = []
    for a, wa in enumerate(basis):
        for b, wb in enumerate(basis):
            y = Ys[k][a][b]
            if y != 0:
                terms.append(sp.Rational(y.numerator, y.denominator) * word(tuple(reversed(wa))) * ell[k] * word(wb))
    rhs += sp.expand(sp.Add(*terms))
m = cert.get('m', 4)
p = sp.Add(*[word(w) for w in itertools.permutations(range(n), m)])
lhs = lam_s = sp.Rational(lam.numerator, lam.denominator) - side * p
diff = sp.expand(rhs - lhs)
print(f"(2) sympy: expand(sum_k tr(...) - ({'lam - p' if side > 0 else 'lam + p'})) == 0 : {diff == 0}  ({time.time()-t0:.1f}s)", flush=True)

# (3) random exact evaluations at 3x3 rational symmetric tuples (not necessarily in B_L)
def rmat(N):
    M = [[F(random.randint(-9, 9), random.randint(1, 9)) for _ in range(N)] for _ in range(N)]
    return [[M[i][j] + M[j][i] for j in range(N)] for i in range(N)]
def mm(A, B):
    N = len(A)
    return [[sum(A[i][k] * B[k][j] for k in range(N)) for j in range(N)] for i in range(N)]
def madd(A, B, c=F(1)):
    return [[A[i][j] + c * B[i][j] for j in range(len(A))] for i in range(len(A))]
def eye(N, c=F(1)):
    return [[c if i == j else F(0) for j in range(N)] for i in range(N)]
def mword(X, w, N):
    M = eye(N)
    for i in w:
        M = mm(M, X[i])
    return M
random.seed(1)
N = 3
allok = True
for trial in range(2):
    X = [rmat(N) for _ in range(n)]
    L = [X[k] for k in range(n)] + [madd(eye(N, F(n)), [[sum(X[i][r][c] for i in range(n)) for c in range(N)] for r in range(N)], F(-1))]
    W = {w: mword(X, w, N) for w in basis}
    R = [[F(0)] * N for _ in range(N)]
    for k in range(n + 1):
        for a, wa in enumerate(basis):
            Wt = [list(col) for col in zip(*W[wa])]   # w_a(X)^T = w_a^*(X)
            left = mm(Wt, L[k])
            for b, wb in enumerate(basis):
                y = Ys[k][a][b]
                if y != 0:
                    R = madd(R, mm(left, W[wb]), y)
    Pm = [[F(0)] * N for _ in range(N)]
    for w in itertools.permutations(range(n), m):
        Pm = madd(Pm, mword(X, w, N))
    Lm = madd(eye(N, lam), Pm, F(-side))
    ok = all(R[i][j] == Lm[i][j] for i in range(N) for j in range(N))
    allok &= ok
print(f"(3) exact evaluation at 2 random rational 3x3 tuples: identity holds: {allok}  ({time.time()-t0:.1f}s)")
print("VERIFIED" if all(pd_ok) and all(extra_ok) and diff == 0 and allok else "FAILED")
