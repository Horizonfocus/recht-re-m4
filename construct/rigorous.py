"""Rigorous (exact rational) bounds for lambda2 at (m,n) = (4,4).

UPPER BOUND lambda2 <= lam*:  an exact identity  lam* + p = sum_k tr([w_a^* l_k w_b] Y_k)  with rational,
exactly positive-definite Y_k.  Soundness is elementary: for X in B_L each term f^T l_k(X) f is PSD, so
p(X) >= -lam* I.  (No Positivstellensatz is needed for this direction.)
LOWER BOUND lambda2 >= c:  explicit rational X_i, exactly PSD, with 4I - sum X_i exactly PSD, and a
rational vector v with v^T p(X) v / v^T v = -c, so lambda_min(p(X)) <= -c.
"""
import sys, itertools, pickle, time
from fractions import Fraction as F
import numpy as np
import cvxpy as cp
from ncsos import Structure, canon, rev, gns, eval_p

S = Structure(4, 4)
n, q, basis = S.n, S.q, S.basis
ELL = [[((k,), F(1))] for k in range(n)] + [[((), F(n))] + [((i,), F(-1)) for i in range(n)]]


# ---------- exact helpers ----------
def ldl_pd(M):
    """Exact test that a symmetric rational matrix is positive definite (all LDL^T pivots > 0).
    Returns (is_pd, smallest pivot)."""
    A = [row[:] for row in M]
    N = len(A)
    piv_min = None
    for j in range(N):
        pj = A[j][j]
        if pj <= 0:
            return False, pj
        piv_min = pj if piv_min is None or pj < piv_min else piv_min
        for i in range(j + 1, N):
            if A[i][j] != 0:
                f = A[i][j] / pj
                Ai, Aj = A[i], A[j]
                for k in range(j + 1, N):
                    if Aj[k] != 0:
                        Ai[k] -= f * Aj[k]
    return True, piv_min


def to_frac_sym(Y, denom_bits=52):
    D = 1 << denom_bits
    N = Y.shape[0]
    R = [[F(int(round(Y[i, j] * D)), D) for j in range(N)] for i in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            avg = (R[i][j] + R[j][i]) / 2
            R[i][j] = R[j][i] = avg
    return R


def full_poly(Ys):
    """Exact NC polynomial sum_k sum_{a,b} Y_k[a,b] rev(w_a) l_k w_b over ALL words (no canonicalisation)."""
    P = {}
    for k, terms in enumerate(ELL):
        Y = Ys[k]
        for a, wa in enumerate(basis):
            ra = rev(wa)
            for b, wb in enumerate(basis):
                y = Y[a][b]
                if y == 0:
                    continue
                for t, c in terms:
                    u = ra + t + wb
                    P[u] = P.get(u, F(0)) + c * y
    return P


def target(lam):
    P = {(): F(lam)}
    for w in itertools.permutations(range(n), 4):
        P[w] = P.get(w, F(0)) + 1
    return P


def exact_correct(Ys, lam):
    """Make the identity lam + p = sum_k tr(...Y_k) hold EXACTLY by adjusting one dedicated Gram entry
    per canonical word (triangular: the empty word first, via Y_n[0,0]; then every other word u via the
    entry of block k = u[j] with rev(w_a) = u[:j], w_b = u[j+1:], j = len(u)//2, which touches only u)."""
    idx = {w: i for i, w in enumerate(basis)}
    def resid():
        P = full_poly(Ys); T = target(lam)
        keys = set(P) | set(T)
        return {u: T.get(u, F(0)) - P.get(u, F(0)) for u in keys}
    R = resid()
    # empty word: only Y_n[0,0] contributes, with coefficient n
    Ys[n][0][0] += R.get((), F(0)) / n
    R = resid()
    maxfix = F(0)
    done = set()
    for u, r in R.items():
        if r == 0 or len(u) == 0:
            continue
        cu = canon(u)
        if cu in done:
            continue
        done.add(cu)
        j = len(cu) // 2
        k, wa, wb = cu[j], rev(cu[:j]), cu[j + 1:]
        a, b = idx[wa], idx[wb]
        rr = R.get(cu, F(0))
        if a == b:
            Ys[k][a][b] += rr
        elif cu == rev(cu):
            # even-length palindrome: both entries of the symmetric pair produce the word u itself
            Ys[k][a][b] += rr / 2
            Ys[k][b][a] += rr / 2
        else:
            Ys[k][a][b] += rr
            Ys[k][b][a] += rr
        maxfix = max(maxfix, abs(rr))
    R = resid()
    bad = {u: r for u, r in R.items() if r != 0}
    return Ys, maxfix, bad


def certify(lam_star, label):
    """Solve max t s.t. Y_k - tI PSD, identity at lam_star; round; correct exactly; verify."""
    lam_star = F(lam_star)
    Zs = [cp.Variable((q, q), PSD=True) for _ in range(S.nblk)]
    t = cp.Variable()
    I = np.eye(q)
    yvec = cp.hstack([cp.vec(Z + t * I, order='F') for Z in Zs])
    e0 = np.zeros(len(S.cwords)); e0[S.cidx[()]] = 1.0
    cons = [S.A @ yvec == float(lam_star) * e0 + S.pvec, t <= 1]
    prob = cp.Problem(cp.Maximize(t), cons)
    prob.solve(solver='CLARABEL', tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, max_iter=400)
    Ynum = [Z.value + t.value * I for Z in Zs]
    print(f"[{label}] lam* = {float(lam_star):.8f}: SDP status {prob.status}, max-min-eigenvalue margin t = {t.value:.3e}")
    Ys = [to_frac_sym(Y) for Y in Ynum]
    Ys, maxfix, bad = exact_correct(Ys, lam_star)
    print(f"[{label}]   exact correction: largest single-entry change {float(maxfix):.2e}; nonzero residual words after: {len(bad)}")
    P = full_poly(Ys); T = target(lam_star)
    identity_ok = all(P.get(u, F(0)) == T.get(u, F(0)) for u in set(P) | set(T))
    pd = [ldl_pd(Y) for Y in Ys]
    print(f"[{label}]   exact identity over all {len(set(P)|set(T))} words: {identity_ok}; "
          f"blocks exactly PD: {[ok for ok, _ in pd]}; smallest LDL pivots: {[f'{float(pm):.2e}' for _, pm in pd]}")
    return identity_ok and all(ok for ok, _ in pd), Ys


if __name__ == '__main__':
    t0 = time.time()
    results = {}
    for lam_star, label in [(F(24), 'conjecture bound 24'), (F(2247465, 100000), 'tight, 22.47465'),
                            (F(2247463, 100000), 'tight, 22.47463')]:
        ok, Ys = certify(lam_star, label)
        results[label] = (ok, lam_star, Ys)
        print(f"[{label}]   CERTIFIED lambda2 <= {lam_star} : {ok}   ({time.time()-t0:.0f}s)\n", flush=True)
    pickle.dump({k: (v[0], v[1], [[[str(x) for x in row] for row in Y] for Y in v[2]]) for k, v in results.items()},
                open('certificates44.pkl', 'wb'))
