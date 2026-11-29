"""Noncommutative SOS / moment SDPs for the Recht-Re AM-GM conjecture (Lai-Lim, Conj. 1C).

Free *-algebra in symmetric letters x_0..x_{n-1}; words are tuples of ints, w^* = reversed word.
Constraint polynomials (Lai-Lim):  l_k = x_k (k < n),  l_n = n - sum_i x_i.
Truncated quadratic module  Sigma_d(L) = { sum_k sum_j f_kj^* l_k f_kj : deg f_kj <= d }
                                        = { sum_k  tr( [w_a^* l_k w_b]_{a,b} Y_k ) : Y_k PSD }.
Helton-Klep-McCullough (2012, convex Positivstellensatz): for symmetric f with deg f <= 2d+1 and the
bounded free spectrahedron B_L = {X : X_i >= 0, sum X_i <= n I} (nonempty interior),
    f(X) >= 0 on B_L (all matrix sizes)   <=>   f in Sigma_d(L).
Hence, with p = sum over ordered tuples of DISTINCT indices of x_{j1}...x_{jm} and d = floor(m/2):
    lambda1 = min{lam : lam - p in Sigma_d(L)} = sup_{X in B_L} lambda_max(p(X))
    lambda2 = min{lam : lam + p in Sigma_d(L)} = sup_{X in B_L} -lambda_min(p(X)).
The conjecture (Loewner form) is lambda1, lambda2 <= n!/(n-m)!.
"""
import itertools, math
import numpy as np
import scipy.sparse as sp
import cvxpy as cp


def rev(w):
    return tuple(reversed(w))


def canon(w):
    r = rev(w)
    return w if w <= r else r


def words_upto(n, d):
    out = []
    for L in range(d + 1):
        out += list(itertools.product(range(n), repeat=L))
    return out


def ell_terms(n):
    """l_k as list of (word, coeff); l_n = n*1 - sum_i x_i."""
    terms = [[((k,), 1.0)] for k in range(n)]
    terms.append([((), float(n))] + [((i,), -1.0) for i in range(n)])
    return terms


def target_poly(m, n):
    """p = sum over ordered m-tuples of distinct indices of the word; returns dict canon(word) -> coeff."""
    p = {}
    for w in itertools.permutations(range(n), m):
        c = canon(w)
        # equations are indexed by canonical words; the coefficient of word c in p is p's value at c itself
        # (p is symmetric, so coeff(c) = coeff(rev c)); count only exact matches of c.
        if w == c:
            p[c] = p.get(c, 0.0) + 1.0
    return p


class Structure:
    """Index bookkeeping shared by the SOS (primal) and moment (dual) problems."""

    def __init__(self, m, n, d=None):
        self.m, self.n = m, n
        self.d = m // 2 if d is None else d
        self.basis = words_upto(n, self.d)
        self.q = len(self.basis)
        self.ell = ell_terms(n)
        self.nblk = n + 1
        # canonical words that can appear: all words of length <= 2d+1
        maxdeg = 2 * self.d + 1
        allw = words_upto(n, maxdeg)
        self.cwords = sorted({canon(w) for w in allw}, key=lambda w: (len(w), w))
        self.cidx = {w: i for i, w in enumerate(self.cwords)}
        # sparse map: equation (canonical word u) <- sum_k sum_{a,b} coeff * Y_k[a,b]
        rows, cols, vals = [], [], []
        q = self.q
        for k, terms in enumerate(self.ell):
            off = k * q * q
            for a, wa in enumerate(self.basis):
                ra = rev(wa)
                for b, wb in enumerate(self.basis):
                    for t, c in terms:
                        u = ra + t + wb
                        if u == canon(u):
                            rows.append(self.cidx[u])
                            cols.append(off + a + b * q)  # column-major (Fortran) vec index
                            vals.append(c)
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=(len(self.cwords), self.nblk * q * q))
        # moment matrices: vec(M_k)[a + b q] = sum_{(t,c) in l_k} c * L(canon(rev(w_a) t w_b))
        self.Bk = []
        for k, terms in enumerate(self.ell):
            r_, c_, v_ = [], [], []
            for a, wa in enumerate(self.basis):
                ra = rev(wa)
                for b, wb in enumerate(self.basis):
                    for t, c in terms:
                        u = canon(ra + t + wb)
                        r_.append(a + b * q)
                        c_.append(self.cidx[u])
                        v_.append(c)
            self.Bk.append(sp.csr_matrix((v_, (r_, c_)), shape=(q * q, len(self.cwords))))
        self.p = target_poly(m, n)
        self.pvec = np.zeros(len(self.cwords))
        for w, c in self.p.items():
            self.pvec[self.cidx[w]] = c
        # p's full coefficient sum over ALL words (each ordered distinct tuple once), used by L(p)
        self.pfull = np.zeros(len(self.cwords))
        for w in itertools.permutations(range(n), m):
            self.pfull[self.cidx[canon(w)]] += 1.0
        self.bound = math.factorial(n) / math.factorial(n - m)


def solve_sos(S, side, solver='CLARABEL', verbose=False, **opts):
    """side=+1: lambda1 (lam - p); side=-1: lambda2 (lam + p). Returns lam, [Y_k]."""
    q = S.q
    Ys = [cp.Variable((q, q), PSD=True) for _ in range(S.nblk)]
    lam = cp.Variable()
    yvec = cp.hstack([cp.vec(Y, order='F') for Y in Ys])
    e0 = np.zeros(len(S.cwords)); e0[S.cidx[()]] = 1.0
    # lam*[u=()] - side * p_u == (A y)_u
    cons = [S.A @ yvec == lam * e0 - side * S.pvec]
    prob = cp.Problem(cp.Minimize(lam), cons)
    prob.solve(solver=solver, verbose=verbose, **opts)
    return prob.value, [Y.value for Y in Ys], prob


def solve_moment(S, side, solver='CLARABEL', verbose=False, **opts):
    """Dual: maximize side * L(p) over normalized symmetric functionals L with all localizing M_k PSD."""
    Lv = cp.Variable(len(S.cwords))
    q = S.q
    Ms = [cp.Variable((q, q), symmetric=True) for _ in range(S.nblk)]
    cons = [Lv[S.cidx[()]] == 1]
    for k in range(S.nblk):
        cons += [cp.vec(Ms[k], order='F') == S.Bk[k] @ Lv, Ms[k] >> 0]
    prob = cp.Problem(cp.Maximize(side * (S.pfull @ Lv)), cons)
    prob.solve(solver=solver, verbose=verbose, **opts)
    return prob.value, Lv.value, [M.value for M in Ms], prob


def residual(S, side, lam, Ys):
    """Coefficient residual of lam - side*p - sum_k tr(...Y_k) on canonical words."""
    y = np.concatenate([Y.reshape(-1, order='F') for Y in Ys])
    e0 = np.zeros(len(S.cwords)); e0[S.cidx[()]] = 1.0
    return S.A @ y - (lam * e0 - side * S.pvec)


def eval_word(Xs, w, dim):
    P = np.eye(dim)
    for i in w:
        P = P @ Xs[i]
    return P


def eval_p(S, Xs):
    dim = Xs[0].shape[0]
    P = np.zeros((dim, dim))
    for w in itertools.permutations(range(S.n), S.m):
        P += eval_word(Xs, w, dim)
    return (P + P.T) / 2


def gns(S, Lval, tol=1e-9):
    """Truncated GNS / compression: H = span{[w] : |w| <= d} with <[u],[v]> = L(u^* v).
    X_i is the compression of left multiplication: <X_i[u],[v]> = L(u^* x_i v).  For any feasible L,
    X lies in B_L and, for deg p <= 2d+1, <p(X)[1],[1]> = L(p) with ||[1]|| = 1."""
    q = S.q
    M0 = np.zeros((q, q))
    for a, wa in enumerate(S.basis):
        for b, wb in enumerate(S.basis):
            M0[a, b] = Lval[S.cidx[canon(rev(wa) + wb)]]
    M0 = (M0 + M0.T) / 2
    mu, U = np.linalg.eigh(M0)
    keep = mu > tol * mu.max()
    mu, U = mu[keep], U[:, keep]
    Dm = np.diag(mu ** -0.5)
    Xs = []
    for i in range(S.n):
        Mi = (S.Bk[i] @ Lval).reshape(q, q, order='F')
        Mi = (Mi + Mi.T) / 2
        Xs.append(Dm @ U.T @ Mi @ U @ Dm)
    V = np.diag(mu ** 0.5) @ U.T          # columns = coordinates of [w_b]
    v = V[:, S.basis.index(())]
    return Xs, v, mu
