"""S_n-symmetry reduction of the Recht-Re SOS / moment SDPs (m = 4, d = 2).

Relabelling the letters by sigma in S_n maps a certificate (Y_0..Y_{n-1}, Y_n) to another certificate for the same
lambda (p and the constraint set are invariant), via  Y'_{sigma(k)}[pi a, pi b] = Y_k[a, b],  Y'_n[pi a, pi b] = Y_n[a, b]
(pi = induced permutation of the basis words).  Averaging over S_n keeps the identity and, by concavity of
lambda_min, does not decrease the smallest eigenvalue.  Hence WLOG
    Y_0 is Stab(0) = S_{n-1}-invariant,   Y_k = Pi_{(0 k)} Y_0 Pi_{(0 k)}^T,   Y_n is S_n-invariant,
and the coefficient equations of words in one S_n-orbit (closed under reversal) coincide.  Parameters: one per orbit
of Stab(0) (resp. S_n) on unordered pairs of basis words.  All maps below are exact integer matrices.
"""
import itertools, time
from fractions import Fraction as F
import numpy as np
import scipy.sparse as sp
import cvxpy as cp
from flint import nmod_mat, fmpq_mat, fmpq, fmpz_mat
from ncsos import Structure, canon, rev


class Sym:
    def __init__(self, m, n):
        self.m, self.n = m, n
        S = self.S = Structure(m, n)
        self.basis, self.q = S.basis, S.q
        self.idx = {w: i for i, w in enumerate(self.basis)}
        q = self.q
        self.sig = [tuple(range(n))] + [tuple(k if i == 0 else 0 if i == k else i for i in range(n)) for k in range(1, n)]
        self.pi = {s: [self.idx[tuple(s[c] for c in w)] for w in self.basis] for s in self.sig}

        def relabel(seq, fixed0):
            """lexicographically smallest relabelling of seq under S_n (fixed0=False) or Stab(0) (fixed0=True):
            letters get new labels in order of first appearance (0 stays 0 under Stab(0))."""
            mp_, nxt = ({0: 0}, 1) if fixed0 else ({}, 0)
            out = []
            for c in seq:
                if c not in mp_:
                    mp_[c] = nxt; nxt += 1
                out.append(mp_[c])
            return out

        def pair_classes(fixed0):
            rep = {}
            for a in range(q):
                la = len(self.basis[a])
                for b in range(q):
                    r = relabel(self.basis[a] + self.basis[b], fixed0)
                    rep[(a, b)] = (self.idx[tuple(r[:la])], self.idx[tuple(r[la:])])
            key = {(a, b): min(rep[(a, b)], rep[(b, a)]) for a in range(q) for b in range(q)}
            classes = sorted(set(key.values()))
            cid = {c: i for i, c in enumerate(classes)}
            return np.array([[cid[key[(a, b)]] for b in range(q)] for a in range(q)]), len(classes)

        self._relabel = relabel
        self.K0, self.na = pair_classes(True)         # Y_0[a,b] = alpha[K0[a,b]]
        self.Kn, self.nb = pair_classes(False)        # Y_n[a,b] = beta[Kn[a,b]]
        # T: (alpha, beta) -> vec of all n+1 blocks (column-major, as in Structure.A)
        rows, cols = [], []
        for k in range(n):
            pk = self.pi[self.sig[k]]
            for a in range(q):
                for b in range(q):
                    rows.append(k * q * q + pk[a] + pk[b] * q); cols.append(self.K0[a, b])
        for a in range(q):
            for b in range(q):
                rows.append(n * q * q + a + b * q); cols.append(self.na + self.Kn[a, b])
        self.T = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(S.nblk * q * q, self.na + self.nb))
        self.Afull = (S.A @ self.T).tocsr()            # canonical equations in terms of (alpha, beta)
        # S_n-orbits of canonical words (closed under reversal)
        orb = {}
        for i, w in enumerate(S.cwords):
            orb[i] = min(tuple(relabel(w, False)), tuple(relabel(rev(w), False)))
        self.orbit_of = orb
        reps = sorted(set(orb.values()), key=lambda w: (len(w), w))
        self.reps = reps
        self.rep_rows = [S.cidx[w] for w in reps]
        # sanity: equations within one orbit coincide (exactly; integer data)
        Ad = self.Afull.toarray()
        assert np.allclose(Ad, np.round(Ad))
        for i, w in enumerate(S.cwords):
            assert np.array_equal(Ad[i], Ad[S.cidx[orb[i]]]), "orbit equations differ"
            assert S.pvec[i] == S.pvec[S.cidx[orb[i]]]
        self.Ar = Ad[self.rep_rows]                      # orbit-representative equations (integer)
        # independent subset of representative equations (rank over F_p <= rank over Q; final identity is exact)
        p = (1 << 61) - 1
        nr, nc = self.Ar.shape
        M = nmod_mat(nc, nr, [int(self.Ar[r, c]) % p for c in range(nc) for r in range(nr)], p)
        R, rk = M.rref()
        piv, ri = [], 0
        for c in range(nr):
            if ri < rk and int(R[ri, c]) != 0:
                piv.append(c); ri += 1
        self.indep = piv
        self.rank = rk
        e0 = np.zeros(len(S.cwords)); e0[S.cidx[()]] = 1.0
        self.e0r = e0[self.rep_rows]
        self.pr = S.pvec[self.rep_rows]

    def summary(self):
        return (f"S_{self.n}-reduced: {self.na} Stab(0)-parameters (Y_0) + {self.nb} S_n-parameters (Y_n); "
                f"{len(self.reps)} orbit equations, rank {self.rank}")

    # ---------------- blocks from parameters
    def Y0(self, alpha):
        return alpha[self.K0] if isinstance(alpha, np.ndarray) else [[alpha[self.K0[a, b]] for b in range(self.q)] for a in range(self.q)]

    def blocks(self, alpha, beta):
        """Full list of n+1 blocks (numpy or exact lists)."""
        q, n = self.q, self.n
        out = []
        for k in range(n):
            pk = self.pi[self.sig[k]]
            if isinstance(alpha, np.ndarray):
                Y = np.zeros((q, q))
                Y[np.ix_(pk, pk)] = alpha[self.K0]
            else:
                Y = [[None] * q for _ in range(q)]
                for a in range(q):
                    for b in range(q):
                        Y[pk[a]][pk[b]] = alpha[self.K0[a, b]]
            out.append(Y)
        out.append(beta[self.Kn] if isinstance(beta, np.ndarray) else [[beta[self.Kn[a, b]] for b in range(q)] for a in range(q)])
        return out

    # ---------------- SDPs (Clarabel)
    def _lmi(self, var, K, size):
        # affine symmetric matrix with entries var[K[a,b]]
        E = sp.csr_matrix((np.ones(size * size), (np.arange(size * size), K.reshape(-1, order='F'))), shape=(size * size, var.shape[0]))
        return cp.reshape(E @ var, (size, size), order='F')

    def solve(self, side, lam=None, opts=None):
        """lam=None: minimize lambda (=> lambda1 or lambda2).  lam given: maximize the margin t."""
        opts = opts or dict(tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, tol_ktratio=1e-10, max_iter=1000)
        al = cp.Variable(self.na); be = cp.Variable(self.nb)
        Y0 = self._lmi(al, self.K0, self.q); Yn = self._lmi(be, self.Kn, self.q)
        x = cp.hstack([al, be])
        rows = self.indep
        A = self.Ar[rows]
        if lam is None:
            L = cp.Variable()
            cons = [A @ x == L * self.e0r[rows] - side * self.pr[rows], (Y0 + Y0.T) / 2 >> 0, (Yn + Yn.T) / 2 >> 0]
            prob = cp.Problem(cp.Minimize(L), cons)
            prob.solve(solver='CLARABEL', **opts)
            return prob.status, L.value, al.value, be.value
        t = cp.Variable()
        I = np.eye(self.q)
        cons = [A @ x == float(lam) * self.e0r[rows] - side * self.pr[rows], (Y0 + Y0.T) / 2 - t * I >> 0, (Yn + Yn.T) / 2 - t * I >> 0, t <= 1]
        prob = cp.Problem(cp.Maximize(t), cons)
        prob.solve(solver='CLARABEL', **opts)
        return prob.status, t.value, al.value, be.value

    def solve_moment(self, side, opts=None):
        """Symmetric moment problem: L constant on S_n-orbits; localizing matrices M_0 and M_n PSD (the others
        are permutation conjugates of M_0).  Returns value and the full canonical-word vector L."""
        opts = opts or dict(tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, tol_ktratio=1e-10, max_iter=1000)
        S, q, n = self.S, self.q, self.n
        rid = {w: i for i, w in enumerate(self.reps)}
        Pm = sp.csr_matrix((np.ones(len(S.cwords)), (np.arange(len(S.cwords)), [rid[self.orbit_of[i]] for i in range(len(S.cwords))])),
                           shape=(len(S.cwords), len(self.reps)))
        ell = cp.Variable(len(self.reps))
        Lfull = Pm @ ell
        M0 = cp.reshape(S.Bk[0] @ Lfull, (q, q), order='F')
        Mn = cp.reshape(S.Bk[n] @ Lfull, (q, q), order='F')
        cons = [ell[rid[()]] == 1, (M0 + M0.T) / 2 >> 0, (Mn + Mn.T) / 2 >> 0]
        prob = cp.Problem(cp.Maximize(side * (S.pfull @ Lfull)), cons)
        prob.solve(solver='CLARABEL', **opts)
        return prob.status, prob.value, Pm @ ell.value

    # ---------------- exact correction inside the symmetric parametrization
    def exact(self, alpha_f, beta_f, lam, side, bits=60):
        """Round to the 2^-bits grid, then exact minimum-norm correction on the independent orbit equations."""
        lam = F(lam)
        x = [F(int(round(v * (1 << bits))), 1 << bits) for v in list(alpha_f) + list(beta_f)]
        rows = self.indep
        A = self.Ar[rows].astype(np.int64)
        rhs = [lam * int(self.e0r[r]) - side * int(self.pr[r]) for r in rows]
        res = [rhs[i] - sum(int(A[i, j]) * x[j] for j in range(len(x)) if A[i, j]) for i in range(len(rows))]
        Aq = fmpq_mat(len(rows), len(x), [int(v) for v in A.reshape(-1)])
        rq = fmpq_mat(len(rows), 1, [fmpq(r.numerator, r.denominator) for r in res])
        y = (Aq * Aq.transpose()).solve(rq)
        dx = Aq.transpose() * y
        x = [x[j] + F(int(dx[j, 0].p), int(dx[j, 0].q)) for j in range(len(x))]
        maxcorr = max(abs(float(F(int(dx[j, 0].p), int(dx[j, 0].q)))) for j in range(len(x)))
        return x[:self.na], x[self.na:], maxcorr
