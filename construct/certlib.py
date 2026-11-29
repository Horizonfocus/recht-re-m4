"""Exact-certificate library for the Recht-Re inequality, generic (m, n) with d = floor(m/2) = 2 for m = 4.

Certificate form (Lai-Lim Conj. 1C):  lam - side*p = sum_{k=0}^{n} sum_{a,b} Y_k[a,b] * w_a^* l_k w_b,
  l_k = x_k (k < n),  l_n = n - sum_i x_i,  w_a over all words of degree <= d,  Y_k rational PSD.
side = -1 : lam + p  (lower side, constant lambda2);   side = +1 : lam - p  (upper side, constant lambda1).
Soundness (elementary): for X_i >= 0 with sum X_i <= n I, every sum_{a,b} Y[a,b] w_a(X)^T l_k(X) w_b(X)
is PSD when Y is PSD, hence  lam I - side*p(X) >= 0.

Two exact-correction schemes turn a rounded floating-point Gram solution into an exact identity:
 * pivot_correct (no face): one dedicated Gram entry per canonical word, triangular, small denominators.
 * face_correct (Y_k e = 0 for k < n, e = evaluation-at-identity vector): triangular on words of length
   2d+1 and 2d (Z-pivots only disturb shorter words), then an exact minimum-norm solve on the small core
   of words of length <= 3 using only parameters that touch the core.
"""
import itertools, math, time
from fractions import Fraction as F
import numpy as np
import scipy.sparse as sp
import cvxpy as cp
from flint import fmpq_mat, fmpq, fmpz_mat, nmod_mat
from ncsos import Structure, canon, rev, gns, eval_p
from psdcert import psd_certificate, check_psd_certificate


# ---------------------------------------------------------------- exact linear algebra helpers
def ldl_pd(M):
    """Exact positive-definiteness test of a symmetric rational matrix: all LDL^T pivots > 0."""
    A = [row[:] for row in M]
    N = len(A)
    pmin = None
    for j in range(N):
        pj = A[j][j]
        if pj <= 0:
            return False, pj
        pmin = pj if pmin is None or pj < pmin else pmin
        Aj = A[j]
        for i in range(j + 1, N):
            if A[i][j] != 0:
                f = A[i][j] / pj
                Ai = A[i]
                for k in range(j + 1, N):
                    if Aj[k] != 0:
                        Ai[k] -= f * Aj[k]
    return True, pmin


def frac_round(x, bits=52):
    return F(int(round(x * (1 << bits))), 1 << bits)


def to_frac_sym(Y, bits=52):
    N = Y.shape[0]
    R = [[frac_round(Y[i, j], bits) for j in range(N)] for i in range(N)]
    for i in range(N):
        for j in range(i + 1, N):
            R[i][j] = R[j][i] = (R[i][j] + R[j][i]) / 2
    return R


class Ctx:
    def __init__(self, m, n):
        self.m, self.n = m, n
        self.S = Structure(m, n)
        self.basis = self.S.basis
        self.q = self.S.q
        self.idx = {w: i for i, w in enumerate(self.basis)}
        self.ELL = [[((k,), F(1))] for k in range(n)] + [[((), F(n))] + [((i,), F(-1)) for i in range(n)]]
        self.bound = math.factorial(n) // math.factorial(n - m)
        self.pwords = list(itertools.permutations(range(n), m))

    # ---------------- exact polynomial bookkeeping over ALL words
    def full_poly(self, Ys):
        P = {}
        for k, terms in enumerate(self.ELL):
            Y = Ys[k]
            for a, wa in enumerate(self.basis):
                ra = rev(wa)
                Ya = Y[a]
                for b, wb in enumerate(self.basis):
                    y = Ya[b]
                    if y == 0:
                        continue
                    for t, c in terms:
                        u = ra + t + wb
                        P[u] = P.get(u, F(0)) + c * y
        return P

    def target(self, lam, side):
        T = {(): F(lam)}
        for w in self.pwords:
            T[w] = T.get(w, F(0)) - side
        return T

    def residual(self, Ys, lam, side):
        P = self.full_poly(Ys); T = self.target(lam, side)
        return {u: T.get(u, F(0)) - P.get(u, F(0)) for u in set(P) | set(T)}

    def identity_holds(self, Ys, lam, side):
        return all(v == 0 for v in self.residual(Ys, lam, side).values())

    # ---------------- SDP with margin at fixed lambda
    def margin_sdp(self, lam, side, face=False, tol=1e-12, max_iter=500):
        S, q, n = self.S, self.q, self.n
        I = np.eye(q)
        e0 = np.zeros(len(S.cwords)); e0[S.cidx[()]] = 1.0
        t = cp.Variable()
        if not face:
            Zs = [cp.Variable((q, q), PSD=True) for _ in range(S.nblk)]
            blocks = [Z + t * I for Z in Zs]
        else:
            P = self.face_P()
            Zs = [cp.Variable((q - 1, q - 1), PSD=True) for _ in range(n)] + [cp.Variable((q, q), PSD=True)]
            blocks = [P @ (Zs[k] + t * np.eye(q - 1)) @ P.T for k in range(n)] + [Zs[n] + t * I]
        yvec = cp.hstack([cp.vec(B, order='F') for B in blocks])
        rhs = float(lam) * e0 - side * S.pvec
        if face:
            keep = self.face_independent_rows()
            cons = [S.A[keep] @ yvec == rhs[keep], t <= 1]
        else:
            cons = [S.A @ yvec == rhs, t <= 1]
        prob = cp.Problem(cp.Maximize(t), cons)
        prob.solve(solver='CLARABEL', tol_gap_abs=tol, tol_gap_rel=tol, tol_feas=tol, max_iter=max_iter)
        if not face:
            return prob.status, t.value, [Z.value + t.value * I for Z in Zs]
        Zv = [Zs[k].value + t.value * np.eye(q - 1) for k in range(n)]
        return prob.status, t.value, Zv + [Zs[n].value + t.value * I]

    def face_map(self):
        """Sparse integer map: face parameters (upper triangles of Z_0..Z_{n-1}, Y_n) -> vec(blocks)."""
        q, n = self.q, self.n
        rows, cols, vals = [], [], []
        c = 0
        P = self.face_P()
        for k in range(n):
            for i in range(q - 1):
                for j in range(i, q - 1):
                    E = np.zeros((q - 1, q - 1)); E[i, j] = 1; E[j, i] = 1
                    B = P @ E @ P.T
                    for a, b in zip(*np.nonzero(B)):
                        rows.append(k * q * q + a + b * q); cols.append(c); vals.append(B[a, b])
                    c += 1
        for i in range(q):
            for j in range(i, q):
                rows.append(n * q * q + i + j * q); cols.append(c); vals.append(1.0)
                if i != j:
                    rows.append(n * q * q + j + i * q); cols.append(c); vals.append(1.0)
                c += 1
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.S.nblk * q * q, c))

    # ---------------- structural rank of the face system (fast, rigorous)
    def core_params(self):
        """Face parameters whose effect stays inside the core (canonical words of length <= 3):
        Z_k entries with |w_a| + |w_b| <= 2 (a, b >= 1) and Y_n entries with |w_a| + |w_b| <= 2."""
        q, n = self.q, self.n
        params = []
        for k in range(n):
            for a in range(1, q):
                for b in range(a, q):
                    if len(self.basis[a]) + len(self.basis[b]) <= 2:
                        params.append(('Z', k, a, b))
        for a in range(q):
            for b in range(a, q):
                if len(self.basis[a]) + len(self.basis[b]) <= 2:
                    params.append(('Y', n, a, b))
        return params

    def effect(self, kind, k, a, b):
        """Exact integer effect of one symmetric face parameter on the canonical equations."""
        n = self.n
        eff = {}
        if kind == 'Z':
            pairs = [(a, b, 1), (a, 0, -1), (0, b, -1), (0, 0, 1)]
            if a != b:
                pairs += [(b, a, 1), (b, 0, -1), (0, a, -1), (0, 0, 1)]
            terms = self.ELL[k]
        else:
            pairs = [(a, b, 1)] + ([(b, a, 1)] if a != b else [])
            terms = self.ELL[n]
        for (aa, bb, s) in pairs:
            for tw, c in terms:
                u = rev(self.basis[aa]) + tw + self.basis[bb]
                if u == canon(u):
                    eff[u] = eff.get(u, 0) + s * int(c)
        return {u: v for u, v in eff.items() if v}

    def face_dependencies(self):
        """The n linear functionals that vanish on the face image: phi_0(f) = f(1,..,1) and
        phi_h(f) = d/dt f(1 + t h) at t = 0 for h = e_i - e_{n-1} (i < n-1), written on canonical coordinates
        (a non-palindromic canonical word stands for itself and its reverse)."""
        S, n = self.S, self.n
        Phi = np.zeros((n, len(S.cwords)))
        for j, w in enumerate(S.cwords):
            mult = 1 if w == rev(w) else 2
            Phi[0, j] = mult
            for i in range(n - 1):
                Phi[1 + i, j] = mult * (w.count(i) - w.count(n - 1))
        return Phi

    def face_independent_rows(self, method='structural'):
        """Indices of a maximal set of linearly independent canonical equations on the face.
        structural: long rows (length 2d, 2d+1) are independent via their own Z-pivots (block diagonal); the
        rank defect sits in the core and equals n iff the core-only block has rank (#core - n) (checked mod p,
        rank mod p <= rank over Q), the upper bound #eq - n coming from n exact dependencies (checked exactly).
        rref: rank of the full face system over F_p (slow for n >= 6)."""
        if getattr(self, '_keep', None) is not None:
            return self._keep
        if method == 'structural':
            S, n = self.S, self.n
            t0 = time.time()
            Af = (S.A @ self.face_map()).tocsc()
            assert np.allclose(Af.data, np.round(Af.data)) and np.abs(Af.data).max() < 2 ** 40
            Phi = self.face_dependencies()
            dep = Phi @ Af                                  # exact: small integers in float64
            assert np.abs(dep).max() == 0, "dependency functional does not vanish on the face"
            assert np.linalg.matrix_rank(Phi) == n
            long_rows = [i for i, w in enumerate(S.cwords) if len(w) >= 4]
            core = [w for w in S.cwords if len(w) <= 3]
            params = self.core_params()
            p = (1 << 61) - 1
            M = nmod_mat(len(params), len(core), [0] * (len(params) * len(core)), p)
            cpos = {w: i for i, w in enumerate(core)}
            for j, par in enumerate(params):
                for u, v in self.effect(*par).items():
                    M[j, cpos[u]] = v % p
            R, rk = M.rref()
            piv, ri = [], 0
            for c in range(len(core)):
                if ri < rk and int(R[ri, c]) != 0:
                    piv.append(c); ri += 1
            assert rk == len(core) - n, f"core rank {rk} != {len(core) - n}: structural argument not applicable"
            keep = sorted(long_rows + [S.cidx[core[c]] for c in piv])
            print(f"   face system: {len(S.cwords)} equations, rank {len(keep)} = #eq - {n} (structural: "
                  f"{len(long_rows)} long rows with pivots, core {len(core)} x {len(params)} of rank {rk}; "
                  f"{n} exact dependencies verified) ({time.time()-t0:.1f}s)")
            self._keep = np.array(keep)
            return self._keep
        Af = (self.S.A @ self.face_map()).tocoo()
        assert np.allclose(Af.data, np.round(Af.data))
        p = (1 << 61) - 1
        neq, npar = Af.shape
        M = nmod_mat(npar, neq, [0] * (npar * neq), p)          # transpose: rows = params, cols = equations
        for r_, c_, v_ in zip(Af.row, Af.col, Af.data):
            M[int(c_), int(r_)] = int(round(v_)) % p
        R, rk = M.rref()
        keep, ri = [], 0
        for cidx in range(neq):
            if ri < rk and int(R[ri, cidx]) != 0:
                keep.append(cidx); ri += 1
        print(f"   face system: {neq} equations, rank {rk} (dropping {neq - rk} dependent rows)")
        self._keep = np.array(keep)
        return self._keep

    def face_P(self):
        q = self.q
        P = np.zeros((q, q - 1))
        for a in range(1, q):
            P[a, a - 1] = 1.0
            P[0, a - 1] = -1.0
        return P

    # ---------------- exact correction without face (lower side)
    def pivot_correct(self, Ys, lam, side):
        n = self.n
        R = self.residual(Ys, lam, side)
        Ys[n][0][0] += R.get((), F(0)) / n
        R = self.residual(Ys, lam, side)
        done, maxfix = set(), F(0)
        for u, r in R.items():
            if r == 0 or len(u) == 0:
                continue
            cu = canon(u)
            if cu in done:
                continue
            done.add(cu)
            j = len(cu) // 2
            k, a, b = cu[j], self.idx[rev(cu[:j])], self.idx[cu[j + 1:]]
            rr = R.get(cu, F(0))
            if a == b:
                Ys[k][a][b] += rr
            elif cu == rev(cu):
                Ys[k][a][b] += rr / 2; Ys[k][b][a] += rr / 2
            else:
                Ys[k][a][b] += rr; Ys[k][b][a] += rr
            maxfix = max(maxfix, abs(rr))
        return Ys, maxfix

    # ---------------- exact correction inside the face Y_k e = 0 (k < n)
    @staticmethod
    def face_expand(Z):
        """Y = P Z P^T with P = [e_a - e_0]: Y[a,b] = Z[a-1,b-1] (a,b>=1), Y[0,b] = -sum_a Z[a-1,b-1], Y[0,0] = sum Z."""
        qm = len(Z)
        q = qm + 1
        Y = [[F(0)] * q for _ in range(q)]
        rows = [sum(Z[i]) for i in range(qm)]
        tot = sum(rows)
        for i in range(qm):
            for j in range(qm):
                Y[i + 1][j + 1] = Z[i][j]
            Y[i + 1][0] = Y[0][i + 1] = -rows[i]
        Y[0][0] = tot
        return Y

    def face_blocks(self, Zs, Yn):
        return [self.face_expand(Z) for Z in Zs] + [Yn]

    def face_correct(self, Zs, Yn, lam, side, verbose=True):
        """Zs: n rational (q-1)x(q-1) symmetric (face coordinates of Y_0..Y_{n-1}); Yn: rational q x q.
        Phase A: words of length 5 then 4, Z-pivot (k = middle letter, both halves nonempty): the pivot
        Z[a-1,b-1] of block k changes the words rev(w_a) x_k w_b (+), rev(w_a) x_k (-), x_k w_b (-), x_k (+),
        so it only disturbs strictly shorter words (length <= 3).
        Phase B: exact min-norm solve on the core (canonical words of length <= 3) with all parameters
        whose effect stays inside the core: Z-entries with |w_a|+|w_b| <= 2, and Y_n entries with
        |w_a|+|w_b| <= 2."""
        n, q, idx = self.n, self.q, self.idx
        t0 = time.time()
        for L in (5, 4):
            Ys = self.face_blocks(Zs, Yn)
            R = self.residual(Ys, lam, side)
            done = set()
            for u, r in R.items():
                if len(u) != L or r == 0:
                    continue
                cu = canon(u)
                if cu in done:
                    continue
                done.add(cu)
                j = 2 if L >= 4 else 1
                k, a, b = cu[j], idx[rev(cu[:j])], idx[cu[j + 1:]]
                assert a >= 1 and b >= 1
                rr = R.get(cu, F(0))
                if a == b:
                    Zs[k][a - 1][b - 1] += rr
                elif cu == rev(cu):
                    Zs[k][a - 1][b - 1] += rr / 2; Zs[k][b - 1][a - 1] += rr / 2
                else:
                    Zs[k][a - 1][b - 1] += rr; Zs[k][b - 1][a - 1] += rr
        Ys = self.face_blocks(Zs, Yn)
        R = self.residual(Ys, lam, side)
        long_bad = [u for u, r in R.items() if r != 0 and len(u) >= 4]
        assert not long_bad, f"phase A left {len(long_bad)} long words"
        # Phase B: core
        core = sorted({canon(u) for u in R if len(u) <= 3} | {canon(w) for L in range(4) for w in itertools.product(range(n), repeat=L)},
                      key=lambda w: (len(w), w))
        cidx = {w: i for i, w in enumerate(core)}
        params = []   # (kind, k, a, b) with a <= b
        small = [a for a, w in enumerate(self.basis) if len(w) <= 2]
        for k in range(n):
            for a in range(1, q):
                for b in range(a, q):
                    if len(self.basis[a]) + len(self.basis[b]) <= 2:
                        params.append(('Z', k, a, b))
        for a in range(q):
            for b in range(a, q):
                if len(self.basis[a]) + len(self.basis[b]) <= 2:
                    params.append(('Y', n, a, b))
        # column of each parameter: effect on canonical core equations (exact integers)
        def effect(kind, k, a, b):
            eff = {}
            if kind == 'Z':
                pairs = [(a, b, 1), (a, 0, -1), (0, b, -1), (0, 0, 1)]
                if a != b:
                    pairs += [(b, a, 1), (b, 0, -1), (0, a, -1), (0, 0, 1)]
                terms = self.ELL[k]
            else:
                pairs = [(a, b, 1)] + ([(b, a, 1)] if a != b else [])
                terms = self.ELL[n]
            for (aa, bb, s) in pairs:
                for tw, c in terms:
                    u = rev(self.basis[aa]) + tw + self.basis[bb]
                    if u == canon(u):
                        cu = u
                        eff[cu] = eff.get(cu, 0) + s * int(c)
            return eff
        cols = [effect(*p) for p in params]
        for c in cols:
            for u in c:
                assert u in cidx, ("parameter leaks outside the core", u)
        neq, npar = len(core), len(params)
        A = fmpz_mat(neq, npar)
        for j, c in enumerate(cols):
            for u, v in c.items():
                if v:
                    A[cidx[u], j] = v
        rvec = [R.get(u, F(0)) for u in core]
        # independent rows (rank over F_p equals rank over Q for this small-integer matrix unless unlucky;
        # the final exact identity check guards against that)
        p = (1 << 61) - 1
        Ap = nmod_mat(neq, npar, [int(A[i, j]) % p for i in range(neq) for j in range(npar)], p)
        Rr, rk = Ap.transpose().rref()
        piv, ri = [], 0
        for c in range(Rr.ncols()):
            if ri < rk and int(Rr[ri, c]) != 0:
                piv.append(c); ri += 1
        AR = fmpq_mat(len(piv), npar)
        for ii, u in enumerate(piv):
            for j in range(npar):
                v = int(A[u, j])
                if v:
                    AR[ii, j] = v
        rR = fmpq_mat(len(piv), 1, [fmpq(rvec[u].numerator, rvec[u].denominator) for u in piv])
        y = (AR * AR.transpose()).solve(rR)
        delta = AR.transpose() * y
        for j, (kind, k, a, b) in enumerate(params):
            dv = F(int(delta[j, 0].p), int(delta[j, 0].q))
            if dv == 0:
                continue
            if kind == 'Z':
                Zs[k][a - 1][b - 1] += dv
                if a != b:
                    Zs[k][b - 1][a - 1] += dv
            else:
                Yn[a][b] += dv
                if a != b:
                    Yn[b][a] += dv
        if verbose:
            print(f"   face_correct: core {neq} equations x {npar} parameters, rank {rk}; "
                  f"max core correction {float(max(abs(F(int(delta[j,0].p), int(delta[j,0].q))) for j in range(npar))):.2e} ({time.time()-t0:.1f}s)")
        return Zs, Yn

    # ---------------- top-level certification
    def certify(self, lam, side, face=False, label='', bits=52):
        lam = F(lam)
        t0 = time.time()
        status, tval, blocks = self.margin_sdp(lam, side, face=face)
        print(f"[{label}] lambda* = {float(lam):.9f} side {side:+d} face={face}: SDP {status}, margin t = {tval:.3e} ({time.time()-t0:.0f}s)", flush=True)
        if not face:
            Ys = [to_frac_sym(Y, bits) for Y in blocks]
            Ys, maxfix = self.pivot_correct(Ys, lam, side)
            pd = [ldl_pd(Y) for Y in Ys]
            ok_id = self.identity_holds(Ys, lam, side)
            print(f"[{label}]   pivot correction max {float(maxfix):.2e}; exact identity {ok_id}; "
                  f"blocks PD {[o for o, _ in pd]}; min pivots {[f'{float(p):.1e}' for _, p in pd]} ({time.time()-t0:.0f}s)")
            psd = self.psd_certs(Ys, label)
            return ok_id and all(o for o, _ in pd) and psd is not None, {'Y': Ys, 'psd': psd}
        Zs = [to_frac_sym(Z, bits) for Z in blocks[:self.n]]
        Yn = to_frac_sym(blocks[self.n], bits)
        Zs, Yn = self.face_correct(Zs, Yn, lam, side)
        Ys = self.face_blocks(Zs, Yn)
        ok_id = self.identity_holds(Ys, lam, side)
        pdZ = [ldl_pd(Z) for Z in Zs]; pdY = ldl_pd(Yn)
        print(f"[{label}]   exact identity {ok_id}; Z_k PD {[o for o, _ in pdZ]} min pivots {[f'{float(p):.1e}' for _, p in pdZ]}; "
              f"Y_n PD {pdY[0]} min pivot {float(pdY[1]):.1e} ({time.time()-t0:.0f}s)")
        psd = self.psd_certs(Zs + [Yn], label)
        return ok_id and all(o for o, _ in pdZ) and pdY[0] and psd is not None, {'Z': Zs, 'Yn': Yn, 'Y': Ys, 'psd': psd}

    @staticmethod
    def psd_certs(mats, label=''):
        """R R^T + (diagonally dominant E) certificate for each matrix; None if any fails."""
        out = []
        for M in mats:
            c = psd_certificate(M)
            if c is None or not check_psd_certificate(M, c)[0]:
                print(f"[{label}]   PSD certificate FAILED")
                return None
            out.append(c)
        print(f"[{label}]   R R^T + E certificates: bits {[c['bits'] for c in out]}, "
              f"min slack {float(min(c['slack'] for c in out)):.2e}")
        return out

    def export(self, cert, lam, side, fname, face=False):
        import json
        out = {'m': self.m, 'n': self.n, 'side': side, 'lambda': str(F(lam)),
               'basis': [list(w) for w in self.basis],
               'Y': [[[str(x) for x in row] for row in Y] for Y in cert['Y']],
               'statement': f"lambda*I {'-' if side > 0 else '+'} sum over ordered {self.m}-tuples of distinct indices of "
                            f"X_j1...X_j{self.m} = sum_k sum_(a,b) Y_k[a,b] w_a^* l_k w_b, l_k = x_k (k<{self.n}), "
                            f"l_{self.n} = {self.n} - sum x_i"}
        if face:
            q = self.q
            Pint = [[0] * (q - 1) for _ in range(q)]
            for a in range(1, q):
                Pint[a][a - 1] = 1; Pint[0][a - 1] = -1
            out.update({'Z_reduced': [[[str(x) for x in row] for row in Z] for Z in cert['Z']], 'P': Pint,
                        'reduced_blocks': list(range(self.n)), 'full_blocks': [self.n]})
        if cert.get('psd') is not None:
            # PSD proof per PSD-constrained matrix: Y_0..Y_n (no face) or Z_0..Z_{n-1}, Y_n (face):
            # M = R R^T / 4^bits + E with E diagonally dominant, nonnegative diagonal.
            out['psd_matrices'] = ([f'Z_reduced[{k}]' for k in range(self.n)] + [f'Y[{self.n}]']) if face \
                else [f'Y[{k}]' for k in range(self.n + 1)]
            out['psd'] = [{'bits': c['bits'], 'R': [[str(v) for v in row] for row in c['R']]} for c in cert['psd']]
        json.dump(out, open(fname, 'w'))
