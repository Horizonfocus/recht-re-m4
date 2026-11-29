"""Multiprecision (SDPA-GMP) solves of the S_n-reduced SDPs, high-precision results parsed from SDPA's result file.

CLP form used by sdpap:  minimize c^T x  s.t.  A x - b in J,  x in K
  x = (alpha, beta, z) free  (z = lambda when minimizing lambda, z = t when maximizing the margin at fixed lambda)
  J = {0}^{#indep orbit equations}  x  PSD(q)  x  PSD(q):  orbit equations, Y_0(alpha) - [t] I,  Y_n(beta) - [t] I.
"""
import os, re, time, tempfile
from fractions import Fraction as F
import numpy as np
import scipy.sparse as sp
import mpmath as mp
import sdpap


def _vec_maps(Z):
    q = Z.q
    E0 = sp.csr_matrix((np.ones(q * q), (np.arange(q * q), Z.K0.reshape(-1, order='F'))), shape=(q * q, Z.na))
    En = sp.csr_matrix((np.ones(q * q), (np.arange(q * q), Z.Kn.reshape(-1, order='F'))), shape=(q * q, Z.nb))
    vI = np.eye(q).reshape(-1, order='F')
    return E0, En, vI


def build(Z, side, lam=None):
    rows = Z.indep
    Ar = sp.csr_matrix(Z.Ar[rows])
    neq = len(rows)
    q, na, nb = Z.q, Z.na, Z.nb
    E0, En, vI = _vec_maps(Z)
    nx = na + nb + 1
    if lam is None:                    # minimize lambda
        Aeq = sp.hstack([Ar, sp.csr_matrix(-Z.e0r[rows].reshape(-1, 1))])
        beq = -side * Z.pr[rows]
        L0 = sp.hstack([E0, sp.csr_matrix((q * q, nb)), sp.csr_matrix((q * q, 1))])
        Ln = sp.hstack([sp.csr_matrix((q * q, na)), En, sp.csr_matrix((q * q, 1))])
        c = np.zeros(nx); c[-1] = 1.0
    else:                              # maximize t at fixed lambda
        Aeq = sp.hstack([Ar, sp.csr_matrix((neq, 1))])
        beq = float(lam) * Z.e0r[rows] - side * Z.pr[rows]
        L0 = sp.hstack([E0, sp.csr_matrix((q * q, nb)), sp.csr_matrix(-vI.reshape(-1, 1))])
        Ln = sp.hstack([sp.csr_matrix((q * q, na)), En, sp.csr_matrix(-vI.reshape(-1, 1))])
        c = np.zeros(nx); c[-1] = -1.0
    A = sp.vstack([Aeq, L0, Ln]).tocsc()
    b = np.concatenate([beq, np.zeros(2 * q * q)])
    K = sdpap.SymCone(f=nx)
    J = sdpap.SymCone(f=neq, s=(q, q))
    return A, b, c, K, J


def _nums(s):
    return [F(v) for v in re.findall(r'[+-]?\d\.\d+e[+-]\d+', s)]


def parse_result(fname):
    """SDPA result file: xVec = the CLP's free vector x = (alpha, beta, z) (checked: length and the value of z);
    yMat = the dual blocks of the converted problem (LP block from splitting the equality multipliers, then the two
    PSD blocks), printed with 60 digits.  Returned exactly as the printed decimals (Fractions)."""
    txt = open(fname).read()
    i = txt.index('xVec = ')
    xvec = _nums(txt[txt.index('{', i):txt.index('}', i)])
    j = txt.index('yMat = ')
    ytxt = txt[j:]
    # yMat is printed block by block: '{' block '{' rows '}' ... ; LP blocks are printed as a flat '{...}'
    blocks, depth, cur = [], 0, ''
    for ch in ytxt[ytxt.index('{'):]:
        if ch == '{':
            depth += 1
            if depth == 2:
                cur = ''
            continue
        if ch == '}':
            depth -= 1
            if depth == 1:
                blocks.append(cur)
            if depth == 0:
                break
            if depth >= 2:
                cur += ';'
            continue
        if depth >= 2:
            cur += ch
    return xvec, blocks, txt


def build_moment(Z, side):
    """Symmetric moment problem as a CLP with free x = ell (one value per S_n-orbit of canonical words):
    minimize -side * L(p)  s.t.  ell(()) = 1,  M_0(L) PSD,  M_n(L) PSD   (optimal value = -lambda_side)."""
    S, q, n = Z.S, Z.q, Z.n
    rid = {w: i for i, w in enumerate(Z.reps)}
    nr = len(Z.reps)
    Pm = sp.csr_matrix((np.ones(len(S.cwords)), (np.arange(len(S.cwords)), [rid[Z.orbit_of[i]] for i in range(len(S.cwords))])),
                       shape=(len(S.cwords), nr))
    B0 = (S.Bk[0] @ Pm).tocsr(); Bn = (S.Bk[n] @ Pm).tocsr()
    Aeq = sp.csr_matrix(([1.0], ([0], [rid[()]])), shape=(1, nr))
    A = sp.vstack([Aeq, B0, Bn]).tocsc()
    b = np.concatenate([[1.0], np.zeros(2 * q * q)])
    c = -side * np.asarray(S.pfull @ Pm).ravel()
    return A, b, c, sdpap.SymCone(f=nr), sdpap.SymCone(f=1, s=(q, q)), Pm


def solve_moment(Z, side, prec=256, eps=1e-30, maxit=400, verbose=False):
    A, b, c, K, J, Pm = build_moment(Z, side)
    tmp = tempfile.mkdtemp(prefix='sdpam_')
    out = os.path.join(tmp, 'sdpa.out')
    opt = {'epsilonStar': eps, 'epsilonDash': eps, 'mpfPrecision': prec, 'maxIteration': maxit,
           'lambdaStar': 1.0e3, 'lowerBound': -1.0e10, 'upperBound': 1.0e10,
           'xPrint': '%+.60Fe', 'yPrint': '%+.60Fe', 'sPrint': 'NOPRINT', 'infPrint': '%+10.16e',
           'print': 'display' if verbose else 'no', 'resultFile': '', 'sdpaResult': out}
    t0 = time.time()
    x, y, sdpapinfo, timeinfo, sdpainfo = sdpap.solve(A, b, c, K, J, opt)
    xvec, yblocks, txt = parse_result(out)
    assert len(xvec) == len(Z.reps)
    return dict(ell=xvec, info=sdpainfo, time=time.time() - t0, Pm=Pm, tmp=tmp)


def solve(Z, side, lam=None, prec=256, eps=1e-30, maxit=400, verbose=False):
    A, b, c, K, J = build(Z, side, lam)
    nx = c.shape[0]
    tmp = tempfile.mkdtemp(prefix='sdpa_')
    res = os.path.join(tmp, 'result.txt')
    out = os.path.join(tmp, 'sdpa.out')
    opt = {'epsilonStar': eps, 'epsilonDash': eps, 'mpfPrecision': prec, 'maxIteration': maxit,
           'lambdaStar': 1.0e3, 'betaStar': 0.1, 'betaBar': 0.2, 'gammaStar': 0.9,
           'lowerBound': -1.0e10, 'upperBound': 1.0e10,
           'xPrint': '%+.60Fe', 'yPrint': '%+.60Fe', 'sPrint': 'NOPRINT', 'infPrint': '%+10.16e',
           'print': 'display' if verbose else 'no', 'resultFile': '', 'sdpaResult': out}
    t0 = time.time()
    x, y, sdpapinfo, timeinfo, sdpainfo = sdpap.solve(A, b, c, K, J, opt)
    xvec, yblocks, txt = parse_result(out)
    assert len(xvec) == nx, (len(xvec), nx)
    assert abs(float(xvec[-1]) - float(x.toarray().ravel()[-1])) < 1e-6 * max(1.0, abs(float(xvec[-1])))
    return dict(x=xvec, yblocks=yblocks, info=sdpainfo, tmp=tmp, time=time.time() - t0, nx=nx,
                alpha=xvec[:Z.na], beta=xvec[Z.na:Z.na + Z.nb], z=xvec[-1])
