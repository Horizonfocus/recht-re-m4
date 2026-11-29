"""Small-denominator PSD certificates for exact rational symmetric matrices.

Certificate for M (N x N, rational, symmetric):  an integer lower-triangular matrix R and an exponent b with
    E := M - (R R^T) / 4^b      diagonally dominant with nonnegative diagonal:  E_ii >= sum_{j != i} |E_ij|.
Then M is PSD, because both pieces are:
    x^T R R^T x = |R^T x|^2 >= 0,
    x^T E x  >=  sum_i E_ii x_i^2 - sum_{i<j} |E_ij| (x_i^2 + x_j^2)  =  sum_i x_i^2 (E_ii - sum_{j!=i} |E_ij|)  >= 0
(using 2|x_i x_j| <= x_i^2 + x_j^2).  The check needs only integer/rational arithmetic, no factorization.

How R is found: Cholesky of M - s I (s = s_frac * lambda_min(M)) in high precision, rounded to the grid 2^-b
with the smallest b in bits_list that makes the exact check pass.  Then E = s I + (rounding error), and the
rounding error is O(N^2 max|C| 2^-b), so b ~ log2(N^2 max|C| / s) bits suffice.
"""
from fractions import Fraction as F
import numpy as np
import mpmath as mp
from flint import fmpq, fmpq_mat, fmpz_mat


def _min_eig(M, dps):
    Mf = np.array([[float(x) for x in row] for row in M])
    w = np.linalg.eigvalsh(Mf)
    scale = max(abs(w[0]), abs(w[-1]), 1.0)
    if w[0] > 1e-6 * scale:
        return mp.mpf(w[0])
    with mp.workdps(dps):
        A = mp.matrix([[mp.mpf(x.numerator) / x.denominator for x in row] for row in M])
        ev = mp.eigsy(A, eigvals_only=True)
        return min(ev)


def psd_certificate(M, s_frac=0.5, dps=60, bits_list=(24, 32, 40, 48, 56, 64, 80, 96, 128, 160, 192)):
    """Returns dict(bits, R (list of integer rows, row i has i+1 entries), slack) or None if no certificate found."""
    N = len(M)
    mu = _min_eig(M, dps)
    if mu <= 0:
        return None
    Mq = fmpq_mat(N, N, [fmpq(x.numerator, x.denominator) for row in M for x in row])
    with mp.workdps(dps):
        A = mp.matrix([[mp.mpf(x.numerator) / x.denominator for x in row] for row in M])
        s = mp.mpf(s_frac) * mu
        C = mp.cholesky(A - s * mp.eye(N))
        for b in bits_list:
            Rz = fmpz_mat(N, N)
            two_b = mp.mpf(2) ** b
            for i in range(N):
                for j in range(i + 1):
                    Rz[i, j] = int(mp.nint(C[i, j] * two_b))
            E = Mq - fmpq_mat(Rz * Rz.transpose()) * fmpq(1, 4 ** b)
            slack = None
            for i in range(N):
                r = E[i, i] - sum((abs(E[i, j]) for j in range(N) if j != i), fmpq(0))
                slack = r if slack is None or r < slack else slack
                if slack < 0:
                    break
            if slack >= 0:
                return {'bits': b, 'R': [[int(Rz[i, j]) for j in range(i + 1)] for i in range(N)],
                        'slack': F(int(slack.p), int(slack.q)), 'mu': float(mu), 's': float(s)}
    return None


def check_psd_certificate(M, cert):
    """Independent check with Python integers / Fractions only (no FLINT, no floating point)."""
    N = len(M)
    b = int(cert['bits'])
    R = [[int(v) for v in row] + [0] * (N - len(row)) for row in cert['R']]
    assert len(R) == N
    den = 4 ** b
    E = [[None] * N for _ in range(N)]
    for i in range(N):
        Ri = R[i]
        for j in range(i, N):
            Rj = R[j]
            sij = sum(Ri[k] * Rj[k] for k in range(min(i, j) + 1))
            E[i][j] = E[j][i] = F(M[i][j]) - F(sij, den)
    slack = min(E[i][i] - sum(abs(E[i][j]) for j in range(N) if j != i) for i in range(N))
    sym = all(F(M[i][j]) == F(M[j][i]) for i in range(N) for j in range(i + 1, N))
    return sym and slack >= 0, slack
