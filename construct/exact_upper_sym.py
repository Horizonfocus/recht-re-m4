"""Tight UPPER bound lambda1(4,n) <= n!/(n-4)!  via an S_n-symmetric certificate on the forced face.

Why the face is forced: evaluate a certificate  lambda* - p = sum_k sum_ab Y_k[a,b] w_a^* l_k w_b  at the 1x1 point
x_i = 1 (lambda* = p(1) = n!/(n-4)!): 0 = sum_{k<n} e^T Y_k e * 1 + e^T Y_n e * (n - n), e = (w_a(1))_a = all-ones.
So e^T Y_k e = 0, i.e. Y_k e = 0 for every k < n (Y_k PSD).  Hence Y_k = P Z_k P^T with P = [e_a - e_0]_{a>=1}.

Construction: SDPA-GMP (256 bit) analytic centre of the reduced SOS problem (59 + 22 orbit parameters, 51 orbit
equations), rounding to the 2^-grid lattice, exact pivot correction onto  {all orbit equations at lambda*} + {Y_0 e = 0},
then exact verification of the FULL identity over all words, of Y_0 = P Z_0 P^T, and of Z_0 > 0, Y_n > 0.
Usage: python exact_upper_sym.py n [grid_bits]
"""
import sys, time, json, math
from fractions import Fraction as F
import numpy as np
import mpmath as mp
from flint import fmpq_mat, fmpq, nmod_mat
from symred import Sym
import sdpa_mp
from psdcert import psd_certificate, check_psd_certificate
from certlib import Ctx, ldl_pd

mp.mp.dps = 60
PR = (1 << 61) - 1


def hp(x):
    return mp.mpf(x.numerator) / x.denominator


def rank_pivots(rows, ncols):
    """row pivots (independent equations) and, for those rows, column pivots (an invertible square subsystem);
    computed mod p (rank mod p <= rank over Q; the exact solve below would fail if C_P were singular over Q)."""
    m = len(rows)
    Mt = nmod_mat(ncols, m, [int(rows[r][c]) % PR for c in range(ncols) for r in range(m)], PR)
    R, rk = Mt.rref()
    prow, ri = [], 0
    for c in range(m):
        if ri < rk and int(R[ri, c]) != 0:
            prow.append(c); ri += 1
    sub = [rows[i] for i in prow]
    M = nmod_mat(len(sub), ncols, [int(v) % PR for r in sub for v in r], PR)
    R2, rk2 = M.rref()
    pcol, ri = [], 0
    for c in range(ncols):
        if ri < rk2 and int(R2[ri, c]) != 0:
            pcol.append(c); ri += 1
    assert rk2 == rk == len(pcol)
    return prow, pcol


def pivot_correct(x, rows, rhs, prefer_order=None):
    """exact: keep the free variables at their rounded values, solve the pivot variables from C_P x_P = b - C_F x_F."""
    ncols = len(x)
    order = prefer_order or list(range(ncols))          # column order decides which variables become pivots
    rows_o = [[r[j] for j in order] for r in rows]
    prow, pcol_o = rank_pivots(rows_o, ncols)
    pcol = [order[j] for j in pcol_o]
    free = [j for j in range(ncols) if j not in set(pcol)]
    C = [rows[i] for i in prow]; b = [rhs[i] for i in prow]
    CP = fmpq_mat(len(C), len(pcol), [int(r[j]) for r in C for j in pcol])
    rr = [b[i] - sum(F(int(C[i][j])) * x[j] for j in free if C[i][j]) for i in range(len(C))]
    xP = CP.solve(fmpq_mat(len(C), 1, [fmpq(v.numerator, v.denominator) for v in rr]))
    detP = CP.det()
    out = x[:]
    for t, j in enumerate(pcol):
        out[j] = F(int(xP[t, 0].p), int(xP[t, 0].q))
    corr = max(abs(float(out[j] - x[j])) for j in pcol)
    return out, corr, len(prow), F(int(detP.p), int(detP.q))


def main(n, grid_bits=24):
    t0 = time.time()
    Z = Sym(4, n); S, q = Z.S, Z.q
    lam_star = F(n * (n - 1) * (n - 2) * (n - 3))
    print(f"n={n}: {Z.summary()}  ({time.time()-t0:.0f}s)", flush=True)
    rs = sdpa_mp.solve(Z, +1)
    i = rs['info']
    lam_hp = hp(rs['z'])
    print(f"   SDPA-GMP SOS (lambda - p): {i['phasevalue']}, {i['iteration']} it, primalError {i['primalError']:.1e}, "
          f"dualError {i['dualError']:.1e}, mu {i['mu']:.1e};  lambda1 ~ {mp.nstr(lam_hp, 35)}  (target {lam_star})", flush=True)
    al = [hp(v) for v in rs['alpha']]; be = [hp(v) for v in rs['beta']]
    Y0 = mp.matrix([[al[Z.K0[a, b]] for b in range(q)] for a in range(q)])
    Yn = mp.matrix([[be[Z.Kn[a, b]] for b in range(q)] for a in range(q)])
    ev0 = sorted(mp.eigsy(Y0, eigvals_only=True)); evn = sorted(mp.eigsy(Yn, eigvals_only=True))
    e = mp.matrix([1] * q)
    print(f"   analytic centre: |Y_0 e| = {mp.nstr(mp.norm(Y0 * e), 3)}; eig(Y_0): {mp.nstr(ev0[0], 3)}, then {mp.nstr(ev0[1], 6)} ... "
          f"{mp.nstr(ev0[-1], 6)};  eig(Y_n) min {mp.nstr(evn[0], 6)} max {mp.nstr(evn[-1], 6)}", flush=True)
    # ---- equations: all orbit equations at lambda* (side +1: lambda* e0 - p) and the face Y_0 e = 0
    nx = Z.na + Z.nb
    rows, rhs = [], []
    for r in range(Z.Ar.shape[0]):
        rows.append([int(v) for v in Z.Ar[r]]); rhs.append(lam_star * int(Z.e0r[r]) - int(Z.pr[r]))
    for a in range(q):
        row = [0] * nx
        for b in range(q):
            row[Z.K0[a, b]] += 1
        rows.append(row); rhs.append(F(0))
    x0 = [F(int(mp.nint(v * 2 ** grid_bits)), 1 << grid_bits) for v in al + be]
    # prefer to solve for the parameters of long-word entries (|w_a| + |w_b| large): they appear in few equations
    lens = [None] * nx
    for a in range(q):
        for b in range(q):
            lens[Z.K0[a, b]] = len(Z.basis[a]) + len(Z.basis[b])
            lens[Z.na + Z.Kn[a, b]] = len(Z.basis[a]) + len(Z.basis[b])
    order = sorted(range(nx), key=lambda j: -lens[j])
    x, corr, rk, detP = pivot_correct(x0, rows, rhs, prefer_order=order)
    all_ok = all(sum(F(rw[j]) * x[j] for j in range(nx) if rw[j]) == b for rw, b in zip(rows, rhs))
    dmax = max(len(str(v.denominator)) for v in x)
    print(f"   exact pivot correction: {len(rows)} equations of rank {rk} in {nx} unknowns; |det C_P| = {abs(detP)}; "
          f"max correction {corr:.1e}; max denominator {dmax} digits; ALL equations exact: {all_ok}", flush=True)
    alq, beq = x[:Z.na], x[Z.na:]
    Ys = Z.blocks(alq, beq)
    C = Ctx(4, n)
    ident = C.identity_holds(Ys, lam_star, +1)
    Z0 = [row[1:] for row in Ys[0][1:]]
    face_ok = all(sum(Ys[0][a]) == 0 for a in range(q))          # Y_0 e = 0  <=>  Y_0 = P Z_0 P^T with Z_0 = Y_0[1:,1:]
    Ynq = Ys[n]
    pd0, pdn = ldl_pd(Z0), ldl_pd(Ynq)
    c0, cn = psd_certificate(Z0), psd_certificate(Ynq)
    ok_c = c0 is not None and cn is not None and check_psd_certificate(Z0, c0)[0] and check_psd_certificate(Ynq, cn)[0]
    w0 = np.linalg.eigvalsh(np.array([[float(v) for v in r] for r in Z0]))[0]
    wn = np.linalg.eigvalsh(np.array([[float(v) for v in r] for r in Ynq]))[0]
    print(f"   full identity lambda* - p = sum ... (all {len(S.cwords)} canonical words): {ident};  Y_0 e = 0 exactly: {face_ok}")
    print(f"   Z_0 ({q-1}x{q-1}) PD {pd0[0]} (min eig {w0:.4e}, min LDL pivot {float(pd0[1]):.3e});  Y_n ({q}x{q}) PD {pdn[0]} "
          f"(min eig {wn:.4e});  R R^T + E: bits {c0['bits'] if c0 else None}/{cn['bits'] if cn else None}, ok {ok_c}", flush=True)
    ok = all_ok and ident and face_ok and pd0[0] and pdn[0] and ok_c
    print(f"==> lambda1(4,{n}) <= {lam_star}: {'CERTIFIED (exact)' if ok else 'NOT certified'}  ({time.time()-t0:.0f}s)", flush=True)
    if ok:
        P_list = []
        for k in range(n):
            pk = Z.pi[Z.sig[k]]
            Pk = [[0] * (q - 1) for _ in range(q)]
            for a in range(1, q):              # column a-1 of P is e_a - e_0; Pi_k maps e_a -> e_{pk[a]}, e_0 -> e_0
                Pk[pk[a]][a - 1] = 1; Pk[pk[0]][a - 1] = -1
            P_list.append(Pk)
        cert = {'m': 4, 'n': n, 'side': 1, 'lambda': str(lam_star), 'basis': [list(w) for w in Z.basis],
                'Y': [[[str(v) for v in row] for row in Y] for Y in Ys],
                'Z_reduced': [[[str(v) for v in row] for row in Z0] for _ in range(n)], 'P_list': P_list,
                'reduced_blocks': list(range(n)), 'full_blocks': [n],
                'psd_matrices': [f'Z_reduced[{k}]' for k in range(n)] + [f'Y[{n}]'],
                'psd': [{'bits': c0['bits'], 'R': [[str(v) for v in row] for row in c0['R']]}] * n +
                       [{'bits': cn['bits'], 'R': [[str(v) for v in row] for row in cn['R']]}],
                'symmetric_data': {'alpha': [str(v) for v in alq], 'beta': [str(v) for v in beq]},
                'statement': f"{lam_star} - sum over ordered 4-tuples of distinct indices of x_j1 x_j2 x_j3 x_j4 = "
                             f"sum_k sum_(a,b) Y_k[a,b] w_a^* l_k w_b, l_k = x_k (k<{n}), l_{n} = {n} - sum x_i; "
                             f"Y_k = P_k Z_k P_k^T (k<{n}), Z_k and Y_{n} positive definite (tight at X = I)"}
        fn = f'cert4{n}_lambda1_le_{lam_star}_sym.json'
        json.dump(cert, open(fn, 'w'))
        print(f"   wrote {fn}")
    return ok


if __name__ == '__main__':
    n = int(sys.argv[1]); gb = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    main(n, gb)
