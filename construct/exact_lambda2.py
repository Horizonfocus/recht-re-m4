"""Exact value of lambda2(4,n) = sup over B_L of -lambda_min(p(X)):  matching exact bounds at a rational lambda*.

UPPER bound (lambda2 <= lambda*): S_n-symmetric SOS certificate restricted to its optimal face
    Y_0 = N_0 Z_0 N_0^T,  Y_n = N_n Z_n N_n^T,  Y_k = Pi_k Y_0 Pi_k^T,  Z_0, Z_n positive definite (rational),
  N_0, N_n integer bases of ker M_0(L*), ker M_n(L*) (rational subspaces; strict complementarity).
  Obtained by exact projection of SDPA-GMP's analytic-center solution onto  {orbit equations at lambda*} + {face}.
LOWER bound (lambda2 >= lambda*): S_n-invariant rational moment functional L~ on the optimal moment face,
  exactly feasible; explicit operators on H = (Q^r, <.,.>_G) (truncated GNS, r = rank of the moment matrix):
  G X_i = M_i(L~)[B,B]  =>  X_i are G-self-adjoint, G-PSD, sum X_i <= n (G-sense), and <p(X) e, e>_G = -lambda*
  with <e, e>_G = 1, computed exactly.  Real symmetric matrices: A_i = G^{1/2} X_i G^{-1/2}.
Usage: python exact_lambda2.py n
"""
import sys, time, pickle, math, itertools, json
from fractions import Fraction as F
import numpy as np
import mpmath as mp
from flint import fmpz_mat, fmpq_mat, fmpq, nmod_mat
from symred import Sym
import sdpa_mp
from ncsos import canon, rev
from exact_moment import cf_rational, psd_exact
from psdcert import psd_certificate, check_psd_certificate
from certlib import Ctx, ldl_pd

mp.mp.dps = 60
PR = (1 << 61) - 1


def hp(x):
    return mp.mpf(x.numerator) / x.denominator


def frac_grid(x, bits=200):
    return F(int(mp.nint(x * mp.mpf(2) ** bits)), 1 << bits)


def indep_rows(rows_int):
    """indices of a maximal independent subset of integer row vectors (rank mod p <= rank over Q; the final
    exact checks guard the result)"""
    m, N = len(rows_int), len(rows_int[0])
    M = nmod_mat(N, m, [int(rows_int[r][c]) % PR for c in range(N) for r in range(m)], PR)
    R, rk = M.rref()
    piv, ri = [], 0
    for c in range(m):
        if ri < rk and int(R[ri, c]) != 0:
            piv.append(c); ri += 1
    return piv


def min_norm_correct(x, Crows, rhs):
    """exact x + C^T (C C^T)^{-1} (rhs - C x) on an independent subset of the rows (consistent system assumed;
    verified afterwards on ALL rows)."""
    keep = indep_rows([[int(v) for v in r] for r in Crows]) if all(float(v).is_integer() for r in Crows for v in r) else None
    if keep is None:
        raise ValueError("integer rows expected")
    C = [Crows[i] for i in keep]; b = [rhs[i] for i in keep]
    res = [b[i] - sum(F(int(C[i][j])) * x[j] for j in range(len(x)) if C[i][j]) for i in range(len(C))]
    Cq = fmpq_mat(len(C), len(x), [int(v) for r in C for v in r])
    y = (Cq * Cq.transpose()).solve(fmpq_mat(len(C), 1, [fmpq(r.numerator, r.denominator) for r in res]))
    dx = Cq.transpose() * y
    out = [x[j] + F(int(dx[j, 0].p), int(dx[j, 0].q)) for j in range(len(x))]
    return out, max(abs(float(F(int(dx[j, 0].p), int(dx[j, 0].q)))) for j in range(len(x))), len(keep)


def rref_hp(rows, tiny=mp.mpf(10) ** -30):
    A = [r[:] for r in rows]
    m, N = len(A), len(A[0])
    r = 0
    for c in range(N):
        if r == m:
            break
        p = max(range(r, m), key=lambda i: abs(A[i][c]))
        if abs(A[p][c]) < tiny:
            continue
        A[r], A[p] = A[p], A[r]
        pv = A[r][c]; A[r] = [x / pv for x in A[r]]
        for i in range(m):
            if i != r and A[i][c] != 0:
                f = A[i][c]; A[i] = [a - f * b for a, b in zip(A[i], A[r])]
        r += 1
    return A[:r]


def rational_range(Mhp, tol=mp.mpf(10) ** -20):
    E, Q = mp.eigsy(Mhp)
    cols = [j for j in range(Mhp.rows) if abs(E[j]) > tol]
    R = rref_hp([[Q[i, j] for i in range(Mhp.rows)] for j in cols])
    Rq = [[cf_rational(x, mp.mpf(10) ** -25, maxden=10 ** 9) if abs(x) > mp.mpf(10) ** -40 else F(0) for x in row] for row in R]
    assert all(x is not None for row in Rq for x in row), "range is not (recognizably) rational"
    return Rq


def int_rows(rows):
    out = []
    for r in rows:
        l = math.lcm(*[x.denominator for x in r])
        out.append([int(x * l) for x in r])
    return out


def nullspace_int(rows_int, N):
    A = fmpz_mat(len(rows_int), N, [v for r in rows_int for v in r])
    X, nul = A.nullspace()
    cols = [[int(X[i, j]) for i in range(N)] for j in range(nul)]
    out = []
    for c in cols:                                    # primitive integer vectors
        g = math.gcd(*c)
        out.append([v // g for v in c])
    return out                                        # list of column vectors


def main(n):
    t0 = time.time()
    Z = Sym(4, n); S, q, basis = Z.S, Z.q, Z.basis
    rid = {w: i for i, w in enumerate(Z.reps)}
    nr = len(Z.reps)
    orb = lambda w: rid[Z.orbit_of[S.cidx[canon(w)]]]
    I0 = [[orb(rev(wa) + (0,) + wb) for wb in basis] for wa in basis]
    IG = [[orb(rev(wa) + wb) for wb in basis] for wa in basis]
    IX = [[[orb(rev(wa) + (i,) + wb) for wb in basis] for wa in basis] for i in range(n)]
    def M0of(l):
        return [[l[I0[a][b]] for b in range(q)] for a in range(q)]
    def Mnof(l):
        return [[n * l[IG[a][b]] - sum(l[IX[i][a][b]] for i in range(n)) for b in range(q)] for a in range(q)]
    def Gof(l):
        return [[l[IG[a][b]] for b in range(q)] for a in range(q)]

    # ---- 1. high-precision analytic centres (SDPA-GMP, 256-bit)
    rm = sdpa_mp.solve_moment(Z, -1)
    rs = sdpa_mp.solve(Z, -1)
    ell_hp = [hp(v) for v in rm['ell']]
    lam_hp = hp(rs['z'])
    lam_star = cf_rational(lam_hp, mp.mpf(10) ** -22, maxden=10 ** 12)
    print(f"n={n}: SDPA-GMP moment {rm['info']['phasevalue']} / SOS {rs['info']['phasevalue']}; lambda2 ~ {mp.nstr(lam_hp, 35)}"
          f"  ->  lambda* = {lam_star}  ({time.time()-t0:.0f}s)", flush=True)
    formula = F(n ** 4 * (n - 3) * (3 * n - 4) ** 3, 108 * (n - 1) ** 3 * (n - 2))
    print(f"   closed form n^4(n-3)(3n-4)^3/(108(n-1)^3(n-2)) = {formula}: {'MATCH' if formula == lam_star else 'DIFFERENT'}")

    # ---- 2. rational optimal-face subspaces
    M0hp = mp.matrix(M0of(ell_hp)); Mnhp = mp.matrix(Mnof(ell_hp))
    R0 = int_rows(rational_range(M0hp)); Rn = int_rows(rational_range(Mnhp))
    N0 = nullspace_int(R0, q); Nn = nullspace_int(Rn, q)          # columns spanning ker M_0, ker M_n
    r0, rn = len(R0), len(Rn)
    chk0 = max(abs(sum(M0hp[a, b] * c[b] for b in range(q))) for c in N0 for a in range(q))
    chkn = max(abs(sum(Mnhp[a, b] * c[b] for b in range(q))) for c in Nn for a in range(q))
    print(f"   range M_0: dim {r0}, ker dim {len(N0)} (|M_0 N_0| = {mp.nstr(chk0, 3)});  range M_n: dim {rn}, ker dim {len(Nn)} "
          f"(|M_n N_n| = {mp.nstr(chkn, 3)})")

    # ---- 3. LOWER bound: rational point of the optimal moment face
    rows, rhs = [], []
    e = [0] * nr; e[rid[()]] = 1; rows.append(e); rhs.append(F(1))
    for (Iget, Nlist) in ((None, N0), ('n', Nn)):
        for c in Nlist:
            for a in range(q):
                row = [0] * nr
                for b in range(q):
                    if c[b]:
                        if Iget is None:
                            row[I0[a][b]] += c[b]
                        else:
                            row[IG[a][b]] += n * c[b]
                            for i in range(n):
                                row[IX[i][a][b]] -= c[b]
                if any(row):
                    rows.append(row); rhs.append(F(0))
    ell0 = [frac_grid(x) for x in ell_hp]
    ellq, corr, rk = min_norm_correct(ell0, rows, rhs)
    allrows_ok = all(sum(F(r[j]) * ellq[j] for j in range(nr) if r[j]) == b for r, b in zip(rows, rhs))
    Lp = sum(ellq[orb(w)] for w in itertools.permutations(range(n), 4))
    M0q, Mnq, Gq = M0of(ellq), Mnof(ellq), Gof(ellq)
    ps0, ps_n, psg = psd_exact(M0q), psd_exact(Mnq), psd_exact(Gq)
    print(f"   moment face: {len(rows)} equations, rank {rk}; correction {corr:.1e}; all equations exact {allrows_ok}; "
          f"-L~(p) = {-Lp} (== lambda*: {-Lp == lam_star})")
    print(f"   M_0(L~) PSD {ps0[0]} rank {ps0[1]};  M_n(L~) PSD {ps_n[0]} rank {ps_n[1]};  G(L~) PSD {psg[0]} rank {psg[1]}")
    # explicit operators on H = span of basis words B with G_BB nonsingular (exact greedy, starting with ())
    B = []
    for a in range(q):
        cand = B + [a]
        sub = fmpq_mat(len(cand), len(cand), [fmpq(Gq[i][j].numerator, Gq[i][j].denominator) for i in cand for j in cand])
        if sub.det() != 0:
            B = cand
        if len(B) == psg[1]:
            break
    r = len(B)
    GB = [[Gq[i][j] for j in B] for i in B]
    MiB = [[[ellq[IX[k][a][b]] for b in B] for a in B] for k in range(n)]
    GBq = fmpq_mat(r, r, [fmpq(x.numerator, x.denominator) for row in GB for x in row])
    Xh = []
    for k in range(n):
        Mk = fmpq_mat(r, r, [fmpq(x.numerator, x.denominator) for row in MiB[k] for x in row])
        Xh.append(GBq.solve(Mk))
    v = fmpq_mat(r, 1, [1] + [0] * (r - 1))          # [1] = e_() (B[0] = index of the empty word)
    assert B[0] == 0
    cache = {(): v}
    def right(w):
        if w not in cache:
            cache[w] = Xh[w[0]] * right(w[1:])
        return cache[w]
    pv = fmpq_mat(r, 1, [0] * r)
    for w in itertools.permutations(range(n), 4):
        pv += right(w)
    rho = (v.transpose() * GBq * pv)[0, 0]
    rho = F(int(rho.p), int(rho.q))
    feas = [psd_exact(MiB[k])[0] for k in range(n)]
    slackB = [[n * GB[i][j] - sum(MiB[k][i][j] for k in range(n)) for j in range(r)] for i in range(r)]
    feas_n = psd_exact(slackB)[0]
    gpd = ldl_pd(GB)[0]
    print(f"   explicit operators: dim {r}, G_BB PD {gpd}, X_i G-PSD {all(feas)}, n - sum X_i G-PSD {feas_n}; "
          f"<p(X)e,e>_G = {rho}  =>  lambda2 >= {-rho}  (== lambda*: {-rho == lam_star})", flush=True)
    lower_ok = gpd and all(feas) and feas_n and (-rho == lam_star) and v.transpose() * GBq * v == fmpq_mat(1, 1, [1])

    # ---- 4. UPPER bound: face-restricted symmetric SOS certificate at lambda*
    al0 = [frac_grid(hp(x)) for x in rs['alpha']]; be0 = [frac_grid(hp(x)) for x in rs['beta']]
    x0 = al0 + be0
    nx = Z.na + Z.nb
    rows2, rhs2 = [], []
    Ar = Z.Ar
    for i in range(Ar.shape[0]):           # ALL orbit-representative equations at lambda*
        rows2.append([int(v) for v in Ar[i]]); rhs2.append(lam_star * int(Z.e0r[i]) + int(Z.pr[i]))
    for (K, Rl, off) in ((Z.K0, R0, 0), (Z.Kn, Rn, Z.na)):
        for u in Rl:
            for a in range(q):
                row = [0] * nx
                for b in range(q):
                    if u[b]:
                        row[off + K[a, b]] += u[b]
                if any(row):
                    rows2.append(row); rhs2.append(F(0))
    xq, corr2, rk2 = min_norm_correct(x0, rows2, rhs2)
    allrows2_ok = all(sum(F(rw[j]) * xq[j] for j in range(nx) if rw[j]) == b for rw, b in zip(rows2, rhs2))
    alq, beq = xq[:Z.na], xq[Z.na:]
    Ys = Z.blocks(alq, beq)
    C = Ctx(4, n)
    ident = C.identity_holds(Ys, lam_star, -1)
    def reduce(Y, Ncols):
        Nm = fmpq_mat(q, len(Ncols), [Ncols[j][i] for i in range(q) for j in range(len(Ncols))])
        Yq = fmpq_mat(q, q, [fmpq(x.numerator, x.denominator) for row in Y for x in row])
        NtN_inv = (Nm.transpose() * Nm).inv()
        Zm = NtN_inv * Nm.transpose() * Yq * Nm * NtN_inv
        back = Nm * Zm * Nm.transpose()
        exact_face = (back == Yq)
        Zf = [[F(int(Zm[i, j].p), int(Zm[i, j].q)) for j in range(len(Ncols))] for i in range(len(Ncols))]
        return Zf, exact_face
    Z0, face0 = reduce(Ys[0], N0)
    Zn, facen = reduce(Ys[n], Nn)
    pd0, pdn = ldl_pd(Z0), ldl_pd(Zn)
    c0, cn = psd_certificate(Z0), psd_certificate(Zn)
    ok_c0 = c0 is not None and check_psd_certificate(Z0, c0)[0]
    ok_cn = cn is not None and check_psd_certificate(Zn, cn)[0]
    print(f"   face SOS: {len(rows2)} equations, rank {rk2}, unknowns {nx}; correction {corr2:.1e}; all equations exact {allrows2_ok}; "
          f"full identity lambda* + p = sum ... exact: {ident}")
    print(f"   Y_0 = N_0 Z_0 N_0^T exactly {face0}, Z_0 ({len(N0)}x{len(N0)}) PD {pd0[0]} min pivot {float(pd0[1]):.2e}; "
          f"Y_n = N_n Z_n N_n^T exactly {facen}, Z_n ({len(Nn)}x{len(Nn)}) PD {pdn[0]} min pivot {float(pdn[1]):.2e}; "
          f"R R^T+E bits {c0['bits'] if c0 else None}/{cn['bits'] if cn else None} ok {ok_c0 and ok_cn}")
    upper_ok = allrows2_ok and ident and face0 and facen and pd0[0] and pdn[0] and ok_c0 and ok_cn
    print(f"==> n={n}: EXACT lambda2(4,{n}) = {lam_star} = {float(lam_star):.12f}:  lower bound {lower_ok}, upper bound {upper_ok}  "
          f"({time.time()-t0:.0f}s)", flush=True)

    # ---- 5. export
    if lower_ok and upper_ok:
        P_list, Z_list, psd_list = [], [], []
        for k in range(n):
            pk = Z.pi[Z.sig[k]]
            Pk = [[0] * len(N0) for _ in range(q)]
            for a in range(q):
                for j in range(len(N0)):
                    Pk[pk[a]][j] = N0[j][a]
            P_list.append(Pk); Z_list.append(Z0); psd_list.append(c0)
        P_list.append([[Nn[j][a] for j in range(len(Nn))] for a in range(q)]); Z_list.append(Zn); psd_list.append(cn)
        cert = {'m': 4, 'n': n, 'side': -1, 'lambda': str(lam_star), 'basis': [list(w) for w in basis],
                'Y': [[[str(x) for x in row] for row in Y] for Y in Ys],
                'Z_reduced': [[[str(x) for x in row] for row in Zk] for Zk in Z_list],
                'P_list': P_list, 'reduced_blocks': list(range(n + 1)), 'full_blocks': [],
                'psd_matrices': [f'Z_reduced[{k}]' for k in range(n + 1)],
                'psd': [{'bits': c['bits'], 'R': [[str(v) for v in row] for row in c['R']]} for c in psd_list],
                'statement': f"lambda*I + sum over ordered 4-tuples of distinct indices of X_j1...X_j4 = sum_k sum_(a,b) "
                             f"Y_k[a,b] w_a^* l_k w_b, l_k = x_k (k<{n}), l_{n} = {n} - sum x_i; Y_k = P_k Z_k P_k^T, Z_k PD "
                             f"(tight: lambda* = lambda2)"}
        fn = f"cert4{n}_lambda2_le_{lam_star.numerator}_{lam_star.denominator}_exact.json"
        json.dump(cert, open(fn, 'w'))
        low = {'m': 4, 'n': n, 'lambda_star': str(lam_star), 'basis_B': [list(basis[b]) for b in B],
               'G': [[str(x) for x in row] for row in GB],
               'M': [[[str(x) for x in row] for row in MiB[k]] for k in range(n)],
               'orbit_reps': [list(w) for w in Z.reps], 'L_orbit_values': [str(x) for x in ellq],
               'statement': "H = Q^r with inner product G (PD).  X_i := G^{-1} M_i is G-self-adjoint; X_i >= 0 and "
                            "sum X_i <= n in the G-sense iff M_i >= 0 and nG - sum M_i >= 0.  With e = first basis vector "
                            "(the empty word), <e,e>_G = 1 and <p(X)e,e>_G = -lambda*, so lambda_min(p(A)) <= -lambda* for the "
                            "real symmetric A_i = G^{1/2} X_i G^{-1/2}."}
        fl = f"extremal4{n}_exact_dim{r}.json"
        json.dump(low, open(fl, 'w'))
        print(f"   wrote {fn} and {fl}")
    return lower_ok, upper_ok, lam_star


if __name__ == '__main__':
    for nn in map(int, sys.argv[1:]):
        main(nn)
