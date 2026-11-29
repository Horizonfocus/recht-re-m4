"""Step 1: optimal symmetric moment functional L* for lambda2(4,n) from SDPA-GMP; rational reconstruction;
exact verification of feasibility (M_0(L*), M_n(L*) PSD) and of the value -L*(p).
Usage: python exact_moment.py n   -> Lstar4{n}.pkl"""
import sys, time, pickle
from fractions import Fraction as F
import mpmath as mp
from symred import Sym
import sdpa_mp
from ncsos import canon, rev
mp.mp.dps = 60

def cf_rational(x, tol, maxden=10 ** 15):
    h0, h1, k0, k1 = 0, 1, 1, 0
    y = mp.mpf(x)
    xx = mp.mpf(x)
    for _ in range(60):
        a = int(mp.floor(y))
        h0, h1 = h1, a * h1 + h0
        k0, k1 = k1, a * k1 + k0
        if k1 > maxden:
            return None
        if abs(xx - mp.mpf(h1) / k1) < tol:
            return F(h1, k1)
        if y == a:
            return F(h1, k1)
        y = 1 / (y - a)
    return None

def psd_exact(M):
    """Exact PSD test with diagonal pivoting (Gaussian elimination on a PSD matrix: a zero pivot forces a zero
    row/column).  Returns (is_psd, rank)."""
    A = [row[:] for row in M]
    N = len(A)
    alive = list(range(N))
    rank = 0
    while alive:
        j = max(alive, key=lambda i: A[i][i])
        pj = A[j][j]
        if pj < 0:
            return False, rank
        if pj == 0:
            # all remaining diagonals are <= 0 -> must be 0 and remaining block must vanish
            ok = all(A[i][k] == 0 for i in alive for k in alive)
            return ok, rank
        rank += 1
        alive.remove(j)
        for i in alive:
            if A[i][j] != 0:
                f = A[i][j] / pj
                for k in alive:
                    if A[j][k] != 0:
                        A[i][k] -= f * A[j][k]
    return True, rank

if __name__ == '__main__':
    n = int(sys.argv[1])
    t0 = time.time()
    Z = Sym(4, n)
    S, q = Z.S, Z.q
    r = sdpa_mp.solve_moment(Z, -1)
    info = r['info']
    print(f"n={n}: SDPA-GMP moment problem {info['phasevalue']}, {info['iteration']} it, primalError {info['primalError']:.1e}, "
          f"dualError {info['dualError']:.1e}, mu {info['mu']:.1e} ({r['time']:.1f}s)")
    ell = r['ell']
    rat = [cf_rational(mp.mpf(v.numerator) / v.denominator, mp.mpf(10) ** -24) for v in ell]
    bad = [i for i, v in enumerate(rat) if v is None]
    print(f"   {len(ell)} orbit values; rational reconstruction failed for {len(bad)}")
    dens = sorted({v.denominator for v in rat if v is not None})
    print(f"   denominators: {dens[:12]}{' ...' if len(dens) > 12 else ''}; lcm = {mp.nstr(mp.mpf(__import__('math').lcm(*dens)), 20) if dens else '-'}")
    if bad:
        sys.exit(1)
    rid = {w: i for i, w in enumerate(Z.reps)}
    def L(w):
        return rat[rid[Z.orbit_of[S.cidx[canon(w)]]]]
    lam_star = -sum(L(w) for w in Z.S.p and __import__('itertools').permutations(range(n), 4))
    print(f"   exact -L*(p) = {lam_star} = {float(lam_star):.15f};  L*(()) = {L(())}")
    basis = Z.basis
    M0 = [[L(rev(wa) + (0,) + wb) for wb in basis] for wa in basis]
    Mn = [[n * L(rev(wa) + wb) - sum(L(rev(wa) + (i,) + wb) for i in range(n)) for wb in basis] for wa in basis]
    G = [[L(rev(wa) + wb) for wb in basis] for wa in basis]
    for nm, M in (('M_0', M0), ('M_n', Mn), ('G (moment matrix)', G)):
        ok, rk = psd_exact(M)
        print(f"   {nm}: exactly PSD {ok}, rank {rk}")
    pickle.dump({'n': n, 'ell': rat, 'reps': Z.reps, 'lambda_star': lam_star}, open(f'Lstar4{n}.pkl', 'wb'))
    print(f"done ({time.time()-t0:.0f}s)")
