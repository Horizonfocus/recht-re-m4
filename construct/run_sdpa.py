"""High-precision values of lambda1, lambda2 for m = 4 via the S_n-reduced SDP and SDPA-GMP.
Usage: python run_sdpa.py n [n ...]   -> sdpa_sol{4}{n}.pkl"""
import sys, time, pickle
from fractions import Fraction as F
import mpmath as mp
from symred import Sym
import sdpa_mp
mp.mp.dps = 50
for n in map(int, sys.argv[1:]):
    t0 = time.time()
    Z = Sym(4, n)
    print(f"n={n}: {Z.summary()} ({time.time()-t0:.1f}s)", flush=True)
    out = {}
    for side, nm in ((-1, 'lambda2'), (+1, 'lambda1')):
        r = sdpa_mp.solve(Z, side)
        i = r['info']
        print(f"  {nm}: phase {i['phasevalue']}, {i['iteration']} it, primalError {i['primalError']:.1e}, "
              f"dualError {i['dualError']:.1e}, mu {i['mu']:.1e}, gap {i['dualityGap']:.1e} ({r['time']:.1f}s)")
        print(f"     value = {mp.nstr(mp.mpf(r['z'].numerator) / r['z'].denominator, 45)}", flush=True)
        out[nm] = r
    pickle.dump({k: {kk: v[kk] for kk in ('x', 'yblocks', 'info', 'z', 'alpha', 'beta')} for k, v in out.items()},
                open(f'sdpa_sol4{n}.pkl', 'wb'))
