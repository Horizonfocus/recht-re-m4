"""Exploratory: SDP values lambda1(5,n), lambda2(5,n) (256-bit SDPA-GMP, S_n-reduced) vs the bound n!/(n-5)!.
Numerical only (no certificates)."""
import sys, time, math
import mpmath as mp
from symred import Sym
import sdpa_mp
mp.mp.dps = 40
for n in map(int, sys.argv[1:]):
    t0 = time.time()
    Z = Sym(5, n)
    bound = math.perm(n, 5)
    out = []
    for side, nm in ((+1, 'lambda1'), (-1, 'lambda2')):
        r = sdpa_mp.solve(Z, side)
        v = mp.mpf(r['z'].numerator) / r['z'].denominator
        out.append(f"{nm} = {mp.nstr(v, 20)} [{r['info']['phasevalue']}] (ratio {mp.nstr(v / bound, 10)})")
    print(f"m=5, n={n}: bound {bound}; " + ";  ".join(out) + f"  ({time.time()-t0:.0f}s)", flush=True)
