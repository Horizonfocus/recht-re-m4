import sys, time, pickle
from fractions import Fraction as F
import mpmath as mp
from symred import Sym
import sdpa_mp
mp.mp.dps = 50
def cf_rational(x, tol=mp.mpf(10) ** -22):
    """rational reconstruction by continued fractions (stop at the first huge partial quotient)"""
    h0, h1, k0, k1 = 0, 1, 1, 0
    y = x
    for _ in range(40):
        a = int(mp.floor(y))
        h0, h1 = h1, a * h1 + h0
        k0, k1 = k1, a * k1 + k0
        if abs(x - mp.mpf(h1) / k1) < tol:
            return F(h1, k1)
        y = 1 / (y - a)
    return None
res = {}
for n in map(int, sys.argv[1:]):
    t0 = time.time()
    Z = Sym(4, n)
    tb = time.time() - t0
    bound = n * (n - 1) * (n - 2) * (n - 3)
    line = f"n={n:2d} (build {tb:.0f}s): "
    for side, nm in ((-1, 'lambda2'), (+1, 'lambda1')):
        r = sdpa_mp.solve(Z, side)
        val = mp.mpf(r['z'].numerator) / r['z'].denominator
        rat = cf_rational(val)
        res[(n, nm)] = (val, rat, r['info']['phasevalue'])
        line += f"{nm} = {mp.nstr(val, 30)} [{r['info']['phasevalue']}] ~ {rat} (ratio {rat / bound if rat else '-'});  "
    print(line + f"({time.time()-t0:.0f}s)", flush=True)
pickle.dump(res, open('scan_sdpa_%s.pkl' % '_'.join(sys.argv[1:]), 'wb'))
