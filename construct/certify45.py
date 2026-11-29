import sys, time, pickle
from fractions import Fraction as F
from certlib import Ctx
C = Ctx(4, 5)
t0 = time.time()
jobs = [(F(120), -1, False, 'lower side @ conjecture bound 120', 'cert45_lambda2_le_120.json'),
        (F(802349, 10000), -1, False, 'lower side near-tight 80.2349', 'cert45_lambda2_le_80.2349.json'),
        (F(120), +1, True, 'upper side @ 120 (tight, face)', 'cert45_lambda1_le_120.json')]
for lam, side, face, label, fname in jobs:
    ok, cert = C.certify(lam, side, face=face, label=label)
    print(f"[{label}] CERTIFIED: {ok}   total {time.time()-t0:.0f}s\n", flush=True)
    if ok:
        C.export(cert, lam, side, fname, face=face)
