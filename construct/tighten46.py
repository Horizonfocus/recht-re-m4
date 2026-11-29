import sys, time, pickle
from fractions import Fraction as F
from certlib import Ctx
C = Ctx(4, 6)
for s in sys.argv[1:]:
    lam = F(s)
    t0 = time.time()
    ok, cert = C.certify(lam, -1, face=False, label=s)
    print(f"  => certified lambda2(4,6) <= {float(lam):.9f}: {ok}  ({time.time()-t0:.0f}s)\n", flush=True)
    if ok:
        tag = s if '/' not in s else f"{float(lam):.6f}"
        C.export(cert, lam, -1, f"cert46_lambda2_le_{tag}.json")
