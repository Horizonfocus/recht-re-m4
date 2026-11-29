import sys
from fractions import Fraction as F
from certlib import Ctx
C = Ctx(4, 5)
for s in sys.argv[1:]:
    num, den = s.split('/')
    lam = F(int(num), int(den))
    ok, cert = C.certify(lam, -1, face=False, label=s)
    print(f"  => certified lambda2(4,5) <= {float(lam):.9f}: {ok}\n", flush=True)
    if ok:
        C.export(cert, lam, -1, f"cert45_lambda2_le_{float(lam):.6f}.json")
