import time
from fractions import Fraction as F
from certlib import Ctx
C = Ctx(4, 5)
t0 = time.time()
ok, cert = C.certify(F(120), +1, face=True, label='upper side @ 120 (tight, face)')
print(f"CERTIFIED lambda1(4,5) <= 120: {ok}   total {time.time()-t0:.0f}s", flush=True)
if ok:
    C.export(cert, F(120), +1, 'cert45_lambda1_le_120.json', face=True)
