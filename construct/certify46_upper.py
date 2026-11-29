import time
from fractions import Fraction as F
from certlib import Ctx
C = Ctx(4, 6)
t0 = time.time()
ok, cert = C.certify(F(360), +1, face=True, label='upper side @ 360 (tight, face)')
print(f"CERTIFIED lambda1(4,6) <= 360: {ok}   total {time.time()-t0:.0f}s", flush=True)
if ok:
    C.export(cert, F(360), +1, 'cert46_lambda1_le_360.json', face=True)
    import pickle; pickle.dump(cert, open('cert46_upper.pkl', 'wb'))
