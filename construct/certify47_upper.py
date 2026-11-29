"""Independent full-size construction of the tight upper certificate lambda1(4,7) <= 840 (no symmetry used):
margin SDP on the face {Y_k e = 0, k < 7} (Clarabel), rounding, exact face correction (certlib)."""
import time, pickle
from fractions import Fraction as F
from certlib import Ctx
C = Ctx(4, 7)
t0 = time.time()
ok, cert = C.certify(F(840), +1, face=True, label='upper side @ 840 (tight, face, full size)')
print(f"CERTIFIED lambda1(4,7) <= 840 (full-size construction): {ok}   total {time.time()-t0:.0f}s", flush=True)
if ok:
    C.export(cert, F(840), +1, 'cert47_lambda1_le_840_fullsize.json', face=True)
    print("exported cert47_lambda1_le_840_fullsize.json", flush=True)
