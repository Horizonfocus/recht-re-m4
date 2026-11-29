import time
from certlib import Ctx
C = Ctx(4, 6)
t0 = time.time(); ks = C.face_independent_rows('structural'); t1 = time.time()
C._keep = None
kr = C.face_independent_rows('rref'); t2 = time.time()
print(f"n=6 face system: structural rank {len(ks)} ({t1-t0:.1f}s) vs full rref mod p rank {len(kr)} ({t2-t1:.0f}s): {'AGREE' if len(ks)==len(kr) else 'DISAGREE'}")
