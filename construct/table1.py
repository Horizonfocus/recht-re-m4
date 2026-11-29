"""Reproduce Lai-Lim Table 1 (lambda1, lambda2) with the SOS primal and the moment dual."""
import time, sys
import numpy as np
from ncsos import Structure, solve_sos, solve_moment, residual

LL = {(2,2):(2.0,0.5),(2,3):(6.0,1.5),(2,4):(12.0,3.0),(2,5):(20.0,5.0),(3,3):(6.0,3.4113),(3,4):(24.0,8.5367),
      (3,5):(60.0,17.3611),(4,4):(24.0,22.4746),(4,5):(120.0,80.2349),(5,5):(120.0,144.6488)}
rows = [tuple(map(int, a.split(','))) for a in sys.argv[1:]] or list(LL)
for (m, n) in rows:
    t0 = time.time()
    S = Structure(m, n)
    out = []
    for side in (+1, -1):
        lam, Ys, prob = solve_sos(S, side)
        res = np.abs(residual(S, side, lam, Ys)).max()
        mineig = min(np.linalg.eigvalsh(Y).min() for Y in Ys)
        dval, Lv, Ms, dprob = solve_moment(S, side)
        out.append((lam, dval, res, mineig, prob.status, dprob.status))
    l1, l2 = out[0], out[1]
    print(f"(m,n)=({m},{n}) d={S.d} q={S.q} eqs={len(S.cwords)} | lambda1 SOS={l1[0]:.6f} mom={l1[1]:.6f} | "
          f"lambda2 SOS={l2[0]:.6f} mom={l2[1]:.6f} | Lai-Lim {LL.get((m,n))} bound {S.bound:g} | "
          f"maxres {max(l1[2],l2[2]):.1e} minEigY {min(l1[3],l2[3]):.1e} | {time.time()-t0:.1f}s", flush=True)
