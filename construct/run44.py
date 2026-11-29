"""High-accuracy solve of (m,n)=(4,4): both sides, primal and dual, then the truncated-GNS extraction."""
import numpy as np, pickle, itertools
from ncsos import Structure, solve_sos, solve_moment, residual, gns, eval_p

S = Structure(4, 4)
opts = dict(tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, tol_ktratio=1e-9, max_iter=400)
res = {}
for side, name in ((+1, 'lambda1'), (-1, 'lambda2')):
    lam, Ys, prob = solve_sos(S, side, **opts)
    r = residual(S, side, lam, Ys)
    eigs = [np.linalg.eigvalsh(Y) for Y in Ys]
    dval, Lv, Ms, dprob = solve_moment(S, side, **opts)
    meigs = [np.linalg.eigvalsh((M + M.T) / 2) for M in Ms]
    print(f"{name}: SOS = {lam:.10f} [{prob.status}]  moment = {dval:.10f} [{dprob.status}]  gap = {lam - dval:.2e}")
    print(f"   SOS: max|residual| = {np.abs(r).max():.2e}, min eig of Y_k = {[f'{e.min():.1e}' for e in eigs]}")
    print(f"   SOS: numerical rank of Y_k (eig > 1e-6) = {[int((e > 1e-6).sum()) for e in eigs]} of {S.q}")
    print(f"   moment: min eig of M_k = {[f'{e.min():.1e}' for e in meigs]}, rank(M_k, >1e-6) = {[int((e > 1e-6).sum()) for e in meigs]}")
    res[name] = dict(lam=lam, Ys=Ys, dval=dval, L=Lv, Ms=Ms)
pickle.dump(res, open('sol44.pkl', 'wb'))

# Truncated GNS on the lambda2 moment solution
L2 = res['lambda2']['L']
for tol in (1e-12, 1e-10, 1e-8, 1e-6):
    Xs, v, mu = gns(S, L2, tol=tol)
    dim = Xs[0].shape[0]
    P = eval_p(S, Xs)
    w, V = np.linalg.eigh(P)
    sx = sum(Xs)
    print(f"GNS tol={tol:.0e}: dim={dim}  min eig X_i = {min(np.linalg.eigvalsh((X+X.T)/2).min() for X in Xs):.2e}  "
          f"max eig sum X_i = {np.linalg.eigvalsh((sx+sx.T)/2).max():.10f}  |v|^2 = {v@v:.10f}  "
          f"v'p(X)v = {v@P@v:.8f}  lambda_min(p(X)) = {w[0]:.8f}")
