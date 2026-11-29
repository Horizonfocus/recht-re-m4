"""High-accuracy solve for general (m, n): both sides, primal (SOS) and dual (moment); structure report.
Usage: python run_mn.py m n   -> writes sol{m}{n}.pkl"""
import sys, pickle, itertools, time
import numpy as np
from ncsos import Structure, solve_sos, solve_moment, residual, gns, eval_p

m, n = int(sys.argv[1]), int(sys.argv[2])
t0 = time.time()
S = Structure(m, n)
print(f"(m,n)=({m},{n}): d={S.d}, basis q={S.q}, blocks={S.nblk}, canonical equations={len(S.cwords)}, bound={S.bound:g}")
opts = dict(tol_gap_abs=1e-11, tol_gap_rel=1e-11, tol_feas=1e-11, tol_ktratio=1e-9, max_iter=500)
res = {}
e = np.ones(S.q) / np.sqrt(S.q)          # evaluation vector at X = I (all words -> 1), normalised
for side, name in ((+1, 'lambda1'), (-1, 'lambda2')):
    lam, Ys, prob = solve_sos(S, side, **opts)
    r = residual(S, side, lam, Ys)
    eigs = [np.linalg.eigvalsh(Y) for Y in Ys]
    dval, Lv, Ms, dprob = solve_moment(S, side, **opts)
    meigs = [np.linalg.eigvalsh((M + M.T) / 2) for M in Ms]
    print(f"{name}: SOS = {lam:.10f} [{prob.status}]   moment = {dval:.10f} [{dprob.status}]   gap = {lam - dval:.2e}   ({time.time()-t0:.0f}s)")
    print(f"   SOS max|residual| = {np.abs(r).max():.2e};  min eig Y_k = {[f'{x.min():.1e}' for x in eigs]}")
    print(f"   rank Y_k (eig > 1e-6) = {[int((x > 1e-6).sum()) for x in eigs]} of {S.q};  "
          f"rank M_k (eig > 1e-6) = {[int((x > 1e-6).sum()) for x in meigs]}")
    if name == 'lambda1':
        for k, Y in enumerate(Ys):
            w, V = np.linalg.eigh(Y)
            ker = V[:, w < 1e-6]
            proj = np.linalg.norm(ker.T @ e) if ker.shape[1] else 0.0
            print(f"   Y_{k}: kernel dim {ker.shape[1]}, |projection of e onto kernel| = {proj:.8f}, next eigenvalues {w[ker.shape[1]:ker.shape[1]+3]}")
    res[name] = dict(lam=lam, Ys=Ys, dval=dval, L=Lv, Ms=Ms)
pickle.dump(res, open(f'sol{m}{n}.pkl', 'wb'))

L2 = res['lambda2']['L']
maxdev = 0.0
for perm in itertools.permutations(range(n)):
    for w, i in S.cidx.items():
        w2 = tuple(perm[c] for c in w)
        maxdev = max(maxdev, abs(L2[S.cidx[min(w2, w2[::-1])]] - L2[i]))
print(f"lambda2 moment functional: max deviation under S_{n} relabelling = {maxdev:.2e}")
for tol in (1e-10, 1e-8, 1e-6):
    Xs, v, mu = gns(S, L2, tol=tol)
    P = eval_p(S, Xs)
    sx = sum(Xs)
    print(f"GNS tol={tol:.0e}: dim={Xs[0].shape[0]}  min eig X_i={min(np.linalg.eigvalsh((X+X.T)/2).min() for X in Xs):.2e}  "
          f"max eig sum X={np.linalg.eigvalsh((sx+sx.T)/2).max():.10f}  v'p(X)v={v@P@v:.8f}  lambda_min p(X)={np.linalg.eigvalsh(P)[0]:.8f}")
print(f"done ({time.time()-t0:.0f}s)")
