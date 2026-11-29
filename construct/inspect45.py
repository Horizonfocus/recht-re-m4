import pickle, numpy as np
from ncsos import Structure, gns, eval_p
S = Structure(4, 5)
res = pickle.load(open('sol45.pkl', 'rb'))
Xs, v, mu = gns(S, res['lambda2']['L'], tol=1e-6)
np.set_printoptions(precision=4, suppress=True, linewidth=170)
print('GNS dim', Xs[0].shape[0], '; M_0 kept eigenvalues', np.sort(mu))
for i, X in enumerate(Xs[:2]):
    print(f'spectrum X_{i+1}:', np.linalg.eigvalsh((X + X.T) / 2))
sx = sum(Xs); print('spectrum sum X_i:', np.linalg.eigvalsh((sx + sx.T) / 2))
P = eval_p(S, Xs); w = np.linalg.eigvalsh(P); print('spectrum p(X):', w); print('W = p/120: lambda_min =', w[0] / 120)
