import numpy as np, pickle, itertools
from ncsos import Structure, gns, eval_p
S = Structure(4, 4)
res = pickle.load(open('sol44.pkl', 'rb'))
L2 = res['lambda2']['L']
# symmetry check of the moment functional: S_4 relabelling and reversal
maxdev = 0.0
for perm in itertools.permutations(range(4)):
    for w, i in S.cidx.items():
        w2 = tuple(perm[c] for c in w)
        r = L2[S.cidx[min(w2, w2[::-1])]]
        maxdev = max(maxdev, abs(r - L2[i]))
print('max deviation of L under S_4 relabelling:', f'{maxdev:.2e}')
Xs, v, mu = gns(S, L2, tol=1e-6)
np.set_printoptions(precision=5, suppress=True, linewidth=160)
print('dim', Xs[0].shape[0], ' M_0 eigenvalues kept:', mu)
for i, X in enumerate(Xs):
    e = np.linalg.eigvalsh((X+X.T)/2)
    print(f'X_{i+1}: trace {np.trace(X):.6f}  eigenvalues {e}')
sx = sum(Xs); print('eig(sum X_i):', np.linalg.eigvalsh((sx+sx.T)/2))
P = eval_p(S, Xs); w, V = np.linalg.eigh(P)
print('eig(p(X)) =', w)
print('|<min eigvec, [1]>| =', abs(V[:,0] @ v) / np.linalg.norm(v))
print('W = p/24 min eig =', w[0]/24)
