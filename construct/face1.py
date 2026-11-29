import numpy as np, pickle, cvxpy as cp
from ncsos import Structure
S = Structure(4, 4); q = S.q
res = pickle.load(open('sol44.pkl', 'rb'))
Ys = res['lambda1']['Ys']
e = np.ones(q) / np.sqrt(q)
for k, Y in enumerate(Ys):
    w, V = np.linalg.eigh(Y)
    print(f"Y_{k}: smallest eigs {w[:3]}, |<kernel vec, e>| = {abs(V[:,0] @ e):.8f}")
# reduced SDP: Y_k = P Z_k P^T (k<4) with P^T e = 0, Y_4 free; maximize the margin t
P = np.zeros((q, q - 1))
for a in range(1, q):
    P[a, a - 1] = 1.0; P[0, a - 1] = -1.0
Zs = [cp.Variable((q - 1, q - 1), PSD=True) for _ in range(4)]
Y4 = cp.Variable((q, q), PSD=True)
t = cp.Variable()
blocks = [P @ (Z + t * np.eye(q - 1)) @ P.T for Z in Zs] + [Y4 + t * np.eye(q)]
yvec = cp.hstack([cp.vec(B, order='F') for B in blocks])
e0 = np.zeros(len(S.cwords)); e0[S.cidx[()]] = 1.0
cons = [S.A @ yvec == 24.0 * e0 - S.pvec, t <= 1]
prob = cp.Problem(cp.Maximize(t), cons)
prob.solve(solver='CLARABEL', tol_gap_abs=1e-12, tol_gap_rel=1e-12, tol_feas=1e-12, max_iter=400)
print('reduced SDP status', prob.status, ' margin t =', t.value)
Zv = [Z.value + t.value*np.eye(q-1) for Z in Zs]
print('min eig Z_k:', [np.linalg.eigvalsh(Z).min() for Z in Zv], ' min eig Y_4:', np.linalg.eigvalsh(Y4.value + t.value*np.eye(q)).min())
pickle.dump({'P': P, 'Z': Zv, 'Y4': Y4.value + t.value*np.eye(q)}, open('face1.pkl', 'wb'))
