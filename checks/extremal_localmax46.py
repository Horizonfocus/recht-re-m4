import json, numpy as np, itertools
from fractions import Fraction as F
from scipy.optimize import minimize
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, 'falsify46b.py')).read().split("\nt0 = time.time()")[0]      # reuse f_and_grad without running the search
ns = {}; exec(src, ns)
d = json.load(open(os.path.join(HERE, '..', 'extremal', 'extremal46_exact_dim16.json')))
G = np.array([[float(F(x)) for x in r] for r in d['G']]); M = [np.array([[float(F(x)) for x in r] for r in Mk]) for Mk in d['M']]
w, V = np.linalg.eigh(G); Gh = V @ np.diag(w ** .5) @ V.T; Ghi = V @ np.diag(w ** -.5) @ V.T
A = [Gh @ np.linalg.solve(G, Mk) @ Ghi for Mk in M]; A = [(a + a.T) / 2 for a in A]
def psd_sqrt(a):
    w, V = np.linalg.eigh(a); return V @ np.diag(np.sqrt(np.clip(w, 0, None))) @ V.T
x_star = np.concatenate([psd_sqrt(a).ravel() for a in A])
print(f"value at the explicit extremal: {-ns['f_and_grad'](x_star, 16)[0]:.10f}")
rng = np.random.default_rng(3)
for eps in (1e-3, 1e-2, 5e-2):
    r = minimize(ns['f_and_grad'], x_star + eps * rng.normal(size=x_star.shape), args=(16,), jac=True, method='L-BFGS-B', options={'maxiter': 3000})
    print(f"perturbation {eps:.0e}: local optimisation returns -lambda_min = {-r.fun:.10f}  (proven max 197.568)")
