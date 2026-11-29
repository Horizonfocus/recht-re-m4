"""Export the exact certificates to portable JSON (rationals as strings)."""
import pickle, json
from ncsos import Structure
S = Structure(4, 4)
basis = [list(w) for w in S.basis]
c = pickle.load(open('certificates44.pkl', 'rb'))
for label, fname in [('conjecture bound 24', 'cert44_lower_24.json'), ('tight, 22.47465', None), ('tight, 22.47463', None)]:
    pass
import rigorous
from fractions import Fraction as F
# re-create the tightest lower-side certificates and the 24 one, export each
for lam, fname in [(F(24), 'cert44_lambda2_le_24.json'), (F(22474625, 1000000), 'cert44_lambda2_le_22.474625.json')]:
    ok, Ys = rigorous.certify(lam, fname)
    assert ok
    json.dump({'m': 4, 'n': 4, 'side': -1, 'lambda': str(lam), 'basis': basis,
               'Y': [[[str(x) for x in row] for row in Y] for Y in Ys],
               'statement': 'lambda*I + sum_{sigma in S_4} X_s1 X_s2 X_s3 X_s4 = sum_k sum_{a,b} Y_k[a,b] w_a^* l_k w_b, l_k = x_k (k<4), l_4 = 4 - sum x_i'},
              open(fname, 'w'))
u = pickle.load(open('certificate44_upper.pkl', 'rb'))
P = u['P']; q = S.q
Z = [[[F(x) for x in r] for r in Zk] for Zk in u['Z']]
def PZPt(Zk):
    return [[sum(P[a][i] * Zk[i][j] * P[b][j] for i in range(q-1) for j in range(q-1) if P[a][i] and P[b][j]) for b in range(q)] for a in range(q)]
Ys = [PZPt(Zk) for Zk in Z] + [[[F(x) for x in r] for r in u['Y4']]]
json.dump({'m': 4, 'n': 4, 'side': +1, 'lambda': '24', 'basis': basis,
           'Y': [[[str(x) for x in row] for row in Y] for Y in Ys],
           'Z_reduced': u['Z'], 'P': P, 'reduced_blocks': [0, 1, 2, 3], 'full_blocks': [4],
           'statement': '24*I - sum_{sigma in S_4} X_s1 X_s2 X_s3 X_s4 = sum_k sum_{a,b} Y_k[a,b] w_a^* l_k w_b; Y_k = P Z_k P^T for k<4'},
          open('cert44_lambda1_le_24.json', 'w'))
print('exported')
