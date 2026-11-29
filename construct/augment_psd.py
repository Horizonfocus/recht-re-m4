"""Add R R^T + (diagonally dominant E) PSD proofs to existing certificate files that lack them."""
import json, sys
from fractions import Fraction as F
from psdcert import psd_certificate, check_psd_certificate
for fn in sys.argv[1:]:
    d = json.load(open(fn))
    if 'psd' in d:
        print(f"{fn}: already has PSD proofs"); continue
    if 'Z_reduced' in d:
        names = [f'Z_reduced[{t}]' for t in range(len(d['Z_reduced']))] + [f'Y[{k}]' for k in d['full_blocks']]
    else:
        names = [f'Y[{k}]' for k in range(len(d['Y']))]
    certs = []
    for nm in names:
        key, k = nm[:-1].split('['); M = [[F(x) for x in row] for row in d[key][int(k)]]
        c = psd_certificate(M); assert c is not None and check_psd_certificate(M, c)[0], (fn, nm)
        certs.append(c)
    d['psd_matrices'] = names
    d['psd'] = [{'bits': c['bits'], 'R': [[str(v) for v in row] for row in c['R']]} for c in certs]
    json.dump(d, open(fn, 'w'))
    print(f"{fn}: added {len(certs)} PSD proofs, bits {[c['bits'] for c in certs]}, min slack {float(min(c['slack'] for c in certs)):.2e}")
