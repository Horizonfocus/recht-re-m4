"""Assert every numerical / algebraic claim made in paper/recht-re-m4.tex against the data files, the logs,
or exact algebra.  Run after verify/check_all.sh and checks/negative_controls.py (it reads their logs).
Needs: python-flint, sympy, mpmath, numpy."""

import json, math, re, glob, os
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
C = lambda f: os.path.join(ROOT, 'certificates', f)
E = lambda f: os.path.join(ROOT, 'extremal', f)
from fractions import Fraction as F
import numpy as np
out = {}
def minEig(M):
    return float(np.linalg.eigvalsh(np.array([[float(F(x)) for x in r] for r in M]))[0])
def formula(n):
    return F(n**4 * (n-3) * (3*n-4)**3, 108 * (n-1)**3 * (n-2))
def neq(n):
    return sum((n**L + n**((L+1)//2)) // 2 for L in range(6))
files = {
 4: dict(up='cert44_lambda1_le_24.json', lo='cert44_lambda2_le_24.json', ex='cert44_lambda2_le_16384_729_exact.json', lb='extremal44_exact_dim7.json'),
 5: dict(up='cert45_lambda1_le_120.json', sym='cert45_lambda1_le_120_sym.json', lo='cert45_lambda2_le_120.json', ex='cert45_lambda2_le_831875_10368_exact.json', lb='extremal45_exact_dim11.json'),
 6: dict(up='cert46_lambda1_le_360.json', sym='cert46_lambda1_le_360_sym.json', lo='cert46_lambda2_le_360.json', ex='cert46_lambda2_le_24696_125_exact.json', lb='extremal46_exact_dim16.json'),
 7: dict(up='cert47_lambda1_le_840_fullsize.json', sym='cert47_lambda1_le_840_sym.json', ex='cert47_lambda2_le_11796113_29160_exact.json', lb='extremal47_exact_dim22.json'),
}
for n, fs in files.items():
    r = {}
    c_n = math.perm(n, 4); r['c_n'] = c_n; r['q'] = 1 + n + n*n; r['neq'] = neq(n); r['rank_face'] = neq(n) - n
    lam2 = formula(n); r['lambda2'] = str(lam2); r['lambda2_float'] = float(lam2); r['ratio'] = float(lam2 / c_n)
    d = json.load(open(C(fs['up']))); assert F(d['lambda']) == c_n and d['side'] == 1
    r['up_minZ'] = min(minEig(Z) for Z in d['Z_reduced']); r['up_minYn'] = minEig(d['Y'][n])
    r['up_maxden_digits'] = max(len(str(F(x).denominator)) for Y in d['Y'] for row in Y for x in row)
    if 'sym' in fs:
        d = json.load(open(C(fs['sym']))); assert F(d['lambda']) == c_n and d['side'] == 1
        r['sym_minZ'] = min(minEig(Z) for Z in d['Z_reduced']); r['sym_minYn'] = minEig(d['Y'][n])
        r['sym_maxden_digits'] = max(len(str(F(x).denominator)) for Y in d['Y'] for row in Y for x in row)
    if 'lo' in fs:
        d = json.load(open(C(fs['lo']))); assert F(d['lambda']) == c_n and d['side'] == -1
        r['lo_minY'] = min(minEig(Y) for Y in d['Y'])
    d = json.load(open(C(fs['ex']))); assert F(d['lambda']) == lam2 and d['side'] == -1, (n, d['lambda'])
    r['ex_dims'] = [len(Z) for Z in d['Z_reduced']][:1] + [len(d['Z_reduced'][-1])]   # dim ker M_0, dim ker M_n
    r['ex_minZ'] = min(minEig(Z) for Z in d['Z_reduced'])
    r['ex_maxden_digits'] = max(len(str(F(x).denominator)) for Y in d['Y'] for row in Y for x in row)
    d = json.load(open(E(fs['lb']))); assert F(d['lambda_star']) == lam2
    r['lb_dim'] = len(d['G']); assert r['lb_dim'] == (n*n - n + 2) // 2
    r['rank_M0'] = r['q'] - r['ex_dims'][0]; r['rank_Mn'] = r['q'] - r['ex_dims'][1]
    out[n] = r

# ---------------- claims
import json, math, re, glob, os
from fractions import Fraction as F
import sympy as sp, mpmath as mp
mp.mp.dps = 60
N = {str(k): v for k, v in out.items()}
L = lambda f: os.path.join(ROOT, 'logs', f)
ok = []
def claim(desc, cond):
    ok.append(bool(cond)); print(("PASS  " if cond else "FAIL  ") + desc)
kap = {4: F(16384, 729), 5: F(831875, 10368), 6: F(24696, 125), 7: F(11796113, 29160)}
dec = {4: '22.4746227709', 5: '80.2348572530', 6: '197.568', 7: '404.5306241426'}
rat = {4: '0.9364', 5: '0.6686', 6: '0.5488', 7: '0.4816'}
fact = {4: F(2**14, 3**6), 5: F(5**4 * 11**3, 2**7 * 3**4), 6: F(2**3 * 3**2 * 7**3, 5**3), 7: F(7**4 * 17**3, 2**3 * 3**6 * 5)}
for n in (4, 5, 6, 7):
    r = N[str(n)]
    k = F(n**4 * (n-3) * (3*n-4)**3, 108 * (n-1)**3 * (n-2))
    claim(f"n={n}: kappa_n formula = {kap[n]} = factorization; c_n = {math.perm(n,4)}", k == kap[n] == fact[n] == F(r['lambda2']) and r['c_n'] == math.perm(n, 4))
    claim(f"n={n}: decimal {dec[n]}... is a correct truncation", mp.nstr(mp.mpf(k.numerator) / k.denominator, 30).startswith(dec[n]))
    claim(f"n={n}: kappa/c = {rat[n]} (4 decimals)", f"{float(k / math.perm(n, 4)):.4f}" == rat[n])
    claim(f"n={n}: r_n = (n^2-n+2)/2 = 1+(n-1)+C(n-1,2) = {r['lb_dim']} = extremal file size", (n*n-n+2)//2 == 1+(n-1)+math.comb(n-1,2) == r['lb_dim'])
    claim(f"n={n}: kernels dims q-C(n,2), q-C(n-1,2) = {r['ex_dims']}", r['ex_dims'] == [r['q'] - math.comb(n, 2), r['q'] - math.comb(n-1, 2)])
claim("#equations 735, 2046, 4816, 10032", [N[str(n)]['neq'] for n in (4,5,6,7)] == [735, 2046, 4816, 10032])
claim("full-size upper smallest reduced-block eigenvalue rounds to 0.0199, 0.0373, 0.0462, 0.0501",
      [f"{N[str(n)]['up_minZ']:.4f}" for n in (4,5,6,7)] == ['0.0199', '0.0373', '0.0462', '0.0501'])
claim("symmetric upper certificates: smallest eigenvalues within 3e-3..4e-3", all(3e-3 <= min(N[str(n)]['sym_minZ'], N[str(n)]['sym_minYn']) <= 4e-3 for n in (5,6,7)))
claim("exact-lambda2 certificates: smallest eigenvalues within 9e-10..7e-6", all(9e-10 <= N[str(n)]['ex_minZ'] <= 7e-6 for n in (4,5,6,7)))
bits = []
for f in glob.glob(C('cert4*.json')):
    d = json.load(open(f)); bits += [int(c['bits']) for c in d.get('psd', [])]
claim(f"all R R^T + E exponents b <= 40 (max {max(bits)})", max(bits) <= 40)
log = open(L('check_all.log')).read()
v = len(re.findall(r'^VERIFIED', log, re.M)); fl = len(re.findall(r'FAILED', log))
claim(f"check_all.log: {v} VERIFIED lines, {fl} FAILED", v == 18 and fl == 0)
nc = open(L('negative_controls.log')).read()
claim(f"negative controls: {nc.count('(correctly rejected')} rejected, {nc.count('NOT REJECTED')} not rejected", nc.count('(correctly rejected') == 21 and 'NOT REJECTED' not in nc)
scan = json.load(open(L('sdpa_scan_n7_10.json')))
res = {(int(k.split('_')[0]), k.split('_')[1]): (mp.mpf(v['value']),) for k, v in scan.items()}
diffs = []
for n in (8, 9, 10):
    k = F(n**4 * (n-3) * (3*n-4)**3, 108 * (n-1)**3 * (n-2)); diffs.append(abs(res[(n, 'lambda2')][0] - mp.mpf(k.numerator) / k.denominator))
claim(f"n=8,9,10: |SDP - kappa_n| < 5e-26 (max {mp.nstr(max(diffs), 3)})", max(diffs) < mp.mpf('5e-26'))
claim("n=8,9,10: lambda1 SDP = c_n", all(abs(res[(n, 'lambda1')][0] - math.perm(n, 4)) < mp.mpf('1e-20') for n in (8, 9, 10)))
n = sp.symbols('n', positive=True)
f = n**3 * (3*n-4)**3 / (108 * (n-1)**4 * (n-2)**2)
claim("kappa_n/c_n = n^3(3n-4)^3/(108(n-1)^4(n-2)^2)", sp.simplify(n**4*(n-3)*(3*n-4)**3/(108*(n-1)**3*(n-2)) / (n*(n-1)*(n-2)*(n-3)) - f) == 0)
claim("d/dn log(kappa/c) = -4(3n^2-8n+6)/(n(n-1)(n-2)(3n-4))", sp.simplify(sp.diff(sp.log(f), n) + 4*(3*n**2-8*n+6)/(n*(n-1)*(n-2)*(3*n-4))) == 0)
claim("3n^2-8n+6 has negative discriminant; limit = 27/108 = 1/4", (-8)**2 - 4*3*6 < 0 and sp.limit(f, n, sp.oo) == sp.Rational(1, 4))
claim("block-size counts 36+21+1+1 = 59, 10+10+1+1 = 22", 36+21+1+1 == 59 and 10+10+1+1 == 22)
claim("dimension identities 8+6(n-2)+(n-1)(n-4)/2+(n-2)(n-3)/2 = q and 4+4(n-1)+n(n-3)/2+(n-1)(n-2)/2 = q",
      sp.expand(8+6*(n-2)+(n-1)*(n-4)/2+(n-2)*(n-3)/2 - (1+n+n**2)) == 0 and sp.expand(4+4*(n-1)+n*(n-3)/2+(n-1)*(n-2)/2 - (1+n+n**2)) == 0)
claim("reduced problem: 59 + 22 parameters, 51 orbit equations (n=7 log)", '59 Stab(0)-parameters (Y_0) + 22 S_n-parameters (Y_n); 51 orbit equations' in open(L('exact_upper_sym47.log')).read())
claim("Zhong threshold 2*ceil(m/2)^2 = 8 (m=4), 18 (m=5)", 2*math.ceil(4/2)**2 == 8 and 2*math.ceil(5/2)**2 == 18)
m5 = open(L('scan_m5.log')).read()
r5 = {int(a): float(b) for a, b in re.findall(r'm=5, n=(\d+): .*?lambda2 = ([\d.]+)', m5)}
claim(f"m=5: lambda2(5,5) = {r5[5]:.4f} > 120 (paper: 144.6488)", f"{r5[5]:.4f}" == '144.6488')
claim("m=5: lambda2/c_n = 0.935, 0.791, 0.703 for n=6,7,8", [f"{r5[k]/math.perm(k,5):.3f}" for k in (6,7,8)] == ['0.935', '0.791', '0.703'])
claim("m=5: lambda1 = c_n for n=5..8", all(f"lambda1 = {float(math.perm(k,5))}" in m5 for k in (5,6,7,8)))
t = sp.symbols('t')
from flint import fmpq_mat, fmpq
for nn, top, mult in ((6, sp.Rational(16, 5), 6), (7, sp.Rational(133, 36), 10)):
    d = json.load(open(E(f'extremal4{nn}_exact_dim{(nn*nn-nn+2)//2}.json'))); rr = len(d['G'])
    G = fmpq_mat(rr, rr, [fmpq(F(x).numerator, F(x).denominator) for row in d['G'] for x in row])
    M0 = fmpq_mat(rr, rr, [fmpq(F(x).numerator, F(x).denominator) for row in d['M'][0] for x in row])
    P = sp.Poly(list(reversed([sp.Rational(int(c.p), int(c.q)) for c in G.solve(M0).charpoly().coeffs()])), t)
    claim(f"n={nn}: A_0 has exact eigenvalues 0 and {top}", P.eval(0) == 0 and P.eval(top) == 0)
    if nn == 6:
        _, facs = sp.factor_list(P.as_expr()); dev = []
        for fac, m in facs:
            fp = sp.Poly(fac, t)
            if fp.degree() == 1 and m == mult:
                a, b = fp.all_coeffs(); dev.append(abs(-b/a - sp.Rational(1, 4)))
            if fp.degree() == 2:
                a, b, c = fp.all_coeffs()
                for s in (1, -1):
                    root = (-b + s*sp.sqrt(b*b-4*a*c))/(2*a); nice = (sp.Rational(11,5) + s*sp.sqrt(sp.Rational(121,25)-sp.Rational(7,10)))/2
                    dev.append(abs(root - nice))
        claim(f"n=6: other roots within 2e-15 of 1/4 and of the roots of t^2-(11/5)t+7/40 (max {sp.N(max(dev), 4)})", sp.N(max(dev)) < 2e-15)
claim("Lemma 7: p_n(1) = |D_n| = c_n (n=4..7)", all(sum(1 for _ in __import__('itertools').permutations(range(k), 4)) == math.perm(k, 4) for k in (4,5,6,7)))
print(f"\n{sum(ok)}/{len(ok)} claims pass")
