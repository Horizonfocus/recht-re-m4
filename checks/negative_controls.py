"""Negative controls: 21 deliberately corrupted copies of the n = 6 and n = 7 certificates must FAIL the
independent checkers (verify/check_independent.py, verify/verify_lower_exact.py).
Run from anywhere:  python3 checks/negative_controls.py   (writes the corrupted files to a temporary directory)."""
import json, subprocess, copy, os, sys, tempfile
from fractions import Fraction as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CERT = lambda f: os.path.join(ROOT, 'certificates', f)
EXT = lambda f: os.path.join(ROOT, 'extremal', f)
CHK = os.path.join(ROOT, 'verify', 'check_independent.py')
LOW = os.path.join(ROOT, 'verify', 'verify_lower_exact.py')
tmp = tempfile.mkdtemp(prefix='negctl_')
results = []


def run(script, obj, name):
    fn = os.path.join(tmp, name + '.json'); json.dump(obj, open(fn, 'w'))
    out = subprocess.run([sys.executable, '-I', script, fn], capture_output=True, text=True).stdout.strip().split('\n')
    verdict = 'VERIFIED' if out and out[-1].startswith('VERIFIED') else 'FAILED'
    caught = [l.split(':')[0] for l in out if l.startswith('(') and 'False' in l.split(';')[0]]
    results.append(verdict == 'FAILED')
    print(f"{name:44s} -> {verdict:8s} {'(correctly rejected; caught by ' + ', '.join(caught) + ')' if verdict == 'FAILED' else '!!! NOT REJECTED !!!'}",
          flush=True)


# ---- n = 6 (9 controls)
up = json.load(open(CERT('cert46_lambda1_le_360.json')))
lo = json.load(open(CERT('cert46_lambda2_le_24696_125_exact.json')))
ex = json.load(open(EXT('extremal46_exact_dim16.json')))
c = copy.deepcopy(up); c['lambda'] = '359999/1000'; run(CHK, c, 'n6_upper_lambda_359.999')
c = copy.deepcopy(up); c['Y'][6][5][9] = str(F(c['Y'][6][5][9]) + F(1, 10**30)); c['Y'][6][9][5] = c['Y'][6][5][9]
run(CHK, c, 'n6_upper_Y6_entry_plus_1e-30')
c = copy.deepcopy(lo); c['lambda'] = str(F(lo['lambda']) - F(1, 10**20)); run(CHK, c, 'n6_tight_lambda2_minus_1e-20')
c = copy.deepcopy(lo); c['Z_reduced'][0][0][0] = str(F(-1, 10**6)); run(CHK, c, 'n6_tight_Z0_diag_negative')
c = copy.deepcopy(lo); q = len(c['basis']); a, b = q - 1, q - 2
c['Y'][0][a][b] = str(F(c['Y'][0][a][b]) + F(1, 10**12)); c['Y'][0][b][a] = c['Y'][0][a][b]
run(CHK, c, 'n6_tight_Y0_long_word_entry')
c = copy.deepcopy(lo); c['psd'][0]['R'][5][2] = str(int(c['psd'][0]['R'][5][2]) + 3 * 2**20); run(CHK, c, 'n6_tight_R_factor_tampered')
c = copy.deepcopy(ex); c['lambda_star'] = str(F(ex['lambda_star']) + F(1, 10**20)); run(LOW, c, 'n6_lower_claim_plus_1e-20')
c = copy.deepcopy(ex); c['M'][0][3][3] = str(F(c['M'][0][3][3]) + F(1, 10**9)); run(LOW, c, 'n6_lower_M0_entry_perturbed')
c = copy.deepcopy(ex); c['G'] = [[str(F(x) / 2) for x in row] for row in ex['G']]; run(LOW, c, 'n6_lower_G_halved_infeasible')
# ---- n = 7 (6 controls for each of the two upper certificates)
for tag, fn in (('n7_sym', 'cert47_lambda1_le_840_sym.json'), ('n7_full', 'cert47_lambda1_le_840_fullsize.json')):
    d = json.load(open(CERT(fn))); q = len(d['basis'])
    c = copy.deepcopy(d); c['lambda'] = '8399999/10000'; run(CHK, c, f'{tag}_lambda_839.9999')
    c = copy.deepcopy(d); c['Y'][7][3][8] = str(F(c['Y'][7][3][8]) + F(1, 10**30)); c['Y'][7][8][3] = c['Y'][7][3][8]
    run(CHK, c, f'{tag}_Y7_entry_plus_1e-30')
    c = copy.deepcopy(d); a, b = q - 1, q - 3
    c['Y'][2][a][b] = str(F(c['Y'][2][a][b]) - F(1, 10**15)); c['Y'][2][b][a] = c['Y'][2][a][b]; run(CHK, c, f'{tag}_Y2_long_word_entry')
    c = copy.deepcopy(d); c['Z_reduced'][4][7][7] = str(-F(1, 10**6)); run(CHK, c, f'{tag}_Z4_diag_negative')
    c = copy.deepcopy(d); c['psd'][7]['R'][10][3] = str(int(c['psd'][7]['R'][10][3]) + 5 * 2**21); run(CHK, c, f'{tag}_R_of_Y7_tampered')
    c = copy.deepcopy(d); c['psd_matrices'] = c['psd_matrices'][:-1]; c['psd'] = c['psd'][:-1]; run(CHK, c, f'{tag}_PSD_proof_of_Y7_missing')
print(f"\n{sum(results)}/{len(results)} corrupted files correctly rejected")
sys.exit(0 if all(results) else 1)
