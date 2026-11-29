# The Recht–Ré matrix AM–GM inequality for products of four matrices

**Computer-assisted, exactly checkable proofs for n = 4, 5, 6, 7, with the best possible constants.** Together with
a recent theorem of Zhong for n ≥ 8, this settles the case m = 4 of the Recht–Ré conjecture for every n.

📄 Paper (6 pages): [`paper/recht-re-m4.pdf`](paper/recht-re-m4.pdf) · ✅ Verify everything: `sh verify/check_all.sh`

| n | proven sharp bound for p_n = Σ A_{j1}A_{j2}A_{j3}A_{j4} (distinct indices), when ΣA_i ⪯ nI | conjectured bound n!/(n−4)! |
| --- | --- | --- |
| 4 | −(16384/729)·I ⪯ p_4 ⪯ 24·I | 24 |
| 5 | −(831875/10368)·I ⪯ p_5 ⪯ 120·I | 120 |
| 6 | −(24696/125)·I ⪯ p_6 ⪯ 360·I | 360 |
| 7 | −(11796113/29160)·I ⪯ p_7 ⪯ 840·I | 840 |

Every lower constant fits one formula: **κ_n = n⁴(n−3)(3n−4)³ / (108 (n−1)³ (n−2))**. It is proven for n = 4–7
and matches 256-bit computations for n = 8, 9, 10.

---

## In plain words

**The question.** Many machine-learning algorithms go through training data in random order. You can sample
*with replacement* (the same example may come twice in a row) or *without replacement* (shuffle, then go through
everything once). Shuffling usually works better in practice. In 2012, Recht and Ré showed that, for a family of
algorithms, this would follow from an inequality about matrices.

For ordinary numbers the inequality is a classical fact, a cousin of "arithmetic mean ≥ geometric mean". It says
that the average of products of *different* numbers is never larger than the average of *all* products. For
matrices the order of multiplication matters, and the question becomes hard. The inequality has two parameters:
m, how many matrices are multiplied together, and n, how many matrices there are.

**What was known.**
- True for m = 2 and m = 3 (Lai and Lim, 2020).
- False for m = n = 5 (Lai and Lim, 2020).
- True whenever n is large compared with m (Zhong, 2026). For m = 4 that means n ≥ 8.
- For m = 4 and n = 4, 5, 6, 7 it was open.

**What this repository adds.**
- It proves the m = 4 case for n = 4, 5, 6, 7, which closes m = 4 for every n.
- It finds the *exact* best constants. The upper constant is the conjectured one. The lower constant is much
  smaller and follows the formula above.

**How a computer can prove an inequality.** To show something is never negative, write it as a sum of pieces that
are obviously never negative. A school example is x² − 2x + 1 = (x − 1)². For matrices, the "obviously
nonnegative" pieces are products of the form Fᵀ·(positive semidefinite)·F.

A computer searches for such a decomposition; the search is a semidefinite program. The search itself works with
rounded decimals, so we then convert its answer into exact fractions and adjust them until the identity holds
*exactly*. The result is a **certificate**: a file of exact fractions. A short, independent program can check it by
multiplying out polynomials and testing that a few matrices are positive definite. There are no rounding errors,
and you don't need to trust the search code.

**Why the constants cannot be improved.** For the matching direction we give explicit matrices (sizes 7, 11, 16,
22) on which the bound is reached exactly.

**How it was double-checked.**
- Two independent constructions of the hardest certificates.
- A checker that shares no code with the construction.
- 21 deliberately corrupted certificates, which the checker must reject. It rejects all of them.
- Random and adversarial numerical searches, which never beat the bounds.

---

## What exactly is proven

For n ∈ {4, 5, 6, 7} and all PSD matrices A_0,…,A_{n−1} of any size with ΣA_i ⪯ nI (real or complex, even bounded
operators):

    −κ_n · I  ⪯  Σ_{(j1,j2,j3,j4) distinct}  A_{j1} A_{j2} A_{j3} A_{j4}  ⪯  n!/(n−4)! · I .

Both constants are attained: the upper one at A_i = I, the lower one by the explicit matrices in `extremal/`. By
homogeneity this is equivalent to the original norm form of the Recht–Ré inequality (paper, Lemma 1). Combined
with Zhong's Theorem 1.2 for n ≥ 8, the m = 4 inequality holds for every n ≥ 4.

## Check it yourself (about 6 minutes, exact arithmetic only)

    pip install -r verify/requirements.txt       # sympy, python-flint, numpy
    sh verify/check_all.sh                       # expected: 18 VERIFIED, 0 FAILED
    python3 checks/negative_controls.py          # expected: 21/21 corrupted files rejected

Optionally, assert every number quoted in the paper:

    python3 checks/negative_controls.py > logs/negative_controls.log
    python3 checks/check_paper_claims.py         # expected: 43/43 claims pass

**`verify/check_independent.py`** checks each certificate:
1. positive definiteness of every Gram matrix, by Sylvester's criterion;
2. the face relation Y_k = P_k Z_k P_kᵀ;
3. a second, factorization-free PSD proof M = R Rᵀ/4^b + E, with E diagonally dominant;
4. the polynomial identity, by exact noncommutative expansion (SymPy);
5. the identity again, at random rational 3×3 matrices.

**`verify/verify_lower_exact.py`** checks the explicit extremal matrices and computes the attained value exactly.

## Repository layout

| Folder | Content |
| --- | --- |
| `paper/` | The write-up (PDF + LaTeX source) |
| `certificates/` | 14 exact SOS certificates. `cert4n_lambda1_le_*`: upper side. `cert4n_lambda2_le_*_exact`: lower side at the sharp constant. `cert4n_lambda2_le_{24,120,360}`: lower side at the conjectured constant. `_sym`/`_fullsize`: two independent constructions. |
| `extremal/` | 4 files of exact data for the extremal matrices (the lower bounds) |
| `verify/` | The independent checkers and `check_all.sh` |
| `checks/` | Negative controls, falsification searches, check of the paper's numbers |
| `construct/` | How the certificates were found: SDP models, S_n-symmetry reduction, 256-bit SDPA-GMP solves, exact rounding (`exact_upper_sym.py`, `exact_lambda2.py`, `certify47_upper.py`, …). Run scripts from inside this folder; see `construct/requirements.txt`. |
| `logs/` | Logs of all runs, including the 256-bit scans for n = 7–10 and for m = 5 |

## Status and caveats

- The n ≥ 8 part uses Zhong, *When the noncommutative AM-GM inequality holds*, arXiv:2610.04874 (v1, Oct 2026,
  not yet refereed). The results for n = 4–7 here do not depend on it.
- The closed formula for κ_n is **proven only for n = 4–7**. For larger n it is a conjecture, supported by
  numerical values for n = 8, 9, 10.
- **Open: m = 5 with 6 ≤ n ≤ 17.** Zhong covers n ≥ 18 and (5,5) is false. 256-bit SDP values suggest the
  inequality holds for n = 6, 7, 8. The same method applies.

## References

- B. Recht, C. Ré, *Toward a noncommutative arithmetic-geometric mean inequality*, COLT 2012, PMLR 23; arXiv:1202.4184.
- Z. Lai, L.-H. Lim, *Recht–Ré noncommutative arithmetic-geometric mean conjecture is false*, ICML 2020, PMLR 119; arXiv:2006.01510.
- Y. Zhong, *When the noncommutative AM-GM inequality holds*, arXiv:2610.04874 (2026).
- J. W. Helton, I. Klep, S. McCullough, *The convex Positivstellensatz in a free algebra*, Adv. Math. 231 (2012) 516–534.

## How this was made

The problem search, computations, certificates and write-up were produced with Claude (Anthropic). Every claim
rests on the exact data files in this repository, which anyone can check with the programs above.
