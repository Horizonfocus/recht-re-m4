#!/bin/sh
# Re-verify every certificate and every exact lower-bound file with the independent checkers.
# Run from anywhere; output is also written to logs/check_all.log.  Needs: python3, sympy, python-flint, numpy.
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python3}
{
for f in certificates/*.json; do
  echo "=== $f"; $PY -I verify/check_independent.py "$f"
done
for f in extremal/*.json; do
  echo "=== $f"; $PY -I verify/verify_lower_exact.py "$f"
done
} 2>&1 | tee logs/check_all.log
echo
echo "summary: $(grep -c '^VERIFIED' logs/check_all.log) VERIFIED, $(grep -c 'FAILED' logs/check_all.log) FAILED (expected: 18 VERIFIED, 0 FAILED)"
