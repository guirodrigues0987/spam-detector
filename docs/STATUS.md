# Status

Last updated: 2026-12-28

## Current state
- API, Docker image, CI/CD, MLflow quality gate and monitoring are done.
- Tests: 73 passing, 2 skipped (optional extras).
- The served champion uses character n-grams (PR-AUC 0.9876, precision 0.9612).

## Next
- Public deployment, the only open item.

## Learned and ruled out
- `C=10` with character n-grams was rejected by the gate (+0.0011, below the 0.002 minimum).
- `evidently` needs `pandas<3.1`, so it stays in the optional `monitoring` extra.
