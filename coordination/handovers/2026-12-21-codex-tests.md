# Test suite (codex, 2026-12-21)

Branch: `codex/tests` at the commit created for this work

## Done

- Added `pytest.ini`, with slow tests excluded from the default run.
- Added tests comparing FFT and quadrature log-densities for all 24 cross-sectional models, and closed-form log-densities against both methods for the six normal-noise models.
- Added a test for the README electricity cost-frontier example.
- Added direct reference checks for N-HN and N-EXP on `electricity.csv`.
- Updated the task board. No files under `fronpy/` were changed, and no replication main function or output-writing script was run.

## Checked

- `PYTHONIOENCODING=utf-8 C:\Users\traads\AppData\Local\anaconda3\python.exe -m pytest -q` — 32 passed in 11.22 seconds.
- `git diff --check` — no whitespace errors in tracked changes.

Reference values were generated on `develop` at `77633ad` by loading `electricity.csv` with `fronpy.dataset` and making direct calls to `fronpy.estimate(data, model='nhn', cost=True, gradient='numerical')` and the corresponding `model='nexp'` call. The estimates converged; their `lnlikelihood` values were 66.8649065408424 and 67.9608843366703, rounded to eight decimal places in `tests/reference_values.json`. These match the specifications in `fronpy/replication/stead2024_jpa.py`; that module's `main()` was not called. The owner will check the values against the paper before acceptance.

## Unfinished

- None.

## Open questions for the owner

- Please verify the two reference log-likelihoods against the published paper.

## For the other agent / for review

- Please review model coverage and the numerical tolerances in `tests/test_likelihoods.py`, and confirm the reference-value check is suitable as a quick regression test.
