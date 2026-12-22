# Release 1.1.0: audit and fixes (claude, 2026-12-22)

Branch: `claude/release-1.1.0` (from `develop` 77633ad)

## Audit (of `develop` 77633ad)

- pyflakes on the whole package: no undefined names; only unused imports/variables and f-strings without
  placeholders.
- A sweep of 43 cases (all six normal-noise models in closed form; covariates in sigma_u and mu; clustering; nhn by
  FFT, adaptive and Gauss-Legendre quadrature and simulation; all six Student's t models by FFT; estimated alpha by FFT
  and Gauss-Legendre; logistic and Cauchy noise; the six deterministic frontiers; N-HN, N-TN (BC92), N-G and T-HN with
  components='VW'; summary, coef_table, natural_scale_parameters, to_latex, to_html, results_table, influence,
  meanefficiency; importing the GUI) in two environments: Anaconda (Python 3.11, numpy 1.24.3, scipy 1.10.1, pandas
  1.5.3) and a fresh environment with the latest versions (numpy 2.4.6, scipy 1.17.1, pandas 3.1.2, formulaic 1.2.2,
  statsmodels 0.15.0, mpmath 1.4.1, matplotlib 3.11.2). Log-likelihoods agree to about 1e-10 (N-TN and T-TN differ
  slightly: their likelihoods increase along a ridge towards the exponential limit). No errors except mpmath, no
  warnings.
- `codex/tests` (32 tests): pass in both environments, about 10 s.
- The GUI offers every model, likelihood method, error-component and standard-error option of `estimate()`, but not
  `algorithm`, `tol` or `gradient` (and not `mpmath`, by the owner's decision).

## Done on this branch

- mpmath: `np.frompyfunc(lndensity, 9, 1)` (was 8, which broke mpmath=True for every model after `alpha` was added).
  `estimate()` raises NotImplementedError unless the model is in `MPMATH_MODELS` (N-G, N-NAK), with the closed form
  and components='VU' (before: a TypeError, or the option silently ignored). `tests/test_mpmath.py` (fails on
  `develop`, passes here). Undocumented, as decided.
- README: deterministic frontier as a boundary point for any noise (HN, EXP, TN); FFT line search stepping back; tie
  rule within numerical error and the alpha = 0 projection; typos; code-block formatting.
- `setup.py`: `python_requires='>=3.9'` (vermin: `importlib.resources.files`, `ast.unparse` need 3.9); numpy>=1.24,
  scipy>=1.10, pandas>=1.5 (tested); `find_namespace_packages` with package_data for `fronpy.data` and `fronpy.misc`
  (removes setuptools' "Package would be ignored" warning). CHANGELOG entry.

## Checked

- Built sdist and wheel (setuptools from pip's isolated build): no warnings about packages; the wheel has the package,
  9 csv files, 3 images and the replication code; metadata Requires-Python >=3.9. Installed in the latest-version
  environment: `dataset()` and the GUI images load.
- `codex/tests` suite against this branch: 32 passed. `tests/test_mpmath.py`: 4 passed. pyflakes clean.
- Estimates are unaffected (the changes touch only mpmath=True and packaging); the replication was not run.

## Second round (owner's answers)

- Release date 2026-12-22 in `CITATION.cff` and the CHANGELOG heading.
- Code comments, README and CHANGELOG trimmed to describe what the code does (DECISIONS.md, 2026-12-22).
- `estimate()`'s `algorithm` option: any algorithm other than BFGS failed (also in 1.0.2), because the result's
  `jac` and `hess_inv` were read unconditionally. Now read only where given (`score` NaN otherwise). The default
  standard errors need BFGS's inverse Hessian (L-BFGS-B's gave standard errors of exactly 1 on `electricity`), so
  other algorithms with `vcov=None` and no `cluster` raise a ValueError naming `vcov='hessian'`. The docstring's FFT
  sentence (fits "reported as failed") updated to the line-search step-back.
- GUI: an "Optimiser" row (algorithm, tolerance, gradient; the gradient disabled for Nelder-Mead and Powell), via
  `optimiser_options()`, which passes only non-default settings, checks the tolerance, and refuses non-BFGS
  algorithms with the default standard errors and any optimiser setting with the deterministic frontier. Shown in
  the options summary and recorded in the Script tab's code. README line 110 updated.
- `tests/test_optimiser_options.py` (9 tests).

Checked: the full suite (codex/tests plus the two new files) passes, 47 tests in each environment; pyflakes clean;
CG, Nelder-Mead and Powell with `vcov='hessian'` reach the BFGS log-likelihood on `electricity` (Nelder-Mead and
Powell short of it at the default tolerance); BFGS results unchanged.

GUI layout: the estimation window is 620x900; with the most rows (Student's t-gamma) the form asks for 1018 pixels
(987 on `develop`, so it already did not fit), and the new row is no wider than the rest (637 against 634).

## Third round: documentation order (owner: each feature explained before it is discussed)

- README reordered (c2e66d6): features overview, installation, getting started, models (normal, other noise),
  standard errors and the optimiser (new paragraph), error components, numerical likelihoods, influence functions,
  starting values and the fit sequence, GUI, replication. Sentences carried over verbatim except the forward
  references removed or redirected (GUI LR-test remarks moved to the GUI section; "see components='U' below" now
  "above"). Checked by a sentence-by-sentence comparison with the previous README.
- CHANGELOG: fit-sequence items grouped under the fit sequence; Changed/Fixed entries that described features new in
  1.1.0 (Student's t log-density, alpha = 0, FFT grid errors and step-back, Nakagami moments, fit-sequence boundary
  rules) folded into Added or the FFT entry. The mpmath sentence in Fixed removed (the option stays undocumented).
- `help(fronpy)` docstring typo; its example output checked against the code.
- Decided: 1.1.0 goes to GitHub as one squash commit onto `main`.

## Fourth round: estimation window (owner: taller, scrolling when made smaller)

- `scrollable_frame()`: the estimation form (pop-out and Estimate tab) is built in a frame on a canvas that fills
  the window and scrolls when the window is shorter than the form (scroll bar shown only then; mouse wheel, except
  over the log and drop-down lists). The pop-out and the main window are sized to fit the form with its most rows
  (`ESTIMATION_EXTRA_ROWS`), capped at the screen height less `SCREEN_MARGIN`. The log's minimum height is now 8
  lines (it still takes up any extra height).
- Checked on a 1440-pixel screen: main window 1000x1042, pop-out 640x966; the form fits for every model; at 600
  pixels high the scroll bar appears and the wheel scrolls the form (and not over the log); at 1000 pixels the view
  (934) is still shorter than the Student's t-gamma form (958), and it still scrolls.

## Fifth round: algorithms other than BFGS in the fit sequence

- The fit sequence's own fits of other models (the base-shape model and the normal-noise frontier) are made by
  estimate() with the user's algorithm and no vcov, so with CG etc. they hit the new default-standard-errors check
  (N-G, N-TN and Student's t models failed). `_fit_sequence` now gives them `vcov='hessian'` for such algorithms
  (`inner_vcov`); with BFGS they are unchanged. Checked on `electricity` (vcov='hessian'): N-G, N-NAK and T-HN (GL,
  estimated alpha) give the BFGS log-likelihood with CG and Nelder-Mead; N-TN stops at slightly different points
  on its ridge. New test `test_other_algorithm_with_fit_sequence`.

## Response to Codex's review (reviews/claude-release-1.1.0-codex.md, on codex/review-release-1.1.0)

- CHANGELOG performance ratios ("10 to 100 times", "7% to 75%"): removed, since their source could not be traced
  to a public benchmark; the entry now says only that `influence()` and the fit sequence are faster. The owner can
  restore them if they come from a public benchmark.
- Mouse-wheel bindings accumulating: fixed. One application-wide handler (`_scroll_frame_under_pointer`, bound once
  per Tk root) scrolls the registered frame containing the widget under the pointer (`_SCROLLABLE_CANVASES`, the
  innermost by path); a frame is unregistered when its canvas is destroyed. Checked: after opening and closing five
  pop-outs, one frame registered and one binding; the wheel scrolls the form, not over the log, and does nothing
  when the form fits.
- Getting started before Models: left as it is (a quick start ahead of the reference sections, after the Features
  overview); for the owner to decide if the ordering rule should be read literally.

## Response to Codex's follow-up review

- Registry not root-scoped: fixed. The registry of scrollable frames is now kept on each Tk root
  (`_scrollable_registry`), and the handler looks up the root of the widget under the pointer. Checked with two
  main windows in one process: both have a canvas at `.!notebook.!frame2.!canvas`, each root has its own entry,
  and the wheel in one leaves the other alone.

## Open questions for the owner

- None at present (the history question is settled by the squash merge).

## Superseded open questions
- The earlier commits on `develop` (and on this branch) contain the text removed in the second round; pushing them
  makes it visible in the public history.

## For review

- Codex: please review this branch (item 10), especially the setup.py change (namespace packages) and the mpmath check.
