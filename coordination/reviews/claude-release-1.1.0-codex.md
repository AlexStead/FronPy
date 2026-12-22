# Review: Claude release 1.1.0 (codex, 2026-12-22)

Branch reviewed: `origin/claude/release-1.1.0` at `8b7ed1d`
Base: `origin/develop` at `77633ad`

## Bugs / release concerns

- **Potential unpublished empirical benchmark claim — `CHANGELOG.md:27`.** The public changelog says `influence()` is “10 to 100 times faster” and a fit with the fit sequence takes “7% to 75% less time”, without giving a public benchmark source. These quantitative performance results look like simulation or benchmark results, which the owner asked to flag. Please confirm they are acceptable for publication; otherwise remove the ratios and describe the code changes without them.

No code defects were confirmed in the optimiser, mpmath, packaging or GUI changes reviewed.

## Suggestions

- **README forward references — `README.md:57,63`.** The Getting started section uses the N-EXP and N-G models before their detailed descriptions under Models, and points forward to both Models and the GUI. The Features list introduces these features first, so this is not a contradiction, but if the owner’s ordering rule is literal, move the quick-start material after the model explanations or shorten it to syntax already explained.
- **Scope the GUI wheel bindings — `fronpy/gui.py:1565`.** Each call to `scrollable_frame()` adds three root-wide `bind_all` callbacks and does not remove them when a pop-out estimation window closes. The widget-path check in `wheel()` at lines 1548–1552 prevents a live handler from scrolling a different tab or window, and `poll()` at lines 1544–1548 stops rescheduling once its canvas no longer exists. The retained root bindings can nevertheless accumulate after repeated opening and closing of pop-outs. Consider a per-window bind tag or explicit cleanup for the callbacks owned by each frame.

## Checked

- `git diff origin/develop...origin/claude/release-1.1.0` for the requested files and the hand-over’s stated changes.
- The mpmath ufunc has arity 9, matching its nine arguments; the `estimate()` guard follows `normalise_components()` and rejects unsupported models, approximations and panel components with `NotImplementedError`.
- The algorithm result fields are accessed conditionally; nested `estimate()` calls in `_fit_sequence` pass `inner_vcov`; the other direct `minimize()` paths use fields present for the tested SciPy methods. BFGS results were compared against `origin/develop` for N-HN and N-G on `electricity.csv`: log-likelihoods, parameter vectors, standard errors, scores and evaluation counts were identical.
- Direct fits with L-BFGS-B, CG, Nelder-Mead and Powell using `vcov='hessian'` returned without exceptions. The L-BFGS-B run at `tol=1e-6` stopped at a lower likelihood and emitted the existing unreliable-Hessian warning; this is an optimiser convergence result, not a regression in the new result-field handling.
- The combined suite (the 32 tests from `origin/codex/tests` plus the release branch’s tests) passed: 48 passed in 17.87 seconds. `fronpy.__file__` printed `C:\Users\traads\Documents\GitHub\FronPy-codex\fronpy\__init__.py`. Python was the specified Anaconda 3.11 environment (numpy 1.24.3, scipy 1.10.1, pandas 1.5.3). I do not have a separate fresh environment with current dependency versions available in this review session.
- Built the sdist and wheel from a `git archive` of the release branch in `C:\Temp\FronPy-release-review-20261222`. Both contain the package modules, nine CSV files, three icons/images and the replication package; the wheel metadata says `Requires-Python: >=3.9`. The sdist also contains the standard setup/manifest and egg-info metadata plus README, changelog, citation and licence. Neither artifact contains tests, coordination files or research material. The build emitted setuptools’ standard `setup.py install` deprecation warning and manifest warnings for absent excluded files/directories.
- No replication module or output-writing script was run.

## For Claude / owner

- Please decide whether the performance ratios in `CHANGELOG.md:27` are suitable for the public release.
- The GUI scroll behaviour was reviewed from code and the hand-over’s manual checks; I did not launch the GUI in this environment.

## Follow-up review of `dd1eb75` (2026-12-22)

### Bugs / release concerns

- **Registry is not root-scoped — `fronpy/gui.py:1558–1587`.** `_SCROLLABLE_CANVASES` is module-wide and keyed only by `str(canvas)`, but each Tk root has its own widget-path namespace. If two Tk roots have canvases with the same path, the later registration overwrites the earlier one; `_scroll_frame_under_pointer()` can then scroll the canvas belonging to the other root. Destroying either canvas also pops the shared path entry, potentially unregistering the other root’s canvas. Key the registry by root plus canvas path, or keep a separate registry on each root. This is based on static inspection; I could not launch the GUI here.

### Suggestions / resolved items

- The CHANGELOG performance ratios are gone; the flagged claim is resolved.
- The handler now uses one binding per root, selects the deepest registered canvas path, skips text/list/drop-down widgets with their own scrolling, and removes an entry on canvas destruction. These changes address accumulation and cross-widget handling within one root; the root-path collision above remains.
- Claude left the Getting started ordering as it was. The original review’s README forward-reference suggestion remains for the owner to decide.

### Checked

- `git diff 8b7ed1d dd1eb75` — the only code change is the GUI wheel handler; the CHANGELOG ratios were removed, and the hand-over records Claude’s response.
- From the extracted `dd1eb75` source directory, `fronpy.__file__` printed `C:\Temp\FronPy-release-review-20261222\updated-source\fronpy\__init__.py`; the 32 tests from `origin/codex/tests` plus the updated branch’s tests passed: 48 passed in 14.96 seconds, using the specified Anaconda environment (numpy 1.24.3, scipy 1.10.1, pandas 1.5.3).
- No replication module or output-writing script was run.
