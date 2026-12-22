# Tasks

The owner sets priorities. Agents edit only their own entries (status, branch, hand-over link).
Format: `- [agent / branch] task — status (hand-over file)`

## In progress

- [owner] Release 1.1.0: squash onto `main`, push, tag `v1.1.0` and publish the GitHub release (Zenodo).

## To do

- [unassigned] `noise_scale_from_sd` still calls `t.ppf(0.75)`, which can end the process for tiny degrees of freedom
  (scipy's `stdtrit`); guard it as `_heavy_core` does.
- [unassigned] Optional: a GitHub Actions workflow running the tests with the oldest and newest supported versions.
- [owner] Check the reference log-likelihoods in `tests/reference_values.json` against the paper.
- After the release: start a new `develop` from the released `main` (keep the old one locally as an archive).

## Needs review

## Done

- [claude / claude/release-1.1.0] Release 1.1.0, items 1-8 and the release-date, privacy, optimiser, documentation
  order and estimation-window changes (2026-12-22; handovers/2026-12-22-claude-release-audit.md). Decided: the
  low-level functions' positional arguments stay as they are; `mpmath` stays out of the GUI and undocumented.
- [codex] Release 1.1.0, item 10 review complete, with a follow-up; optional GitHub Actions workflow not added
  (2026-12-22; reviews/claude-release-1.1.0-codex.md)
- [owner] Release 1.1.0, item 9: GUI click-through (2026-12-22).
- [codex / codex/tests] Fast pytest suite: all 24 FFT/quadrature comparisons, six closed-form comparisons, README example, and N-HN/N-EXP reference checks (2026-12-21; handovers/2026-12-21-codex-tests.md)
- [claude] Repository hygiene: `.gitignore`, compiled caches untracked, packaging guards (`setup.py` include filter,
  `MANIFEST.in`, `.gitattributes` export-ignore), agent files (2026-12-21; handovers/2026-12-21-claude-repository-setup.md)
