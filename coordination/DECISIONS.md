# Decisions

Append only. Newest last. Each entry: date, decision, who decided, why (if given).

## 2026-12-21

- Branches: `main` (released), `develop` (reviewed, unreleased), agent branches `claude/<topic>` and `codex/<topic>`
  from `develop`, each agent in its own clone; the owner merges. (Owner)
- Research material is kept in a separate private repository, never in this one. (Owner) Why: unpublished research
  must not become public.
- Version 1.1.0 has not been released; the first release from `develop` will be 1.1.0. (Owner)
- The old `local` branch is to be deleted. (Owner)

## 2026-12-22

- The low-level functions' positional arguments (new `alpha`, `groups` in the middle) stay as they are, as documented
  in the CHANGELOG. (Owner)
- `mpmath` stays an undocumented option, out of the GUI: it is for checking accuracy, of little use to users. (Owner)
- Release date of 1.1.0: 2026-12-22. (Owner)
- The GUI offers the optimiser settings (`algorithm`, `tol`, `gradient`). (Owner)
- Unpublished theoretical results stay out of the public repository until published: code comments, the README and
  the CHANGELOG say what the code does, without the derivations. Likewise no simulation results. (Owner)
- 1.1.0 reaches GitHub as a single squash commit onto `main`, so that `develop`'s earlier commits (which contain text
  since removed) are never pushed. (Owner)
- Documentation order: each feature is introduced and explained before any passage that discusses it. (Owner)

## Earlier decisions about the code (recorded retrospectively by Claude)

- No silent fallbacks: when a method fails, report it. No arbitrary-percentage warnings or thresholds. (Owner)
- The fit sequence reports a boundary point when its log-likelihood is at least the best interior fit's; a boundary
  candidate wins when the best interior fit exceeds it by less than the numerical error of the log-likelihoods. (Owner)
- When the FFT grid cannot resolve a trial point, the line search steps back (the objective returns inf). (Owner)
- Replication outputs must stay identical; the replication is never run automatically. (Owner)
