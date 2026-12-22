# Repository set-up (claude, 2026-12-21)

Branch: `develop` (created from `main`; not yet pushed)

## Done

- Created `develop` from `main` and committed the unreleased 1.1.0 work to it in groups: package code, metadata,
  replication code.
- Added `.gitignore` (caches, build output, replication output folders, research folders) and untracked the compiled
  caches that were in git (`fronpy/__pycache__`; the files stay on disk).
- Packaging guards: `setup.py` packages only `fronpy` and its subpackages; `MANIFEST.in` limits the source
  distribution; `.gitattributes` keeps the agent files out of GitHub's release archives.
- Agent files: `AGENTS.md`, `CLAUDE.md`, `coordination/`.

## Checked

- The sdist and wheel built from a `git archive` of `develop` contain only the package and the top-level documents.

## Open questions for the owner

- Pushing `develop` publishes the 1.1.0 work, including the methods its code and comments describe.
