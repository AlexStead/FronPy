# Instructions for AI coding agents (FronPy)

**Agents permitted: Claude Code and OpenAI Codex.**
This file is read by both: Codex reads `AGENTS.md` directly; Claude Code reads it through `CLAUDE.md`. Keep the shared
rules here, in one place.

## The project

FronPy is a Python package for stochastic frontier analysis, with a GUI (`fronpy/gui.py`), the estimation code
(`fronpy/funcs.py`) and replication code for published papers (`fronpy/replication/`). **This repository is public.**

Research that uses FronPy (simulation studies, working notes, unpublished results) lives in a separate private
repository, `FronPy-research`. **Never copy anything from it into this repository**, including into code comments,
the README, the changelog, commit messages, issues or pull requests: describe changes here in terms of the code only.

## Branches and review

- `main`: released, reviewed code. `develop`: reviewed work not yet released.
- Work only on your own branch, `claude/<topic>` or `codex/<topic>`, cut from `develop`, in your own clone
  (`FronPy-claude`, `FronPy-codex`), never in the owner's folder.
- Never commit to `main` or `develop`. Never push, merge, rebase, reset or delete branches without the owner's explicit
  approval in this session. Never discard work (`git reset --hard`, `git clean`, `git checkout -- <file>`).
- Finished work becomes a pull request into `develop`; the other agent reviews it; the owner merges. Releases are a
  pull request from `develop` into `main`, then a tag `vX.Y.Z` (which Zenodo archives).

## Rules for the code

- Keep the user-facing behaviour stable: the cross-sectional syntax of `estimate()`, the GUI's splash screen, the
  hard-coded prediction in `rfrontier`, the FFT code and adaptive quadrature.
- **The replication must never be run automatically**, only when the owner asks, and its outputs must stay identical.
  Any change to `funcs.py` that could alter estimates must be checked against the stored replication results.
- Report problems rather than silently switching methods (no silent fallbacks to another approximation or optimiser).
- No arbitrary-percentage warnings or thresholds; derive any threshold, or explain where it comes from.
- Keep commented-out code: it is the owner's reference material. When rewriting a function, carry it over.
- Do not modify files unrelated to the task. Record user-visible changes in `CHANGELOG.md`.

## Conventions

- British spelling in text, comments, docstrings and messages.
- Encoding UTF-8 without BOM. Line endings in the owner's folder: CRLF for `funcs.py`, `gui.py`, `__init__.py`,
  `setup.py`, `README.md`, `CHANGELOG.md`; LF for `session.py` and `fronpy/replication/*.py`. Git stores them all
  with LF, and a clone on Windows may check them all out with CRLF; either is fine, but do not convert a file's line
  endings as part of an edit (it makes the whole file appear changed).

## Coordination

At the start of every session: `git fetch`; read `coordination/TASKS.md`, `coordination/DECISIONS.md` and the newest
files in `coordination/handovers/` and `coordination/reviews/`, including on the other agent's branches
(`git show origin/<branch>:<path>`). At the end of every session: write a new hand-over file
`coordination/handovers/YYYY-MM-DD-<agent>-<topic>.md` (what changed, tests run with results, open questions, what
needs review); update your own lines in `TASKS.md`; append the owner's decisions to `DECISIONS.md`. Reviews go in
`coordination/reviews/<branch-name>-<reviewer>.md`, findings most severe first, with evidence.
Keep these files about the code: no research results.

## Running things

- Python: the owner's Anaconda (`C:\Users\traads\AppData\Local\anaconda3\python.exe`); set `PYTHONIOENCODING=utf-8`.
- There is no test suite yet (see `TASKS.md`).
- Release check: build the sdist and wheel in a temporary folder outside the repository and list their contents; they
  must contain only `fronpy/` (with its data, icons and replication code) and the top-level documentation files.
