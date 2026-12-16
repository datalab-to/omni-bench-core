# omni-bench-core

The shared core of the omni benchmarks: tasks, adapters, scorers, runs and the predict-and-grade loop
over them. [omni-parse-bench](https://github.com/datalab-to/omni_parse_bench) and
[omni-extract-bench](https://github.com/datalab-to/omni_extract_bench) are task packages built on
it. Published to PyPI as `omni-bench-core`. User documentation: the README and `OVERVIEW.md`.

## Layout

| Path | What it is |
| --- | --- |
| `omni_bench_core/` | The library: `task`, `adapter`, `scorer`, `benchmark`, `run`, `config`, `data`, `errors`, `progress` |
| `tests/test_core.py` | A whole toy task, with a test of every rule; runs as a plain script |
| `OVERVIEW.md` | The pieces one at a time, with diagrams |

## Setup and checks

```bash
uv venv && . .venv/bin/activate
uv pip install -e ".[hub]"
python tests/test_core.py
```

This is what CI runs on every PR (`test.yml`). The repo has no lockfile and no linter.

## Rules

- Follow the [org guide](https://github.com/datalab-to/.github/blob/main/CONTRIBUTING.md). Write PR
  descriptions with the headings in the PR template.
- Title PRs as Conventional Commits, `<type>(<scope>): <description>`; the guide lists the types.
  Add a scope naming the part of the repo you changed, usually a package or top-level folder
  (`fix(cli): ...`); leave it out only when no single part fits. PRs are squash-merged, so the
  title becomes the commit message.
- Keep each PR to one change. Match the patterns and tests near the code you change, and don't
  reformat unrelated files.
- Run the smallest relevant checks first, and say in the PR which checks you didn't run and why.
- Don't bump the version or edit `CHANGELOG.md` unless a maintainer asks: merging a version bump
  publishes to PyPI. When asked, load the `release` skill.
- omni-parse-bench and omni-extract-bench pin this package to a minor series (`>=0.14,<0.15`).
  Below 1.0, a breaking change bumps the minor version, and they must raise their pins to take it.
  Say in the PR what changes for them.
- When you change a public class, method or rule, update its docstring, `OVERVIEW.md`, the README
  and the test in `tests/test_core.py` to match.
- Don't commit `uv.lock`, API keys, or documents you don't have the rights to share.

## Skills

Skills live in `.agents/skills/`; `.claude/skills` is a link to the same folder.

- `release`: bump the version and write the changelog section.
