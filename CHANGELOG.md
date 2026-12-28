# Changelog

## 0.14.4 - 2026-12-28

New:

- `Scorer.summarize` can return `None` for its `headline` key when the headline is not defined for a run
  (for example, when a system cannot produce an output one of its parts grades); the scorer's other numbers
  still stand, and the grade log line prints `none`.

## 0.14.3 - 2026-12-17

New:

- `config.apply` (and `--set`) accepts a leading `+` (`+path=value`) to add or overwrite a leaf key inside
  an existing mapping without touching sibling keys. Every parent segment must still exist and be a mapping,
  and plain `--set path=value` stays strict.
- `adapter.check_served` compares nested dicts recursively when both `server()` and `served` hold a dict at
  the same key, reporting mismatches by dotted path. `Served.stated` now accepts dotted paths with `*` as a
  single-segment wildcard (such as `"sidecars.*.args"`) to allow omitted nested keys.

## 0.14.2 - 2026-12-16

New:

- Batched adapters can override `Adapter.call_all(items, *, state, timeout)` instead of (or alongside)
  `Adapter.call` to run external batch APIs through `Benchmark.predict` and `resume`. Overriding
  `call_all` sets `Adapter.batched` to `True`, keeps scratch metadata under `.batch/` inside the run
  folder, and lets the core apply `account_failure`, `read` (`unread` recovery), and plain-JSON checks
  to each yielded `(row_id, Call | SystemFailed)`.
- `errors.Pending` lets a batched adapter stop predicting cleanly while external batches are still in
  flight, without marking unsettled rows failed and without grading, until a later `resume`.
- `adapter.record` accepts `wall_s=None` and `timeout=None` for batch answers that have no per-row
  wall time or per-row timeout.
- `adapter.check` verifies that an adapter defines `call` or `call_all` matching `batched` before any
  call, and `scorer.check` requires judge adapters to implement `call`.

Fixed:

- `Cost.reported` ignores non-finite floats (`NaN`, `inf`) instead of recording invalid JSON numbers.

## 0.14.1 - 2026-11-09

New:

- A folder dataset can name its version in a one-line `COMMIT` file. `settings.json` records it as
  `dataset_commit`, and a resume refuses a dataset whose commit changed.

Changed:

- A resume also refuses a dataset that recorded a commit but names none now. To resume a run read
  from the Hub from a local copy, write the Hub's commit into the copy's `COMMIT` file.

## 0.14.0 - 2026-11-02

Breaking:

- The summary no longer has `answered` (added in 0.13.0). Every row's numbers and `status` are in
  `scores.jsonl`, which answers that and any other slice.

## 0.13.0 - 2026-11-02

Changed:

- The summary gains `answered`, the summary of the scored rows alone, for diagnosing a system rather
  than ranking it.
- `score_failure` means "no credit" rather than "the worst score".
- A failure's result keys must match a score's; a mismatch is refused when grading starts instead of
  failing later with a `KeyError`.

## 0.12.0 - 2026-10-29

Breaking:

- Every scorer must implement `score_failure(gold)`, the score of a failed row.
- The headline is computed by `summarize` over every row, including failed ones, instead of being
  multiplied by coverage. The scorer's other numbers (per suite, precision, error rates) now count
  failures too.

## 0.11.0 - 2026-10-29

Breaking:

- `config.resolved` takes the scorers instead of a benchmark, so resolving a config no longer needs
  the dataset. `config.write` is unchanged.

## 0.10.1 - 2026-10-28

New:

- `Scorer.zero` and `Scorer.detail_fields`.

## 0.10.0 - 2026-10-26

Breaking:

- Tasks have no options: `Task.options` and `Task.identity` are removed, and `settings.json` names
  the task as a string. Runs made with earlier versions can't be graded or resumed.

## 0.9.1 - 2026-10-23

New:

- `Served.details` records what a served system's server reports about itself (such as vLLM's engine
  config) in the run's `server.json`, launch by launch.

## 0.9.0 - 2026-10-23

Breaking:

- A run folder is named `<label>-<time>-<4 hex>`, so every launch is unique. A resume compares its
  question with the one in `settings.json` and names the keys that differ.

New:

- `adapter.Served` for systems whose answers come from a server you run: the weights, revision,
  software and flags are part of the run's question and are checked against the server before any
  call.
- Options that say where a system runs (such as `base_url`) are recorded but don't change the run's
  question, so the same model run locally or at an endpoint is one run.
- `--set` matches the longest key at each step, so keys containing dots (model IDs) can be set.

## 0.8.1 - 2026-10-21

- Removes a `uv.lock` added by mistake; the library pins no lockfile.

## 0.8.0 - 2026-10-21

Breaking:

- Every launch is a new run; to resume, name the run. Each launch is recorded.

## 0.7.3 - 2026-10-21

- `Benchmark.dataset_name` names the dataset in a run's question, wherever it was read from.

## 0.7.2 - 2026-10-21

- The grade log line shows coverage as a count, to four decimals.

## 0.7.1 - 2026-10-21

- Progress log lines show failed rows and the cost so far, as the live table does.

## 0.7.0 - 2026-10-20

Breaking:

- `Adapter`, `Task` and `Scorer` are abstract base classes, and a scorer returns a `Score` or an
  `Unscored`. Everything written to disk is plain JSON.

## 0.6.1 - 2026-10-20

- Only the core fails a row; a scorer either scores a row or leaves it unscored.

## 0.6.0 - 2026-10-20

Breaking:

- Scorers write the summary through `summarize`, with a headline from 0 to 1 and `headline_is`
  naming what it measures. Suites are removed, and scorers raise native exceptions.

## 0.5.1 - 2026-10-20

- The grade log line shows the headline as the score over the scored rows times coverage.

## 0.5.0 - 2026-10-20

- `--partial` summaries count unfinished rows and name a few of them instead of every ID.

## 0.4.0 - 2026-10-20

Breaking:

- One rule for errors: a row counts as 0 only when code raises `SystemFailed`.

## 0.3.2 - 2026-10-20

- Says when a run resumes, and draws the progress table only once there is something to predict.

## 0.3.1 - 2026-10-20

- A bug report prints its traceback and versions instead of saving a file.

## 0.3.0 - 2026-10-20

- Runs, records and bug reports name the system and its options.

## 0.2.0 - 2026-10-20

- One run is one system answering one exact question.

## 0.1.0 - 2026-10-20

- First release: the shared core of the omni benchmarks.
