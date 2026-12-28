"""The core on a toy task, offline: copy a text file's text.

    python tests/test_core.py

A row is a text file and its gold `{"text": ...}`; an adapter answers `{"text": ...}`; `Exact` scores whether
the two are equal, with one detail line per differing character.
"""

from __future__ import annotations

import dataclasses
import datetime
import functools
import json
import logging
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, ClassVar

import pyarrow as pa
import pyarrow.parquet as pq

from omni_bench_core import adapter, benchmark, data, errors, scorer, task
from omni_bench_core import run as runs

CALLS: list[str] = []
LOCK = threading.Lock()


@dataclasses.dataclass(frozen=True)
class Doc:
    doc_id: str
    doc_path: Path
    gt_path: Path
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def id(self) -> str:
        return self.doc_id


@dataclasses.dataclass(frozen=True)
class Copying(task.Task):
    def rows(self, dataset, manifest=data.MANIFEST) -> tuple[Doc, ...]:
        _, rs = data.read_manifest(dataset, manifest, columns=(), id="doc_id", inputs=("doc_path",))
        return tuple(Doc(**r) for r in rs)

    def input(self, row: Doc) -> Path:
        if not row.doc_path.exists(): raise FileNotFoundError(row.doc_path)
        return row.doc_path


@dataclasses.dataclass(frozen=True)
class GoldEcho(adapter.Adapter):
    def call(self, x: Path, *, timeout: float) -> adapter.Call:
        with LOCK: CALLS.append(x.stem)
        return adapter.Call(raw=json.loads((x.parent.parent / "gold" / f"{x.stem}.json").read_text()))


@dataclasses.dataclass(frozen=True)
class Copy(adapter.Adapter):
    """Copies the file's text; `upper` shouts it. A file holding "refuse" is refused with a 400, "garble" is
    answered with what `read` can't read, "account" is a 402, and "flaky" is a 503 on its first try."""

    workers: ClassVar[int] = 2
    backoff: ClassVar[tuple[float, ...]] = ()
    upper: bool = False
    temperature: float = 0.0

    def call(self, x: Path, *, timeout: float) -> adapter.Call:
        with LOCK:
            CALLS.append(x.stem)
            first = CALLS.count(x.stem) == 1
        text = x.read_text()
        if "refuse" in text: raise errors.SystemFailed("refused", status=400)
        if "account" in text: raise errors.SystemFailed("out of credits", status=402)
        if "flaky" in text and first: raise errors.SystemFailed("busy", status=503)
        if "garble" in text: return adapter.Call(raw="<garbled>", cost=adapter.Cost(usd=0.5))
        return adapter.Call(raw={"answer": text.upper() if self.upper else text}, cost=adapter.Cost(usd=0.25))

    def read(self, raw: Any, x: Path) -> Any:
        with adapter.reading("the answer"):
            return {"text": raw["answer"]}


@dataclasses.dataclass(frozen=True)
class Exact(scorer.Scorer):
    headline: ClassVar[str] = "exact"

    def gold(self, row: Doc) -> str:
        got = json.loads(row.gt_path.read_text())
        if not isinstance(got.get("text"), str): raise ValueError(f'{row.gt_path} holds {got}, not {{"text": ...}}')
        return got["text"]

    def prediction(self, output: Any) -> str:
        if not (isinstance(output, dict) and isinstance(output.get("text"), str)):
            raise errors.SystemFailed(f"the prediction has no text: {str(output)[:80]}")
        return output["text"]

    def score(self, pred: str, gold: str) -> scorer.Score:
        diffs = [{"at": i, "pred": a, "gold": b} for i, (a, b) in enumerate(zip(pred, gold)) if a != b]
        return scorer.Score({"exact": pred == gold, "length": len(pred)}, diffs or None)

    def score_failure(self, gold: str) -> scorer.Score:
        return scorer.Score({"exact": False, "length": 0})

    def summarize(self, lines):
        exact = sum(x["exact"] for x in lines) / len(lines)
        return {"exact": exact,
                "length": sum(x["length"] for x in lines) / len(lines)}


@dataclasses.dataclass(frozen=True)
class ExactPooled(Exact):
    workers: ClassVar[int] = 2


JUDGED: list[str] = []
SEEN: set[str] = set()   # what the judge has been asked, never cleared, so "flaky" fails once per test run


@dataclasses.dataclass(frozen=True)
class Judge(adapter.Adapter):
    """A judge that agrees when the two texts match, and doesn't answer the first time it sees "flaky"."""

    retries: ClassVar[int] = 0
    strict: bool = True

    def call(self, x: tuple[str, str], *, timeout: float) -> adapter.Call:
        pred, gold = x
        with LOCK:
            JUDGED.append(gold)
            first, _ = gold not in SEEN, SEEN.add(gold)
        if "flaky" in gold and first: raise errors.SystemTimeout("the judge took too long")
        same = pred == gold if self.strict else pred.casefold() == gold.casefold()
        return adapter.Call(raw={"verdict": "yes" if same else "no"}, cost=adapter.Cost(usd=0.01))


@dataclasses.dataclass(frozen=True)
class Agree(Exact):
    headline: ClassVar[str] = "agree"
    cache: ClassVar[bool] = True
    pool: ClassVar[str] = "thread"
    workers: ClassVar[int] = 4
    judge: adapter.Adapter = Judge()

    def score(self, pred: str, gold: str) -> scorer.Score:
        rec = scorer.ask(self.judge, (pred, gold), timeout=5)
        return scorer.Score({"agree": rec["output"]["verdict"] == "yes", "judge_usd": rec["cost"]["usd"]},
                            [rec["output"]])

    def score_failure(self, gold: str) -> scorer.Score:
        return scorer.Score({"agree": False, "judge_usd": 0.0})

    def summarize(self, lines):
        agree = sum(x["agree"] for x in lines) / len(lines)
        return {"agree": agree,
                "judge_usd": sum(x["judge_usd"] for x in lines) / len(lines)}


TEXTS = {"a1": ("letters", "hello"), "a2": ("letters", "world"), "b1": ("numbers", "123"),
         "b2": ("numbers", "456"), "c1": ("other", "refuse me")}


def dataset(root: Path, texts=TEXTS, gold=None) -> Path:
    (root / "docs").mkdir(parents=True)
    (root / "gold").mkdir()
    for i, (_, t) in texts.items():
        (root / "docs" / f"{i}.txt").write_text(t)
        (root / "gold" / f"{i}.json").write_text(json.dumps(gold(t) if gold else {"text": t}))
    cols = {"doc_id": list(texts), "doc_path": [f"docs/{i}.txt" for i in texts],
            "gt_path": [f"gold/{i}.json" for i in texts], "lang": ["en"] * len(texts)}
    pq.write_table(pa.table(cols), root / "manifest.parquet")
    return root


def bench(root: Path, *scorers: scorer.Scorer) -> benchmark.Benchmark:
    return benchmark.Benchmark(Copying(), root, scorers or (Exact(),))


def refused(f, *args, match: str = "", **kwargs) -> str:
    try:
        f(*args, **kwargs)
    except (TypeError, ValueError, OSError) as exc:
        said = "\n".join([str(exc), *getattr(exc, "__notes__", [])])     # the message, then the core's notes
        assert match in said, f"{match!r} not in {said}"
        return said
    raise AssertionError(f"{f.__name__} was not refused")


def test_defaults(tmp: Path) -> None:
    assert (GoldEcho.name, ExactPooled.name, Copying.name) == ("gold_echo", "exact_pooled", "copying")
    rows = bench(dataset(tmp / "d")).rows()
    assert rows[0].extra == {"lang": "en"} and rows[0].doc_path.is_absolute()


def test_gold_echo_scores_one(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    g = b.run(GoldEcho(), tmp / "runs")
    name = g["run"]
    s = g["scorers"]["exact"]
    assert s["headline"] == 1.0 and s["exact"] == 1.0 and s["length"] == 5.0 and s["headline_is"] == "exact", s
    assert list(s)[:8] == ["scorer", "options", "run", "rows", "failed", "coverage", "headline", "headline_is"], s
    assert s["failed"] == {"system": 0, "unusable": 0, "no_answer": 0, "not_scored": 0} and s["coverage"] == 1.0, s
    assert g["cost"] == {"usd": None, "credits": None}
    assert (tmp / "runs" / name / "exact" / "scores.jsonl").exists()
    assert not (tmp / "runs" / name / "exact" / "details").exists()


def test_resume_calls_nothing(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {**TEXTS, "f1": ("other", "flaky")}))
    CALLS.clear()
    name = b.run(Copy(), tmp / "runs")["run"]
    assert CALLS.count("f1") == 2, CALLS          # a 503 is retried within the row
    CALLS.clear()
    said: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda r: said.append(r.getMessage())
    logging.getLogger("omni_bench_core").addHandler(handler)
    logging.getLogger("omni_bench_core").setLevel(logging.INFO)
    try:
        g = b.run(Copy(), tmp / "runs", resume=name)
    finally:
        logging.getLogger("omni_bench_core").removeHandler(handler)
    assert CALLS == [] and g["run"] == name, CALLS
    assert any("all 6 rows done in an earlier run; nothing to predict" in m for m in said), said
    # the log line says the headline, how many rows were scored, and why the rest failed
    assert any("headline 0.8333 (exact); 5/6 scored, failed: 1 system" in m for m in said), said
    s = g["scorers"]["exact"]
    assert s["failed"] == {"system": 1, "unusable": 0, "no_answer": 0, "not_scored": 0} and abs(s["coverage"] - 5 / 6) < 1e-9
    assert abs(s["headline"] - 5 / 6) < 1e-9, s     # a refused row counts as 0
    assert g["cost"]["usd"] == 1.25


def test_each_launch_is_a_new_run_and_resume_continues_only_the_same_question(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    one = b.run(GoldEcho(), tmp / "runs", launch={"by": "me", "commit": "abc"})["run"]
    two = b.run(GoldEcho(), tmp / "runs")["run"]
    assert one != two and one.startswith("gold_echo-") and two.startswith("gold_echo-"), (one, two)
    said = json.loads((tmp / "runs" / one / "settings.json").read_text())
    assert said["launch"] == {"by": "me", "commit": "abc"} and said["started"].endswith("+00:00"), said
    CALLS.clear()
    assert b.run(GoldEcho(), tmp / "runs", resume=one, launch={"by": "you"})["run"] == one and CALLS == []
    # a resumed run keeps its first launch's record
    assert json.loads((tmp / "runs" / one / "settings.json").read_text())["launch"]["by"] == "me"
    refused(b.plan, GoldEcho(), tmp / "runs", sample=2, resume=one, match="it differs in rows")
    refused(b.plan, Copy(), tmp / "runs", resume=one, match="it differs in system, options")
    refused(b.plan, GoldEcho(), tmp / "runs", resume="nope", match="no run nope under")
    refused(b.plan, GoldEcho(), tmp / "runs", resume=f"runs/{one}", match="last part of its folder")
    refused(b.plan, GoldEcho(), tmp / "runs", retry_failed=True, match="name the run with resume")
    refused(b.plan, GoldEcho(), tmp / "runs", launch={"at": object()}, match="launch")


def test_a_choice_of_rows_is_its_own_finished_run(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    g = b.run(GoldEcho(), tmp / "runs", limit=2)
    few = g["run"]
    s = g["scorers"]["exact"]
    assert s["rows"] == 2 and s["headline"] == 1.0 and s["headline_is"] == "exact", s
    g = b.run(GoldEcho(), tmp / "runs")
    every = g["run"]
    assert every != few and g["scorers"]["exact"]["rows"] == 5, (few, every)     # another question, another folder
    assert json.loads((tmp / "runs" / few / "settings.json").read_text())["rows"] == {"limit": 2}
    refused(b.plan, GoldEcho(), tmp / "runs", limit=2, sample=2, match="not both")


def test_failures_and_details(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {**TEXTS, "g1": ("other", "garble")}))
    g = b.run(Copy(upper=True), tmp / "runs")
    name = g["run"]
    folder = tmp / "runs" / name
    lines = {x["id"]: x for x in map(json.loads, (folder / "exact" / "scores.jsonl").read_text().splitlines())}
    assert lines["c1"]["status"] == "failed" and "refused" in lines["c1"]["error"]
    assert lines["g1"]["status"] == "failed" and "Unreadable" in lines["g1"]["error"]
    assert lines["c1"]["cause"] == lines["g1"]["cause"] == "system" and lines["c1"]["exact"] is False
    rec = json.loads((folder / "records" / "g1.json").read_text())
    assert rec["raw"] == "<garbled>" and rec["output"] is None and rec["error"]["type"] == "Unreadable"
    assert lines["a1"]["exact"] is False
    assert len((folder / "exact" / "details" / "a1.jsonl").read_text().splitlines()) == 5
    assert abs(g["scorers"]["exact"]["headline"] - 2 / 4 * 4 / 6) < 1e-9    # digits survive upper()


def test_reread_after_a_fix(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {**TEXTS, "g1": ("other", "garble")}))
    name = b.run(Copy(), tmp / "runs")["run"]

    @dataclasses.dataclass(frozen=True)
    class Fixed(Copy):
        name: ClassVar[str] = "copy"

        def read(self, raw: Any, x: Path) -> Any:
            return {"text": raw} if isinstance(raw, str) else super().read(raw, x)

    CALLS.clear()
    assert b.reread(tmp / "runs" / name, Fixed()) == ["g1"]          # a folder's path and the system
    assert CALLS == []
    assert json.loads((tmp / "runs" / name / "predictions" / "g1.json").read_text()) == {"text": "<garbled>"}
    assert b.reread(runs.Run(tmp / "runs" / name, Fixed())) == []     # a Run with its system; nothing left to fix
    refused(b.reread, tmp / "runs" / name, match="needs the system that made it")


def test_pool_matches_serial(tmp: Path) -> None:
    g = bench(dataset(tmp / "d"), Exact(), ExactPooled()).run(Copy(), tmp / "runs")
    one, two = g["scorers"]["exact"], g["scorers"]["exact_pooled"]
    assert {k: v for k, v in one.items() if k != "scorer"} == {k: v for k, v in two.items() if k != "scorer"}


def test_restore_from_record(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    name = b.run(GoldEcho(), tmp / "runs")["run"]
    (tmp / "runs" / name / "predictions" / "a1.json").unlink()
    CALLS.clear()
    g = b.run(GoldEcho(), tmp / "runs", resume=name)
    assert CALLS == [] and g["scorers"]["exact"]["headline"] == 1.0
    assert (tmp / "runs" / name / "predictions" / "a1.json").exists()


def test_brought_predictions(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    mine = tmp / "mine"
    (mine / "predictions").mkdir(parents=True)
    for i in ("a1", "a2", "b1"):
        (mine / "predictions" / f"{i}.json").write_text(json.dumps({"text": TEXTS[i][1]}))
    refused(b.grade, mine, match="2 rows with no file in")
    s = b.grade(mine, partial=True)["scorers"]["exact"]
    assert s["failed"] == {"system": 0, "unusable": 0, "no_answer": 2, "not_scored": 0} and abs(s["headline"] - 0.6) < 1e-9, s
    assert s["partial"] == {"no_answer": 2, "not_scored": 0, "e.g.": ["b2", "c1"]} and s["coverage"] == 0.6, s
    assert not (mine / "settings.json").exists()       # grading writes only its results into your folder
    stray = tmp / "stray"
    (stray / "predictions").mkdir(parents=True)
    (stray / "predictions" / "zzz.json").write_text("{}")
    refused(b.grade, stray, match="names a row")
    refused(b.grade, tmp / "nowhere", match="no folder")


def test_refused_before_any_call(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", gold=lambda t: {"html": t}))
    CALLS.clear()
    refused(b.run, GoldEcho(), tmp / "runs", match="can't read the gold of row a1")
    assert CALLS == []
    b = bench(dataset(tmp / "ok"))
    refused(adapter.configure, Copy, {"uper": True}, match="did you mean 'upper'")
    refused(adapter.configure, Copy, {"upper": "yes"}, match="takes a bool")
    assert adapter.configure(Copy, {"temperature": 0}) == Copy()
    assert adapter.configure(Exact, {}) == Exact()
    refused(adapter.configure, Exact, {"strict": True}, match="exact has no option 'strict'")
    refused(adapter.configure, Doc, {}, match="an adapter or a scorer")
    q = b.question()
    asks = functools.partial(runs.identity, question=q)
    assert asks(Copy()) == asks(Copy(temperature=0.0)) != asks(Copy(upper=True))
    assert runs.identity(Copy(), q) != runs.identity(Copy(), b.question({"sample": 2}))
    refused(b.plan, [Copy()], tmp / "runs", match="not one adapter instance")
    refused(b.plan, GoldEcho(), tmp / "runs", workers=-1, match="workers is -1")
    refused(benchmark.Benchmark, Copying(), tmp / "ok", (), match="at least one scorer")
    refused(benchmark.Benchmark, Copying(), tmp / "ok", (Exact(), Exact()), match="twice")


def test_forgotten_decorator_is_refused(tmp: Path) -> None:
    class Forgot(Copy):
        mode: str = "balanced"

    class Loose(Exact):
        fold_case: bool = True

    refused(lambda a: a.options(), Forgot(), match="decorate it with @dataclasses.dataclass(frozen=True)")
    refused(adapter.configure, Forgot, {}, match="Forgot declares mode")
    refused(benchmark.Benchmark, Copying(), tmp, (Loose(),), match="Loose declares fold_case")


def test_judge_cached_and_unscored(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {**TEXTS, "f1": ("other", "flaky")}), Agree(), Agree(Judge(strict=False)))
    try:
        b.run(GoldEcho(), tmp / "runs")
    except ValueError as exc:
        assert "1 row not scored" in str(exc) and "f1" in str(exc) and "grade again" in str(exc), exc
    else:
        raise AssertionError("a row the judge didn't answer was graded")
    [name] = [f.name for f in (tmp / "runs").iterdir()]
    strict, loose = (Agree().folder_name, Agree(Judge(strict=False)).folder_name)
    assert strict != loose and strict.startswith("agree-"), (strict, loose)
    JUDGED.clear()
    g = b.grade(tmp / "runs" / name)
    # Note: the first grading stopped at the strict scorer, so grading again asks it the unscored row only,
    # and asks the loose scorer every row for the first time.
    assert JUDGED.count("flaky") == 2 and len(JUDGED) == 7, JUDGED
    assert all(g["scorers"][f]["headline"] == 1.0 for f in (strict, loose)), g
    assert g["scorers"][strict]["options"] == {"judge": {"system": "judge", "strict": True}}
    assert abs(g["scorers"][strict]["judge_usd"] - 0.01) < 1e-9
    JUDGED.clear()
    b.grade(tmp / "runs" / name)
    assert JUDGED == []
    assert (tmp / "runs" / name / strict / "details" / "a1.jsonl").exists()
    refused(benchmark.Benchmark, Copying(), tmp / "d", (Agree(), Agree()), match="twice")


@dataclasses.dataclass(frozen=True)
class AgreeOnPaths(Agree):
    name: ClassVar[str] = "agree"

    def gold(self, row: Doc) -> Path:
        return row.gt_path


def test_cache_keys(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"), Agree())
    name = b.run(GoldEcho(), tmp / "runs")["run"]
    JUDGED.clear()
    (tmp / "d" / "gold" / "a1.json").write_text(json.dumps({"text": "hullo"}))
    s = b.grade(tmp / "runs" / name)["scorers"][Agree().folder_name]
    assert JUDGED == ["hullo"], JUDGED                    # a changed gold is a new key
    assert s["agree"] == 0.8 and s["judge_usd"] == 0.01, s
    fresh = json.loads((tmp / "runs" / name / Agree().folder_name / "scores.jsonl").read_text().splitlines()[0])
    JUDGED.clear()
    b.grade(tmp / "runs" / name)
    kept = json.loads((tmp / "runs" / name / Agree().folder_name / "scores.jsonl").read_text().splitlines()[0])
    assert JUDGED == [] and fresh == kept
    assert Agree()._code() != AgreeOnPaths()._code()      # a change to the code is a new key
    refused(bench(dataset(tmp / "d2"), AgreeOnPaths()).run, GoldEcho(), tmp / "runs2", match="must be JSON")


@dataclasses.dataclass(frozen=True)
class BatchAgree(Agree):
    """A judge asked about every row at once, as a batching judge would be."""

    def score_all(self, rows, preds, golds):
        BATCHES.append([r.id for r in rows])
        return super().score_all(rows, preds, golds)


BATCHES: list[list[str]] = []


def test_score_all_override_is_cached(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"), BatchAgree())
    name = b.run(GoldEcho(), tmp / "runs")["run"]
    assert BATCHES == [["a1", "a2", "b1", "b2", "c1"]], BATCHES
    BATCHES.clear()
    (tmp / "d" / "gold" / "b2.json").write_text(json.dumps({"text": "457"}))
    s = b.grade(tmp / "runs" / name)["scorers"][BatchAgree().folder_name]
    assert BATCHES == [["b2"]] and s["agree"] == 0.8, (BATCHES, s)    # only the row with no kept score


def test_grade_is_not_overridden(tmp: Path) -> None:
    try:
        type("Graded", (Exact,), {"grade": lambda self, run, rows: {}})
    except TypeError as exc:
        assert "override score_all" in str(exc)
    else:
        raise AssertionError("a grade override was not refused")


@dataclasses.dataclass(frozen=True)
class ByLanguage(Exact):
    def row_fields(self, row: Doc) -> dict[str, Any]:
        return {"lang": row.extra["lang"], "pages": 1}

    def summarize(self, lines):
        by: dict[str, int] = {}
        for x in lines: by[x["row"]["lang"]] = by.get(x["row"]["lang"], 0) + 1
        return {**super().summarize(lines), "per_lang": {k: {"n": n} for k, n in by.items()}}


def test_row_fields_and_dry_grading(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"), ByLanguage())
    g = b.run(GoldEcho(), tmp / "runs")
    name = g["run"]
    s = g["scorers"]["by_language"]
    assert s["per_lang"] == {"en": {"n": 5}} and s["headline"] == 1.0, s
    line = json.loads((tmp / "runs" / name / "by_language" / "scores.jsonl").read_text().splitlines()[0])
    assert line["row"] == {"lang": "en", "pages": 1}
    assert Exact().summarize([line])["exact"] == 1.0 and "pages" not in Exact().summarize([line])   # not averaged
    mine = tmp / "mine"
    (mine / "predictions").mkdir(parents=True)
    (mine / "predictions" / "a1.json").write_text(json.dumps({"text": "hello"}))
    s = bench(tmp / "d").grade(mine, partial=True, write=False)["scorers"]["exact"]
    assert s["partial"]["no_answer"] == 4 and abs(s["headline"] - 0.2) < 1e-9, s
    assert sorted(p.name for p in mine.iterdir()) == ["predictions"]       # nothing written


@dataclasses.dataclass(frozen=True)
class Overcounts(Exact):
    def summarize(self, lines):
        return {**super().summarize(lines), "failed": 0}


def test_a_summary_key_the_core_writes_is_refused(tmp: Path) -> None:
    refused(bench(dataset(tmp / "d"), Overcounts()).run, Copy(), tmp / "runs", match="returned ['failed'], which the core")


@dataclasses.dataclass(frozen=True)
class Chars(Exact):
    """The share of gold characters matched, pooled over rows, so a long row weighs more than a short one."""

    headline: ClassVar[str] = "chars"

    def score(self, pred: str, gold: str) -> scorer.Score:
        return scorer.Score({"right": sum(a == b for a, b in zip(pred, gold)), "chars": len(gold)})

    def score_failure(self, gold: str) -> scorer.Score:
        return scorer.Score({"right": 0, "chars": len(gold)}, [{"missed": gold}])

    def detail_fields(self, row: Doc) -> dict[str, Any]:
        return {"lang": row.extra["lang"]}

    def summarize(self, lines):
        return {"chars": sum(x["right"] for x in lines) / sum(x["chars"] for x in lines)}


def test_score_failure_scores_a_failed_row_in_the_scorers_own_units(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"), Chars(), Exact())
    g = b.run(Copy(), tmp / "runs")
    s = g["scorers"]["chars"]
    # c1's 9 characters count as missed, so 16/25, where a failed row as one row's 0 would give 4/5
    assert s["failed"] == {"system": 1, "unusable": 0, "no_answer": 0, "not_scored": 0} and s["coverage"] == 0.8 and abs(s["headline"] - 16 / 25) < 1e-9, s
    assert abs(g["scorers"]["exact"]["headline"] - 0.8) < 1e-9
    lines = {x["id"]: x for x in map(json.loads, (tmp / "runs" / g["run"] / "chars" / "scores.jsonl").open())}
    assert lines["c1"]["status"] == "failed" and lines["c1"]["chars"] == 9 and "refused" in lines["c1"]["error"]
    c1 = json.loads((tmp / "runs" / g["run"] / "chars" / "details" / "c1.jsonl").read_text())
    assert c1 == {"lang": "en", "missed": "refuse me"}, c1                 # detail_fields, on a failed row too
    assert "lang" not in lines["c1"], lines["c1"]                           # and only on details


@dataclasses.dataclass(frozen=True)
class CharsSkipping(Chars):
    """`Chars`, leaving b1 unscored, as a judge that didn't answer would."""

    def score_all(self, rows, preds, golds):
        return [errors.Unscored("skipped") if r.id == "b1" else self.score(p, g)
                for r, p, g in zip(rows, preds, golds, strict=True)]


def test_a_partial_gradings_failed_rows_get_their_failure_details(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"), CharsSkipping())
    mine = tmp / "mine"
    (mine / "predictions").mkdir(parents=True)
    for i in ("a1", "a2", "b1"):
        (mine / "predictions" / f"{i}.json").write_text(json.dumps({"text": TEXTS[i][1]}))
    s = b.grade(mine, partial=True)["scorers"]["chars_skipping"]
    assert (s["failed"]["no_answer"], s["failed"]["not_scored"]) == (2, 1), s
    details = mine / "chars_skipping" / "details"
    assert sorted(p.stem for p in details.iterdir()) == ["b1", "b2", "c1"], "each failed row's, none for a scored one"
    assert json.loads((details / "b1.jsonl").read_text()) == {"lang": "en", "missed": "123"}
    refused(CharsSkipping().grade, runs.Run.at(mine), [], match="no rows to grade")


@dataclasses.dataclass(frozen=True)
class Clashes(Chars):
    def detail_fields(self, row: Doc) -> dict[str, Any]:
        return {"missed": 1}


def test_a_detail_field_that_a_detail_line_holds_is_refused(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"), Clashes())
    refused(b.run, Copy(), tmp / "runs", match="hold ['missed'], which its detail_fields add")


@dataclasses.dataclass(frozen=True)
class ExactInTwos(Exact):
    batch_size: ClassVar[int | None] = 2


@dataclasses.dataclass(frozen=True)
class ExactAtOnce(Exact):
    batch_size: ClassVar[int | None] = None


def test_batches_change_nothing(tmp: Path) -> None:
    g = bench(dataset(tmp / "d"), Exact(), ExactInTwos(), ExactAtOnce()).run(Copy(upper=True), tmp / "runs")
    name = g["run"]
    one, *rest = [{k: v for k, v in s.items() if k != "scorer"} for s in g["scorers"].values()]
    assert all(r == one for r in rest), (one, rest)
    folder = tmp / "runs" / name
    assert sorted(p.name for p in (folder / "exact_in_twos" / "details").iterdir()) == ["a1.jsonl", "a2.jsonl"]


def test_predict_through_another_executor(tmp: Path) -> None:
    import concurrent.futures as cf

    b = bench(dataset(tmp / "d", {**TEXTS, "z1": ("other", "missing")}))
    (tmp / "d" / "docs" / "z1.txt").unlink()
    refused(b.plan, Copy(), tmp / "runs", match="input files that don't exist: 1 row, e.g. z1")
    p = b.plan(Copy(), tmp / "runs", only=list(TEXTS))
    r = p.run
    # Note: processes stand in for a cluster: what is sent must pickle, and only the driver writes files.
    b.predict(p, executor=cf.ProcessPoolExecutor)
    assert sorted(f.stem for f in r.records.iterdir()) == ["a1", "a2", "b1", "b2", "c1"]
    s = b.grade(r)["scorers"]["exact"]
    assert s["rows"] == 5 and s["failed"]["system"] == 1 and abs(s["headline"] - 0.8) < 1e-9, s


@dataclasses.dataclass(frozen=True)
class Billing(adapter.Adapter):
    """Fails "busy" rows with a paid 503 once, then answers; refuses "key" rows with a 401 and "quota" rows
    with a message about credits."""

    backoff: ClassVar[tuple[float, ...]] = ()

    def call(self, x: Path, *, timeout: float) -> adapter.Call:
        text = x.read_text()
        with LOCK:
            CALLS.append(x.stem)
            first = CALLS.count(x.stem) == 1
        if "key" in text: raise errors.SystemFailed("bad key", status=401)
        if "quota" in text: raise errors.SystemFailed("error: insufficient_quota for this org", status=429)
        if "busy" in text and first:
            raise errors.SystemFailed("busy", status=503, sent={"mode": "fast"}, cost=adapter.Cost(usd=0.5))
        if "never" in text:
            raise errors.SystemFailed("bad request", status=400, sent={"mode": "fast"}, cost=adapter.Cost(usd=0.1),
                                     job_id="job-1")
        return adapter.Call(raw={"text": text}, cost=adapter.Cost(usd=0.25), sent={"mode": "fast"})


def test_failed_calls_keep_cost_and_what_was_sent(tmp: Path) -> None:
    for name, text in (("k", "key"), ("q", "quota")):
        (tmp / f"{name}.txt").write_text(text)
        refused_stop = False
        try:
            adapter.predict(Billing(), tmp / f"{name}.txt")
        except PermissionError:
            refused_stop = True
        assert refused_stop, name
    (tmp / "b.txt").write_text("busy")
    rec = adapter.predict(Billing(), tmp / "b.txt")
    assert rec["error"] is None and rec["cost"]["usd"] == 0.75 and rec["cost"]["attempts"] == 2, rec["cost"]
    (tmp / "n.txt").write_text("never")
    rec = adapter.predict(Billing(), tmp / "n.txt")
    assert rec["error"]["status"] == 400 and rec["sent"] == {"mode": "fast"} and rec["cost"]["usd"] == 0.1, rec
    assert rec["job_id"] == "job-1"


def test_dataset_check(tmp: Path) -> None:
    b = benchmark.Benchmark(Copying(), tmp / "d", [Exact()])
    dataset(tmp / "d")
    assert b.check() == {"rows": 5}
    (tmp / "d" / "docs" / "a1.txt").unlink()
    refused(b.check, match="input files that don't exist: 1 row")


def test_old_records_are_not_restored(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    name = b.run(GoldEcho(), tmp / "runs")["run"]
    folder = tmp / "runs" / name
    rec = json.loads((folder / "records" / "a1.json").read_text())
    (folder / "records" / "a1.json").write_text(json.dumps({**{k: v for k, v in rec.items() if k != "output"}, "result": {}}))
    (folder / "predictions" / "a1.json").unlink()
    s = b.grade(folder)["scorers"]["exact"]
    assert s["failed"] == {"system": 0, "unusable": 0, "no_answer": 1, "not_scored": 0}, s     # a record from before the output was kept


def test_reading_marks_the_systems_fault(tmp: Path) -> None:
    try:
        with adapter.reading("the job's status"):
            {}["status"]
    except errors.SystemFailed as exc:
        assert "the job's status" in str(exc)
    else:
        raise AssertionError("a malformed answer was not the system's failure")
    try:
        with adapter.reading("the job's status"):
            raise RuntimeError("a bug of ours")
    except RuntimeError:
        pass


class CopyingTwice(Copying):
    pass


@dataclasses.dataclass(frozen=True)
class CopyingSome(Copying):
    some: bool = True


def test_another_task_is_another_folder_and_a_task_has_no_options(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    other = benchmark.Benchmark(CopyingTwice(), tmp / "d", [Exact()])
    refused(benchmark.Benchmark, CopyingSome(), tmp / "d", [Exact()], match="CopyingSome has fields some")
    assert runs.identity(GoldEcho(), b.question()) != runs.identity(GoldEcho(), other.question())
    name = b.run(GoldEcho(), tmp / "runs")["run"]
    refused(other.grade, tmp / "runs" / name, match="answers task")
    assert json.loads((tmp / "runs" / name / "settings.json").read_text())["task"] == "copying"


def test_failures_can_be_audited(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    g = b.run(Copy(), tmp / "runs")
    name = g["run"]       # c1 ("refuse me") is refused with a 400
    lines = [json.loads(x) for x in (tmp / "runs" / name / "exact" / "scores.jsonl").read_text().splitlines()]
    [failed] = [x for x in lines if x["status"] == "failed"]
    assert failed["id"] == "c1" and "refused" in failed["error"] and g["scorers"]["exact"]["failed"]["system"] == 1
    assert json.loads((tmp / "runs" / name / "records" / "c1.json").read_text())["error"]["status"] == 400


def test_another_dataset_is_another_folder(tmp: Path) -> None:
    one = bench(dataset(tmp / "d1")).run(GoldEcho(), tmp / "runs")["run"]
    two = bench(dataset(tmp / "d2")).run(GoldEcho(), tmp / "runs")["run"]
    assert one != two
    refused(bench(tmp / "d2").grade, tmp / "runs" / one, match="answers dataset")


def test_a_stop_records_nothing_and_grades_nothing(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {**TEXTS, "z9": ("other", "account")}))
    try:
        b.run(Copy(), tmp / "runs", workers=1)
    except PermissionError:
        pass
    else:
        raise AssertionError("an account failure was not raised")
    [folder] = (tmp / "runs").iterdir()
    assert not (folder / "records" / "z9.json").exists() and not (folder / "exact").exists()
    msg = refused(b.grade, folder, match="1 row never predicted, or answered but not yet read: z9")
    assert "run the command that made this run again" in msg and "--partial" in msg, msg
    s = b.grade(folder, partial=True)["scorers"]["exact"]
    assert s["partial"] == {"no_answer": 1, "not_scored": 0, "e.g.": ["z9"]} and s["failed"]["system"] == 1, s


@dataclasses.dataclass(frozen=True)
class Keyed(Copy):
    keys: ClassVar[tuple[str, ...]] = ("OMNI_BENCH_TEST_KEY",)


@dataclasses.dataclass(frozen=True)
class Buggy(Copy):
    def call(self, x: Path, *, timeout: float) -> adapter.Call:
        if x.stem == "b1": return {}["a field the code forgot"]
        return super().call(x, timeout=timeout)


@dataclasses.dataclass(frozen=True)
class Late(Copy):
    """Answers after its budget, ignoring the timeout it is given."""

    def call(self, x: Path, *, timeout: float) -> adapter.Call:
        time.sleep(timeout + 0.2)
        return super().call(x, timeout=timeout)


def test_an_answer_after_the_budget_is_a_timeout(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {"a1": ("letters", "hello")}))
    name = b.run(Late(), tmp / "runs", timeout=0.1)["run"]
    rec = json.loads((tmp / "runs" / name / "records" / "a1.json").read_text())
    assert rec["error"]["type"] == "SystemTimeout" and "past the 0.1 s budget" in rec["error"]["message"], rec
    assert rec["raw"] == {"answer": "hello"} and rec["cost"]["usd"] == 0.25      # paid for, so kept


@dataclasses.dataclass(frozen=True)
class Unserved(Copy):
    """Calls a server of its own that isn't running."""

    def call(self, x: Path, *, timeout: float) -> adapter.Call:
        import socket

        with socket.socket() as sock:
            sock.connect(("127.0.0.1", 9))   # nothing listens on the discard port
        return super().call(x, timeout=timeout)


@dataclasses.dataclass(frozen=True)
class Crashes(Exact):
    def score(self, pred: str, gold: str) -> scorer.Score:
        if gold == "world": return {}["a field the code forgot"]
        return super().score(pred, gold)


def test_a_refused_connection_stops_the_run(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    try:
        b.run(Unserved(), tmp / "runs")
    except ConnectionRefusedError as exc:     # raised as it is, with a note saying what to do
        assert "connection was refused" in exc.__notes__[0] and "start it" in exc.__notes__[0], exc.__notes__
    else:
        raise AssertionError("a refused connection didn't stop the run")
    [folder] = (tmp / "runs").iterdir()
    assert not any((folder / "records").iterdir())


def test_a_selection_of_every_row_is_every_row(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    every = b.plan(GoldEcho(), tmp / "runs").question
    limited = b.plan(GoldEcho(), tmp / "runs", limit=100).question
    sampled = b.plan(GoldEcho(), tmp / "runs", sample=2).question
    assert every == limited != sampled


def test_a_scorer_bug_names_its_row(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"), Crashes())
    try:
        b.run(GoldEcho(), tmp / "runs")
    except KeyError as exc:      # the scorer's own exception, with a note saying where
        assert exc.__notes__ == ["Crashes raised this while scoring a2"], exc.__notes__
    else:
        raise AssertionError("a bug in a scorer was not raised")
    [folder] = (tmp / "runs").iterdir()
    assert not (folder / "crashes" / "summary.json").exists()


@dataclasses.dataclass(frozen=True)
class Polls(Copy):
    """Reads a job id from an answer that hasn't one."""

    def call(self, x: Path, *, timeout: float) -> adapter.Call:
        with adapter.reading("the job id"):
            job = {"status": "queued"}["job_id"]
        return adapter.Call(raw={"answer": job})


def test_a_failure_our_code_read_keeps_its_traceback(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {"a1": ("letters", "hello"), "g1": ("other", "garble" * 2000)}))
    p = b.plan(Polls(), tmp / "runs")
    b.predict(p)
    folder = p.run.folder
    err = json.loads((folder / "records" / "a1.json").read_text())["error"]
    assert err["type"] == "SystemFailed" and "couldn't be read (the job id): KeyError" in err["message"], err
    assert "Traceback" in err["traceback"] and "in call" in err["traceback"], err
    name = b.run(Copy(), tmp / "runs")["run"]
    err = json.loads((tmp / "runs" / name / "records" / "g1.json").read_text())["error"]
    assert err["type"] == "Unreadable" and "in read" in err["traceback"], err      # the reader's own line
    assert len(err["message"]) < errors.CAP + 40


@dataclasses.dataclass(frozen=True)
class MisReads(Copy):
    """Answers like Copy, but its read has a bug on one row."""

    name: ClassVar[str] = "mis_reads"

    def read(self, raw: Any, x: Path) -> Any:
        if raw.get("answer") == "world": return {}["a field the code forgot"]
        return super().read(raw, x)


@dataclasses.dataclass(frozen=True)
class ReadsRight(Copy):
    name: ClassVar[str] = "mis_reads"


@dataclasses.dataclass(frozen=True)
class PredictionBug(Exact):
    def prediction(self, output: Any) -> str:
        return output["txet"]


def test_a_bug_in_read_stops_keeps_the_answer_and_a_rerun_reads_it(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {k: v for k, v in TEXTS.items() if k != "c1"}))
    try:
        b.run(MisReads(), tmp / "runs", workers=1)
    except KeyError as exc:
        [note] = exc.__notes__
        assert "MisReads raised this while reading the answer of a2" in note and "is saved" in note, note
    else:
        raise AssertionError("a bug in read was counted instead of stopping the run")
    [folder] = (tmp / "runs").iterdir()
    rec = json.loads((folder / "records" / "a2.json").read_text())
    assert rec["unread"] and rec["raw"] == {"answer": "world"} and rec["error"] is None, rec
    assert not (folder / "predictions" / "a2.json").exists()
    refused(b.grade, folder, match="3 rows never predicted, or answered but not yet read: a2, b1, b2")
    CALLS.clear()
    g = b.run(ReadsRight(), tmp / "runs", resume=folder.name)     # the fix, then resume: no call for a2
    assert g["run"] == folder.name and "a2" not in CALLS and g["scorers"]["exact"]["headline"] == 1.0, (CALLS, g)


def test_a_bug_in_prediction_stops_grading_and_failures_keep_their_traceback(tmp: Path) -> None:
    name = bench(dataset(tmp / "d")).run(Copy(), tmp / "runs")["run"]
    rec = json.loads((tmp / "runs" / name / "records" / "c1.json").read_text())
    assert rec["error"]["type"] == "SystemFailed" and "in call" in rec["error"]["traceback"], rec["error"]
    try:
        bench(tmp / "d", PredictionBug()).grade(tmp / "runs" / name)
    except KeyError as exc:
        assert exc.__notes__ == ["PredictionBug raised this while reading the prediction of a1"], exc.__notes__
    else:
        raise AssertionError("a bug in prediction() was counted instead of stopping grading")


def test_a_missing_key_is_refused_before_any_call(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    CALLS.clear()
    try:
        b.plan(Keyed(), tmp / "runs")
    except ValueError as exc:
        assert "keyed needs OMNI_BENCH_TEST_KEY" in str(exc) and "export OMNI_BENCH_TEST_KEY=" in str(exc), exc
    else:
        raise AssertionError("a missing key was not refused")
    assert CALLS == [] and not (tmp / "runs").exists()
    (tmp / "a.txt").write_text("hello")
    refused(adapter.predict, Keyed(), tmp / "a.txt", match="keyed needs OMNI_BENCH_TEST_KEY")   # called directly too
    assert CALLS == []


def test_a_bug_stops_the_run_and_prints_its_traceback(tmp: Path) -> None:
    b = bench(dataset(tmp / "d"))
    try:
        b.run(Buggy(), tmp / "runs", workers=1)
    except KeyError as exc:      # raised as it is: the adapter's own exception and traceback
        assert exc.__notes__ == ["Buggy raised this while predicting b1"], exc.__notes__
        assert exc.__traceback__ is not None
    else:
        raise AssertionError("a bug in an adapter was not raised")
    [folder] = (tmp / "runs").iterdir()
    assert not (folder / "records" / "b1.json").exists() and sorted(p.name for p in folder.iterdir()) == [
        "predictions", "records", "settings.json"]


def test_sample_spreads_over_the_manifest(tmp: Path) -> None:
    rows = bench(dataset(tmp / "d")).rows()
    assert [r.id for r in data.select(rows, sample=3)] == ["a1", "a2", "b2"]     # rows 0, 1 and 3 of 5
    assert [r.id for r in data.select(rows, sample=9)] == [r.id for r in rows]


@dataclasses.dataclass(frozen=True)
class NoSummary(scorer.Scorer):
    def gold(self, row):
        return None

    def score_failure(self, gold):
        return scorer.Score({"n": 0})

    def score(self, pred, gold):
        return scorer.Score({"n": 1})


@dataclasses.dataclass(frozen=True)
class NoScoreFailure(scorer.Scorer):
    def gold(self, row):
        return None

    def summarize(self, lines):
        return {"n": 1.0}


@dataclasses.dataclass(frozen=True)
class NoScore(scorer.Scorer):
    headline: ClassVar[str] = "n"

    def gold(self, row):
        return None

    def score_failure(self, gold):
        return scorer.Score({"n": 0})

    def summarize(self, lines):
        return {"n": 1.0}


@dataclasses.dataclass(frozen=True)
class BadResult(Exact):
    def score(self, pred, gold):
        return scorer.Score([pred == gold])


@dataclasses.dataclass(frozen=True)
class BadDetails(Exact):
    def score(self, pred, gold):
        return scorer.Score({"exact": pred == gold, "length": 1}, "a diff")


@dataclasses.dataclass(frozen=True)
class BatchJudge(Exact):
    """Scores rows together, and couldn't score b1: it returns that row's Unscored rather than raising it."""

    def score_all(self, rows, preds, golds):
        return [errors.Unscored("the batch judge skipped it") if r.id == "b1" else self.score(p, g)
                for r, p, g in zip(rows, preds, golds, strict=True)]


@dataclasses.dataclass(frozen=True)
class Headline(Exact):
    value: Any = 2.0

    def summarize(self, lines):
        return {"exact": self.value}


@dataclasses.dataclass(frozen=True)
class NoHeadlineKey(Exact):
    headline: ClassVar[str] = "accuracy"


@dataclasses.dataclass(frozen=True)
class NoHeadline(NoSummary):
    def summarize(self, lines):
        return {"n": 1.0}


@dataclasses.dataclass(frozen=True)
class OffKeys(Exact):
    """A `score_failure` out of step with `score`: it leaves out `length`."""

    def score_failure(self, gold):
        return scorer.Score({"exact": False})


@dataclasses.dataclass(frozen=True)
class WritesHeadline(Exact):
    def summarize(self, lines):
        return {**super().summarize(lines), "headline": 1.0}


@dataclasses.dataclass(frozen=True)
class Errs(Exact):
    def score(self, pred, gold):
        return scorer.Score({"exact": pred == gold, "length": 1, "error": 0.0})


@dataclasses.dataclass(frozen=True)
class Status(Exact):
    status: str = "ok"

    def score(self, pred, gold):
        return scorer.Score({"status": self.status, "exact": pred == gold, "length": 1})


def test_the_scorer_summarizes_the_scored_rows_and_the_core_checks_its_headline(tmp: Path) -> None:
    refused(NoSummary, match="abstract method 'summarize'")             # Python refuses it: summarize is abstract
    refused(NoScoreFailure, match="abstract method 'score_failure'")    # a failed row's score is the scorer's too
    refused(bench, dataset(tmp / "d"), NoScore(), match="NoScore has neither score")
    for value in (2.0, -0.1, True, False, "0.5"):
        refused(bench(tmp / "d", Headline(value)).run, GoldEcho(), tmp / f"runs-{value}", match=f'"exact": {value!r}, its headline')
    # None: the run has no headline (what it is built from isn't defined for it); the summary says so, and the log too
    said: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: said.append(record.getMessage())
    logging.getLogger("omni_bench_core").addHandler(handler)
    logging.getLogger("omni_bench_core").setLevel(logging.INFO)
    try:
        g = bench(tmp / "d", Headline(None)).run(GoldEcho(), tmp / "runs-null-headline")
    finally:
        logging.getLogger("omni_bench_core").removeHandler(handler)
    [name], s = list(g["scorers"].keys()), next(iter(g["scorers"].values()))
    assert s["headline"] is None and s["exact"] is None and s["headline_is"] == "exact", g
    disk = json.loads((tmp / "runs-null-headline" / g["run"] / name / "summary.json").read_text())
    assert disk["headline"] is None and disk["exact"] is None, disk
    assert any("headline none (exact)" in m for m in said), said
    partial_mine = tmp / "partial-null-headline"
    (partial_mine / "predictions").mkdir(parents=True)
    (partial_mine / "predictions" / "a1.json").write_text(json.dumps({"text": TEXTS["a1"][1]}))
    partial_said: list[str] = []
    partial_handler = logging.Handler()
    partial_handler.emit = lambda record: partial_said.append(record.getMessage())
    logging.getLogger("omni_bench_core").addHandler(partial_handler)
    logging.getLogger("omni_bench_core").setLevel(logging.INFO)
    try:
        pg = bench(tmp / "d", Headline(None)).grade(partial_mine, partial=True)
    finally:
        logging.getLogger("omni_bench_core").removeHandler(partial_handler)
    ps = next(iter(pg["scorers"].values()))
    assert ps["headline"] is None and ps["exact"] is None and ps["partial"]["no_answer"] > 0, pg
    assert any("headline none (exact)" in m and "PARTIAL:" in m for m in partial_said), partial_said
    refused(bench(tmp / "d", NoHeadlineKey()).run, GoldEcho(), tmp / "runs-nokey", match='headline is "accuracy", but')
    refused(bench, tmp / "d", NoHeadline(), match="NoHeadline has no headline")
    refused(bench(tmp / "d", OffKeys()).run, Copy(), tmp / "runs-offkeys", match="gave row c1 the keys ['exact'], where")
    refused(bench(tmp / "d", WritesHeadline()).run, GoldEcho(), tmp / "runs-writes", match="returned ['headline'], which the core")
    for status in ("ok", "failed"):     # a result can't say its own status: only the core fails a row
        refused(bench(tmp / "d", Status(status)).run, GoldEcho(), tmp / f"runs-{status}", match="holds ['status']")
    # nor a key a failed line keeps for its cause, which summarize would never get
    refused(bench(tmp / "d", Errs()).run, GoldEcho(), tmp / "runs-errs", match="holds ['error']")
    for bad in (BadResult(), BadDetails()):    # what a Score holds is checked as each row is scored
        refused(bench(tmp / "d", bad).run, GoldEcho(), tmp / f"runs-{bad.name}", match=f"{type(bad).__name__} scored row")
    msg = refused(bench(tmp / "d", BatchJudge()).run, GoldEcho(), tmp / "runs-batch", match="1 row not scored")
    assert "the batch judge skipped it" in msg and "b1" in msg, msg
    s = bench(tmp / "d", BatchJudge()).grade(next((tmp / "runs-batch").iterdir()), partial=True)["scorers"]["batch_judge"]
    assert s["failed"]["not_scored"] == 1 and s["partial"]["not_scored"] == 1 and s["headline"] == 0.8, s
    every = dataset(tmp / "refused", {"r1": ("", "refuse 1"), "r2": ("", "refuse 2")})
    s = bench(every).run(Copy(), tmp / "runs-none")["scorers"]["exact"]
    assert s["headline"] == 0.0 and s["coverage"] == 0.0 and s["failed"]["system"] == 2, s   # every row failed


@dataclasses.dataclass(frozen=True)
class WithClient(Copy):
    client: Any = dataclasses.field(default_factory=object)    # an object, not plain data


@dataclasses.dataclass(frozen=True)
class ReadsAnObject(Copy):
    def read(self, raw: Any, x: Path) -> Any:
        return {"text": raw["answer"], "at": datetime.datetime(2026, 1, 1)} if raw["answer"] == "world" \
            else super().read(raw, x)


@dataclasses.dataclass(frozen=True)
class NanScore(Exact):
    def score(self, pred, gold):
        return scorer.Score({"exact": pred == gold, "length": float("nan")})


@dataclasses.dataclass(frozen=True)
class ObjectSummary(Exact):
    def summarize(self, lines):
        return {**super().summarize(lines), "when": datetime.date(2026, 1, 1)}


def test_everything_written_is_plain_json(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {k: v for k, v in TEXTS.items() if k != "c1"}))
    refused(b.plan, WithClient(), tmp / "runs", match="WithClient's options isn't plain JSON")
    try:
        b.run(ReadsAnObject(), tmp / "runs", workers=1)
    except TypeError as exc:       # a bug in read: raised, and the paid answer kept unread
        assert "ReadsAnObject.read's output isn't plain JSON" in str(exc), exc
    else:
        raise AssertionError("an output that isn't plain JSON was written")
    [folder] = (tmp / "runs").iterdir()
    assert json.loads((folder / "records" / "a2.json").read_text())["unread"]
    name = b.run(GoldEcho(), tmp / "runs")["run"]
    refused(bench(tmp / "d", NanScore()).grade, tmp / "runs" / name, match="NanScore's result for row a1 isn't plain")
    refused(bench(tmp / "d", ObjectSummary()).grade, tmp / "runs" / name, match="summarize's summary isn't plain JSON")


def test_progress_lines_say_failed_and_cost(tmp: Path) -> None:
    said: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda r: said.append(r.getMessage())
    logging.getLogger("omni_bench_core").addHandler(handler)
    logging.getLogger("omni_bench_core").setLevel(logging.INFO)
    try:
        bench(dataset(tmp / "d")).run(Copy(), tmp / "runs", workers=1)     # not a terminal: one line per answer
    finally:
        logging.getLogger("omni_bench_core").removeHandler(handler)
    last = [m for m in said if " 5/5 " in m]
    assert last and last[0].endswith("; 1 failed, $1.00"), said     # c1 is refused; four answers at $0.25


def test_a_dataset_name_makes_one_question_wherever_the_data_is_read(tmp: Path) -> None:
    here, there = dataset(tmp / "here"), dataset(tmp / "there")      # one dataset, read from two places
    named = [benchmark.Benchmark(Copying(), d, [Exact()], dataset_name="texts") for d in (here, there)]
    assert named[0].question() == named[1].question()
    assert named[0].question()["dataset"] == "texts"
    assert bench(here).question()["dataset"] != bench(there).question()["dataset"]     # without it, the address
    refused(benchmark.Benchmark, Copying(), here, [Exact()], dataset_name=" ", match="dataset_name is ' '")



@dataclasses.dataclass(frozen=True)
class Inner:
    a: int = 1


@dataclasses.dataclass(frozen=True)
class Stops(Copy):
    name: ClassVar[str] = "stops"
    stops: tuple[str, ...] = ("x",)


@dataclasses.dataclass(frozen=True)
class Nested(Copy):
    name: ClassVar[str] = "nested"
    inner: Inner = dataclasses.field(default_factory=Inner)


def test_options_from_a_config_are_the_types_the_adapter_takes(tmp: Path) -> None:
    """A config's list is a tuple option's tuple, so the adapter is the one its class describes; a nested dataclass
    option, which a config can't say, is refused."""
    assert adapter.configure(Stops, {"stops": ["a", "b"]}) == Stops(stops=("a", "b"))
    refused(adapter.configure, Nested, {"inner": {"a": 2}}, match="option inner is a Inner, a dataclass")


SERVER: dict[str, Any] = {}   # what ServedCopy's server says it serves


@dataclasses.dataclass(frozen=True)
class ServedCopy(adapter.Served):
    """Copies the file's text, as a model served by us would answer; its server says it serves `SERVER`."""

    name: ClassVar[str] = "served_copy"
    stated: ClassVar[tuple[str, ...]] = ("args",)

    def call(self, x: Path, *, timeout: float) -> adapter.Call:
        return adapter.Call(raw={"answer": x.read_text()})

    def read(self, raw: Any, x: Path) -> Any:
        with adapter.reading("the answer"):
            return {"text": raw["answer"]}

    def server(self, *, timeout: float) -> dict[str, Any]:
        if not SERVER: raise ConnectionRefusedError("nothing listens")
        return dict(SERVER)

    def details(self, *, timeout: float) -> dict[str, Any]:
        return {"engine": {"max_model_len": 8192, "dtype": "bfloat16"}}


def test_how_a_model_is_served_is_part_of_the_question_and_checked_before_any_call(tmp: Path) -> None:
    """Two servings of one model are two runs; a server that serves something other than `served` says is refused
    before any call, as is one that isn't running; `served` is required."""
    b = bench(dataset(tmp / "d"))
    one = {"weights": "org/m", "revision": "a" * 40, "vllm": "0.20.1", "args": ["--max-model-len 8192"]}
    SERVER.update(weights="org/m", revision="a" * 40, vllm="0.20.1")
    p = b.plan(ServedCopy(base_url="http://a", served=one), tmp / "runs")
    q = b.question()
    assert runs.identity(ServedCopy(base_url="http://a", served=one), q) != runs.identity(
        ServedCopy(base_url="http://a", served={**one, "args": ["--max-model-len 4096"]}), q)
    assert runs.identity(ServedCopy(base_url="http://a", served=one), q) == runs.identity(
        ServedCopy(base_url="http://b", served=one), q)
    b.predict(p)
    assert b.grade(p.run)["scorers"]["exact"]["headline"] == 1.0
    said = json.loads((p.run.folder / "settings.json").read_text())
    assert said["options"]["served"] == one and "base_url" not in said["options"], said
    assert said["located"] == {"base_url": "http://a"}, said
    # where the server is isn't the question: the same model at another address resumes the same run, and says so
    elsewhere = ServedCopy(base_url="http://b", served=one)
    assert b.plan(elsewhere, tmp / "runs", resume=p.run.name).run.folder == p.run.folder
    b.predict(b.plan(elsewhere, tmp / "runs", resume=p.run.name))
    assert json.loads((p.run.folder / "settings.json").read_text())["located"] == {"base_url": "http://b"}
    # what answered is kept a launch at a time: where the server was, what it is, and what else it says
    launches = json.loads((p.run.folder / "server.json").read_text())["launches"]
    assert [x["located"] for x in launches] == [{"base_url": "http://a"}, {"base_url": "http://b"}], launches
    assert launches[0]["server"] == {"weights": "org/m", "revision": "a" * 40, "vllm": "0.20.1"}, launches
    assert launches[0]["details"] == {"engine": {"max_model_len": 8192, "dtype": "bfloat16"}} and launches[0]["started"]
    vendor = b.plan(Copy(), tmp / "runs")
    b.predict(vendor)
    assert not (vendor.run.folder / "server.json").exists(), "a system we don't serve has no server.json"
    SERVER.update(revision="b" * 40)
    refused(b.plan, ServedCopy(base_url="http://a", served={**one, "revision": "b" * 40}), tmp / "runs", resume=p.run.name,
            match="answers another question")
    said = refused(b.plan, ServedCopy(base_url="http://a", served=one), tmp / "runs", match="serves something other than its served says")
    assert f"revision is {'b' * 40!r} there and {'a' * 40!r} in served" in said, said
    SERVER.update(revision="a" * 40, quantization="fp8")
    refused(b.plan, ServedCopy(base_url="http://a", served=one), tmp / "runs", match="quantization is 'fp8' there and '(not given)'")
    SERVER.pop("quantization")
    refused(b.plan, ServedCopy(base_url="http://a", served={**one, "revison": "a" * 40}), tmp / "runs", match="says revison, which its server")
    SERVER.clear()
    try:
        b.plan(ServedCopy(base_url="http://a", served=one), tmp / "runs")
        raise AssertionError("a server that isn't running was not refused")
    except ConnectionRefusedError as exc:
        assert "couldn't ask its server what it serves" in exc.__notes__[0], exc.__notes__
    refused(adapter.configure, ServedCopy, {"base_url": "http://a"}, match="needs its served")


def test_a_config_is_one_run_written_out_and_its_run_keeps_it_whole(tmp: Path) -> None:
    import os

    import yaml

    from omni_bench_core import config

    def make(name, opts):
        if name != "copy": raise ValueError(f"no system {name!r}; the systems are copy")
        return adapter.configure(Copy, opts)

    good = {"dataset": str(dataset(tmp / "d")), "manifest": "manifest.parquet", "scorers": {"exact": {}},
            "rows": {"sample": 0, "limit": 2, "only": None}, "timeout": 60.0, "workers": 1, "system": {"copy": {}}}
    (path := tmp / "c.yaml").write_text(yaml.safe_dump(good))
    c = config.load(path, ["rows.limit=3"])
    b, s = config.benchmark(c, Copying(), {"exact": Exact}), config.system(c, make)
    p = config.plan(c, b, s, tmp / "runs")
    assert len(p.rows) == 3 and p.timeout == 60.0 and p.workers == 1
    b.predict(p)
    # the run keeps its config resolved, and loading it again asks the same question
    kept = config.load(config.write(c, b, s, p.run.folder))
    assert kept.rows.limit == 3 and kept.system == {"copy": s.options()} and kept.scorers == {"exact": Exact().options()}
    assert config.plan(kept, b, s, tmp / "runs", resume=p.run.name).run.folder == p.run.folder
    # a dataset folder is kept as its full path, so the config reads the same folder from anywhere
    rel = config.parse({**good, "dataset": os.path.relpath(good["dataset"])}, "rel")
    assert config.resolved(rel, b.scorers, s)["dataset"] == str(Path(good["dataset"]).resolve())
    # resolving reads no dataset: a config whose dataset isn't here resolves as one whose is, its scorers checked
    gone = config.parse({**good, "dataset": str(tmp / "not-here")}, "gone")
    assert config.resolved(gone, config.scorers(gone, {"exact": Exact}), s)["scorers"] == {"exact": Exact().options()}
    refused(config.resolved, gone, [Exact(), Exact()], s, match="name one results folder twice")
    # a template writes every option of the system, at its defaults
    t = config.template(make, "copy", dataset="d", manifest="manifest.parquet", scorers={"exact": {}}, timeout=60)
    assert config.parse(t, "t").system == {"copy": Copy().options()}
    for bad, sets, match in (
        ({k: v for k, v in good.items() if k != "rows"}, [], "rows: missing"),
        ({**good, "benchmark": "x"}, [], "benchmark: not a key a config has"),
        ({**good, "timeout": 0}, [], "timeout: Input should be greater than 0; it is 0"),
        ({**good, "system": {"a": {}, "b": {}}}, [], "system is one system"),
        (good, ["rows.limt=3"], "did you mean rows.limit"),
        (good, ["rows.limit"], "write path=value"),
    ):
        path.write_text(yaml.safe_dump(bad))
        refused(config.load, path, sets, match=match)
    refused(config.scorers, config.parse({**good, "scorers": {"nope": {}}}, "x"), {"exact": Exact}, match="no scorer 'nope'")
    refused(config.system, config.parse({**good, "system": {"nope": {}}}, "x"), make, match="no system 'nope'")
    refused(config.apply, {"system": {"m": {True: 1}}}, ["system.m.on=2"], match="system.m has True")
    refused(config.apply, {"system": {"m.x": {"v": 1}, "m": {"x": {"v": 2}}}}, ["system.m.x.v=5"], match="could be read as")
    refused(config.apply, {"scorers": {"e": [{"x": 1}]}}, ["scorers.e.0.x=2"], match="scorers.e is a list")
    refused(config.parse, {**good, "scorers": {"exact": 5}}, "x", match="scorers.exact is 5; give its options")
    refused(config.parse, {**good, "rows": {**good["rows"], "only": [83]}}, "x", match="quote it")
    dotted = {"system": {"org/model-1.5": {"x": {"y": 1}}}}
    assert config.apply(dotted, ["system.org/model-1.5.x.y=2"]) == {"system": {"org/model-1.5": {"x": {"y": 2}}}}


def test_a_plus_set_adds_or_updates_a_leaf_key_in_an_existing_mapping(tmp: Path) -> None:
    """`+path=value` inserts or overwrites a leaf key inside an existing dict without touching sibling keys, while
    still refusing missing or non-dict parents, typos, ambiguous paths and new dotted leaf keys."""
    import yaml

    from omni_bench_core import config

    base = {
        "rows": {"sample": 0, "limit": 2, "only": None},
        "list_val": [1, 2],
        "system": {
            "worker-parse": {
                "served": {"settings": {"EXISTING": "keep"}, "empty": {}},
                "count": 3,
                "flag": True,
                "label": "hi",
            },
        },
    }
    # adds a leaf key inside an existing mapping without touching siblings or mutating input
    got = config.apply(base, [
        "+system.worker-parse.served.settings.CHANDRA_SERVER_URL=https://example.com/v1",
        "+system.worker-parse.served.empty.TIMEOUT=30",
        "+system.worker-parse.served.empty.ENABLED=true",
        "+system.worker-parse.served.empty.EMPTY=",
        "+system.worker-parse.served.empty.TAGS=[a, b]",
    ])
    assert got["system"]["worker-parse"]["served"]["settings"] == {
        "EXISTING": "keep",
        "CHANDRA_SERVER_URL": "https://example.com/v1",
    }
    assert got["system"]["worker-parse"]["served"]["empty"] == {
        "TIMEOUT": 30,
        "ENABLED": True,
        "EMPTY": "",
        "TAGS": ["a", "b"],
    }
    assert "CHANDRA_SERVER_URL" not in base["system"]["worker-parse"]["served"]["settings"]
    # updates an existing leaf key with + without wiping siblings
    upd = config.apply(got, ["+system.worker-parse.served.settings.EXISTING=changed"])
    assert upd["system"]["worker-parse"]["served"]["settings"] == {
        "EXISTING": "changed",
        "CHANDRA_SERVER_URL": "https://example.com/v1",
    }
    # sequential + can create a mapping and then add a leaf inside it
    seq = config.apply(base, ["+system.worker-parse.served.empty.sub={}", "+system.worker-parse.served.empty.sub.k=1"])
    assert seq["system"]["worker-parse"]["served"]["empty"] == {"sub": {"k": 1}}
    # works when a parent key contains a dot
    dotted = {"system": {"org/model-1.5": {"settings": {"A": 1}}}}
    assert config.apply(dotted, ["+system.org/model-1.5.settings.B=2"]) == {
        "system": {"org/model-1.5": {"settings": {"A": 1, "B": 2}}}
    }
    # + cannot add a brand-new leaf key that itself contains a dot
    refused(config.apply, dotted, ["+system.org/model-1.5.settings.org/x-1.5=2"],
            match="the config has no system.org/model-1.5.settings.org/x-1")
    # + on an ambiguous dotted path still raises "could be read as"
    ambig = {"system": {"m.x": {"v": {}}, "m": {"x": {"v": {}}}}}
    refused(config.apply, ambig, ["+system.m.x.v.new=5"], match="could be read as")
    # plain --set (without +) stays strict
    refused(config.apply, base, ["system.worker-parse.served.settings.NEW=1"], match="the config has no")
    # typos in parent segments still raise the "did you mean" ValueError
    refused(config.apply, base, ["+system.worker-parse.servd.settings.NEW=1"],
            match="did you mean system.worker-parse.served")
    refused(config.apply, base, ["+system.worker-parse.served.setings.NEW=1"],
            match="did you mean system.worker-parse.served.settings")
    # missing intermediate parent segment (not just the final leaf) is refused
    refused(config.apply, base, ["+system.worker-parse.served.missing.leaf=1"],
            match="the config has no system.worker-parse.served.missing")
    # + on a list or non-dict parent is refused with a clear ValueError naming the fix
    refused(config.apply, base, ["+list_val.0=9"], match="list_val is a list")
    refused(config.apply, base, ["+list_val.x=9"], match="list_val is a list")
    said = refused(config.apply, base, ["+system.worker-parse.count.x=1"], match="is not a mapping")
    assert "without '+'" in said, said
    refused(config.apply, base, ["+system.worker-parse.flag.x=1"], match="is not a mapping")
    refused(config.apply, base, ["+system.worker-parse.label.x=1"], match="is not a mapping")
    refused(config.apply, base, ["+rows.only.x=1"], match="is not a mapping")
    # malformed + forms are refused
    refused(config.apply, base, ["+=1"], match="write path=value")
    refused(config.apply, base, ["++rows.limit=1"], match="write path=value")
    refused(config.apply, base, ["+rows.limit"], match="write path=value")
    refused(config.apply, base, ["+system.worker-parse.served.settings.=1"], match="empty key")
    # works end-to-end through config.load; an unknown top-level +key passes apply and is refused by Config
    assert config.apply(base, ["+newtop=1"])["newtop"] == 1
    full = {"dataset": str(dataset(tmp / "d-plus")), "manifest": "manifest.parquet", "scorers": {"exact": {}},
            "rows": {"sample": 0, "limit": 0, "only": None}, "timeout": 60.0, "workers": 1,
            "system": {"served_copy": {"base_url": "http://a", "served": {"settings": {"A": "1"}}}}}
    (path := tmp / "plus.yaml").write_text(yaml.safe_dump(full))
    loaded = config.load(path, ["+system.served_copy.served.settings.B=https://example.com/v1"])
    assert loaded.system["served_copy"]["served"]["settings"] == {"A": "1", "B": "https://example.com/v1"}
    refused(config.load, path, ["+newtop=1"], match="newtop: not a key a config has")


def test_a_served_dict_is_compared_recursively_and_stated_takes_wildcards(tmp: Path) -> None:
    """`check_served` recurses where both `server()` and `served` hold a dict, reports dotted paths on mismatch,
    and matches omitted keys against `stated` using exact paths or single-segment `*` wildcards."""
    import copy

    @dataclasses.dataclass(frozen=True, kw_only=True)
    class NestedServed(adapter.Served):
        name: ClassVar[str] = "nested_served"
        stated: ClassVar[tuple[str, ...]] = (
            "args",
            "org.flag",
            "sidecars.*.args",
            "sidecars.*.gpu",
            "sidecars.*.gpus",
            "sidecars.*.served_model_name",
            "sidecars.*.env",
            "sidecars.chandra-1.5.note",
            "settings.extra",
            "deep.*.*.tag",
            "side*",
        )
        reply: dict[str, Any] = dataclasses.field(default_factory=dict)

        def call(self, x: Path, *, timeout: float) -> adapter.Call:
            return adapter.Call(raw={"text": x.read_text()})

        def server(self, *, timeout: float) -> dict[str, Any]:
            return copy.deepcopy(self.reply)

    got = {
        "worker": "0.1.0",
        "settings": {"mode": "fast"},
        "sidecars": {
            "chandra": {"weights": "org/c", "revision": "aaa", "vllm": "0.20.1"},
            "chandra-1.5": {"weights": "org/c15", "revision": "bbb", "vllm": "0.20.2"},
        },
        "deep": {"x": {"y": {"v": 1}}},
        "empty": {},
    }
    served = {
        "worker": "0.1.0",
        "args": ["--port", "8000"],
        "org.flag": True,
        "settings": {"mode": "fast", "extra": "ok"},
        "sidecars": {
            "chandra": {
                "weights": "org/c", "revision": "aaa", "vllm": "0.20.1",
                "args": ["--max-model-len", "8192"], "gpu": "H100", "gpus": 1,
                "served_model_name": "chandra", "env": {"FOO": "bar"},
            },
            "chandra-1.5": {
                "weights": "org/c15", "revision": "bbb", "vllm": "0.20.2",
                "args": ["--max-model-len", "4096"], "gpu": "A100", "gpus": 2,
                "served_model_name": "chandra-1.5", "note": "exact dotted key match",
            },
        },
        "deep": {"x": {"y": {"v": 1, "tag": "t1"}}},
        "empty": {},
    }
    res = adapter.check_served(NestedServed(base_url="http://a", served=served, reply=got))
    assert res == {"server": got, "details": {}}, res

    # nested leaf mismatch reports dotted path clearly
    bad_rev = copy.deepcopy(got)
    bad_rev["sidecars"]["chandra"]["revision"] = "zzz"
    refused(adapter.check_served, NestedServed(base_url="http://a", served=served, reply=bad_rev),
            match="sidecars.chandra.revision is 'zzz' there and 'aaa' in served")

    # extra nested key reported by server is refused with dotted path
    extra_rep = copy.deepcopy(got)
    extra_rep["sidecars"]["chandra"]["quantization"] = "fp8"
    refused(adapter.check_served, NestedServed(base_url="http://a", served=served, reply=extra_rep),
            match="sidecars.chandra.quantization is 'fp8' there and '(not given)' in served")

    # extra whole sidecar reported by server is refused
    extra_sc = copy.deepcopy(got)
    extra_sc["sidecars"]["rogue"] = {"weights": "org/r"}
    refused(adapter.check_served, NestedServed(base_url="http://a", served=served, reply=extra_sc),
            match="sidecars.rogue is {'weights': 'org/r'} there and '(not given)' in served")

    # stated key that server DOES report with a wrong value is still refused
    bad_args = copy.deepcopy(got)
    bad_args["sidecars"]["chandra"]["args"] = ["--wrong"]
    refused(adapter.check_served, NestedServed(base_url="http://a", served=served, reply=bad_args),
            match="sidecars.chandra.args is ['--wrong'] there and ['--max-model-len', '8192'] in served")

    # dict vs non-dict mismatch (both directions) reports dotted path
    non_dict_got = copy.deepcopy(got)
    non_dict_got["sidecars"]["chandra"] = "v1"
    refused(adapter.check_served, NestedServed(base_url="http://a", served=served, reply=non_dict_got),
            match="sidecars.chandra is 'v1' there")
    non_dict_served = copy.deepcopy(served)
    non_dict_served["sidecars"]["chandra"] = "v1"
    refused(adapter.check_served, NestedServed(base_url="http://a", served=non_dict_served, reply=got),
            match="sidecars.chandra is {'weights': 'org/c'")

    # partial dict from server is checked key by key against stated
    partial_got = copy.deepcopy(got)
    partial_got["settings"] = {}
    refused(adapter.check_served, NestedServed(base_url="http://a", served=served, reply=partial_got),
            match="says settings.mode")
    partial_served = copy.deepcopy(served)
    partial_served["settings"] = {"extra": "ok"}
    assert adapter.check_served(NestedServed(base_url="http://a", served=partial_served, reply=partial_got))

    # nested key in served omitted by server and not in stated is refused
    typo_served = copy.deepcopy(served)
    typo_served["sidecars"]["chandra"]["revison"] = "aaa"
    said = refused(adapter.check_served, NestedServed(base_url="http://a", served=typo_served, reply=got),
                   match="says sidecars.chandra.revison")
    assert "sidecars.chandra.weights" in said and "sidecars.*.args" in said, said

    # exact dotted path in stated does not match sibling keys
    other_setting = copy.deepcopy(served)
    other_setting["settings"]["other"] = "nope"
    refused(adapter.check_served, NestedServed(base_url="http://a", served=other_setting, reply=got),
            match="says settings.other")

    # whole sidecar in served omitted by server is refused (only sidecars.*.<field> is stated)
    missing_sc = copy.deepcopy(served)
    missing_sc["sidecars"]["ghost"] = {"weights": "org/g", "args": []}
    refused(adapter.check_served, NestedServed(base_url="http://a", served=missing_sc, reply=got),
            match="says sidecars.ghost")

    # * must be a whole segment: partial wildcards are literal, and * matches neither 0 nor 2 segments
    refused(adapter.check_served, NestedServed(base_url="http://a", served={**served, "sidewalk": 1}, reply=got),
            match="says sidewalk")
    zero_seg = copy.deepcopy(served)
    zero_seg["sidecars"]["args"] = ["--x"]
    refused(adapter.check_served, NestedServed(base_url="http://a", served=zero_seg, reply=got),
            match="says sidecars.args")
    two_seg_got = copy.deepcopy(got)
    two_seg_got["sidecars"]["chandra"]["sub"] = {}
    two_seg_served = copy.deepcopy(served)
    two_seg_served["sidecars"]["chandra"]["sub"] = {"args": ["--x"]}
    refused(adapter.check_served, NestedServed(base_url="http://a", served=two_seg_served, reply=two_seg_got),
            match="says sidecars.chandra.sub.args")

    # top-level "*" allows any omitted top-level key, not nested keys
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class TopWildcard(NestedServed):
        stated: ClassVar[tuple[str, ...]] = ("*",)

    assert adapter.check_served(TopWildcard(base_url="http://a", served={"w": 1, "extra": 2}, reply={"w": 1}))
    refused(adapter.check_served, TopWildcard(base_url="http://a", served={"a": {"b": 1}}, reply={"a": {}}),
            match="says a.b")


def test_a_folder_names_its_commit_and_a_resume_refuses_another(tmp: Path) -> None:
    d = dataset(tmp / "data")
    first = bench(d).run(GoldEcho(), tmp / "runs")["run"]
    assert "dataset_commit" not in json.loads((tmp / "runs" / first / "settings.json").read_text())   # no COMMIT
    (d / data.COMMIT).write_text("abc123\n")
    b = bench(d)
    one = b.run(GoldEcho(), tmp / "runs")["run"]
    assert json.loads((tmp / "runs" / one / "settings.json").read_text())["dataset_commit"] == "abc123"
    (d / data.COMMIT).write_text("def456")
    refused(b.run, GoldEcho(), tmp / "runs", resume=one, match="at commit abc123, and it is now at def456")
    (d / data.COMMIT).unlink()
    refused(b.run, GoldEcho(), tmp / "runs", resume=one, match="at commit abc123, and it is now at no commit")
    (d / data.COMMIT).write_text("two words")
    refused(data.commit, d, d, match="one commit on one line")


BATCH_SEEN: list[list[tuple[str, Any]]] = []


@dataclasses.dataclass(frozen=True)
class BatchCopy(Copy):
    """Copies files through `call_all` when `use_batch` is True; optionally settles `settle` rows per call and
    raises `Pending` until every row has settled, using `state` to track launches."""

    use_batch: bool = True
    settle: int = 0

    @property
    def batched(self) -> bool:
        return self.use_batch

    def call_all(self, items, *, state, timeout):
        BATCH_SEEN.append(list(items))
        log_path = state / "launches.json"
        launches = json.loads(log_path.read_text()) if log_path.is_file() else []
        launches.append([i for i, _ in items])
        log_path.write_text(json.dumps(launches))
        take = items[:self.settle] if self.settle else items
        for row_id, x in take:
            text = x.read_text()
            if "account" in text:
                yield row_id, errors.SystemFailed("out of credits", status=402)
            elif "refuse" in text:
                yield row_id, errors.SystemFailed("refused", status=400, sent={"batch": True},
                                                  cost=adapter.Cost(usd=0.1), job_id="bjob-1")
            elif "garble" in text:
                yield row_id, adapter.Call(raw="<garbled>", cost=adapter.Cost(usd=0.5))
            else:
                yield row_id, adapter.Call(raw={"answer": text.upper() if self.upper else text},
                                           cost=adapter.Cost(usd=0.25), sent={"batch": True})
        if len(take) < len(items):
            raise errors.Pending(f"{len(items) - len(take)} rows still running")


@dataclasses.dataclass(frozen=True)
class PureBatch(adapter.Adapter):
    """A batch-only adapter with no `call` and no explicit `batched` override."""

    def call_all(self, items, *, state, timeout):
        for row_id, x in items:
            yield row_id, adapter.Call(raw={"text": x.read_text()}, cost=adapter.Cost(usd=0.1))


def test_batched_adapter_predicts_grades_and_hides_gold(tmp: Path) -> None:
    d = dataset(tmp / "d", {k: v for k, v in TEXTS.items() if k != "c1"})
    b = bench(d)
    BATCH_SEEN.clear()
    p = b.plan(BatchCopy(), tmp / "runs")
    assert "4 to predict, batched" in b.describe(p)
    b.predict(p)
    g = b.grade(p.run)
    assert g["scorers"]["exact"]["headline"] == 1.0 and g["cost"]["usd"] == 1.0, g
    # items are only (row_id, input) pairs, never the Row or its gold
    assert len(BATCH_SEEN) == 1 and [i for i, _ in BATCH_SEEN[0]] == ["a1", "a2", "b1", "b2"]
    assert all(isinstance(x, Path) and x.parent.name == "docs" for _, x in BATCH_SEEN[0])
    rec = json.loads((p.run.folder / "records" / "a1.json").read_text())
    assert rec["cost"]["wall_s"] is None and rec["timeout_s"] is None and rec["cost"]["usd"] == 0.25, rec
    assert (p.run.folder / ".batch" / "launches.json").is_file()
    # restore and dynamic batched=False work cleanly
    (p.run.folder / "predictions" / "a1.json").unlink()
    assert p.run.restore(b.rows()) == ["a1"] and b.grade(p.run)["scorers"]["exact"]["headline"] == 1.0
    BATCH_SEEN.clear()
    CALLS.clear()
    assert b.run(BatchCopy(use_batch=False), tmp / "runs")["scorers"]["exact"]["headline"] == 1.0
    assert BATCH_SEEN == [] and sorted(CALLS) == ["a1", "a2", "b1", "b2"]
    # a pure batch-only adapter sets batched=True automatically with no stub call
    assert PureBatch().batched is True
    assert b.run(PureBatch(), tmp / "runs-pure")["scorers"]["exact"]["headline"] == 1.0


def test_batched_pending_stops_before_grading_and_resumes(tmp: Path) -> None:
    d = dataset(tmp / "d", {k: v for k, v in TEXTS.items() if k != "c1"})
    b = bench(d)
    BATCH_SEEN.clear()
    try:
        b.run(BatchCopy(settle=2), tmp / "runs")
    except errors.Pending as exc:
        assert "2 rows still running" in str(exc) and not getattr(exc, "__notes__", None), exc
    else:
        raise AssertionError("Pending did not stop Benchmark.run")
    [folder] = (tmp / "runs").iterdir()
    assert sorted(p.stem for p in (folder / "records").iterdir()) == ["a1", "a2"]
    assert not (folder / "exact").exists()     # Pending stops before grading
    refused(b.grade, folder, match="2 rows never predicted")
    g = b.run(BatchCopy(settle=2), tmp / "runs", resume=folder.name)
    assert g["run"] == folder.name and g["scorers"]["exact"]["headline"] == 1.0 and g["cost"]["usd"] == 1.0, g
    assert json.loads((folder / ".batch" / "launches.json").read_text()) == [["a1", "a2", "b1", "b2"], ["b1", "b2"]]
    # resuming a finished batched run calls call_all zero times
    BATCH_SEEN.clear()
    assert b.run(BatchCopy(settle=2), tmp / "runs", resume=folder.name)["run"] == folder.name and BATCH_SEEN == []

    # Pending raised before any row settles leaves no records and still resumes cleanly
    @dataclasses.dataclass(frozen=True)
    class SubmitThenCollect(adapter.Adapter):
        def call_all(self, items, *, state, timeout):
            flag = state / "submitted"
            if not flag.exists():
                flag.write_text("1")
                raise errors.Pending("submitted")
            for row_id, x in items:
                yield row_id, adapter.Call(raw={"text": x.read_text()})

    try:
        b.run(SubmitThenCollect(), tmp / "runs-zero")
    except errors.Pending:
        pass
    else:
        raise AssertionError("Pending with zero rows saved did not stop Benchmark.run")
    [f_zero] = (tmp / "runs-zero").iterdir()
    assert list((f_zero / "records").iterdir()) == []
    assert b.run(SubmitThenCollect(), tmp / "runs-zero", resume=f_zero.name)["scorers"]["exact"]["headline"] == 1.0


def test_batched_failures_unreadable_account_and_reread(tmp: Path) -> None:
    d = dataset(tmp / "d", {**TEXTS, "g1": ("other", "garble")})
    b = bench(d)
    g = b.run(BatchCopy(), tmp / "runs")
    folder = tmp / "runs" / g["run"]
    s = g["scorers"]["exact"]
    assert s["failed"] == {"system": 2, "unusable": 0, "no_answer": 0, "not_scored": 0}
    assert abs(s["headline"] - 4 / 6) < 1e-9, s
    assert abs(g["cost"]["usd"] - 1.6) < 1e-9, g["cost"]     # c1 ($0.1) + g1 ($0.5) + 4 ok ($1.0)
    c1 = json.loads((folder / "records" / "c1.json").read_text())
    assert c1["error"]["status"] == 400 and c1["sent"] == {"batch": True} and c1["job_id"] == "bjob-1"
    assert c1["cost"]["usd"] == 0.1 and c1["cost"]["wall_s"] is None and c1["timeout_s"] is None
    g1 = json.loads((folder / "records" / "g1.json").read_text())
    assert g1["raw"] == "<garbled>" and g1["output"] is None and g1["error"]["type"] == "Unreadable"

    @dataclasses.dataclass(frozen=True)
    class FixedBatch(BatchCopy):
        name: ClassVar[str] = "batch_copy"

        def read(self, raw: Any, x: Path) -> Any:
            return {"text": raw} if isinstance(raw, str) else super().read(raw, x)

    BATCH_SEEN.clear()
    assert b.reread(folder, FixedBatch()) == ["g1"] and BATCH_SEEN == []
    assert json.loads((folder / "predictions" / "g1.json").read_text()) == {"text": "<garbled>"}

    # account failure raises PermissionError in the core without writing a record, so the adapter can't swallow it
    b2 = bench(dataset(tmp / "d2", {"a1": ("letters", "hello"), "z9": ("other", "account")}))
    try:
        b2.run(BatchCopy(), tmp / "runs2")
    except PermissionError as exc:
        assert "out of credits" in str(exc) and "predicting z9" in exc.__notes__[0], (exc, exc.__notes__)
    else:
        raise AssertionError("account_failure did not raise PermissionError")
    [f2] = (tmp / "runs2").iterdir()
    assert (f2 / "records" / "a1.json").exists() and not (f2 / "records" / "z9.json").exists()


def test_batched_read_bug_saves_unread_and_resumes_without_calling(tmp: Path) -> None:
    @dataclasses.dataclass(frozen=True)
    class BatchMisReads(BatchCopy):
        name: ClassVar[str] = "batch_mis_reads"

        def read(self, raw: Any, x: Path) -> Any:
            if raw.get("answer") == "world": return {}["missing"]
            return super().read(raw, x)

    @dataclasses.dataclass(frozen=True)
    class BatchReadsRight(BatchCopy):
        name: ClassVar[str] = "batch_mis_reads"

    b = bench(dataset(tmp / "d", {"a1": ("letters", "hello"), "a2": ("letters", "world")}))
    try:
        b.run(BatchMisReads(), tmp / "runs")
    except KeyError as exc:
        assert len(exc.__notes__) == 1 and "reading the answer of a2" in exc.__notes__[0] and "is saved" in exc.__notes__[0], exc.__notes__
    else:
        raise AssertionError("a bug in read inside batch settle was not raised")
    [folder] = (tmp / "runs").iterdir()
    rec = json.loads((folder / "records" / "a2.json").read_text())
    assert rec["unread"] and rec["raw"] == {"answer": "world"} and rec["error"] is None
    assert not (folder / "predictions" / "a2.json").exists()
    BATCH_SEEN.clear()
    g = b.run(BatchReadsRight(), tmp / "runs", resume=folder.name)
    assert BATCH_SEEN == [] and g["scorers"]["exact"]["headline"] == 1.0, (BATCH_SEEN, g)


def test_adapter_check_refuses_missing_call_or_call_all_and_batch_only_judges(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {"a1": ("letters", "hello")}))

    @dataclasses.dataclass(frozen=True)
    class NoCall(adapter.Adapter):
        pass

    @dataclasses.dataclass(frozen=True)
    class NoCallAll(Copy):
        batched: ClassVar[bool] = True

    @dataclasses.dataclass(frozen=True)
    class BatchOnlyOff(PureBatch):
        batched: ClassVar[bool] = False

    @dataclasses.dataclass(frozen=True)
    class BadBatched(PureBatch):
        batched: ClassVar[Any] = "false"

    refused(b.plan, NoCall(), tmp / "runs-nocall", match="NoCall has neither call")
    refused(b.plan, NoCallAll(), tmp / "runs-missing", match="NoCallAll has batched=True but no call_all")
    refused(b.plan, BatchOnlyOff(), tmp / "runs-off", match="BatchOnlyOff has batched=False but no call")
    refused(b.plan, BadBatched(), tmp / "runs-bad-batched", match="BadBatched.batched must be a bool")
    refused(adapter.predict, PureBatch(), tmp / "d" / "docs" / "a1.txt", match="PureBatch has no call")

    @dataclasses.dataclass(frozen=True)
    class BadJudgeScorer(Exact):
        judge: adapter.Adapter = NoCall()

    @dataclasses.dataclass(frozen=True)
    class BatchJudgeScorer(Exact):
        judge: adapter.Adapter = PureBatch()

    refused(bench, tmp / "d", BadJudgeScorer(), match="NoCall has neither call")
    refused(bench, tmp / "d", BatchJudgeScorer(), match="PureBatch has no call")
    refused(scorer.ask, PureBatch(), tmp / "d" / "docs" / "a1.txt", match="PureBatch has no call")


def test_batched_yield_validation_and_missing_rows(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {"a1": ("letters", "hello"), "a2": ("letters", "world")}))

    @dataclasses.dataclass(frozen=True)
    class BadYield(Copy):
        case: str = ""

        def call_all(self, items, *, state, timeout):
            match self.case:
                case "shape": yield "a1"
                case "unknown": yield "zzz", adapter.Call(raw={"answer": "x"})
                case "dup":
                    yield "a1", adapter.Call(raw={"answer": "hello"})
                    yield "a1", adapter.Call(raw={"answer": "hello"})
                case "bad_res": yield "a1", {"answer": "hello"}
                case "bad_cost": yield "a1", adapter.Call(raw={"answer": "hello"}, cost=0.1)
                case "bad_raw": yield "a1", adapter.Call(raw=object())
                case "bad_sent": yield "a1", adapter.Call(raw={"answer": "hello"}, sent=object())
                case "bad_err_sent": yield "a1", errors.SystemFailed("bad", sent=object())
                case "unsaved": yield "a1", adapter.Call(raw={"answer": "hello"})

    for case, match in (
        ("shape", "must yield (row_id, Call | SystemFailed)"),
        ("unknown", "yielded unknown row 'zzz'"),
        ("dup", "yielded 'a1' more than once"),
        ("bad_res", "must yield (row_id, Call | SystemFailed)"),
        ("bad_cost", "Call.cost of type float, not adapter.Cost"),
        ("bad_raw", "raw answer isn't plain JSON"),
        ("bad_sent", "sent isn't plain JSON"),
        ("bad_err_sent", "SystemFailed sent isn't plain JSON"),
        ("unsaved", "returned without yielding 1 row"),
    ):
        refused(b.run, BadYield(case=case), tmp / f"runs-{case}", match=match)

    # non-JSON output from read stops and keeps unread record
    @dataclasses.dataclass(frozen=True)
    class BadBatchRead(BatchCopy):
        def read(self, raw: Any, x: Path) -> Any:
            return {"text": raw["answer"], "at": datetime.datetime(2026, 1, 1)}

    refused(b.run, BadBatchRead(), tmp / "runs-bad-output", match="read's output isn't plain JSON")
    [f_out] = (tmp / "runs-bad-output").iterdir()
    assert json.loads((f_out / "records" / "a1.json").read_text())["unread"]


def test_batched_retry_failed_interrupt_errors_and_served(tmp: Path) -> None:
    b = bench(dataset(tmp / "d", {"a1": ("letters", "hello"), "a2": ("letters", "world")}))

    # resume with retry_failed=True re-asks transient batch failures and replaces their records
    flaky_calls: list[list[str]] = []

    @dataclasses.dataclass(frozen=True)
    class FlakyBatch(adapter.Adapter):
        def call_all(self, items, *, state, timeout):
            flaky_calls.append([i for i, _ in items])
            for row_id, x in items:
                if len(flaky_calls) == 1 and row_id == "a2":
                    yield row_id, errors.SystemFailed("busy", status=503, cost=adapter.Cost(usd=0.05))
                else:
                    yield row_id, adapter.Call(raw={"text": x.read_text()}, cost=adapter.Cost(usd=0.1))

    g_flaky = b.run(FlakyBatch(), tmp / "runs-flaky")
    assert g_flaky["scorers"]["exact"]["headline"] == 0.5
    g_fixed = b.run(FlakyBatch(), tmp / "runs-flaky", resume=g_flaky["run"], retry_failed=True)
    assert g_fixed["scorers"]["exact"]["headline"] == 1.0 and flaky_calls == [["a1", "a2"], ["a2"]]

    # KeyboardInterrupt inside call_all keeps already-yielded rows
    @dataclasses.dataclass(frozen=True)
    class InterruptedBatch(adapter.Adapter):
        def call_all(self, items, *, state, timeout):
            yield items[0][0], adapter.Call(raw={"text": items[0][1].read_text()})
            raise KeyboardInterrupt

    try:
        b.run(InterruptedBatch(), tmp / "runs-int")
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("KeyboardInterrupt in call_all was not raised")
    [f_int] = (tmp / "runs-int").iterdir()
    assert sorted(p.stem for p in (f_int / "records").iterdir()) == ["a1"]

    # a bug raised directly by call_all is noted with the row count, not an earlier yielded row
    @dataclasses.dataclass(frozen=True)
    class BuggyBatch(adapter.Adapter):
        def call_all(self, items, *, state, timeout):
            yield items[0][0], adapter.Call(raw={"text": items[0][1].read_text()})
            return {}["missing"]

    try:
        b.run(BuggyBatch(), tmp / "runs-bug")
    except KeyError as exc:
        assert exc.__notes__ == ["BuggyBatch raised this while predicting 2 rows"], exc.__notes__
    else:
        raise AssertionError("a bug in call_all was not raised")

    # refused connection inside call_all gets the connect note
    @dataclasses.dataclass(frozen=True)
    class RefusedBatch(PureBatch):
        def call_all(self, items, *, state, timeout):
            raise ConnectionRefusedError("no server")
            yield  # pragma: no cover

    try:
        b.run(RefusedBatch(), tmp / "runs-refused")
    except ConnectionRefusedError as exc:
        assert "couldn't connect" in exc.__notes__[0], exc.__notes__
    else:
        raise AssertionError("ConnectionRefusedError in call_all was not raised")

    # a missing input file after planning keeps the disappeared-input note
    p_gone = b.plan(BatchCopy(), tmp / "runs-gone")
    (tmp / "d" / "docs" / "a2.txt").unlink()
    refused(b.predict, p_gone, match="the input of row a2 disappeared after the run was planned")
    (tmp / "d" / "docs" / "a2.txt").write_text("world")

    # Served + call_all writes both server.json and .batch/
    @dataclasses.dataclass(frozen=True, kw_only=True)
    class ServedBatch(adapter.Served):
        def server(self, *, timeout):
            return {"weights": "org/model"}

        def call_all(self, items, *, state, timeout):
            (state / "ok").write_text("1")
            for row_id, x in items:
                yield row_id, adapter.Call(raw={"text": x.read_text()})

    g_served = b.run(ServedBatch(served={"weights": "org/model"}, base_url="http://127.0.0.1:8000"), tmp / "runs-served")
    f_served = tmp / "runs-served" / g_served["run"]
    assert g_served["scorers"]["exact"]["headline"] == 1.0 and (f_served / "server.json").is_file()
    assert (f_served / ".batch" / "ok").is_file()

    # Cost.reported drops non-finite values instead of breaking record on the sync path
    assert adapter.Cost.reported(float("nan"), "usage.cost").usd is None
    assert adapter.Cost.reported(float("inf"), "usage.cost").usd is None
    assert adapter.Cost.reported(0.25, "usage.cost").usd == 0.25


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            d = Path(tempfile.mkdtemp())
            try:
                f(d)
            finally:
                shutil.rmtree(d)
            print("ok", name)
