"""The released runs, loaded as tables, and the files in each run's archive.

The release (a Hugging Face dataset) holds one row per run that the paper scores, the per-call records, the run
conditions, and an archive of each run's files. `fetch.py` downloads it; set HARNESSTAX_DATA to read it from another
folder, and HARNESSTAX_TRACES to read the archives from a folder that holds them extracted (`<folder>/<run_key>/`).
"""

from __future__ import annotations

import gzip
import json
import multiprocessing
import os
import tarfile
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(os.environ.get("HARNESSTAX_DATA", Path(__file__).resolve().parents[1] / "data"))
TRACES = os.environ.get("HARNESSTAX_TRACES")

BENCHMARKS = {"swe": "SWE-bench Lite", "tb2": "TB2", "tb4": "TB4", "science": "TB-Science"}
HARNESSES = {"cc": "Claude Code", "codex": "Codex", "pi": "Pi", "cursor": "Cursor CLI"}
MODELS = {  # in the paper's order
    "fable": "Fable 5",
    "opus55": "Opus 5.5",
    "opus48": "Opus 4.8",
    "sonnet": "Sonnet 4.6",
    "haiku": "Haiku 4.5",
    "sol": "GPT-5.6 Sol",
    "luna": "GPT-5.6 Luna",
    "kimi": "Kimi K3",
}
CLAUDE = ("fable", "opus55", "opus48", "sonnet", "haiku")
GPT = ("sol", "luna")
PROVIDER = {**{m: "cc" for m in CLAUDE}, **{m: "codex" for m in GPT}}  # each model's provider harness (Kimi K3: none)
MAIN_HARNESSES = ("cc", "codex", "pi")
PAIRS = (("cc", "codex"), ("cc", "pi"), ("codex", "pi"))


def full_name(model: str) -> str:
    """The model's name as the tables print it, such as 'Claude Opus 5.5'."""
    return ("Claude " if model in CLAUDE else "") + MODELS[model]


def short_name(model: str) -> str:
    """The model's name as the text and table notes print it, such as 'Opus~5.5' (GPT-5.6 models keep their space)."""
    name = MODELS[model]
    return name if model in GPT else name.replace(" ", "~")


# ------------------------------------------------------------------------------------------------------------- tables


@cache
def runs() -> pd.DataFrame:
    """Every released run: one row per run that the paper scores (README of the release, 'The runs table')."""
    df = pd.read_parquet(DATA / "runs.parquet")
    df["cost_usd"] = pd.to_numeric(df["cost_usd"], errors="coerce")
    return df


def end_to_end() -> pd.DataFrame:
    """The end-to-end study: eight models (six on TB-Science) in Claude Code, Codex and Pi."""
    return runs()[runs()["study"] == "end-to-end"]


@cache
def cursor() -> pd.DataFrame:
    """Cursor CLI's runs, with `scored` marking the ones that the paper scores: all of them, except that on TB-Science,
    where Cursor CLI ran Opus 5.5 three times per task, only each task's first run."""
    c = runs()[runs()["study"] == "cursor"].copy()
    c["scored"] = (c["benchmark"] != "science") | (c["replicate_or_slot"] == "1")
    return c


def has_cost(df: pd.DataFrame) -> pd.Series:
    """Runs whose cost is recorded. The paper declares every recorded cost final, complete or partial."""
    return df["cost_status"].isin(["complete", "partial"]) & df["cost_usd"].notna()


@cache
def conditions() -> pd.DataFrame:
    """The run conditions of each end-to-end pair, keyed by short names and in the paper's model order."""
    cond = pd.read_csv(DATA / "run_conditions.csv")
    keys = {**{v: k for k, v in BENCHMARKS.items()}, **{v: k for k, v in HARNESSES.items()},
            **{full_name(m): m for m in MODELS}}
    cond = cond.replace({"benchmark": keys, "harness": keys, "model": keys})
    return cond.assign(order=cond["model"].map(list(MODELS).index)).sort_values(["order"], kind="stable")


@cache
def percall(name: str) -> pd.DataFrame:
    """One of the per-run summaries in `percall/`, such as 'end_to_end_runs.csv'."""
    return pd.read_csv(DATA / "percall" / name)


def percall_runs() -> pd.DataFrame:
    """Per-run sums of the per-call records of the end-to-end study (SWE-bench Lite, TB2, TB4)."""
    return percall("end_to_end_runs.csv")


def percall_calls(benchmark: str):
    """The per-call records of one benchmark ('swe', 'tb2' or 'tb4'): one dict per run, with its list of calls."""
    with gzip.open(DATA / "percall" / f"end_to_end_calls_{benchmark}.jsonl.gz", "rt") as f:
        for line in f:
            yield json.loads(line)


@cache
def prices() -> pd.DataFrame:
    """Each model's fixed token prices (USD per million tokens: fresh input, cache read, cache write, output).

    They are read back from the per-call records of SWE-bench Lite, where every call goes through the API gateway and
    its input cost is fresh input, cache writes and cache reads, each at its price. Kimi K3 reports no cache writes;
    its cache-write price is the 1.25x fresh-input rate that the paper lists for every model.
    """
    calls = {m: [] for m in MODELS}
    for rec in percall_calls("swe"):
        calls[rec["model"]] += [(c["unc"], c["cw"], c["cr"], c["O"], c["in_cost"], c["out_cost"]) for c in rec["calls"]]
    rows = {}
    for m, v in calls.items():
        a = np.array(v, dtype=float)
        has_writes = a[:, 1].any()
        x = a[:, :3] if has_writes else a[:, [0, 2]]
        fit, *_ = np.linalg.lstsq(x, a[:, 4], rcond=None)
        fresh, write, read = (fit if has_writes else (fit[0], 1.25 * fit[0], fit[1]))
        assert np.allclose(x @ fit, a[:, 4], rtol=0, atol=1e-9), f"{m}: one price per token kind"
        rows[m] = dict(fresh=1e6 * fresh, read=1e6 * read, write=1e6 * write,
                       output=1e6 * a[:, 5].sum() / a[:, 3].sum())
    return pd.DataFrame.from_dict(rows, orient="index").round(4)


# ----------------------------------------------------------------------------------------------------------- archives


@cache
def _archive_of() -> dict[str, str]:
    return dict(zip(runs()["run_key"], runs()["trace_archive"]))


def archive_files(run_key: str, wanted) -> dict[str, bytes]:
    """Files of one run's archive, keyed by their path below the run's folder (such as 'result.json').

    `wanted` is a collection of paths, or a function that accepts or rejects a path. Files the archive does not hold
    are left out, and the one run published as a row only (no archive) gives {}. The files come from
    $HARNESSTAX_TRACES/<run_key>/ when that variable is set, else from the archive in the release's `traces/` folder,
    which is slower. Either way they come in the archive's order (sorted by path).
    """
    archive = _archive_of()[run_key]
    if not archive:
        return {}
    if TRACES:
        root = Path(TRACES) / run_key
        if not root.is_dir():  # an unpacked copy of another version of the release would silently miss runs
            raise FileNotFoundError(f"{root} does not exist: HARNESSTAX_TRACES must hold every archive of this "
                                    f"release, unpacked")
        if not callable(wanted):
            return {p: (root / p).read_bytes() for p in wanted if (root / p).is_file()}
        paths = sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())
        return {p: (root / p).read_bytes() for p in paths if wanted(p)}
    import zstandard

    names = None if callable(wanted) else set(wanted)
    found = {}
    with zstandard.open(DATA / archive, "rb") as fh, tarfile.open(fileobj=fh, mode="r|") as tar:
        for member in tar:
            path = member.name.split("/", 1)[-1]
            if member.isfile() and (path in names if names is not None else wanted(path)):
                found[path] = tar.extractfile(member).read()
                if names is not None and len(found) == len(names):
                    break
    return found


def map_runs(fn, runs: pd.DataFrame) -> list:
    """fn(run) for every row of `runs` (in order), in parallel processes; `fn` must be a module-level function."""
    return parallel(fn, [r for _, r in runs.iterrows()])


def parallel(fn, items: list) -> list:
    """[fn(x) for x in items], in parallel processes. A fork server starts them, because the parent holds threads
    (pyarrow's) that fork() does not copy safely."""
    if not items:
        return []
    context = multiprocessing.get_context("forkserver")
    with ProcessPoolExecutor(min(32, len(items), os.cpu_count() or 1), mp_context=context) as pool:
        return list(pool.map(fn, items))
