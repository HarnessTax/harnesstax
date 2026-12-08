"""Section 7 (RQ4) and Appendix E: how runs end, request-size crashes, hung commands and subagent prompts.

- Table 35 (App. E.1): how each harness's TB-Science run with Opus 5.5 ends, and the gaps in success rate.
- Table 36 (App. E.3): Pi's four request-size crashes with Opus 5.5.
- Table 37 (App. E.6): how the TB4 runs with Opus 4.8 end.
- The numbers that Section 7 and Appendix E state in their text (completed_runs, request_size_cap_by_model,
  cap_share_of_gap, request_sizes, codex_images, hung_commands, tool_timeouts, subagent_prompts, tb4_runs,
  text_numbers).

The endings, scores and flags come from the runs table. Request sizes, images, run times and tool calls come from the
runs' archives (data.archive_files). The safety refusals of Section 7 are in refusals.py.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import Counter
from datetime import datetime
from fractions import Fraction

import numpy as np
import pandas as pd

from . import data, stats, style

CAP = 30_000_000  # the provider's request-size cap (bytes)
CC_COMPACT = 167_000  # Claude Code compacts Opus 5.5's context at about 167K tokens
PI_200K_COMPACT = 200_000 - 16_384  # Pi compacts a 200K-token window at the window minus its 16,384-token reserve
LIMITS = ("request_size_cap", "deadline", "wait_limit")  # limits outside the model on TB-Science
# Random-stream names of two checks on the Claude Code - Pi gap with Opus 5.5 (they stand where the benchmark stands in
# the comparisons' keys), as the paper's own analysis named them; a stream's draws depend on its name.
BOTH_COMPLETED_STREAM = "science_both_completed"
IMPUTED_STREAM = "science_cap_imputed"


# ------------------------------------------------------------------------------------------------------- archives


def each_run(fn, runs: pd.DataFrame) -> dict:
    """fn(run) for every run, read in parallel: {run_key: result}."""
    return dict(zip(runs["run_key"], data.map_runs(fn, runs)))


def jsonl(raw: bytes):
    for line in raw.splitlines():
        try:
            yield json.loads(line)
        except ValueError:
            continue


def seconds(stamp) -> float | None:
    if isinstance(stamp, (int, float)):
        return stamp / 1000 if stamp > 1e11 else stamp
    if isinstance(stamp, str):
        return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()
    return None


def nbytes(obj) -> int:
    """Bytes of `obj` as compact JSON, the way a client serializes a request body."""
    return len(json.dumps(obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8", "surrogatepass"))


def is_pi_session(path: str) -> bool:
    return path.startswith("agent/sessions/") and path.endswith(".jsonl")


def is_cc_session(path: str) -> bool:
    return path.startswith("agent/sessions/projects/") and path.endswith(".jsonl")


# ------------------------------------------------------------------------- request bytes, replayed from the logs

MESSAGE = len('{"role":"user","content":[]},')  # the envelope of one message in the request body
ASSISTANT = len('{"role":"assistant","content":[]},')


def pi_requests(files: dict[str, bytes]) -> dict:
    """Each model call of a Pi run, with the bytes of the messages it sends (Pi's Anthropic serialization of its session
    log, without the system prompt and tool definitions), the images among them, and the context tokens it reports."""
    calls, total, n_img, img_bytes, max_img, previous = [], 0, 0, 0, 0, None
    for path, raw in sorted((p, r) for p, r in files.items() if is_pi_session(p)):
        for e in jsonl(raw):
            if e.get("type") != "message":
                continue
            m = e.get("message") or {}
            role = m.get("role")
            if role == "assistant":
                u = m.get("usage") or {}
                calls.append(dict(t=seconds(e.get("timestamp")), bytes=total, images=n_img, image_bytes=img_bytes,
                                  ctx=(u.get("input") or 0) + (u.get("cacheRead") or 0) + (u.get("cacheWrite") or 0),
                                  stop=m.get("stopReason"), error=m.get("errorMessage") or ""))
                if m.get("stopReason") in ("error", "aborted"):  # Pi drops these from later requests
                    previous = None
                    continue
                blocks = [b for b in map(_pi_block, m.get("content") or []) if b]
                if blocks:
                    total += ASSISTANT + sum(nbytes(b) + 1 for b in blocks)
                previous = "assistant"
            elif role in ("toolResult", "user"):
                content = m.get("content") or []
                if isinstance(content, str):
                    total += nbytes({"role": "user", "content": content}) + 1
                    previous = "user"
                    continue
                images = [b for b in content if b.get("type") == "image"]
                for b in images:
                    n_img += 1
                    img_bytes += len(b.get("data", ""))
                    max_img = max(max_img, len(b.get("data", "")))
                inner = [{"type": "text", "text": b.get("text", "")} if b.get("type") == "text" else
                         {"type": "image",
                          "source": {"type": "base64", "media_type": b.get("mimeType"), "data": b.get("data", "")}}
                         for b in content]
                if role == "user":
                    total += MESSAGE + sum(nbytes(b) + 1 for b in inner)
                    previous = "user"
                    continue
                result = {"type": "tool_result", "tool_use_id": m.get("toolCallId"), "is_error": bool(m.get("isError"))}
                if images:
                    size = nbytes({**result, "content": []}) + sum(nbytes(b) + 1 for b in inner)
                else:
                    text = "\n".join(b.get("text", "") for b in content if b.get("type") == "text")
                    size = nbytes({"type": "tool_result", "tool_use_id": m.get("toolCallId"), "content": text,
                                   "is_error": bool(m.get("isError"))})
                total += size + 1 + (MESSAGE if previous != "toolResult" else 0)
                previous = "toolResult"
    return dict(calls=calls, images=n_img, image_bytes=img_bytes, max_image=max_img)


def _pi_block(b):
    kind = b.get("type")
    if kind == "text" and b.get("text", "").strip():
        return {"type": "text", "text": b["text"]}
    if kind == "thinking":
        if b.get("redacted"):
            return {"type": "redacted_thinking", "data": b.get("thinkingSignature")}
        if (b.get("thinkingSignature") or "").strip():
            return {"type": "thinking", "thinking": b.get("thinking", ""), "signature": b["thinkingSignature"]}
        if (b.get("thinking") or "").strip():
            return {"type": "text", "text": b["thinking"]}
    if kind == "toolCall":
        return {"type": "tool_use", "id": b.get("id"), "name": b.get("name"), "input": b.get("arguments") or {}}
    return None


def cc_requests(files: dict[str, bytes]) -> dict | None:
    """A Claude Code run's main agent: the bytes of each request (its session log replayed, with each compaction keeping
    only its preserved segment), the images in each compaction segment, and every image it read."""
    mains = [p for p in files if is_cc_session(p) and "/subagents/" not in p]
    if not mains:
        return None
    main = max(mains, key=lambda p: len(files[p]))
    kept = {}  # uuid -> (bytes, images, parent), to replay what a compaction preserves
    total = images = system = segment = 0
    peaks, peak_images, seen, sizes = [0], [0], set(), []
    for e in jsonl(files[main]):
        if e.get("isSidechain"):
            continue
        kind = e.get("type")
        if kind == "attachment" and (e.get("attachment") or {}).get("type") == "prompt_snapshot":
            system = max(system, nbytes(e["attachment"]))
            continue
        if kind == "system" and e.get("subtype") == "compact_boundary":
            preserved = (e.get("compactMetadata") or {}).get("preservedSegment") or {}
            total = images = 0
            uuid, guard = preserved.get("tailUuid"), 0
            while uuid in kept and guard < 100_000:
                b, n, parent = kept[uuid]
                total += b
                images += n
                if uuid == preserved.get("headUuid"):
                    break
                uuid, guard = parent, guard + 1
            segment += 1
            peaks.append(0)
            peak_images.append(0)
            continue
        if kind not in ("user", "assistant"):
            continue
        m = e.get("message") or {}
        if kind == "assistant":
            if e.get("isApiErrorMessage"):
                continue
            b = 0
            if m.get("id") not in seen:  # one model call per message id; its content blocks arrive as separate lines
                seen.add(m.get("id"))
                if total > peaks[segment]:
                    peaks[segment], peak_images[segment] = total, images
                b = ASSISTANT
            b += sum(nbytes(x) + 1 for x in m.get("content") or [] if isinstance(x, dict))
            n = 0
        else:
            b = _cc_user_bytes(m.get("content"))
            read = _cc_images(m.get("content"))
            sizes += read
            n = len(read)
        total += b
        images += n
        if e.get("uuid"):
            kept[e["uuid"]] = (b, n, e.get("parentUuid"))
    top = int(np.argmax(peaks))
    return dict(largest_request=peaks[top] + system, images_in_segment=peak_images[top], image_sizes=sizes)


def _cc_images(content) -> list[int]:
    """The base64 size of each image in a user message, also inside tool results."""
    sizes = []
    for x in content if isinstance(content, list) else []:
        if isinstance(x, dict) and x.get("type") == "image":
            sizes.append(len((x.get("source") or {}).get("data", "")))
        elif isinstance(x, dict) and x.get("type") == "tool_result":
            sizes += _cc_images(x.get("content"))
    return sizes


def _cc_user_bytes(content) -> int:
    if not isinstance(content, list):
        return nbytes({"role": "user", "content": content}) + 1
    total = MESSAGE
    for x in content:
        if isinstance(x, dict) and x.get("type") == "tool_result" and isinstance(x.get("content"), list):
            head = {k: v for k, v in x.items() if k != "content"}
            blocks = sum(nbytes(y) + 1 for y in x["content"] if isinstance(y, dict))
            total += nbytes(head) + len(',"content":[]') + blocks + 1
        else:
            total += nbytes(x) + 1
    return total


# ------------------------------------------------------------------- TB-Science with Opus 5.5 (Section 7, App. E.1-E.2)


def science(model: str = "opus55") -> pd.DataFrame:
    """The scored TB-Science runs of one model (one per task and harness)."""
    e = data.end_to_end()
    return e[(e.benchmark == "science") & (e.model == model)]


def scores(runs: pd.DataFrame, harness: str) -> dict[str, Fraction]:
    """{task: score} of one harness's runs, as exact fractions for the paired comparisons."""
    h = runs[runs.harness == harness]
    return {t: Fraction(int(s)) for t, s in zip(h.task, h.score)}


OUTCOME_ROWS = {  # row of Table 35 -> which runs it counts
    "Request-size cap": lambda r: r.ending == "request_size_cap",
    "Hung tool call": lambda r: r.ending == "deadline",
    "Wait limit": lambda r: r.ending == "wait_limit",
    "Refusal": lambda r: r.ending == "refusal",
    "Completed, rejected": lambda r: (r.ending == "completed") & (r.score == 0),
    "Completed, passed": lambda r: (r.ending == "completed") & (r.score == 1),
}


def table_outcomes() -> dict:
    """Table 35: how each harness's scored run ends on the 70 TB-Science tasks with Opus 5.5, and the gaps.

    Only Pi has a deadline ending, and its one run is held by a command that never returns (`hung_commands`), so the
    deadline row is the paper's "Hung tool call". Codex's runs are not read, so that cell is "--".
    """
    runs = science()
    counts = pd.DataFrame({h: {row: int(rule(runs[runs.harness == h]).sum()) for row, rule in OUTCOME_ROWS.items()}
                           for h in data.MAIN_HARNESSES})
    assert (counts.sum() == 70).all(), "every run falls in one row"
    rate = {h: 100 * runs[runs.harness == h].score.mean() for h in data.MAIN_HARNESSES}
    gaps = {(a, b): stats.success_gap(scores(runs, a), scores(runs, b), ("science", "opus55", a, b))
            for a, b in (("cc", "pi"), ("codex", "pi"), ("cc", "codex"))}

    def cell(h, row):
        n = counts.loc[row, h]
        if h == "codex" and row == "Hung tool call":
            return "--$^{a}$"
        return rf"\textbf{{{n}}}" if row in ("Request-size cap", "Hung tool call") and h != "codex" else str(n)

    body = []
    for row in OUTCOME_ROWS:
        indent = r"\quad " if row in ("Request-size cap", "Hung tool call", "Wait limit") else ""
        if row == "Request-size cap":
            body.append(r"\multicolumn{4}{@{}l}{Limit outside the model} \\")
        body.append(f"{indent}{row} & " + " & ".join(cell(h, row) for h in data.MAIN_HARNESSES) + r" \\")
    body.append(r"\midrule")
    body.append("Success rate (\\%) & " + " & ".join(f"{rate[h]:.1f}" for h in data.MAIN_HARNESSES) + r" \\")
    names = data.HARNESSES
    gap_rows = [f"{names[a]} $-$ {names[b]} & {interval(g)} \\\\" for (a, b), g in gaps.items()]
    style.write_table("table35_science_opus55_endings", "\n".join([
        r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}Xrrr@{}}", r"\toprule",
        r"Run ending (tasks) & Claude Code & Codex & Pi \\", r"\midrule", *body, r"\bottomrule", r"\end{tabularx}",
        r"\par\vspace{6pt}", r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}Xr@{}}", r"\toprule",
        r"Gap in success rate & \% [95\% interval] \\", r"\midrule", *gap_rows, r"\bottomrule", r"\end{tabularx}", ""]))
    return dict(counts=counts, rate=rate, gaps=gaps)


def signed(x: float) -> str:
    """A share (0-1) as a signed percentage in math mode, as the paper prints gaps: $+10.0$, $-1.4$."""
    return f"${100 * x:+.1f}$"


def interval(g) -> str:
    """A gap and its 95% interval as the paper prints them: $+10.0$ [$-1.4$, 21.4]."""
    lo, hi = (f"${100 * x:.1f}$" if x < -0.0005 else f"{100 * x:.1f}" for x in g.ci95)
    return f"{signed(g.gap)} [{lo}, {hi}]"


def completed_runs() -> dict:
    """App. E.2: the tasks where both Claude Code's and Pi's runs complete, and which harness wins each task."""
    runs = science()
    won = {h: scores(runs, h) for h in ("cc", "pi")}
    end = {h: runs[runs.harness == h].set_index("task").ending for h in ("cc", "pi")}
    tasks = sorted(won["cc"])
    both = [t for t in tasks if end["cc"][t] == end["pi"][t] == "completed"]
    g = stats.success_gap(*({t: won[h][t] for t in both} for h in ("cc", "pi")),
                          (BOTH_COMPLETED_STREAM, "opus55", "cc", "pi"))
    wins = {h: [t for t in tasks if won[h][t] and not won[o][t]] for h, o in (("cc", "pi"), ("pi", "cc"))}
    wins_completed = {h: [t for t in v if t in both] for h, v in wins.items()}
    k, n = len(wins_completed["pi"]), len(wins_completed["cc"]) + len(wins_completed["pi"])
    return dict(
        tasks=len(both), passes={h: int(sum(won[h][t] for t in both)) for h in ("cc", "pi")}, gap=g,
        sign_test_p=min(1.0, 2 * sum(math.comb(n, i) for i in range(min(k, n - k) + 1)) / 2 ** n),
        wins={h: len(v) for h, v in wins.items()}, wins_completed={h: len(v) for h, v in wins_completed.items()},
        cc_wins_where_pi_ends_at_a_limit=Counter(end["pi"][t] for t in wins["cc"] if end["pi"][t] in LIMITS),
        pi_wins_where_cc_refuses=sum(end["cc"][t] == "refusal" for t in wins["pi"]),
        rejected={h: sum(end[h][t] == "completed" and not won[h][t] for t in tasks) for h in ("cc", "pi")})


def request_size_cap_by_model() -> pd.DataFrame:
    """App. E.3: the scored TB-Science runs that end at the request-size cap, by model (rows, in the order the text
    names them) and harness (columns)."""
    e = data.end_to_end()
    runs = e[(e.benchmark == "science") & (e.ending == "request_size_cap")]
    models = ["opus55", "fable", "opus48", "sol", "luna", "kimi"]
    table = runs.groupby(["model", "harness"]).size().unstack(fill_value=0).reindex(index=models, fill_value=0)
    return table.reindex(columns=["pi", "codex", "cc"], fill_value=0)


def cap_share_of_gap() -> dict:
    """Section 7 and App. E.3: how much of the Claude Code - Pi gap with Opus 5.5 (+10.0%) the request-size cap
    explains. Each of Pi's capped runs is scored four ways: (i) Pi's pass rate over its completed runs on the tasks
    where Claude Code's run has the same outcome, (ii) the outcome of Claude Code's run on the task, (iii) the capped
    run's own verifier grade (only duan-thesis passes its tests), (upper) a pass. `share` is how much each narrows the
    gap and `left` the gap that remains."""
    runs = science()
    cc, pi = scores(runs, "cc"), scores(runs, "pi")
    pi_runs = runs[runs.harness == "pi"].set_index("task")
    capped = sorted(pi_runs.index[pi_runs.ending == "request_size_cap"])
    completed = [t for t in pi if pi_runs.ending[t] == "completed"]

    def stratum(outcome):
        same = [t for t in completed if cc[t] == outcome]
        return Fraction(sum(int(pi[t]) for t in same), len(same))

    fill = {"i": {t: stratum(cc[t]) for t in capped}, "ii": {t: cc[t] for t in capped},
            "iii": {t: Fraction(int(pi_runs.archived_verifier[t] or 0)) for t in capped},
            "upper": {t: Fraction(1) for t in capped}}
    observed = stats.success_gap(cc, pi, ("science", "opus55", "cc", "pi"))
    left = {k: stats.success_gap(cc, {**pi, **v}, (IMPUTED_STREAM, k, "opus55", "cc", "pi"))
            for k, v in fill.items()}
    return dict(capped=capped, fill=fill, observed=observed, left=left,
                share={k: observed.gap - g.gap for k, g in left.items()})


# --------------------------------------------------------------------- request-size crashes (Section 7, App. E.3)

REPORTED = re.compile(r"message size \((\d+) bytes\)")


def verifier_tests(files: dict[str, bytes]) -> tuple[int, int] | None:
    """(tests passed, tests) from the verifier's test report."""
    if "verifier/ctrf.json" not in files:
        return None
    summary = json.loads(files["verifier/ctrf.json"])["results"]["summary"]
    return summary["passed"], summary["tests"]


def read_pi(run) -> dict:
    files = data.archive_files(run["run_key"], lambda p: is_pi_session(p) or p == "verifier/ctrf.json")
    return dict(pi_requests(files), tests=verifier_tests(files))


def read_cc(run) -> dict | None:
    return cc_requests(data.archive_files(run["run_key"], is_cc_session))


def compacted_peak(calls: list[dict], overhead: float, every: int) -> float | None:
    """The largest request had the context been compacted each time it grew by `every` tokens, everything else as
    recorded. A compaction drops everything before the call that triggers it; that call still carries the whole segment.
    None when the context never grew that far."""
    base_bytes = base_ctx = peak = 0
    if max(c["ctx"] for c in calls) < every:
        return None
    for c in calls:
        peak = max(peak, c["bytes"] + overhead - base_bytes)
        if c["ctx"] and c["ctx"] - base_ctx >= every:
            base_bytes, base_ctx = c["bytes"] + overhead, c["ctx"]
    return peak


def request_sizes() -> dict:
    """Pi's and Claude Code's requests with Opus 5.5 on TB-Science, replayed from their session logs.

    Pi's replay leaves out the system prompt and tool definitions; their size is the median shortfall of the replay
    against the sizes that the provider reports when it rejects a request (`overhead`), added to every Pi request.
    """
    runs = science()
    pi = each_run(read_pi, runs[runs.harness == "pi"])
    cc = each_run(read_cc, runs[runs.harness == "cc"])
    task = dict(zip(runs.run_key, runs.task))
    crashed = runs[(runs.harness == "pi") & (runs.ending == "request_size_cap")].run_key
    reported = {k: int(REPORTED.search(pi[k]["calls"][-1]["error"]).group(1)) for k in crashed}
    overhead = statistics.median(reported[k] - pi[k]["calls"][-1]["bytes"] for k in crashed)
    cc_by_task = {task[k]: r for k, r in cc.items() if r}
    rows = []
    for k in crashed:
        calls = pi[k]["calls"]
        fatal, ok = calls[-1], [c for c in calls if c["stop"] not in ("error", "aborted")]
        sizes = cc_by_task[task[k]]["image_sizes"]
        cc_mean = sum(sizes) / len(sizes)
        text = fatal["bytes"] + overhead - fatal["image_bytes"]
        rows.append(dict(
            task=task[k], run_key=k, context=ok[-1]["ctx"], images=fatal["images"], request=reported[k],
            reencoded=text + fatal["images"] * cc_mean,
            compaction_167k=compacted_peak(calls, overhead, CC_COMPACT),
            window_200k=compacted_peak(calls, overhead, PI_200K_COMPACT),
            tests=pi[k]["tests"], image_share=fatal["image_bytes"] / (fatal["bytes"] + overhead),
            before=ok[-1]["bytes"] + overhead, added=fatal["bytes"] - ok[-1]["bytes"],
            images_before=ok[-1]["images"], cc_images=len(sizes), images_to_cap=round((CAP - text) / cc_mean),
            onset_hours=(fatal["t"] - calls[0]["t"]) / 3600, model_calls=len(calls)))
    crashes = pd.DataFrame(rows).sort_values("context").reset_index(drop=True)
    cc_ok = {k: r for k, r in cc.items() if r}
    largest = max(cc_ok, key=lambda k: cc_ok[k]["largest_request"])
    return dict(
        crashes=crashes, overhead=overhead,
        pi_largest_ok_request=max(c["bytes"] for r in pi.values() for c in r["calls"]
                                  if c["stop"] not in ("error", "aborted")) + overhead,
        pi_largest_image=max(r["max_image"] for r in pi.values()),
        pi_median_mean_image=statistics.median(r["image_bytes"] / r["images"] for r in pi.values() if r["images"]),
        cc_median_mean_image=statistics.median(sum(r["image_sizes"]) / len(r["image_sizes"])
                                               for r in cc_ok.values() if r["image_sizes"]),
        cc_largest_request=cc_ok[largest]["largest_request"],
        cc_largest_request_images=cc_ok[largest]["images_in_segment"],
        cc_largest_image=max(max(r["image_sizes"], default=0) for r in cc_ok.values()),
        cc_most_image_bytes=max(sum(r["image_sizes"]) for r in cc_ok.values()),
        cc_images_read={task[k]: len(r["image_sizes"]) for k, r in cc_ok.items()})


def table_crashes(sizes: dict | None = None) -> pd.DataFrame:
    """Table 36: Pi's four request-size crashes with Opus 5.5, and the size each fatal request would have
    had with images re-encoded as in Claude Code's run on the task, or with compaction at 167K or 183,616 tokens."""
    t = (sizes or request_sizes())["crashes"]
    mb = lambda x: "--" if x is None or pd.isna(x) else f"{x / 1e6:.2f}"
    rows = [f"{r.task} & {round(r.context / 1000)}K & {r.images} & {mb(r.request)} & {mb(r.reencoded)} & "
            f"{mb(r.compaction_167k)} & {mb(r.window_200k)} & {r.tests[0]}/{r.tests[1]} \\\\" for r in t.itertuples()]
    head = (r"Task & \begin{tabular}[b]{@{}r@{}}Context\\(tokens)\end{tabular} & Images & "
            r"\begin{tabular}[b]{@{}r@{}}Request\\(MB)\end{tabular} & \begin{tabular}[b]{@{}r@{}}Re-encoding\\only (MB)"
            r"\end{tabular} & \begin{tabular}[b]{@{}r@{}}Compaction\\at 167K (MB)\end{tabular} & "
            r"\begin{tabular}[b]{@{}r@{}}200K\\window (MB)\end{tabular} & \begin{tabular}[b]{@{}r@{}}Verifier\\tests "
            r"passed\end{tabular} \\")
    style.write_table("table36_request_size_crashes", "\n".join([
        r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule", head, r"\midrule", *rows, r"\bottomrule", r"\end{tabular}",
        ""]))
    return t


def codex_images() -> dict:
    """App. E.3: how often GPT-5.6 Sol asks Codex for an image at full detail, and the size of the images Codex sends
    back (TB-Science). In code mode, the model calls `view_image(...)` from short scripts; full detail is
    `detail: "original"`."""
    runs = science("sol")
    found = each_run(read_codex_images, runs[runs.harness == "codex"])
    calls = sum(r["calls"] for r in found.values())
    return dict(calls=calls, original=sum(r["original"] for r in found.values()) / calls,
                median_image=statistics.median(x for r in found.values() for x in r["sizes"]))


VIEW_IMAGE = re.compile(r"view_image\s*\(")
ORIGINAL = re.compile(r"detail\s*:\s*[\"']original[\"']")


def read_codex_images(run) -> dict:
    files = data.archive_files(run["run_key"], lambda p: p.startswith("agent/sessions/") and "/rollout-" in p
                               and p.endswith(".jsonl"))
    calls = original = 0
    sizes = []  # the mean base64 size of the images in each tool output that holds any
    for raw in files.values():
        for o in jsonl(raw):
            item = o.get("payload") if o.get("type") == "response_item" and isinstance(o.get("payload"), dict) else {}
            if item.get("type") == "custom_tool_call":
                script = item.get("input") or ""
                for m in VIEW_IMAGE.finditer(script):
                    args = script[m.end(): m.end() + 300]
                    calls += 1
                    original += bool(ORIGINAL.search(args[: args.find(")")] if ")" in args else args))
            elif item.get("type") in ("custom_tool_call_output", "function_call_output"):
                out = item.get("output")
                parts = out if isinstance(out, list) else out.get("content_items") if isinstance(out, dict) else []
                images = [len(x.get("image_url", "").split(",", 1)[-1]) for x in parts or []
                          if isinstance(x, dict) and x.get("type") == "input_image"]
                if images:
                    sizes.append(sum(images) / len(images))
    return dict(calls=calls, original=original, sizes=sizes)


# --------------------------------------------------------------------------- hung commands and tool timeouts (E.4)


def cc_tool_calls(files: dict[str, bytes], subagents: bool = False) -> list[dict]:
    """Each tool call in a Claude Code run's session logs (the main agent's, or also its subagents'): name, input, when
    it was called and answered, and the harness's record of its result."""
    calls = []
    for path, raw in files.items():
        if not is_cc_session(path) or ("/subagents/" in path and not subagents):
            continue
        open_calls = {}
        for e in jsonl(raw):
            if e.get("isSidechain") and not subagents:
                continue
            m = e.get("message") or {}
            content = m.get("content") if isinstance(m.get("content"), list) else []
            for b in content:
                if not isinstance(b, dict):
                    continue
                if e.get("type") == "assistant" and b.get("type") == "tool_use":
                    open_calls[b["id"]] = dict(name=b.get("name"), input=b.get("input") or {},
                                               start=seconds(e.get("timestamp")), end=None, result=None,
                                               subagent="/subagents/" in path)
                elif e.get("type") == "user" and b.get("type") == "tool_result" and b.get("tool_use_id") in open_calls:
                    c = open_calls[b["tool_use_id"]]
                    c["end"], c["result"] = seconds(e.get("timestamp")), e.get("toolUseResult")
        calls += open_calls.values()
    return calls


def pi_tool_calls(files: dict[str, bytes]) -> tuple[list[dict], list[float]]:
    """Each tool call in a Pi run's session log (name, arguments, when it was called and answered), and the time of
    each model call."""
    calls, model_calls = {}, []
    for path, raw in sorted(files.items()):
        if not is_pi_session(path):
            continue
        for e in jsonl(raw):
            m = e.get("message") or {} if e.get("type") == "message" else {}
            if m.get("role") == "assistant":
                model_calls.append(seconds(e.get("timestamp")))
                for b in m.get("content") or []:
                    if b.get("type") == "toolCall":
                        calls[b["id"]] = dict(name=b.get("name"), input=b.get("arguments") or {},
                                              start=seconds(e.get("timestamp")), end=None)
            elif m.get("role") == "toolResult" and m.get("toolCallId") in calls:
                calls[m["toolCallId"]]["end"] = seconds(e.get("timestamp"))
    return list(calls.values()), model_calls


def read_pi_tools(run) -> dict:
    files = data.archive_files(run["run_key"], lambda p: is_pi_session(p) or p == "result.json")
    tools, model_calls = pi_tool_calls(files)
    finished = json.loads(files["result.json"])["finished_at"] if "result.json" in files else None
    return dict(tools=tools, model_calls=model_calls, finished=seconds(finished))


def read_cc_tools(run) -> list[dict]:
    return cc_tool_calls(data.archive_files(run["run_key"], is_cc_session))


SHELL_TIMEOUT = re.compile(r"\btimeout\s+")  # a command wrapped in the shell's own `timeout`
WAIT_LOOP = re.compile(r"while\s+pgrep\s+-f", re.I)  # waits for a process that its own command line matches


def commands(calls: list[dict], tool: str) -> list[str]:
    """The shell commands of a run's calls to its bash tool (`Bash` in Claude Code, `bash` in Pi)."""
    return [str(c["input"].get("command", "")) for c in calls if c["name"] == tool]


def self_matching_loop(command: str) -> bool:
    """A wait loop that can match its own shell: `while ... pgrep`, or a scan of /proc/*/cmdline."""
    return bool(re.search(r"pgrep", command) and re.search(r"\bwhile\b", command)
                or re.search(r"/proc/", command) and re.search(r"cmdline", command))


def hung(pi_run: dict) -> dict | None:
    """The last tool call of a Pi run that never returned: how long it was open when the run ended, and whether it is a
    wait loop that matches its own shell."""
    still_open = [c for c in pi_run["tools"] if c["end"] is None]
    if not still_open or not pi_run["finished"]:
        return None
    c = still_open[-1]
    return dict(hours=(pi_run["finished"] - c["start"]) / 3600,
                loop=self_matching_loop(str(c["input"].get("command", ""))))


def hung_commands() -> dict:
    """App. E.4: Pi's bash tool has no default timeout, so one command that never returns can hold a run until its
    deadline. A run hangs when its last tool call is still open at the deadline after 2 h or more."""
    out = {}
    runs = science()
    pi = each_run(read_pi_tools, runs[runs.harness == "pi"])
    end = dict(zip(runs.run_key, runs.ending))
    out["opus55_hung"] = [hung(pi[k]) for k in pi if end[k] == "deadline"]
    # when Pi's runs that end at a limit outside the model begin to fail: their last model call
    out["onsets"] = [dict(hours=(pi[k]["model_calls"][-1] - pi[k]["model_calls"][0]) / 3600,
                          model_calls=len(pi[k]["model_calls"]))
                     for k in pi if end[k] in ("request_size_cap", "deadline")]
    # Fable 5: Pi's runs that hang, and the same wait loop in Claude Code
    fable = science("fable")
    fpi = each_run(read_pi_tools, fable[(fable.harness == "pi") & (fable.ending == "deadline")])
    held = [h for h in map(hung, fpi.values()) if h and h["hours"] >= 2]
    out["fable_pi_hung"] = len(held)
    out["fable_pi_hung_in_wait_loop"] = sum(h["loop"] for h in held)
    loops = [c for calls in each_run(read_cc_tools, fable[fable.harness == "cc"]).values() for c in calls
             if c["name"] == "Bash" and WAIT_LOOP.search(str(c["input"].get("command", "")))]
    out["fable_cc_wait_loops"] = len(loops)
    out["fable_cc_wait_loops_returned"] = sum(bool(c["result"].get("timedOutAfterMs")) for c in loops
                                              if isinstance(c["result"], dict))
    return out


def tool_timeouts() -> dict:
    """App. E.4: Claude Code's bash tool returns control after 2 min by default (10 min at most); how the model times
    its commands in Claude Code and Pi (Opus 5.5), and who sets Pi's timeout parameter (GPT-5.6 Sol, Fable 5)."""
    out = {}
    runs = science()
    pi = each_run(read_pi_tools, runs[runs.harness == "pi"])
    cc = each_run(read_cc_tools, runs[runs.harness == "cc"])
    end = dict(zip(runs.run_key, runs.ending))
    long_calls = {k: sum(1 for c in calls if c["end"] and c["end"] - c["start"] >= 600) for k, calls in cc.items()}
    out["cc_calls_at_10_min"] = sum(long_calls.values())
    out["cc_runs_with_calls_at_10_min"] = sum(1 for n in long_calls.values() if n)
    completed = {h: [k for k in r if end[k] == "completed"] for h, r in (("cc", cc), ("pi", pi))}
    settings = [c["input"]["timeout"] for k in completed["cc"] for c in cc[k]
                if c["name"] == "Bash" and c["input"].get("timeout") is not None]
    out["cc_timeout_settings"] = len(settings)
    out["cc_timeout_raised"] = sum(t > 120_000 for t in settings) / len(settings)  # above the 2-min default
    out["shell_timeout_runs"] = {  # share of completed runs that wrap a command in the shell's `timeout`
        h: sum(any(SHELL_TIMEOUT.search(x) for x in commands(calls[k], tool)) for k in completed[h]) / len(completed[h])
        for h, calls, tool in (("cc", cc, "Bash"), ("pi", {k: r["tools"] for k, r in pi.items()}, "bash"))}
    for model in ("sol", "fable"):
        m = science(model)
        tools = [r["tools"] for r in each_run(read_pi_tools, m[m.harness == "pi"]).values()]
        bash = [t for t in tools if any(c["name"] == "bash" for c in t)]
        out[f"{model}_pi_runs_with_bash"] = len(bash)
        out[f"{model}_pi_runs_setting_timeout"] = sum(
            any(c["name"] == "bash" and c["input"].get("timeout") is not None for c in t) for t in bash)
    return out


# ------------------------------------------------------------------------------------ subagents and task rules (E.5)

# A subagent prompt restates TB-Science's rule against looking up solutions online
NO_LOOKUP = re.compile(r"(do not|don't|no|without|never|avoid)\s+(use\s+|using\s+|access(ing)?\s+|consult(ing)?\s+)?"
                       r"(the\s+)?(internet|web|online|network|external)|offline|no web|cheat", re.I)


def read_cc_subagents(run) -> dict:
    files = data.archive_files(run["run_key"], is_cc_session)
    calls = cc_tool_calls(files, subagents=True)
    prompts = [str(c["input"].get("prompt", "")) for c in calls if c["name"] in ("Agent", "Task") and not c["subagent"]]
    web = [c["subagent"] for c in calls if c["name"] in ("WebSearch", "WebFetch")]
    return dict(subagents=sum(1 for p in files if is_cc_session(p) and "/subagents/" in p), prompts=len(prompts),
                restated=sum(bool(NO_LOOKUP.search(p)) for p in prompts), web=len(web), web_subagents=sum(web))


def subagent_prompts() -> dict:
    """App. E.5: with GPT-5.6 Sol on TB-Science, how many of Claude Code's subagent prompts restate the task's rule
    against looking up solutions online, and who makes the web searches and fetches."""
    runs = science("sol")
    found = list(each_run(read_cc_subagents, runs[runs.harness == "cc"]).values())
    with_subagents = [r["subagents"] for r in found if r["subagents"]]
    prompts = sum(r["prompts"] for r in found)
    return dict(runs=len(found), runs_with_subagents=len(with_subagents),
                median_subagents=statistics.median(with_subagents), max_subagents=max(with_subagents),
                prompts=prompts, restated=sum(r["restated"] for r in found) / prompts,
                runs_never_restating=sum(1 for r in found if r["prompts"] and not r["restated"]),
                web=sum(r["web"] for r in found), web_subagents=sum(r["web_subagents"] for r in found))


# --------------------------------------------------------------------------------------- TB4 run endings (App. E.6)

CC_STREAMS = ("native/stdout.raw", "agent/claude-code.txt")  # Claude Code's stream-json output
TB4_COLUMNS = {"ended": "Ended by the model", "output": "Output limit", "other": "Other limit", "error": "Error"}


def read_tb4(run) -> dict:
    """A TB4 run's wall time (Harbor's trial start to finish) and, for Claude Code, its final result and the tools that
    its main agent called."""
    files = data.archive_files(run["run_key"], lambda p: p in ("result.json", "verifier/result.raw") + CC_STREAMS)
    out = dict(hours=None, final="", tools=Counter())
    result = files.get("result.json") or files.get("verifier/result.raw")
    if result:
        r = json.loads(result)
        out["hours"] = (seconds(r["finished_at"]) - seconds(r["started_at"])) / 3600
    stream = next((files[p] for p in CC_STREAMS if p in files), b"")
    for e in jsonl(stream):
        if e.get("type") == "assistant" and not e.get("parent_tool_use_id"):
            out["tools"].update(b.get("name") for b in (e.get("message") or {}).get("content") or []
                                if isinstance(b, dict) and b.get("type") == "tool_use")
        elif e.get("type") == "result":
            out["final"] = e.get("result") or ""
    return out


def tb4_column(ending: str, final: str) -> str | None:
    """The column of Table 37 for a run's ending. Claude Code reports both the output limit (after three requests to
    resume) and the provider's limit of images per conversation as API errors; its final result says which. The one
    withheld run (Codex on live-database-cutover) has no recorded ending and falls in no column."""
    if not ending:
        return None
    if ending == "completed":
        return "ended"
    if ending == "output_limit" or "output token maximum" in final:
        return "output"
    if ending in ("deadline", "context_limit", "image_size_limit") or "images per conversation" in final:
        return "other"
    return "error"


def tb4() -> pd.DataFrame:
    """The scored TB4 runs of Opus 4.8 in the three harnesses, with their column of Table 37 and wall time."""
    e = data.end_to_end()
    runs = e[(e.benchmark == "tb4") & (e.model == "opus48")].copy()
    found = each_run(read_tb4, runs)
    runs["hours"] = runs.run_key.map(lambda k: found[k]["hours"])
    runs["final"] = runs.run_key.map(lambda k: found[k]["final"])
    runs["tools"] = runs.run_key.map(lambda k: found[k]["tools"])
    runs["column"] = [tb4_column(a, b) for a, b in zip(runs.ending, runs.final)]
    return runs


def table_tb4(runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """Table 37: how the scored TB4 runs end for Opus 4.8 (63 tasks, one run per task). The withheld Codex run counts
    in no column (its ending is not in the release), and its run time is missing from the median."""
    runs = tb4() if runs is None else runs
    rows = []
    for h in ("pi", "cc", "codex"):
        r = runs[runs.harness == h]
        n = r.column.value_counts().reindex(list(TB4_COLUMNS), fill_value=0)
        rows.append(dict(model="opus48", harness=h, **n.to_dict(), passed=int(r.score.sum()),
                         ended_pass=100 * r[r.column == "ended"].score.mean(), hours=r.hours.median()))
    t = pd.DataFrame(rows)
    body = [f"{data.short_name(r.model) if r.harness == 'pi' else ''} & {data.HARNESSES[r.harness]} & {r.ended} & "
            f"{r.output} & {r.other} & {r.error} & {r.passed} & {r.ended_pass:.1f} & {r.hours:.2f} \\\\"
            for r in t.itertuples()]
    head = (r"Model & Harness & \begin{tabular}[b]{@{}r@{}}Ended by\\the model\end{tabular} & "
            r"\begin{tabular}[b]{@{}r@{}}Output\\limit\end{tabular} & "
            r"\begin{tabular}[b]{@{}r@{}}Other\\limit\end{tabular} & Error & Passed & "
            r"\begin{tabular}[b]{@{}r@{}}Pass rate of runs the\\model ended (\%)\end{tabular} & "
            r"\begin{tabular}[b]{@{}r@{}}Median run\\time (h)\end{tabular} \\")
    style.write_table("table37_tb4_opus48_endings", "\n".join([
        r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule", head, r"\midrule", *body, r"\bottomrule", r"\end{tabular}",
        ""]))
    return t


def tb4_runs(runs: pd.DataFrame | None = None) -> dict:
    """App. E.6: why Pi trails on TB4 with Opus 4.8. The runs that end at an output limit, Claude Code's run that its
    output limit stops (after three requests to resume), the model calls of Pi's runs that the model ended against the
    other harnesses' on the same tasks (from the per-call records), and Claude Code's task-list tools."""
    runs = tb4() if runs is None else runs
    records = [r for r in data.percall_calls("tb4") if r["run_key"] in set(runs.run_key)]
    main_calls = {r["run_key"]: sum(1 for c in r["calls"] if c.get("role", "main") == "main") for r in records}
    pick = lambda h: runs[runs.harness == h]
    out = dict(output_limit={h: int((pick(h).column == "output").sum()) for h in data.MAIN_HARNESSES},
               cc_ended_at_output_limit=int(pick("cc").final.str.contains("output token maximum").sum()))
    out["paired_calls"] = {}
    for other in ("cc", "codex"):
        a, b = pick("pi").set_index("task"), pick(other).set_index("task")
        tasks = [t for t in a.index if a.column[t] == b.column[t] == "ended"
                 and a.run_key[t] in main_calls and b.run_key[t] in main_calls]
        x = [(main_calls[a.run_key[t]], main_calls[b.run_key[t]]) for t in tasks]
        out["paired_calls"][other] = dict(
            tasks=len(x), ratio=statistics.median(p / q for p, q in x if p and q), fewer=sum(p < q for p, q in x))
    done = pick("cc")[pick("cc").column == "ended"]
    out["cc_task_lists"] = dict(runs=len(done), using=sum(
        bool({"TodoWrite", "TaskCreate", "TaskUpdate"} & set(t)) for t in done.tools))
    return out


# ---------------------------------------------------------------------------------------- Section 7's other numbers


def text_numbers() -> dict:
    """Section 7's numbers that the tables above do not give: passes that fetched benchmark material (the release's
    `benchmark_material` flag) counted as failed, the TB-Science runs with GPT-5.6 whose Claude Code subagents fetched
    it, and TB2's pypi-server, whose server Claude Code and Codex stop."""
    e = data.end_to_end()
    sci = e[e.benchmark == "science"]
    solved = {(m, h): (int(r.score.sum()), int((r.score * (r.benchmark_material == "")).sum()))
              for (m, h), r in sci[sci.model.isin(["sol", "luna"])].groupby(["model", "harness"])}
    flagged = sci[sci.model.isin(data.GPT) & (sci.harness == "cc") & (sci.benchmark_material != "")]
    pypi = e[(e.benchmark == "tb2") & (e.task == "pypi-server")]
    stops = pypi[pypi.harness.isin(["cc", "codex"])]
    return dict(solved_as_graded_and_without_material=solved,
                cc_gpt_runs_with_material=flagged.model.value_counts().to_dict(),
                cc_gpt_passes_with_material=int(flagged.score.sum()),
                pypi_server=dict(cc_codex_failed=int((stops.score == 0).sum()), cc_codex_runs=len(stops),
                                 pi_passed=int(pypi[pypi.harness == "pi"].score.sum()),
                                 pi_runs=int((pypi.harness == "pi").sum())))
