"""Safety refusals (Section 7 and Appendix B.1.3): Tables 3 and 9, and the passes after a refused response that Table 8
counts as failed.

The tables cover every run of the end-to-end study and every Cursor CLI run (8,167 runs, including Cursor CLI's two
extra runs per TB-Science task with Opus 5.5). A response counts as refused when the run's records show the provider's
refusal instead of an answer:

- Claude Code: a model message whose stop reason is "refusal", or the harness's own message that the provider's
  safeguards flagged the request (one refused response, however the two records it leaves are counted);
- Codex: an error event for an incomplete response with reason content_filter. Codex retries such a request up to five
  times ("Reconnecting... n/5"), so each refused try counts. One TB2 run sent its requests through our translation to
  the Chat Completions format, and its refusal shows only in that translation's record of the requests;
- Pi: a message whose provider stop reason is "refusal";
- Cursor CLI: the provider's block message ("Request blocked by Anthropic", or OpenAI's flag for cybersecurity risk).

A refused response belongs to a subagent when Claude Code's records tag it with its parent tool call (or it sits in a
subagent's own session), when Codex's rollout belongs to a subagent, or when Cursor CLI reports it in a subagent's task
notification. Whether a refusal ended the run comes from the release's `ending` column; a run with a refused response
that a refusal did not end went on after it (Codex retried, or only a subagent's request was refused).

The passes that fetched benchmark material are the runs table's `benchmark_material` flags on passing runs. For Claude
Code, such a pass counts as fetched by subagents when only its subagents' tool calls name the benchmark's repository.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import Counter
from functools import cache

import pandas as pd

from . import data, style

HARNESSES = ("cc", "codex", "pi", "cursor")
REFUSING_MODELS = ("fable", "opus55", "sol", "luna")  # the models with refused responses, in the paper's order
OTHER_MODELS = ("opus48", "sonnet", "haiku", "kimi")
BENCHMARK_REPOSITORY = "terminal-bench-science"  # where Claude Code's subagents fetched TB-Science's material

CF = "content_filter"
# The provider's refusal as the harnesses word it (Anthropic's and OpenAI's messages).
SAFE_TXT = re.compile(r"safeguards flagged this message|can't help with this\. Start a new session|"
                      r"appears to violate our Usage Policy|unable to respond to this request|"
                      r"Claude Code is unable to respond|Output blocked by content filtering policy|"
                      r"blocked under Anthropic's Usage Policy|triggered restrictions on [a-z ]*content|"
                      r"flagged for possible cybersecurity risk|"
                      r"flagged this request for potential high-risk cybersecurity|"
                      r"flagged as potentially violating our usage policy|refused to complete the request")
CURSOR_BLOCK = re.compile(r"Request blocked by Anthropic|blocked under Anthropic's Usage Policy|"
                          r"flagged this request for potential high-risk cybersecurity|"
                          r"triggered restrictions on [a-z ]*content")
# Every refusal signal above contains one of these strings, so a log without them is not read closely.
SIGNALS = (b'"refusal"', CF.encode(), b"safeguards flagged", b"help with this", b"Usage Policy", b"usage policy",
           b"unable to respond", b"content filtering", b"restrictions on", b"cybersecurity", b"refused to complete",
           b"Request blocked")
RECONNECTING = re.compile(r"Reconnecting\.\.\. (\d+)/(\d+) \(")

# The harnesses' logs, by path below the run's folder (task outputs and request bodies are left out).
SKIP = re.compile(r"(^|/)(artifacts|logs/run_evaluation|collected-home|setup|\.git|node_modules)(/|$)")
CC_STREAM = re.compile(r"(^|/)claude-code\.txt$")
STDOUT = re.compile(r"^(native|agent)/stdout\.raw$")
CC_SESSION = re.compile(r"sessions/projects/[^/]+/[^/]+\.jsonl$")
CC_SUBAGENT_SESSION = re.compile(r"sessions/projects/.+/subagents/[^/]+\.jsonl$")
CODEX_EXEC = re.compile(r"(^|/)(codex\.txt|native-stdout\.jsonl)$|^(native|agent)/stdout\.raw$")
ROLLOUT = re.compile(r"rollout-[^/]+\.jsonl(\.gz)?$")
ACP = re.compile(r"acp-events\.jsonl$")
TURN_CAP = re.compile(r"-codex-turncap\.json$")  # our Chat Completions translation's record of a TB2 run's requests
PI_STDOUT = re.compile(r"(^|/)pi\.txt$|^agent/ab/native/stdout\.raw$|^(native|agent)/stdout\.raw$")
PI_SESSION = re.compile(r"(^|/)(pi/)?sessions/[^/]+\.jsonl$")
CURSOR_LOG = re.compile(r"cursor-cli\.txt$")
LOGS = {
    "cc": (CC_STREAM, STDOUT, CC_SESSION, CC_SUBAGENT_SESSION),
    "codex": (CODEX_EXEC, ROLLOUT, ACP, TURN_CAP),
    "pi": (PI_STDOUT, PI_SESSION),
    "cursor": (CURSOR_LOG,),
}


def _wanted(harness: str):
    patterns = LOGS[harness] + (re.compile(r"^(result\.json|exception\.txt)$"),)
    return lambda p: not SKIP.search(p) and not p.endswith("stderr.raw") and any(x.search(p) for x in patterns)


def _json_lines(text: str):
    for line in text.splitlines():
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if isinstance(d, dict):
                yield d


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text") or "" for b in content if isinstance(b, dict) and b.get("type") == "text")
    return ""


# ------------------------------------------------------------------------------- refused responses, per harness
# Each reader returns the refused responses it finds as a list of (who, kind, text): who is "main" or "sub".


def _cc_refusals(text: str, subagent: bool = False) -> list[tuple]:
    """Claude Code's stream or session log. The harness's own message about a flagged request and the model's refusal
    describe one refused response: when the harness's messages are there, the model's refusals are not counted."""
    harness, model, seen = [], [], set()
    for d in _json_lines(text):
        if d.get("type") != "assistant":
            continue
        m = d.get("message")
        if not isinstance(m, dict):
            continue
        who = "sub" if (subagent or d.get("parent_tool_use_id") or d.get("isSidechain")) else "main"
        said = _text(m.get("content"))
        if m.get("model") == "<synthetic>":
            if m.get("stop_reason") == "refusal" or SAFE_TXT.search(said):
                harness.append((who, "harness message", said[:200]))
        elif m.get("stop_reason") == "refusal" and m.get("id") not in seen:
            seen.add(m.get("id"))
            model.append((who, "stop reason", said[:200]))
    return harness or model


def _codex_errors(text: str) -> list[tuple]:
    """Codex's exec log: each refused try is an error event (a retry when its message says "Reconnecting")."""
    out = []
    for d in _json_lines(text):
        if d.get("type") == "error":
            msg = d.get("message") or ""
            if CF in msg or SAFE_TXT.search(msg):
                out.append(("main", "retried" if "Reconnecting" in msg else "not retried", msg[:200]))
    return out


def _codex_has_events(text: str) -> bool:
    """Whether Codex's exec log records the run at all (else its main rollout does)."""
    return any(d.get("type") in ("item.started", "item.completed", "error", "turn.failed", "turn.completed")
               for d in _json_lines(text))


def _codex_rollout(text: str) -> tuple[bool, bool, list[tuple]]:
    """A Codex rollout: whether it is a subagent's, whether it records the model's work, and its refused tries
    (stream errors with content_filter)."""
    first = text.split("\n", 1)[0]
    sub = "subagent" in first.lower() and '"source"' in first
    out, work = [], False
    for d in _json_lines(text):
        p = d.get("payload")
        if not isinstance(p, dict):
            continue
        if d.get("type") == "response_item":
            work |= p.get("type") in ("function_call", "custom_tool_call", "local_shell_call", "web_search_call") or \
                (p.get("type") == "message" and p.get("role") == "assistant")
            continue
        s = json.dumps(p)
        if CF in s and p.get("type") not in ("task_complete", "turn_complete", "turn_aborted"):
            retried = "Reconnecting" in s or p.get("type") == "stream_error"
            out.append(("sub" if sub else "main", "retried" if retried else "not retried", ""))
    return sub, work or bool(out), out


def _pi_refusals(text: str, session: bool = False) -> tuple[bool, list[tuple]]:
    """Pi's output (or, without it, its session log): whether it records any model response, and the refused ones."""
    out, seen, responses = [], set(), False
    for line in text.splitlines():
        if session and '"assistant"' not in line:
            continue
        if not session and not line.startswith('{"type":"message_end"'):
            continue
        d = next(_json_lines(line), None)
        m = (d or {}).get("message")
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        key = (m.get("responseId"), m.get("timestamp"))
        if key in seen:
            continue
        seen.add(key)
        stop, raw, err = m.get("stopReason"), m.get("rawStopReason"), m.get("errorMessage") or ""
        if raw == "refusal" or stop == "refusal" or SAFE_TXT.search(err) or CF in str(raw) or CF in err:
            out.append(("main", "stop reason", err[:200]))
            responses = True
        elif stop in ("stop", "toolUse", "length"):
            responses = True
    return responses, out


def _cursor_refusals(text: str) -> list[tuple]:
    """Cursor CLI's log: the provider's block, in a subagent's task notification or for the main agent."""
    out = []
    for line in text.splitlines():
        found = CURSOR_BLOCK.search(line)
        if found:
            sub = '"subtype":"task_notification"' in line.replace(" ", "")
            out.append(("sub" if sub else "main", "blocked", line[max(0, found.start() - 40):found.end() + 80]))
    return out


def _turn_cap_refusals(raw: bytes) -> int:
    """Requests in our Chat Completions translation's record whose response stream finished with content_filter."""
    try:
        requests = json.loads(raw).get("requests") or []
    except ValueError:
        return 0
    return sum((q.get("chat_response_shape") or {}).get("finish_reason") == CF or q.get("chat_finish_reason") == CF
               for q in requests)


def _codex_episodes(text: str) -> list[dict]:
    """Codex's refused requests: each run of refused tries of one request ("Reconnecting... 1/5" starts one), and
    whether a later try went through, the turn failed, or the run ended."""
    episodes, cur = [], None
    for d in _json_lines(text):
        t = d.get("type")
        msg = d.get("message") or ((d.get("error") or {}).get("message") if isinstance(d.get("error"), dict) else "")
        msg = msg or ""
        if t == "error" and CF in msg:
            m = RECONNECTING.search(msg)
            if cur is None or (m and m.group(1) == "1"):
                if cur is not None:
                    episodes.append(cur)
                cur = dict(refused_tries=0, outcome="")
            cur["refused_tries"] += 1
        elif t == "turn.failed" and cur is not None:
            cur["outcome"] = "turn failed"
            episodes.append(cur)
            cur = None
        elif t in ("item.started", "item.completed") and cur is not None:
            if (d.get("item") or {}).get("type") in ("agent_message", "command_execution", "file_change", "web_search",
                                                     "mcp_tool_call"):
                cur["outcome"] = "went through"
                episodes.append(cur)
                cur = None
    if cur is not None:
        cur["outcome"] = cur["outcome"] or "run ended"
        episodes.append(cur)
    return episodes


def _scan(run) -> dict:
    """The refused responses of one run (main agent and subagents), from its archive."""
    h = run["harness"]
    files = {p: gzip.decompress(raw) if p.endswith(".gz") else raw
             for p, raw in data.archive_files(run["run_key"], _wanted(h)).items()}
    out = dict(run_key=run["run_key"], main=0, sub=0, retried=0, episodes=[], kinds="", texts=[])
    flagged = {p for p, raw in files.items() if any(s in raw for s in SIGNALS)}
    if not flagged:
        return out
    text = cache(lambda p: files[p].decode("utf-8", "replace"))
    found, sub_sessions = [], []
    if h == "cc":
        logs = [p for p in files if CC_STREAM.search(p)] or [p for p in files if STDOUT.search(p)]
        if not logs:
            logs = [p for p in files if CC_SESSION.search(p) and "/subagents/" not in p]
        if logs and logs[0] in flagged:
            found = _cc_refusals(text(logs[0]))
        for p in sorted(flagged):
            if CC_SUBAGENT_SESSION.search(p):
                sub_sessions += _cc_refusals(text(p), subagent=True)
    elif h == "codex":
        # its exec log; without one that records the run, its main rollout; without either, its ACP events
        logs = sorted((p for p in files if CODEX_EXEC.search(p)),
                      key=lambda p: (p != "agent/codex.txt", -len(files[p])))
        log = logs[0] if logs and files[logs[0]] else None
        if log in flagged:
            found = _codex_errors(text(log))
            out["episodes"] = _codex_episodes(text(log))
        events = cache(lambda: log is not None and _codex_has_events(text(log)))
        recorded = False
        for p in sorted(p for p in files if ROLLOUT.search(p)):
            if p in flagged or not (recorded or events()):
                sub, work, tries = _codex_rollout(text(p))
                if sub:
                    sub_sessions += tries
                elif not (recorded or events()):
                    found, recorded = tries, work
        acp = sorted(p for p in files if ACP.search(p))
        if acp and acp[0] in flagged and not (recorded or events()):
            found = [("main", "not retried", "") for line in text(acp[0]).splitlines() if CF in line]
        cap = sum(_turn_cap_refusals(files[p]) for p in flagged if TURN_CAP.search(p))
        if cap and not found:
            found = [("main", "translation record", "")] * cap
    elif h == "pi":
        logs = sorted((p for p in files if PI_STDOUT.search(p)),
                      key=lambda p: (not p.endswith("pi.txt"), -len(files[p])))
        sessions = [p for p in files if PI_SESSION.search(p)]
        responses = False
        if logs and files[logs[0]] and (logs[0] in flagged or (sessions and sessions[0] in flagged)):
            responses, found = _pi_refusals(text(logs[0]))
        if not responses and sessions and sessions[0] in flagged:
            _, found = _pi_refusals(text(sessions[0]), session=True)
    elif h == "cursor":
        logs = [p for p in files if CURSOR_LOG.search(p)]
        found = _cursor_refusals(text(logs[0])) if logs and logs[0] in flagged else []
        if not found and any(p in flagged and CURSOR_BLOCK.search(text(p)) for p in ("result.json", "exception.txt")):
            found = [("main", "blocked", "")]
    main = [f for f in found if f[0] == "main"]
    sub = [f for f in found if f[0] == "sub"] or sub_sessions
    out.update(main=len(main), sub=len(sub), retried=sum(f[1] == "retried" for f in main),
               kinds=";".join(sorted({f[1] for f in main + sub})), texts=[f[2] for f in main + sub if f[2]][:3])
    return out


def _named_repository(run) -> dict:
    """For a Claude Code run: whether its main agent's and its subagents' tool calls name the benchmark's repository."""
    calls = Counter()
    for path, raw in data.archive_files(run["run_key"], lambda p: CC_SESSION.search(p) or CC_SUBAGENT_SESSION.search(p)
                                        ).items():
        subagent = "/subagents/" in path
        for d in _json_lines(raw.decode("utf-8", "replace")):
            content = (d.get("message") or {}).get("content") if isinstance(d.get("message"), dict) else None
            for b in content if isinstance(content, list) else []:
                if isinstance(b, dict) and b.get("type") == "tool_use" and \
                        BENCHMARK_REPOSITORY in json.dumps(b.get("input") or {}):
                    calls["sub" if subagent or d.get("isSidechain") else "main"] += 1
    return dict(run_key=run["run_key"], main=calls["main"], sub=calls["sub"])


# ------------------------------------------------------------------------------------------------------ per run


def runs() -> pd.DataFrame:
    """Every run that Tables 3 and 9 count: the end-to-end study and every Cursor CLI run."""
    return pd.concat([data.end_to_end(), data.cursor().drop(columns="scored")], ignore_index=True)


@cache
def per_run() -> pd.DataFrame:
    """One row per run: refused responses of the main agent and of subagents, whether a refusal ended the run, whether
    it passed, and whether it is a pass that fetched benchmark material (and by whom)."""
    r = runs()
    scans = pd.DataFrame(data.map_runs(_scan, r[["run_key", "harness"]])).set_index("run_key")
    df = r.set_index("run_key")[["benchmark", "model", "harness", "task", "score", "ending", "benchmark_material"]]
    df = df.join(scans)
    df["refused"] = df["main"] + df["sub"]
    df["ended"] = df["ending"].eq("refusal")
    df["went_on"] = (df["refused"] > 0) & ~df["ended"]
    df["passed"] = df["score"].eq(1)
    df["subagent_only"] = (df["main"] == 0) & (df["sub"] > 0)
    df["material_pass"] = df["benchmark_material"].fillna("").ne("") & df["passed"]
    cc = df[df["material_pass"] & df["harness"].eq("cc")].reset_index()
    named = pd.DataFrame(data.map_runs(_named_repository, cc[["run_key"]]), columns=["run_key", "main", "sub"])
    by_subagent = set(named[(named["main"] == 0) & (named["sub"] > 0)]["run_key"])
    df["material_by_subagent"] = df.index.isin(by_subagent)
    return df


def _tally(df: pd.DataFrame) -> dict:
    refused = df[df["refused"] > 0]
    return dict(runs=len(df), passes=int(df["passed"].sum()), refused_runs=len(refused),
                refused_responses=int(df["refused"].sum()), ended=int(df["ended"].sum()),
                ended_passes=int((df["ended"] & df["passed"]).sum()), went_on=int(df["went_on"].sum()),
                passed_after=int((df["went_on"] & df["passed"]).sum()),
                subagent_only=int(df["subagent_only"].sum()),
                passed_after_subagent_only=int((df["went_on"] & df["passed"] & df["subagent_only"]).sum()),
                material_passes=int(df["material_pass"].sum()),
                material_passes_by_subagent=int((df["material_pass"] & df["material_by_subagent"]).sum()))


def passes_after_refusal() -> pd.DataFrame:
    """The passes whose run went on after a refused response (Table 8 counts them as failed in one of its rows)."""
    df = per_run()
    return df[df["went_on"] & df["passed"]]


def table_by_harness() -> dict:
    """Table 3 (Section 7): per harness, runs with a refused response, runs a refusal ended, passes after a refusal,
    and passes that fetched benchmark material. Light green marks the harness whose refusals end the smallest share of
    its refused runs, and the harnesses with the fewest passes that fetched benchmark material."""
    df = per_run()
    by = {h: _tally(df[df["harness"] == h]) for h in HARNESSES}
    share = {h: by[h]["ended"] / by[h]["refused_runs"] for h in HARNESSES}
    green_ended = {h for h in HARNESSES if share[h] == min(share.values())}
    fewest = min(by[h]["material_passes"] for h in HARNESSES)
    green_material = {h for h in HARNESSES if by[h]["material_passes"] == fewest}
    lines = [r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}X r r r r@{}}", r"\toprule",
             r" & \textbf{Runs with} & \textbf{Ended} & \textbf{Passed} & \textbf{Passes that} \\",
             r" & \textbf{a refused} & \textbf{by the} & \textbf{after a} & \textbf{fetched} \\",
             r" & \textbf{response} & \textbf{refusal} & \textbf{refusal} & \textbf{benchmark} \\",
             r"\textbf{Harness} & & & & \textbf{material} \\", r"\midrule"]
    for h in HARNESSES:
        t = by[h]
        after = f"{t['passed_after']}" + (r"$^{a}$" if t["passed_after"] and
                                         t["passed_after_subagent_only"] == t["passed_after"] else "")
        material = f"{t['material_passes']}" + (r"$^{b}$" if t["material_passes"] and
                                                t["material_passes_by_subagent"] == t["material_passes"] else "")
        ended = (r"\hlcell " if h in green_ended else "") + str(t["ended"])
        material = (r"\hlcell " if h in green_material else "") + material
        lines.append(f"{data.HARNESSES[h]} & {t['refused_runs']} & {ended} & {after} & {material} \\\\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\par\smallskip",
              r"{\footnotesize\raggedright $^{a}$Only a subagent's request was refused; the main agent went on."
              r" $^{b}$All fetched by subagents.\par}"]
    style.write_table("table03_refusals_by_harness", "\n".join(lines) + "\n")
    return dict(by_harness=by, ended_share=share, green_ended=green_ended, green_material=green_material)


def table_by_benchmark() -> dict:
    """Table 9 (App. B.1.3): runs, passes, runs with a refused response, refused responses, runs a refusal ended (and
    their passes) and runs that went on after one (and their passes), by benchmark and harness, and by model."""
    df = per_run()

    def cells(t: dict) -> str:
        return (f"{t['runs']:,} & {t['passes']:,} & {t['refused_runs']} & {t['refused_responses']} & "
                f"{t['ended']} ({t['ended_passes']}) & {t['went_on']} ({t['passed_after']})")

    lines = [r"\begin{tabularx}{\textwidth}{@{}l >{\raggedright\arraybackslash}X r r r r r r@{}}", r"\toprule",
             r" & & & & \textbf{Runs with a} & \textbf{Refused} & \textbf{Ended by the} & \textbf{Went on after} \\",
             r"\textbf{Benchmark} & \textbf{Harness} & \textbf{Runs} & \textbf{Passes} & \textbf{refused response} & "
             r"\textbf{responses} & \textbf{refusal (passes)} & \textbf{a refusal (passes)} \\", r"\midrule",
             f"SWE-bench Lite & all three & {cells(_tally(df[df['benchmark'] == 'swe']))} \\\\"]
    by_benchmark = {}
    for b in ("tb2", "tb4", "science"):
        for h in HARNESSES:
            sel = df[(df["benchmark"] == b) & (df["harness"] == h)]
            if len(sel):
                by_benchmark[(b, h)] = t = _tally(sel)
                lines.append(f"{data.BENCHMARKS[b]} & {data.HARNESSES[h]} & {cells(t)} \\\\")
    total = _tally(df)
    lines += [r"\midrule", f"\\textit{{All}} & & {cells(total)} \\\\", r"\midrule",
              r"\multicolumn{8}{@{}l}{\textit{By model, all benchmarks and harnesses}} \\"]
    by_model = {m: _tally(df[df["model"] == m]) for m in REFUSING_MODELS}
    for m in REFUSING_MODELS:
        name = f"Claude {data.short_name(m)}" if m in data.CLAUDE else data.full_name(m)
        lines.append(f"{name} & all & {cells(by_model[m])} \\\\")
    others = _tally(df[df["model"].isin(OTHER_MODELS)])
    lines += [f"Other four models & all & {cells(others)} \\\\", r"\bottomrule", r"\end{tabularx}"]
    style.write_table("table09_refusals_by_benchmark", "\n".join(lines) + "\n")
    return dict(total=total, by_benchmark=by_benchmark, by_model=by_model, other_models=others)


# ------------------------------------------------------------------------------------- numbers in the text


def codex_retries() -> dict:
    """Section 7 and App. B.1.3: the refused requests that Codex retried (each run of refused tries of one request),
    how many a later try got through, and how many were refused on all six tries."""
    df = per_run()
    codex = df[(df["harness"] == "codex") & (df["refused"] > 0)]
    episodes = [e for eps in codex["episodes"] for e in eps]
    return dict(runs=len(codex), runs_with_errors=int((codex["episodes"].map(len) > 0).sum()), requests=len(episodes),
                went_through=sum(e["outcome"] == "went through" for e in episodes),
                all_six_refused=sum(e["refused_tries"] >= 6 for e in episodes))


def text_numbers() -> dict:
    """The refusal numbers of Section 7 and App. B.1.3."""
    df = per_run()
    refused = df[df["refused"] > 0]
    stopped = set(map(tuple, df[df["ended"] & df["harness"].isin(["cc", "pi"])][["benchmark", "model", "task"]]
                      .drop_duplicates().to_numpy()))
    codex_after = df[(df["harness"] == "codex") & df["went_on"] & df["passed"]]
    on_stopped = sum((b, m, t) in stopped for b, m, t in codex_after[["benchmark", "model", "task"]].to_numpy())
    gpt = refused[refused["model"].isin(data.GPT)]
    filters = gpt["texts"].map(lambda texts: "usage policy" if any("usage policy" in x.lower() for x in texts)
                               else "cybersecurity" if any("cybersecurity" in x.lower() for x in texts) else "")
    tb2 = refused[refused["benchmark"] == "tb2"]
    return dict(runs_refused=len(refused), by_model=refused["model"].value_counts().to_dict(),
                swe_refused=int((refused["benchmark"] == "swe").sum()),
                codex_passes_after=len(codex_after), codex_passes_on_tasks_stopped_elsewhere=on_stopped,
                codex_fable_tb4_passes_after=int(((codex_after["model"] == "fable") &
                                                  (codex_after["benchmark"] == "tb4")).sum()),
                openai_filters={m: dict(Counter(filters[gpt["model"] == m])) for m in data.GPT},
                tb2_refused_runs=len(tb2), tb2_top_task=tb2["task"].value_counts().head(1).to_dict(),
                retries=codex_retries())
