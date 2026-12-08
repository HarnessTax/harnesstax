/**
 * HarnessTax for Pi: where this session's tokens go.
 *
 * - `/ht` shows the report in place of the editor (Enter or Esc closes it); `/ht all` shows every session on this
 *   computer, and writes a dashboard of them.
 * - The footer shows a one-line summary, refreshed after each prompt.
 * - When you quit, the report prints in your terminal; after a compaction, it is saved.
 * - It records the system prompt and tool definitions Pi sends, which Pi's session log does not keep, so the
 *   report can price each tool definition.
 *
 * Install: `pi install npm:harnesstax`. It runs the harnesstax code of the same package with `python3`, through the
 * package's launcher, or the `harnesstax` command when this file is used on its own.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Key, matchesKey, truncateToWidth, visibleWidth } from "@earendil-works/pi-tui";
import { execFile, spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HOME = process.env.HARNESSTAX_HOME ?? join(homedir(), ".harnesstax");
// The repository's launcher of its Python code: unlike `python3 -m`, it keeps the user's project folder (Pi's
// working directory) off the module path, where a project's json.py would replace Python's own.
const LAUNCHER = join(dirname(fileURLToPath(import.meta.url)), "..", "run_harnesstax.py");
const MAX_OUTPUT = 1 << 26; // 64 MB: the overview of every session can be long

/** The command that runs `harnesstax <args>`: the repository's launcher if this file sits in the repository, else
 * the installed command. */
function harnesstax(args: string[]): { file: string; args: string[] } {
  return existsSync(LAUNCHER) ? { file: "python3", args: [LAUNCHER, ...args] } : { file: "harnesstax", args };
}

/** What `harnesstax <args>` prints; if it prints nothing and fails, or cannot start, its error. */
function run(args: string[], env: NodeJS.ProcessEnv = process.env): Promise<string> {
  const c = harnesstax(args);
  return new Promise((resolve) =>
    execFile(c.file, c.args, { maxBuffer: MAX_OUTPUT, env }, (error, out, err) =>
      resolve(out || (error ? err || `harnesstax: ${error.message}` : "")),
    ),
  );
}

/** Run `harnesstax <args>` detached, so it outlives Pi; `stdout` "inherit" prints to Pi's terminal. A command that
 * cannot start (no python3, or no harnesstax) is let go: Node ends the process on an 'error' event nobody hears,
 * and that process is Pi. */
function background(args: string[], stdout: "ignore" | "inherit"): void {
  const c = harnesstax(args);
  const child = spawn(c.file, c.args, { detached: true, stdio: ["ignore", stdout, "ignore"] });
  child.on("error", () => {});
  child.unref();
}

// A number as the report writes it ("1,071", "$4.54", "<$0.01", "(43%)", "16.3K", "11.4x"): no line breaks between it
// and the word after it, as in the report's own lines (formatting.NUMBER).
const NUMBER = /^[(<~]*\$?\d[\d,.]*[%KMBx]?\)?$/;
const REPORT_WIDTH = 64; // the report's rows are at most this wide (formatting.WIDTH)
const COLOR = /\x1b\[[0-9;]*m/g; // the escape codes of the report's colors, the only ones it prints through a pipe

/** The palette HarnessTax colors the panel in (HARNESSTAX_COLOR): Pi's own dark or light theme's; for another theme,
 * "unknown", whose colors read on a dark background and a light one alike. */
function palette(ui: { theme?: { name?: string } }): string {
  try {
    const name = ui.theme?.name;
    return name === "dark" || name === "light" ? name : "unknown";
  } catch {
    return "unknown"; // no theme loaded
  }
}

/** A row without its colors: what the panel measures and wraps. */
function plain(row: string): string {
  return row.replace(COLOR, "");
}

/** The report's text fitted to a panel `width` columns wide. On a panel narrower than the report, its lines are
 * wrapped again, as the report wraps them, from the lines it wrapped (`unwrap`): wrapping its rows again left
 * fragments of a word or two. A table first gives up the spaces between its columns that it can spare (`squeeze`).
 * All of this works on the text without its colors, which `recolor` then puts back; the bar of the whole cost, as wide
 * as the report, is left out, and the bar on each row of its table still shows each share. The overview ends with
 * where its dashboard is (a link, a file, an ssh command), lines it never wraps so that they can be clicked and
 * copied: they stay whole here too. */
function panel(text: string, width: number): string[] {
  const rows = text.trimEnd().split("\n");
  if (width >= REPORT_WIDTH) return rows;
  const end = rows.findIndex((row) => plain(row) === "Dashboard") + 1 || rows.length;
  const lines = rows.slice(0, end).filter((row) => !/^[█▒]+$/.test(plain(row)));
  const fitted = squeeze(unwrap(lines.map(plain)), width).flatMap((line) => fit(line, width));
  return [...recolor(fitted, lines), ...rows.slice(end)];
}

/** `rows` in the colors of `colored`: the same text, with only spaces added or taken away (`unwrap`, `squeeze` and
 * `fit` add or take away nothing else). Each other character takes the colors of the same character in `colored`, in
 * order. A space between two characters of the same colors keeps them; another is plain, as the report leaves the
 * spaces between its pieces and before a row. */
function recolor(rows: string[], colored: string[]): string[] {
  const codes: string[] = []; // the escape codes in force at each character of `colored` that is not a space
  for (const row of colored) {
    let now = "";
    for (const piece of row.split(/(\x1b\[[0-9;]*m)/)) {
      if (piece.startsWith("\x1b[")) now = piece === "\x1b[0m" ? "" : now + piece;
      else for (const ch of piece) if (ch !== " ") codes.push(now);
    }
  }
  let k = 0; // the next character of `colored` that is not a space
  return rows.map((row) => {
    let out = "";
    let now = "";
    for (const ch of row) {
      const want = ch !== " " ? (codes[k++] ?? "") : codes[k] === now ? now : "";
      if (want !== now) out += (now ? "\x1b[0m" : "") + want;
      now = want;
      out += ch;
    }
    return out + (now ? "\x1b[0m" : "");
  });
}

/** A row of a table: its columns leave two spaces or more between words. */
function tabular(row: string): boolean {
  return /\S {2,}\S/.test(row.trim());
}

/** Lines with each table (`tabular` lines in a row, and the line of a tool's name too long for its column, between
 * two of them) narrowed towards `width`: the columns of spaces all its rows share lose spaces, the widest run first
 * and down to one space, so that its columns stay aligned. */
function squeeze(lines: string[], width: number): string[] {
  const out = [...lines];
  const inside = (k: number) => tabular(out[k]) || (out[k].trim() !== "" && tabular(out[k + 1] ?? ""));
  for (let i = 0; i < out.length; i++) {
    let j = i;
    while (j < out.length && (tabular(out[j]) || (j > i && inside(j)))) j++;
    if (j > i) {
      const rows = out.slice(i, j).map((row, k) => [i + k, row] as const).filter(([, row]) => tabular(row));
      const table = rows.map(([, row]) => row);
      const longest = Math.max(...table.map((row) => row.length));
      const lead = Math.min(...table.map((row) => row.length - row.trimStart().length)); // indentation stays
      const blank = (c: number) => table.every((row) => c >= row.length || row[c] === " ");
      const runs: { start: number; size: number }[] = [];
      for (let c = lead; c < longest; c++) {
        if (!blank(c)) continue;
        const start = c;
        while (c < longest && blank(c)) c++;
        runs.push({ start, size: c - start });
      }
      const dropped = new Set<number>();
      for (let excess = longest - width; excess > 0; excess--) {
        const run = runs.reduce((a, b) => (b.size > a.size ? b : a), { start: 0, size: 1 });
        if (run.size <= 1) break;
        run.size--;
        dropped.add(run.start + run.size); // the run's last column
      }
      rows.forEach(([k, row]) => (out[k] = row.split("").filter((_, c) => !dropped.has(c)).join("")));
      i = j;
    }
  }
  return out;
}

/** The report's lines as they were before it wrapped them at REPORT_WIDTH. A row continues the line above it when
 * it is indented two more than that line's first row, when neither is a row of a table (whose columns leave two
 * spaces or more between words), and when the row above ended with " ·" or had no room for this row's first word
 * (with the number before it, if any): the report breaks a line only where the next word does not fit. */
function unwrap(rows: string[]): string[] {
  const lines: string[] = [];
  let lead = 0;
  rows.forEach((row, i) => {
    const above = rows[i - 1] ?? "";
    const indent = row.length - row.trimStart().length;
    const words = row.trim().split(" ");
    const first = NUMBER.test(words[0]) && words.length > 1 ? `${words[0]} ${words[1]}` : words[0];
    if (i > 0 && above.trim() && row.trim() && !tabular(above) && !tabular(row) && indent === lead + 2
        && (above.endsWith(" ·") || above.length + 1 + first.length > REPORT_WIDTH)) {
      lines[lines.length - 1] += " " + row.trimStart();
    } else {
      lines.push(row);
      lead = indent;
    }
  });
  return lines;
}

/** A line fitted to `width` columns, as the report breaks its own lines: between words, each row after the first
 * indented two more than the line, and never between a number and its word ("2 compactions"); a line of items
 * separated by " · " breaks after a "·" when it can. A word wider than the panel is cut. */
function fit(line: string, width: number): string[] {
  if (width < 1) return [line];
  const lead = line.length - line.trimStart().length;
  const indent = " ".repeat(Math.max(0, Math.min(lead + 2, width - 20))); // on a very narrow panel, room for words
  const rows: string[] = [];
  let rest = line;
  let start = lead; // where the words of the current row start
  while (rest.length > width) {
    const cut = breakAt(rest, width, start);
    rows.push(rest.slice(0, cut).trimEnd());
    rest = indent + rest.slice(cut).trimStart();
    start = indent.length;
  }
  return [...rows, rest];
}

/** Where to cut `text` so that what comes before fits `width`: after the last " ·" that fits; else at the last
 * space that fits and does not follow a number; else at the last space that fits; else at `width`. A cut is never
 * at or before `start`, in the row's indentation. */
function breakAt(text: string, width: number, start: number): number {
  let item = -1, word = -1, space = -1;
  for (let i = start + 1; i <= Math.min(width, text.length - 1); i++) {
    if (text[i] !== " " || text[i - 1] === " " || text[i + 1] === "·") continue; // after a word, not before a "·"
    space = i;
    if (text[i - 1] === "·" && text[i - 2] === " ") item = i;
    if (!NUMBER.test(text.slice(text.lastIndexOf(" ", i - 1) + 1, i))) word = i;
  }
  const at = [item, word, space].find((i) => i > start);
  return at ?? width;
}

/** A value if it is a list, else an empty one. */
function list(value: unknown): any[] {
  return Array.isArray(value) ? value : [];
}

/** The text of a system prompt: a string, a block with `text` (Anthropic, Bedrock), a message with `content`
 * (OpenAI, Mistral), Google's `parts`, or a list of these. Other blocks, such as a cache point, hold none. */
function textOf(value: unknown): string {
  if (typeof value === "string") return value;
  if (Array.isArray(value)) return value.map(textOf).filter(Boolean).join("\n");
  if (value && typeof value === "object") {
    const v = value as { text?: unknown; content?: unknown; parts?: unknown };
    return textOf(v.text ?? v.content ?? v.parts);
  }
  return "";
}

/** The system and developer messages that open a list of messages (not one that only brings tools). */
function opening(messages: unknown): unknown[] {
  const all = list(messages);
  const end = all.findIndex((m) => !["system", "developer"].includes(m?.role) || (m.type ?? "message") !== "message");
  return end < 0 ? all : all.slice(0, end);
}

/** The system prompt and tool definitions of a request, wherever each of Pi's provider APIs puts them:
 * - Anthropic: `system` and `tools`; Bedrock: `system` and `toolConfig.tools`;
 * - OpenAI chat completions and Mistral: the system or developer messages that open `messages`, and `tools`;
 * - OpenAI Responses (and Azure's): the same at the start of `input`, and `tools`; Codex: `instructions`;
 * - Google: `config.systemInstruction` and the `functionDeclarations` of `config.tools`;
 * - Pi's own protocol: `context.systemPrompt` and `context.tools`.
 * A tool that loads during the session (deferred) comes in a message of its own, with a `tools` list. */
function prompt(payload: any): { system: string; tools: unknown[] } {
  const config = payload?.config ?? {};
  const context = payload?.context ?? {};
  const messages = [...list(payload?.messages), ...list(payload?.input)];
  const system = [payload?.system, payload?.instructions, config.systemInstruction, context.systemPrompt,
    opening(payload?.messages), opening(payload?.input)].map(textOf).filter(Boolean).join("\n");
  const tools = [
    ...list(payload?.tools),
    ...list(payload?.toolConfig?.tools),
    ...list(context.tools),
    ...list(config.tools).flatMap((t) => (Array.isArray(t?.functionDeclarations) ? t.functionDeclarations : [t])),
    ...messages.flatMap((m) => list(m?.tools)),
  ];
  return { system, tools };
}

export default function (pi: ExtensionAPI) {
  let recorded = "";

  // Record each new version of the system prompt and tool definitions, as the provider receives them.
  pi.on("before_provider_request", (event, ctx) => {
    const session = ctx.sessionManager.getSessionId();
    const { system, tools } = prompt(event.payload);
    const key = createHash("sha1").update(session).update(system).update(JSON.stringify(tools)).digest("hex");
    if (key === recorded) return;
    recorded = key;
    const dir = join(HOME, "pi");
    mkdirSync(dir, { recursive: true, mode: 0o700 }); // only you may read what it records: your prompts and tools
    const line = JSON.stringify({ time: new Date().toISOString(), system, tools });
    appendFileSync(join(dir, `${session}.jsonl`), line + "\n");
  });

  pi.registerCommand("ht", {
    description: "HarnessTax report of the session you are in (/ht all for every session)",
    handler: async (args, ctx) => {
      const file = ctx.sessionManager.getSessionFile();
      const env = { ...process.env, HARNESSTAX_COLOR: palette(ctx.ui) }; // colors, though the output comes by a pipe
      let text: string;
      if (args.trim() === "all") {
        ctx.ui.notify("HarnessTax: reading every session…", "info");
        text = await run(["all"], { ...env, HARNESSTAX_AGAIN: "/ht all" });  // what brings the link back here
      } else if (file) {
        text = await run(["report", file, "--harness", "pi", "--save"], env);
      } else {
        return ctx.ui.notify("HarnessTax: this session is not saved to a file.", "warning");
      }
      await ctx.ui.custom<void>((_tui, theme, _keybindings, done) => {
        const close = theme.fg("dim", "Enter or Esc to close");
        return {
          // A row wider than the panel stops Pi with an error: what still does not fit (a line of the dashboard's on
          // a narrow panel, wide characters) is cut, its colors kept. Pi measures a row without its escape codes.
          render: (width: number) =>
            [...panel(text, width), "", close].map((row) =>
              visibleWidth(row) > width ? truncateToWidth(row, width, "…") : row),
          invalidate: () => {},
          handleInput: (data: string) => {
            if (matchesKey(data, Key.enter) || matchesKey(data, Key.escape)) done();
          },
        };
      });
    },
  });

  pi.on("agent_end", async (_event, ctx) => {
    const file = ctx.sessionManager.getSessionFile();
    if (!file || !ctx.hasUI) return;
    try {
      const report = JSON.parse(await run(["report", file, "--harness", "pi", "--json"]));
      ctx.ui.setStatus("harnesstax", `HarnessTax ${report.summary}`);
    } catch {
      // the next prompt tries again
    }
  });

  pi.on("session_compact", (_event, ctx) => {
    const file = ctx.sessionManager.getSessionFile();
    if (file) background(["report", file, "--harness", "pi", "--save"], "ignore");
  });

  pi.on("session_shutdown", (event, ctx) => {
    const file = ctx.sessionManager.getSessionFile();
    if (event.reason !== "quit" || !file) return;
    // Detached, with the terminal as output: the report prints once Pi has closed its screen.
    background(["report", file, "--harness", "pi", "--save", "--tty"], "inherit");
  });
}
