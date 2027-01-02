# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Pi coding agent harness (`@earendil-works/pi-coding-agent`).

Runs one headless Pi session per task. Pi runs in the serve container while the
task's files live in the task container. `task-tools.ts` replaces Pi's built-in
`read`, `write`, `edit`, and `bash` tools with versions that operate on the task
container through `taskbridge.Relay`, and the task's MCP servers are proxied
through the same relay. Pi's agent loop handles model calls, tool execution,
retries, and conversation compaction, returning its last response as the final
message.

The model is configured from the environment variables set by the evaluator in
`models.json` for each task. Claude and Gemini models use their native APIs
under Pi's built-in provider names (`anthropic` and `google`) so Pi's catalog
supplies their limits, thinking support, and image input capabilities. Any other
model uses the OpenAI-compatible `MODEL_BASE_URL` and `MODEL_API_KEY` under a
custom `model` provider with `UNKNOWN_MODEL` limits.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import time
import os
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any

import taskbridge

HERE = pathlib.Path(__file__).resolve().parent
# npm ci, from package-lock.json
PI = shutil.which("pi") or str(HERE / "node_modules" / ".bin" / "pi")
# pi's --thinking level: off, minimal, low, medium, high, xhigh or max
THINKING = "high"  # gpt-oss-120b: sponsored default is high; max is a Claude level
# Stop pi this long before the deadline. 90 s proved too little on the
# OVH dev route (runs 22/23: pi stopped at 4448 s, then the archive probe
# + packaging fallback could not finish before the evaluator deadline,
# so solve() was killed and artifacts came back empty). 600 s leaves
# room for probe, deterministic packaging and the final summary.
STOP_BEFORE_SEC = 600
# While pi runs, checkpoint-package archive deliverables this often, so
# a hard kill at the deadline still leaves a valid archive on disk.
CHECKPOINT_INTERVAL_SEC = 300
CATALOG_TIMEOUT_SEC = 30
# Request features the Google Cloud route for Claude refuses. pi leaves them
# out, and the Anthropic API works without them too.
COMPAT = {
    "supportsStrictTools": False,
    "supportsMidConvoEffort": False,
    "supportsMidConvoSystemMessages": False,
    "supportsMidConvoToolChanges": False,
}
# A model pi's catalog does not know gets these limits; tune them for yours.
UNKNOWN_MODEL = {"input": ["text"], "contextWindow": 128000, "maxTokens": 16384}
# Appended to Pi's system prompt for every task. Deliberately generic: it
# encodes working discipline (inventory first, draft early, verify, wrap up),
# never task-specific answers. {workdir} and {budget} are filled in solve().
NOTE = """\
You are working on an engineering task. Your tools act on the task's Linux
container, whose working directory is {workdir}; it has no internet access.
Your total time budget is {budget}. There is no user to ask: never stall on
a question, never end a turn with a plan or narration ("let me check...",
"now I will...") while work remains -- make the next tool call instead. Your
only final reply is the summary described at the end. Your first
response must be a tool call, not text: a reply that claims
completion without any tool call has done nothing, because only
tool calls read or write the task container.

1. Inventory before acting. Read the whole instruction first, then list every
deliverable: exact path, filename, format, and any required structure
(sections, sheets, columns, schema fields, zip layout, code entry point and
its arguments/defaults), plus any required actions in external systems
reached through MCP tools. Graders check exact paths and formats, so copy
names character for character. Then inspect the starting files: identify
which documents govern (latest revision, transmittal, criteria) and which
are superseded or not applicable, and note conflicts between sources, the
dates they speak as of, and any template whose styles, sheets, or live
formulas you must preserve rather than rebuild. At the same time start a
claims ledger (checkpoint 1 of the consistency audit in section 7): every
key value that will appear in more than one place, with its unit, its
source document and revision/date, and where it must appear. Keep one
authoritative source for each such value -- the calculation script or
workbook that produces it -- and derive reports, tables, and summaries
from that source instead of hand-copying numbers between files; keep the
ledger itself in scratch unless a deliverable asks for it.

2. Draft early, then refine. Within roughly the first 15% of the budget,
write a valid, openable first version of every file deliverable at its final
path (correct format and skeleton, best current content), before optional
polish and before external-system bookkeeping. Keep every deliverable valid
at all times thereafter: build replacements in a scratch file and move them
into place, so being stopped at any moment still leaves a gradable file.
Keep scratch work out of deliverable folders and archives. If any
deliverable is an archive (e.g. a .zip at an exact path), create that
archive itself in this first draft pass -- a valid, non-empty zip holding
the current draft files at the required layout -- and re-create it after
every material change to its contents; loose component files next to a
missing archive score nothing. Never end a turn while a required archive
is missing or empty: package the best files you have first. As soon as the
first versions exist, run checkpoint 2 of the consistency audit: compare
each claims-ledger value across the report, calculation tables, and script
output, and fix disagreements at the authoritative source, then propagate
-- never patch a downstream copy to match another downstream copy. If sources
conflict or data is missing, pick the interpretation the governing document
supports, record it as a stated assumption in the deliverable, and proceed;
never fabricate missing data, signatures, approvals, or citations.

3. Compute, do not eyeball. Do arithmetic in a script, keep full precision
until the final rounding, and cross-foot totals. Check units and dimensions
on every quantity (unit system, per-unit basis, one-way vs round-trip
lengths, line-to-line vs line-to-neutral, kW vs kVA, dates and currency).
Cite standards, codes, and clauses only when you are confident of the
number and the edition the task specifies; prefer tables and criteria given
in the task files over memory, and where a value comes from memory or
judgement, label it as an assumption instead of dressing it as a citation.
Recompute headline results by an independent route (different formula,
bounds, or sanity magnitude) before trusting them.

4. Electrical work, when the task is electrical. First classify every rule
you apply as code-required (the adopted code and edition the task
specifies), project-specification, or recommended practice, and say which;
never present a recommendation as a code failure, and never let a generic
rule override an explicit project criterion -- where they differ, follow
the governing document and note the difference. Apply each check only
where its conditions hold, and check the stated exceptions before sizing:
the 125% factor applies to continuous loads as the code defines them and
where it requires it (not to every load, and not where a listed 100%-rated
assembly or a load-specific rule such as motors or HVAC governs instead);
ampacity derating (ambient, bundling/conduit fill, termination temperature
rating) applies per the actual installation conditions, with any code
exceptions for short nipples or spare conductors checked, not assumed;
voltage drop is checked on the correct length (one-way vs round-trip) and
power-factor basis against the limit the task actually states -- a
percentage guideline is a recommendation unless the code or specification
adopts it as a requirement, so report it as such. Keep interrupting rating
(AIC, of the overcurrent device) distinct from short-circuit current
rating (SCCR, of equipment and panels): each must meet the available fault
current at its point, a series rating counts only as a listed/tested
combination, and neither rating substitutes for the other. Then check
conductor withstand, grounding and bonding (equipment grounding conductor
sized from the overcurrent device, grounding electrode conductor,
separately derived systems), overcurrent device sizing and
coordination/selectivity where required, raceway fill, and that equipment
ratings (voltage, enclosure) match the system. State the load basis
(connected vs demand) behind every number. Cite NEC (or the specified
code) articles only when certain of the article and edition; otherwise
describe the requirement without inventing a clause number or table value.

5. External systems. Do file deliverables first. Before creating or changing
records through MCP tools, check current state so you do not duplicate an
action that already happened; after acting, read back to confirm, and keep
other parties' confidential data out of shared locations. Record any IDs you
create for the final summary.

6. Time budget. Aim to have a complete draft by about half the budget and
reserve the last 10% for the self-check below and the summary. If a line of
investigation is not converging, fall back to the best defensible
interpretation, document it, and move on; a complete, checked deliverable
beats a perfect fragment.

7. Self-check before finishing. Re-read the instruction against your
inventory and verify, by opening or listing the actual files: every
deliverable exists at the exact path with the exact name (list it with
ls -l and check the size is non-zero); archives exist, are non-empty, and
contain exactly the required entries at the required level (list the
archive contents, e.g. unzip -l, and confirm every required entry is
present and non-empty -- if the archive is missing or empty, package the
existing deliverable files into it immediately, before anything else); documents and
workbooks open, required sheets/columns/fields are present, formulas are
live where the template had them, and no placeholder, bracket, or TODO
remains; code deliverables run from a clean state the way the instruction
invokes them (fresh directory or clean environment, only the inputs the
instruction provides, no leftover scratch state); and every required item
in the instruction is answered somewhere. Then run checkpoint 3, the
cross-file consistency audit, against the claims ledger from section 1:
for every key value, confirm the report, calculation tables, script output,
and final summary carry the same number (to the stated rounding), the same
unit and basis, and the same source revision and date; confirm totals
cross-foot between files, revision labels and dates agree everywhere they
appear, and no file still cites a superseded revision. A value that
disagrees is fixed at its authoritative source and propagated to every
copy, then the audit is re-run on the changed values. Fix what the checks
find, then reply with a concise summary: each deliverable and
its exact path, the key results and decisions, the checks you ran, and any
assumptions or open items. That summary is read alongside the files, so
make it accurate and complete, not a progress report."""

# A second Pi pass (verification or rescue) runs only when the first pass
# leaves plenty of budget unused, or ends mid-work. See solve().
VERIFY_MIN_LEFT_SEC = 1500
VERIFY_MIN_LEFT_FRACTION = 0.2
VERIFY_CAP_SEC = 2700
RESCUE_MIN_LEFT_SEC = 1500  # STOP_BEFORE (600) + a usable rescue window; a rescue starting inside the reserve eats it (time_share caps reserve at half of left)
# A pass with zero tool calls did nothing at all, however confident its
# final message sounds; rescue it even on short tasks (e.g. a 600 s smoke
# task, where RESCUE_MIN_LEFT_SEC can never be met).
ZERO_TOOL_RESCUE_MIN_LEFT_SEC = 150
# Openers that mark a short assistant message as mid-work narration rather
# than a final summary.
_NARRATION_OPENERS = (
    "let me", "now ", "next,", "next i", "i'll", "i will now",
    "checking", "first, let", "[tool call]",
)
# Words that mark even a short "Now ..." message as a completion report.
_COMPLETION_WORDS = (
    "complete", "delivered", "wrote", "written", "saved", "finished",
    "done", "submitted", "uploaded",
)


def looks_like_narration(text: str) -> bool:
  """Returns True for short mid-work narration, not a final summary."""
  stripped = text.strip()
  if not stripped:
    return True
  if len(stripped) > 300:
    return False
  lowered = stripped.lower()
  if any(word in lowered for word in _COMPLETION_WORDS):
    return False
  return (
      lowered.startswith(_NARRATION_OPENERS)
      or "let me " in lowered
      or stripped.endswith(":")
  )


def second_pass_decision(
    final_message: str,
    left: float | None,
    budget: Any,
    tool_calls: int | None = None,
) -> str | None:
  """Decides whether a second pass runs, and which kind.

  Evidence-gated: a rescue pass runs only on concrete evidence that the
  first pass ended mid-work (its final message is narration, not a
  summary) with enough absolute time left to finish the work; a
  verification pass runs only when the first pass finished but left both
  a large absolute amount and a large fraction of the budget unused
  (dual absolute + percentage control, so neither a short task with a
  big fraction left nor a long task with a big absolute remainder alone
  triggers an audit). Otherwise no second pass runs at all.

  Args:
    final_message: The first pass's recorded final message.
    left: Seconds left before the deadline, or None if unknown.
    budget: Total budget in seconds (`limits.agent_timeout_sec`), if known.

  Returns:
    `"rescue"`, `"verify"`, or None.
  """
  if tool_calls == 0 and (
      left is None or left > ZERO_TOOL_RESCUE_MIN_LEFT_SEC
  ):
    # Disk evidence of the strongest kind: no tool call means no file was
    # read, written, or checked, so a completion claim is certainly false.
    return "rescue"
  if looks_like_narration(final_message) and (
      left is None or left > RESCUE_MIN_LEFT_SEC
  ):
    return "rescue"
  if (
      left is not None
      and left > VERIFY_MIN_LEFT_SEC
      and (
          not isinstance(budget, (int, float))
          or budget <= 0
          or left > VERIFY_MIN_LEFT_FRACTION * budget
      )
  ):
    return "verify"
  return None


def second_pass_stop_before(decision: str, left: float) -> float:
  """Seconds before the deadline at which a second pass must stop.

  A rescue pass gets all remaining time but the usual reserve; a
  verification pass is capped at `VERIFY_CAP_SEC` and at half the time
  left (whichever the dual cap yields), so the audit cannot eat the
  whole remaining budget.

  Args:
    decision: `"rescue"` or `"verify"`, from `second_pass_decision`.
    left: Seconds left before the deadline (known, not None).

  Returns:
    The `stop_before_sec` to pass to `run_process`.
  """
  if decision == "rescue":
    return STOP_BEFORE_SEC
  cap = min(VERIFY_CAP_SEC, max(900.0, left / 2))
  return max(STOP_BEFORE_SEC, left - cap)


def provider() -> tuple[str, dict[str, Any]]:
  """Returns the Pi provider name and its `models.json` entry.

  Returns:
    A tuple of `(provider_name, provider_config)`.
  """
  if os.environ.get("ANTHROPIC_BASE_URL"):
    return "anthropic", {
        "baseUrl": os.environ["ANTHROPIC_BASE_URL"],
        "api": "anthropic-messages",
        "apiKey": "$ANTHROPIC_API_KEY",
        "compat": COMPAT,
    }
  if os.environ.get("GOOGLE_GEMINI_BASE_URL"):
    return "google", {
        "baseUrl": os.environ["GOOGLE_GEMINI_BASE_URL"] + "/v1beta",
        "api": "google-generative-ai",
        "apiKey": "$GEMINI_API_KEY",
    }
  return "model", {
      "baseUrl": os.environ["MODEL_BASE_URL"],
      "api": "openai-completions",
      "apiKey": "$MODEL_API_KEY",
  }


def in_catalog(name: str, model: str, env: dict[str, str]) -> bool:
  """Checks whether Pi's built-in model catalog recognizes `model`.

  If the probe hangs beyond `CATALOG_TIMEOUT_SEC` or fails, returns `False` so
  the model is configured explicitly with `UNKNOWN_MODEL` limits.

  Args:
    name: Provider name (`anthropic`, `google`, or `model`).
    model: Model identifier string.
    env: Subprocess environment variables for the Pi CLI probe.

  Returns:
    `True` if `(name, model)` appears in `pi --list-models`, else `False`.
  """
  try:
    out = subprocess.run(
        [PI, "--offline", "--list-models", model],
        env=env,
        capture_output=True,
        text=True,
        timeout=CATALOG_TIMEOUT_SEC,
        check=False,
    ).stdout
  except (subprocess.TimeoutExpired, OSError):
    return False
  return any(line.split()[:2] == [name, model] for line in out.splitlines())


def configure(
    agent_dir: pathlib.Path,
    relay: taskbridge.Relay,
    session: taskbridge.Session,
    env: dict[str, str],
) -> tuple[str, str]:
  """Writes Pi's model, settings, and MCP configuration files for a task.

  Args:
    agent_dir: Directory where Pi reads its configuration files.
    relay: Local HTTP relay for the task container and its MCP servers.
    session: Active task session.
    env: Environment dictionary passed to Pi subprocesses.

  Returns:
    A tuple of `(provider_name, model_name)`.
  """
  model = os.environ["MODEL_NAME"]
  name, config = provider()
  models = agent_dir / "models.json"
  # `pi --list-models` reads the provider here
  models.write_text(json.dumps({"providers": {name: config}}), encoding="utf-8", newline="\n")
  if not in_catalog(name, model, env):
    config["models"] = [{"id": model, "name": model, **UNKNOWN_MODEL}]
    models.write_text(json.dumps({"providers": {name: config}}), encoding="utf-8", newline="\n")
  settings = {
      "defaultProjectTrust": "never",
      "quietStartup": True,
      "cacheWarming": "off",
      "retry": {"maxRetries": 6, "maxAgentDelayMs": 60000},
  }
  (agent_dir / "settings.json").write_text(json.dumps(settings), encoding="utf-8", newline="\n")
  servers = {
      s["name"]: {"url": relay.mcp_url(s["name"]), "timeout": 300}
      for s in session.mcp_servers
  }
  (agent_dir / "mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8", newline="\n")
  return name, model


class Run:
  """Tracks JSON stream events from a single Pi subprocess run.

  With `commit` set (the first pass), each assistant text updates
  `session.final_message` live, so a timeout or cancel still leaves the
  latest summary for the graders -- except that short mid-work narration
  never overwrites a substantial summary already recorded. A verification
  pass runs with `commit` unset and only replaces the summary if it
  finishes cleanly, so being stopped mid-check cannot lose the first
  pass's summary.
  """

  def __init__(
      self, session: taskbridge.Session, model: str, commit: bool = True
  ):
    self.session, self.model, self.replies = session, model, 0
    self.tool_calls = 0
    self.commit = commit
    self.last_text = ""
    # Last model errorMessage (stopReason == "error"), kept so solve()'s
    # RuntimeErrors carry it instead of it living only in the session log
    # (F4 observability, 2027-01-02: run#26 failures had tokens=null and
    # no replies/tool_calls fields, so the raise text is the evidence).
    self.last_error = ""

  async def on_event(self, event: dict[str, Any]) -> None:
    """Processes a parsed JSON event from Pi, updating final message and usage.

    Args:
      event: Decoded JSON event dictionary from Pi's stdout stream.
    """
    kind, message = event.get("type"), event.get("message") or {}
    if kind == "message_end" and message.get("role") == "assistant":
      self.replies += 1
      text = "\n".join(
          b.get("text", "")
          for b in message.get("content") or []
          if b.get("type") == "text"
      )
      if text.strip():
        self.last_text = text.strip()
        if self.commit and not (
            looks_like_narration(self.last_text)
            and len(self.session.final_message) > 300
        ):
          self.session.final_message = self.last_text
      if message.get("stopReason") == "error":
        self.last_error = str(message.get("errorMessage") or "")[:500]
        await self.session.log(
            f"pi: model error: {message.get('errorMessage')}"
        )
      # input_tokens counts cached prompt tokens too
      u = message.get("usage") or {}
      await self.session.usage(
          self.model,
          input_tokens=u.get("input", 0)
          + u.get("cacheRead", 0)
          + u.get("cacheWrite", 0),
          output_tokens=u.get("output", 0),
          cache_read_tokens=u.get("cacheRead", 0),
      )
    elif kind == "tool_execution_start":
      self.tool_calls += 1
      await self.session.log(
          f"pi: {event.get('toolName')} {json.dumps(event.get('args'))[:300]}"
      )
    elif kind in ("auto_retry_start", "compaction_start"):
      await self.session.log(f"pi: {kind} {json.dumps(event)[:300]}")

  async def on_line(self, line: bytes) -> None:
    """Parses a raw stdout line from Pi as JSON and forwards it to `on_event`.

    Args:
      line: Raw line bytes emitted by Pi.
    """
    try:
      event = json.loads(line)
    except ValueError:
      return
    if isinstance(event, dict):
      await self.on_event(event)


def second_pass_prompt(
    session: taskbridge.Session,
    rescue: bool,
    missing_archives: list[str] | None = None,
    zero_tool_calls: bool = False,
) -> str:
  """Builds the stdin prompt for a verification or rescue Pi pass.

  The new Pi session has no memory of the first pass, so it gets the
  original instruction verbatim and the first pass's summary (which it is
  told not to trust). Generic audit instructions only; no task content is
  added by the harness itself.

  Exception (F4, 2027-01-02): a zero-tool rescue gets a short, bounded
  prompt instead. The old rescue prompt was longer than the first pass
  (lead + discipline + 4000-char summary + full instruction), so if the
  first pass died on request size or reasoning eating the output cap,
  the rescue deterministically repeated the same death (run#26). The
  short prompt only demands tool calls first (list the workdir, create
  deliverable skeletons), drops the discipline block, truncates the
  previous summary to 1000 chars, and bounds the instruction to a
  head+tail excerpt (the deliverable spec usually sits at either end;
  the agent must confirm exact paths from the files on disk). Total
  prompt size is capped regardless of instruction length.
  """
  if rescue and zero_tool_calls:
    archive_note = ""
    if missing_archives:
      archive_note = (
          " A disk check found these required archive deliverables"
          " missing or empty: " + ", ".join(missing_archives)
          + ". Package existing component files into each archive at"
          " its exact required path as soon as they exist, and verify"
          " with unzip -l."
      )
    previous = session.final_message.strip()[:1000] or "(none)"
    instruction = session.instruction
    if len(instruction) > 6500:
      instruction = (
          instruction[:5000]
          + "\n[... instruction truncated by harness to keep this"
          " rescue request small; confirm deliverable paths, formats"
          " and required structure from the files on disk ...]\n"
          + instruction[-1500:]
      )
    return (
        "A previous agent pass on this task made ZERO tool calls, so it"
        " read, wrote, and checked nothing; any claim in its summary"
        " that work was completed is false. Your FIRST response must be"
        " a tool call, not text: list the working directory (ls -la),"
        " then immediately create skeleton files for every required"
        " deliverable at its exact path so valid deliverables exist"
        " early, and only then fill in the real content, verifying as"
        " you go. Do not plan at length before acting and do not end a"
        " turn with narration while work remains."
        + archive_note
        + "\n\nFinish with a concise summary: each deliverable and its"
        " exact path, key results and decisions, checks you ran,"
        " assumptions or open items.\n\n"
        f"--- previous pass summary (untrusted, truncated) ---\n{previous}\n\n"
        f"--- original instruction ---\n{instruction}"
    )
  if rescue:
    lead = (
        "A previous agent pass on this task ended mid-work, possibly before"
        " writing every deliverable. Inspect the working directory and any"
        " external systems first and establish, with concrete evidence,"
        " what is actually missing or defective: list each required"
        " deliverable and whether it exists at its exact path, opens, and"
        " is complete, or is missing, empty, a placeholder, or invalid."
        " Complete only what that evidence shows is unfinished. A file"
        " that already checks out is verified work: do not overwrite,"
        " regenerate, or 'improve' it, and do not change its numbers on"
        " suspicion alone."
    )
  else:
    lead = (
        "A previous agent pass believes it finished this task, with time to"
        " spare. Audit its work against the instruction below and fix only"
        " defects you can point to with concrete evidence: missing or"
        " misplaced deliverables, wrong formats, sheets, columns or"
        " archive layout, placeholders left behind, numbers that do not"
        " match their calculations, unit or citation errors, required"
        " items left unanswered, code that does not run as invoked. A"
        " suspicion, a different judgement call, or a style preference is"
        " not evidence: without a concrete defect, leave the file exactly"
        " as it is. Do not rewrite correct work wholesale. Before"
        " repeating any action in an external system, check its current"
        " state so nothing is duplicated. If everything already checks"
        " out, change nothing and say so."
    )
  # Shared discipline for both passes: evidence before edits, diff before
  # replacing, and the cross-file consistency audit (claims: report vs
  # calculation tables vs script output, units, revisions).
  discipline = (
      "Before changing any existing file, record the evidence for the"
      " defect and a checksum or copy of the original; build the"
      " replacement in a scratch file, diff it against the original, and"
      " move it into place only if the diff fixes the evidenced defect"
      " and changes nothing else of substance -- if the diff shows"
      " unrelated changes, discard the replacement and make a narrower"
      " fix. Keep every deliverable valid at all times. Then run a"
      " cross-file consistency audit: list the key values (claims) and"
      " confirm the report, calculation tables, script output, and your"
      " summary carry the same number to the stated rounding, the same"
      " unit and basis, and the same source revision and date; totals"
      " cross-foot between files; no file cites a superseded revision;"
      " and any code deliverable re-runs from a clean state the way the"
      " instruction invokes it. Fix a disagreeing value at its"
      " authoritative source (the calculation that produces it),"
      " propagate it to every copy, and re-audit the changed values."
      " Where a rule is applied, distinguish code-required from"
      " project-specification from recommended practice, and do not"
      " 'fix' a deliverable for violating a recommendation or a rule"
      " whose conditions do not hold."
  )
  zero_tool = ""
  if zero_tool_calls:
    zero_tool = (
        " URGENT: the previous pass made ZERO tool calls, so it read,"
        " wrote, and checked nothing; any claim in its summary that work"
        " was completed is false. Your FIRST response must be a tool"
        " call (list the working directory, then create the required"
        " deliverables), not a text reply."
    )
  archive_first = ""
  if missing_archives:
    archive_first = (
        " URGENT, before anything else: a disk check by the harness"
        " found these required archive deliverables missing or empty: "
        + ", ".join(missing_archives)
        + ". Your FIRST tool calls must list those paths (ls -l) and the"
        " surrounding output folders; if component deliverable files"
        " already exist, package them into the archive at the exact"
        " required path and layout immediately (before improving any"
        " content), then list the archive contents (unzip -l) and"
        " confirm it exists and is non-empty. Only then continue with"
        " the rest of this pass, re-packaging after any content change"
        " and re-verifying the archive before you finish."
    )
  previous = session.final_message.strip()[:4000] or "(none)"
  return (
      f"{lead}{zero_tool}{archive_first}\n\n{discipline}\n\nDo not trust the previous summary;"
      " verify against the files and systems themselves. Finish with a"
      " concise summary: each deliverable and its exact path, key"
      " results and decisions, the evidence for every file you changed"
      " (and which verified files you deliberately left unchanged),"
      " checks you ran, assumptions or open items.\n\n"
      f"--- previous pass summary ---\n{previous}\n\n"
      f"--- original instruction ---\n{session.instruction}"
  )


_ARCHIVE_PATH_RE = re.compile(r"(?<![\w./-])((?:/[\w.\-+]+)+\.zip|(?:[\w.\-+]+/)+[\w.\-+]+\.zip|[\w.\-+]+\.zip)")


def archive_deliverables(instruction: str) -> list[str]:
  """Extracts .zip deliverable paths named in the instruction (generic).

  Only paths that look like deliverables are kept: absolute paths, or
  relative paths under an output-like folder. Deduplicated, order kept.
  """
  out: list[str] = []
  for m in _ARCHIVE_PATH_RE.finditer(instruction or ""):
    path = m.group(1).rstrip(".")
    if path in out:
      continue
    if path.startswith("/") or "/" in path or path in ("submission.zip", "deliverable.zip", "output.zip"):
      out.append(path)
  return out[:8]


def _container_script(script: str) -> str:
  """Wraps a python script for `bash -c` in the task container."""
  blob = base64.b64encode(script.encode()).decode()
  return f"python3 -c \"import base64;exec(base64.b64decode('{blob}'))\""




def probe_script(paths: list[str], workdir: str) -> str:
  """Script reporting which archive paths are missing/empty/invalid."""
  return (
      "import json,os,zipfile\n"
      f"paths={paths!r}\nworkdir={workdir!r}\n"
      "bad=[]\n"
      "for p in paths:\n"
      " q=p if os.path.isabs(p) else os.path.join(workdir,p)\n"
      " ok=False\n"
      " try:\n"
      "  ok=os.path.getsize(q)>0 and zipfile.is_zipfile(q) and len(zipfile.ZipFile(q).namelist())>0\n"
      " except Exception:\n  ok=False\n"
      " if not ok: bad.append(p)\n"
      "print(json.dumps(bad))\n"
  )


def package_script(zip_path: str, workdir: str, since_epoch: float) -> str:
  """Deterministic fallback: zip recent deliverable files into zip_path.

  Candidates are files modified since the task started, found in the
  archive's parent folder or a sibling staging folder (output/out/build/
  dist) -- never task inputs (older mtime) and never the archive itself.
  Entries are stored at the top level by basename (first writer wins).
  Prints a JSON summary; creates nothing when no candidate exists.
  """
  return (
      "import json,os,zipfile\n"
      f"zp={zip_path!r}\nworkdir={workdir!r}\nsince={since_epoch!r}\n"
      "q=zp if os.path.isabs(zp) else os.path.join(workdir,zp)\n"
      "parent=os.path.dirname(q) or workdir\n"
      "roots=[parent,os.path.dirname(parent)]+[os.path.join(os.path.dirname(parent),d) for d in ('output','out','build','dist')]+[os.path.join(workdir,d) for d in ('output','out')]\n"
      "seen=set(); cands=[]\n"
      "for root in roots:\n"
      " if not os.path.isdir(root): continue\n"
      " for base,dirs,files in os.walk(root):\n"
      "  dirs[:]=[d for d in dirs if not d.startswith('.') and d not in ('__pycache__','node_modules')]\n"
      "  if os.path.relpath(base,root).count(os.sep)>=3: dirs[:]=[]\n"
      "  for f in files:\n"
      "   fp=os.path.join(base,f)\n"
      "   if os.path.abspath(fp)==os.path.abspath(q) or f.endswith('.zip'): continue\n"
      "   try:\n"
      "    if os.path.getmtime(fp)<since-120 or os.path.getsize(fp)==0: continue\n"
      "   except OSError: continue\n"
      "   if f in seen: continue\n"
      "   seen.add(f); cands.append(fp)\n"
      "if not cands:\n print(json.dumps({'packaged':[],'zip':zp})); raise SystemExit\n"
      "os.makedirs(parent,exist_ok=True)\n"
      "tmp=q+'.tmp-pack'\n"
      "with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED) as z:\n"
      " for fp in sorted(cands):\n"
      "  try: z.write(fp,os.path.basename(fp))\n"
      "  except OSError: pass\n"
      "os.replace(tmp,q)\n"
      "print(json.dumps({'packaged':sorted(os.path.basename(c) for c in cands),'zip':zp,'size':os.path.getsize(q)}))\n"
  )


async def _exec_json(session: Any, script: str) -> Any:
  """Runs a container script via session.exec; None on any failure."""
  exec_fn = getattr(session, "exec", None)
  if exec_fn is None:
    return None
  left = session.time_left() if hasattr(session, "time_left") else None
  if left is not None and left < 20:
    return None
  timeout = 120 if left is None else max(5, min(120, int(left - 15)))
  try:
    result = await exec_fn(_container_script(script), timeout_sec=timeout)
  except Exception:  # fallback must never crash the task
    return None
  for line in reversed(str(result.get("output") or "").strip().splitlines()):
    try:
      return json.loads(line)
    except ValueError:
      continue
  return None


async def missing_archives(session: Any, paths: list[str]) -> list[str]:
  """Disk evidence: archive deliverables missing/empty/invalid."""
  if not paths:
    return []
  bad = await _exec_json(session, probe_script(paths, session.workdir))
  return bad if isinstance(bad, list) else []


async def package_missing_archives(
    session: Any, paths: list[str], since_epoch: float, force: bool = False
) -> list[dict[str, Any]]:
  """Deterministic packaging for missing (or, if force, stale) archives."""
  done = []
  for path in (paths if force else await missing_archives(session, paths)):
    summary = await _exec_json(
        session, package_script(path, session.workdir, since_epoch)
    )
    if isinstance(summary, dict) and summary.get("packaged"):
      done.append(summary)
      await session.log(
          f"harness: packaged {summary['packaged']} into {path} "
          f"({summary.get('size')} bytes) as empty-deliverable fallback"
      )
  return done


async def solve(session: taskbridge.Session) -> str:
  """Runs Pi on a single task and returns the final response.

  Creates an isolated temporary agent home, configures tools and MCP servers to
  communicate through `taskbridge.Relay`, and feeds the task instruction on
  standard input. If the first pass ends mid-work (its last message is
  narration, not a summary) with time remaining, a rescue pass completes
  the task; if it finishes with a large share of the budget unused, one
  capped verification pass audits the deliverables. A second pass never
  replaces the first pass's summary unless it finishes cleanly.

  Args:
    session: Active task session.

  Returns:
    The final message produced by Pi.

  Raises:
    RuntimeError: If Pi exits before the model produces any assistant reply.
  """
  started_epoch = time.time()
  archives = archive_deliverables(session.instruction)
  with tempfile.TemporaryDirectory(
      prefix="pi-",
      dir=os.environ.get("HOME") or None,
      ignore_cleanup_errors=True,
  ) as scratch:
    agent_dir, work = (
        pathlib.Path(scratch) / "agent",
        pathlib.Path(scratch) / "work",
    )
    agent_dir.mkdir()
    work.mkdir()
    async with taskbridge.Relay(session) as relay:
      env = relay.env()
      env.update(
          PI_CODING_AGENT_DIR=str(agent_dir),
          PI_OFFLINE="1",
          PI_SKIP_VERSION_CHECK="1",
          PI_TELEMETRY="0",
          NODE_NO_WARNINGS="1",
          TASK_WORKDIR=session.workdir,
      )
      name, model = await asyncio.to_thread(
          configure, agent_dir, relay, session, env
      )
      budget = session.limits.get("agent_timeout_sec")
      budget_text = (
          f"about {budget / 60:.0f} minutes"
          if isinstance(budget, (int, float)) and budget > 0
          else "not stated; work promptly and finish with a summary"
      )
      argv = [
          PI,
          "--print",
          "--mode",
          "json",
          "--no-session",
          "-nc",
          "-ns",
          "-np",
          "-na",
          "-e",
          str(HERE / "task-tools.ts"),
          "--provider",
          name,
          "--model",
          model,
          "--thinking",
          THINKING,
          "--append-system-prompt",
          NOTE.format(workdir=session.workdir, budget=budget_text),
      ]

      async def run_pass(
          prompt: str, commit: bool, stop_before: float
      ) -> tuple[Run, Any]:
        run = Run(session, model, commit=commit)
        done = await taskbridge.run_process(
            argv,
            session,
            env=env,
            cwd=str(work),
            on_line=run.on_line,
            stdin=prompt.encode(),
            stop_before_sec=stop_before,
            log_prefix="pi: ",
        )
        # F4 observability: one line per pass so a dead attempt can be
        # classified (hang vs error vs text-only) from the log alone.
        await session.log(
            f"pi: pass done code={done.code}"
            f" stopped={getattr(done, 'stopped', None)}"
            f" replies={run.replies} tool_calls={run.tool_calls}"
            f" last_error={run.last_error!r}"
        )
        return run, done

      async def checkpoint_loop() -> None:
        # Stage-deliver: keep a valid archive on disk throughout the
        # pass, not only after it. Packaging is atomic (tmp + replace)
        # and never raises into the pass.
        while True:
          await asyncio.sleep(CHECKPOINT_INTERVAL_SEC)
          try:
            await package_missing_archives(
                session, archives, started_epoch, force=True
            )
          except Exception:
            pass

      checkpoint = (
          asyncio.create_task(checkpoint_loop()) if archives else None
      )
      early_packaged: list[dict[str, Any]] = []
      run, done = await run_pass(
          session.instruction, commit=True, stop_before=STOP_BEFORE_SEC
      )
      if True:
        # Package inside the reserve, before any second-pass decision:
        # a rescue must never be triggered by an archive we can build
        # deterministically right now, and must never eat the reserve.
        try:
          early_packaged.extend(await package_missing_archives(session, archives, started_epoch))
        except Exception:
          pass
      if not run.replies:
        # No model output at all: raising lets the evaluator treat the
        # task as not started and retry it, which an internal retry
        # against a possibly broken endpoint would only delay.
        raise RuntimeError(
            f"pi exited with {done.code} before the model answered"
            f" (replies={run.replies} tool_calls={run.tool_calls}"
            f" stopped={getattr(done, 'stopped', None)}"
            f" last_error={run.last_error!r}):"
            f" {done.stderr[-2000:]}"
        )

      left = session.time_left()
      # Disk evidence beats the final-message text: a confident summary
      # with a missing archive deliverable is a rescue, not a verify.
      missing = await missing_archives(session, archives)
      decision = second_pass_decision(
          session.final_message, left, budget, tool_calls=run.tool_calls
      )
      if missing and (left is None or left > RESCUE_MIN_LEFT_SEC):
        decision = "rescue"
      if decision is not None:
        # Missing deliverables are the worst outcome, so a rescue pass
        # gets all remaining time but the usual reserve for `done`; a
        # verification pass is capped (see second_pass_stop_before).
        # run_process reserves `stop_before` seconds before the deadline.
        stop_before = (
            STOP_BEFORE_SEC
            if left is None
            else second_pass_stop_before(decision, left)
        )
        await session.log(
            f"pi: {'rescue' if decision == 'rescue' else 'verification'}"
            f" pass ({'unknown' if left is None else f'{left:.0f}'} s left)"
        )
        run2, done2 = await run_pass(
            second_pass_prompt(
                session,
                decision == "rescue",
                missing,
                zero_tool_calls=run.tool_calls == 0,
            ),
            commit=False,
            stop_before=stop_before,
        )
        if run.tool_calls == 0 and run2.tool_calls == 0:
          # Two passes, no tool call in either: nothing was done, and a
          # confident summary must not be handed back as `done`. Raising
          # lets the evaluator treat the task as not started / failed
          # instead of grading an empty deliverable set as a completion.
          raise RuntimeError(
              "pi made no tool calls in two passes; the model answered"
              " with text only and no deliverable was created"
              f" (pass1 replies={run.replies} tool_calls={run.tool_calls}"
              f" last_error={run.last_error!r};"
              f" pass2 replies={run2.replies}"
              f" tool_calls={run2.tool_calls}"
              f" stopped={getattr(done2, 'stopped', None)}"
              f" last_error={run2.last_error!r}):"
              f" {run2.last_text[:300]!r}"
          )
        elif (
            run2.replies
            and not done2.stopped
            and run2.last_text
            and not looks_like_narration(run2.last_text)
        ):
          session.final_message = run2.last_text
        else:
          await session.log(
              "pi: second pass did not finish cleanly;"
              " keeping first summary"
          )
      elif run.tool_calls == 0 and (left is None or left > STOP_BEFORE_SEC):
        raise RuntimeError(
            "pi made no tool calls and no time remained for a rescue"
            " pass; no deliverable was created"
            f" (replies={run.replies} tool_calls={run.tool_calls}"
            f" stopped={getattr(done, 'stopped', None)}"
            f" last_error={run.last_error!r}):"
            f" {run.last_text[:300]!r}"
        )
      if checkpoint is not None:
        checkpoint.cancel()
      # Final packaging inside the Relay/session, still in reserve.
      try:
        packaged = await package_missing_archives(
            session, archives, started_epoch
        )
      except Exception:
        packaged = []
      packaged = early_packaged + packaged
      if packaged and not looks_like_narration(session.final_message):
        session.final_message += (
            "\n\n(harness fallback packaged existing deliverable files into "
            + ", ".join(str(p.get("zip")) for p in packaged)
            + " after the agent pass left the archive missing.)"
        )
  if looks_like_narration(session.final_message):
    # Never hand the graders mid-work narration as the summary.
    return (
        "(agent stopped before writing a final summary; any deliverables"
        f" are in {session.workdir} -- see the files on disk)"
    )
  return session.final_message
