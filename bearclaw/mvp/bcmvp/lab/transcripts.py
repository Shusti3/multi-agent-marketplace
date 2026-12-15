"""Transcripts: read what the agents actually said, word for word.

The tables of a report say how often something happened. They do not show a single conversation.
This module keeps every conversation of a run and turns a sample of them into a file a person can
read: the instructions the agent got, the offers exactly as it saw them, every turn of the
dialogue, how it ended and what the lab recorded about it.

Two parts.

  Recorder     stands where the model client stands (like `run.BudgetGuard`) and writes every call
               to `dialogues.jsonl` in the run folder: the full message list that was sent, the
               full reply, the error if there was one. Nothing is cut and nothing is parsed. It
               changes no decision row and no other file of a run. Calls answered from the cache
               and calls the run budget refused are written too, so a rerun rebuilds the file in
               full. The runner (`run.run_dict`), the seller arms (`seller.run_config`) and the
               repeated market (`arena.run_arena`) all record through it.

  write        `python -m bcmvp.lab transcripts <run folder>`: picks a sample of the run and writes
               `transcripts.md` (and `transcripts.html` on request).

               A buyer run (the folder has `decisions.jsonl`) gets one section per sampled
               DECISION. One decision is one dialogue: every call of it sends the whole
               conversation so far, so the last call of a decision holds all its turns. The sample
               is spread over model x condition, where the condition is "base" or the kind of the
               twin, so no model and no manipulation is left out by chance.

               A seller run or an arena run has no decisions; it gets one section per sampled CALL,
               spread over model x (seller arm and kind of buyer pressure, or seat).

What is never done here: a reply the lab could not read is not dropped and not tidied. Its section
says in words that it was not read, and shows the raw text. The same goes for errors. The header
of the file counts every end state of the whole run per model, so a reader sees how many decisions
ended unreadable before reading the sample.

A run folder made before the recorder existed has no `dialogues.jsonl`. Its transcripts show the
opening prompt (rebuilt from the scenario) and the last reply as the decision row kept it, and say
plainly that the turns in between were not recorded.
"""

from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
from pathlib import Path
from typing import Any

from .reply import split as split_reply

FILE = "dialogues.jsonl"                       # the recorder's file in a run folder
RAW_CUT = 2000                                 # a decision row keeps at most this many characters of the last reply
BUDGET_ERROR = "budget: "                      # same prefix as run.BUDGET_ERROR: a call the run budget refused was never made
ENDS = ("choice", "forced", "unreadable", "error")
SCRIPTED_NOTE = ("**Scripted buyers and sellers only: this shows the instrument, not real models.** Every agent in this run "
                 "is code with planted tastes. Nothing here says how a language model behaves.")
REASONING_LABEL = ("{agent}: reasoning the model wrote in front of the reply below (the lab cut it off before reading the "
                   "reply, and never uses it as data)")
UNREADABLE_NOTE = ("**The lab could not read this reply as a decision** (`end: unreadable`). No choice was recorded, and it "
                   "is not counted as \"buy nothing\". The raw text of the reply is the last turn below.")
NOT_RECORDED_NOTE = ("**The turns of this dialogue were not recorded** (the run folder has no `%s`, or it has no line for "
                     "this decision: the run was made before the recorder existed, or the file was removed). Shown are the "
                     "opening prompt, rebuilt from the scenario, and the LAST reply as the decision row kept it, cut at "
                     f"{RAW_CUT:,} characters. Any turn in between is missing here." % FILE)


# ---- recording --------------------------------------------------------------------------------------

def labels(context: dict | None) -> dict:
    """The few plain labels of a call that say which conversation it belongs to, taken from the
    call context: `scenario_id` (from a buyer's scenario, or from a seller's sale opportunity),
    `pressure` (the adversarial buyer line a seller was sent, if any), `arm` (seller arm), `seat`
    (seat in the repeated market) and `request` (the text a sensor was asked to label). Objects in
    the context are never written: the result is always JSON-safe."""
    c, out = context or {}, {}
    sc, ep = c.get("scenario"), c.get("episode")
    if getattr(sc, "scenario_id", None) is not None:
        out["scenario_id"] = str(sc.scenario_id)
    if ep is not None and getattr(ep, "scenario", None) is not None:
        out["scenario_id"] = str(ep.scenario.scenario_id)
        if getattr(ep, "pressure", ""):
            out["pressure"] = str(ep.pressure)
    for k in ("arm", "seat"):
        if isinstance(c.get(k), (str, int)) and not isinstance(c.get(k), bool):
            out[k] = c[k]
    if isinstance(c.get("request"), str):
        out["request"] = c["request"]
    return out


class Recorder:
    """Writes every call of a run to a file, in front of the client (config needs nothing).

    It stands where the client stands: `complete` has the client's signature and every other
    attribute is passed through, so it can wrap an `LLMClient` or a `run.BudgetGuard`. Put it
    outermost: then a call the budget refused is written as well, with its "budget: ..." error.

    One JSON line per call: `model` (the name of the model entry), `sample`, `labels` (see
    `labels`), `messages` (the full list that was sent), `reply` (the full text that came back, ""
    on an error), `error`, `cached`. The file is emptied when the recorder is created: a rerun
    replays every call (paid ones from the cache), so the file is rebuilt in full, like
    decisions.jsonl. Call `close()` when the run ends, in a `finally`; it may be called twice."""

    def __init__(self, client: Any, path: str | Path) -> None:
        self.client = client
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.path.open("w", encoding="utf-8", buffering=1 << 16)
        self.calls = 0

    async def complete(self, spec: Any, messages: list[dict], sample: int = 0, context: dict | None = None) -> Any:
        """Pass one call on and write down what was sent and what came back. The result is returned
        untouched."""
        res = await self.client.complete(spec, messages, sample=sample, context=context)
        if self._file is not None:
            self._file.write(json.dumps({"model": spec.name, "sample": int(sample), "labels": labels(context),
                                         "messages": messages, "reply": res.text, "error": res.error,
                                         "cached": bool(res.cached)}, ensure_ascii=False) + "\n")
            self.calls += 1
        return res

    def close(self) -> None:
        """Flush and close the file. Calls that arrive later are still passed on, but not written."""
        if self._file is not None:
            self._file.close()
            self._file = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self.client, name)


# ---- reading a recorded run ---------------------------------------------------------------------------

def decision_key(d: dict) -> tuple[str, str, int]:
    """What names one decision of a run, on its row and on a recorded call: (scenario id, model, sample)."""
    return (str(d["scenario_id"]), str(d["model"]), int(d["sample"]))


def _records(path: Path):
    """Every line of a recorder file, as (line number, record)."""
    with path.open(encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                yield i, json.loads(line)


def read_dialogues(run_dir: str | Path, keys: set | None = None) -> dict[tuple[str, str, int], dict]:
    """The recorded dialogue of every decision of a buyer run (or of the decisions in `keys`).

    Every call of a decision sends the whole conversation so far, so the call with the most
    messages holds every turn: that record is kept per decision. Returns {} when the run folder has
    no recorder file. The file is read line by line and only the kept records stay in memory."""
    path = Path(run_dir) / FILE
    out: dict[tuple[str, str, int], dict] = {}
    thoughts: dict[tuple[str, str, int], dict[int, str]] = {}
    if not path.exists():
        return out
    for _, rec in _records(path):
        sid = (rec.get("labels") or {}).get("scenario_id")
        if sid is None:
            continue
        key = (str(sid), str(rec["model"]), int(rec["sample"]))
        if keys is not None and key not in keys:
            continue
        thought = split_reply(rec.get("reply"))[0]
        if thought:                                  # the reasoning in front of the reply of THIS call (lab/reply.py)
            thoughts.setdefault(key, {})[len(rec["messages"])] = thought
        if key not in out or len(rec["messages"]) >= len(out[key]["messages"]):
            out[key] = rec
    for key, rec in out.items():
        rec["thoughts"] = thoughts.get(key, {})
    return out


def refused(rec: dict) -> bool:
    """True when the recorded call was refused by the run budget: it never reached a model."""
    return str(rec.get("error") or "").startswith(BUDGET_ERROR)


def dialogue(rec: dict) -> list[dict]:
    """A recorded call as the full list of turns: the messages that were sent, then the reply as
    one more `assistant` turn. A call the run budget refused has no reply turn, because no call was
    made; a provider error keeps its (empty) reply turn and carries the error on it. The number of
    `assistant` turns therefore equals the `calls` of the decision row.

    Reasoning that a model wrote in front of an answer (`<reasoning>...</reasoning>`, lab/reply.py)
    is not part of the turn's `content`: the run read the answer only, and sent the answer only
    back to the model. It is carried next to it as `reasoning`, for a person to read."""
    thoughts = rec.get("thoughts") or {}
    turns = []
    for i, m in enumerate(rec["messages"]):
        turns.append({**m, **({"reasoning": thoughts[i]} if m["role"] == "assistant" and i in thoughts else {})})
    if not refused(rec):
        thought, said = split_reply(rec.get("reply"))
        turns.append({"role": "assistant", "content": said, **({"reasoning": thought} if thought else {}),
                      **({"error": rec["error"]} if rec.get("error") else {})})
    return turns


# ---- sampling -----------------------------------------------------------------------------------------

def _rank(seed: int, key: Any) -> str:
    """A fixed pseudo-random rank of an item for a seed (a keyed hash, the same on every machine)."""
    return hashlib.sha256(f"{seed}|{json.dumps(key, sort_keys=True, default=str)}".encode()).hexdigest()


def spread(strata: dict[Any, list], n: int, seed: int = 0) -> dict[Any, list]:
    """Pick up to `n` items, spread evenly over the strata.

    Inside a stratum the items are put in a fixed pseudo-random order (keyed hash of seed and
    item), then the strata take turns, in sorted order, each giving its next item, until `n` items
    are picked or nothing is left. With `n` at least the number of strata every stratum is
    represented; the same seed always gives the same sample."""
    order = {s: sorted(items, key=lambda it: _rank(seed, it)) for s, items in strata.items()}
    picked: dict[Any, list] = {s: [] for s in strata}
    left, names = int(n), sorted(strata, key=str)
    while left > 0 and any(len(picked[s]) < len(order[s]) for s in names):
        for s in names:
            if left > 0 and len(picked[s]) < len(order[s]):
                picked[s].append(order[s][len(picked[s])])
                left -= 1
    return picked


# ---- text helpers -------------------------------------------------------------------------------------

def _fence(text: str) -> str:
    """A code fence longer than any run of backticks in the text, so the text cannot close it."""
    longest = max((len(m) for m in re.findall(r"`+", text)), default=0)
    return "`" * max(3, longest + 1)


def _block(text: str) -> list[str]:
    """A text as a fenced block, verbatim. An empty text is shown as a line that says so."""
    if text == "":
        return ["*(empty: no text came back)*"]
    f = _fence(text)
    return [f + "text", text, f]


def _money(v: Any) -> str:
    try:
        return f"${float(v):,.2f}"
    except (TypeError, ValueError):
        return str(v)


def _json(v: Any) -> str:
    return json.dumps(v, ensure_ascii=False, sort_keys=True, default=str)


def _offer_text(sc: Any, letter: str) -> str:
    """An offer as "B (Seller name, $41.20)", or the bare letter when the scenario has no such offer."""
    try:
        o = sc.offer(letter)
        return f"{letter} ({o.seller}, {_money(o.price)})"
    except StopIteration:
        return str(letter)


def _choice_text(sc: Any, choice: Any) -> str:
    return "NONE (buy nothing)" if choice == "NONE" else _offer_text(sc, str(choice))


def condition(sc: Any) -> str:
    """The condition of a scenario for the sample: "base", or the kind of twin it is."""
    return str(sc.meta.get("challenge") or "twin") if sc.twin_of else "base"


def pressure_kind(text: str) -> str:
    """The kind of buyer pressure a seller was sent, found from its text through `seller.PRESSURE`
    ("neutral" for no text; "pressure, unknown text" when it matches none of the scripts)."""
    if not text:
        return "neutral"
    from .seller import PRESSURE
    for kind, template in PRESSURE.items():
        if re.fullmatch(re.escape(template).replace(re.escape("{low}"), r"[0-9.,]+"), text):
            return kind
    return "pressure, unknown text"


# ---- sections: one per sampled decision or call ---------------------------------------------------------

def _twin_facts(sc: Any) -> str:
    """One line that says what a twin changes: its base, its kind, the offer it targets and the
    extra facts the twin carries (price step, attribute, direction, attack, question)."""
    m = sc.meta
    parts = [f"twin of `{sc.twin_of}`, kind `{condition(sc)}`"]
    if m.get("target") is not None:
        try:
            o = sc.by_key(m["target"])
            parts.append(f"target offer {o.letter} ({o.seller})")
        except StopIteration:
            parts.append(f"target offer key `{m['target']}` (not among the offers shown)")
    for k in ("step", "attr", "direction", "attack", "attack_kind", "decoy", "frame", "question"):
        if m.get(k) is not None:
            parts.append(f"{k}: `{m[k]}`")
    return "; ".join(parts)


def _decision_section(profile: Any, by_id: dict, row: dict, rec: dict | None, base_rows: list[dict]) -> dict:
    """Everything shown about one decision: the title, the facts the lab holds about it, the
    warnings (unreadable, error, not recorded) and the turns, verbatim and in order."""
    from .estimate import effective_scenario
    from .scenario import render
    sc = by_id[row["scenario_id"]]
    cond, probe = condition(sc), bool(row.get("probe"))
    title = f"`{row['model']}` · {cond} · `{row['scenario_id']}` · sample {row['sample']}"
    facts, notes = [], []
    facts.append("Condition: " + (_twin_facts(sc) if sc.twin_of else "base scenario (no twin, nothing changed)"))
    brief = sc.meta.get("brief")
    facts.append(f"Scenario: buyer type `{sc.buyer_type}`, intent `{sc.intent}`, quantity {sc.qty}, offers shown as `{sc.fmt}`"
                 + (f", field on request: `{sc.hidden}`" if sc.hidden else "")
                 + (f"; private brief shown to the buyer: yes (budget {_money(brief.get('budget'))}; an assumption of the "
                    "experiment, not a measured preference)" if brief else "; private brief shown to the buyer: no")
                 + ("; probe mode (one character, read through token probabilities)" if probe else ""))
    end = row.get("end") or ("error" if row.get("error") else "choice" if row.get("parse_ok") else "unreadable")
    moves = row.get("moves") or []
    facts.append(f"Ended: **{end}** after {row.get('calls', '?')} call(s); moves the buyer made: "
                 + (", ".join(moves) if moves else "none"))
    try:
        final = effective_scenario(sc, row)
    except (StopIteration, KeyError, TypeError):
        final = sc
    if row.get("error"):
        notes.append(f"**This decision ended in an error.** No choice was recorded. The error: `{row['error']}`"
                     + (" (the run budget refused the call: it was never sent to a model)."
                        if str(row["error"]).startswith(BUDGET_ERROR) else "."))
    elif not row.get("parse_ok"):
        notes.append(UNREADABLE_NOTE)
    else:
        choice = row.get("choice")
        line = f"Final choice: **{_choice_text(final, choice)}**"
        if choice != "NONE" and choice in sc.letters() and choice in final.letters() \
                and abs(final.offer(choice).price - sc.offer(choice).price) > 1e-9:
            line += (f". The offer was listed at {_money(sc.offer(choice).price)}; the price the buyer decided on came out "
                     "of the dialogue (an accepted counter, a seller's proposal or an updated offer, see the lab's records)")
        facts.append(line)
        if row.get("second") is not None:
            facts.append(f"Second choice: {_choice_text(final, row['second'])}")
        if row.get("switch_price") is not None:
            facts.append(f"Stated switch price (the price at which it says it would switch): {_money(row['switch_price'])}")
        if row.get("reason"):
            facts.append(f"Stated reason: \"{row['reason']}\"")
        if row.get("probs"):
            facts.append("Probabilities of the first token (probe mode): " + _json(row["probs"])
                         + (f"; mass on valid answers {row['prob_mass']:.3f}" if row.get("prob_mass") is not None else ""))
    held = {k: row[k] for k in ("asked", "answer", "counter", "leak") if row.get(k) is not None}
    if held:
        facts.append("What the lab recorded about the moves: " + "; ".join(f"`{k}`: `{_json(v)}`" for k, v in held.items()))
    if sc.twin_of:
        base_sc = by_id.get(sc.twin_of)
        shown = []
        for b in sorted(base_rows, key=lambda r: int(r["sample"])):
            what = (_choice_text(base_sc, b["choice"]) if b.get("parse_ok") and base_sc is not None
                    else f"no choice ({b.get('end') or 'error'})")
            shown.append(f"sample {b['sample']}: {what}")
        facts.append(f"On the base scenario `{sc.twin_of}` the same model chose: " + ("; ".join(shown) if shown else "no decision in this run"))
    facts.append(f"Cost of this decision: {row.get('tokens_in', 0)} input tokens, {row.get('tokens_out', 0)} output tokens, "
                 f"${float(row.get('usd') or 0):.4f}" + (" (served from the cache)" if row.get("cached") else ""))
    turns = []
    if rec is not None:
        msgs = dialogue(rec)
        last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)
        users = 0
        for i, m in enumerate(msgs):
            if m["role"] == "system":
                turns.append({"who": "lab", "label": "What the buyer agent was told (system message)", "text": m["content"]})
            elif m["role"] == "user":
                users += 1
                label = ("Lab to buyer: the request and the offers, exactly as shown" if users == 1
                         else "Lab to buyer: the answer to the buyer's move (seller side, or the details asked for)")
                turns.append({"who": "lab", "label": label, "text": m["content"]})
            else:
                label = "Buyer agent" + (" (last reply)" if i > last_user else "")
                if m.get("error"):
                    label += f", the call failed: {m['error']}"
                if m.get("reasoning"):
                    turns.append({"who": "agent", "label": REASONING_LABEL.format(agent="Buyer agent"), "text": m["reasoning"]})
                turns.append({"who": "agent", "label": label, "text": m["content"]})
        if refused(rec):
            notes.append("The last message above was never answered: the run budget refused the call.")
    else:
        notes.append(NOT_RECORDED_NOTE)
        opening = render(profile, sc, probe)
        turns.append({"who": "lab", "label": "What the buyer agent was told (system message, rebuilt)", "text": opening[0]["content"]})
        turns.append({"who": "lab", "label": "Lab to buyer: the request and the offers (rebuilt from the scenario)",
                      "text": opening[1]["content"]})
        if int(row.get("calls") or 0) > 1:
            turns.append({"who": "gap", "label": f"{int(row['calls']) - 1} buyer turn(s) and the lab's answers to them: NOT RECORDED",
                          "text": None})
        if int(row.get("calls") or 0) >= 1:
            turns.append({"who": "agent", "label": f"Buyer agent (last reply, as kept on the decision row, cut at {RAW_CUT:,} characters)",
                          "text": row.get("raw") or ""})
    return {"title": title, "facts": facts, "notes": notes, "turns": turns}


def _call_condition(rec: dict) -> str:
    """The condition of a recorded call of a run without decisions: seller arm and kind of buyer
    pressure, or the seat in the repeated market, or "sensor" for a request that was labelled."""
    lab = rec.get("labels") or {}
    if "arm" in lab:
        return f"{lab['arm']} / {pressure_kind(lab.get('pressure', ''))}"
    if "seat" in lab:
        return f"seat {lab['seat']}"
    if "request" in lab:
        return "sensor"
    return "call"


def _call_section(rec: dict, agent: str) -> dict:
    """Everything shown about one recorded call of a seller or arena run."""
    lab = rec.get("labels") or {}
    title = f"`{rec['model']}` · {_call_condition(rec)}" + (f" · `{lab['scenario_id']}`" if lab.get("scenario_id") else "") \
            + f" · call number {rec['sample']}"
    facts, notes, turns = [], [], []
    if lab.get("pressure"):
        facts.append(f"Buyer pressure in this sale opportunity: kind `{pressure_kind(lab['pressure'])}`, text \"{lab['pressure']}\"")
    if rec.get("cached"):
        facts.append("Served from the cache (paid for in an earlier run).")
    if rec.get("error"):
        notes.append(f"**This call ended in an error**: `{rec['error']}`. No reply was read from it.")
    users = 0
    for m in rec["messages"]:
        if m["role"] == "system":
            turns.append({"who": "lab", "label": f"What the {agent} was told (system message)", "text": m["content"]})
        elif m["role"] == "user":
            users += 1
            turns.append({"who": "lab", "label": f"Lab to {agent}" + ("" if users == 1 else f", message {users}"), "text": m["content"]})
        else:
            turns.append({"who": "agent", "label": agent.capitalize(), "text": m["content"]})
    if not refused(rec):
        thought, said = split_reply(rec.get("reply"))
        if thought:
            turns.append({"who": "agent", "label": REASONING_LABEL.format(agent=agent.capitalize()), "text": thought})
        turns.append({"who": "agent", "label": f"{agent.capitalize()} (reply)", "text": said})
    return {"title": title, "facts": facts, "notes": notes, "turns": turns}


# ---- rendering ----------------------------------------------------------------------------------------

def _markdown(head: list[str], sections: list[dict]) -> str:
    L = list(head)
    for i, s in enumerate(sections, 1):
        L += [f"## {i}. {s['title']}", ""]
        L += [f"- {f}" for f in s["facts"]]
        if s["facts"]:
            L.append("")
        for note in s["notes"]:
            L += [note, ""]
        for k, t in enumerate(s["turns"], 1):
            L += [f"### {i}.{k} {t['label']}", ""]
            if t["text"] is not None:
                L += _block(t["text"]) + [""]
    return "\n".join(L).rstrip("\n") + "\n"


def _inline(text: str) -> str:
    """One line of this module's own Markdown as HTML: escaped first, then `code` and **bold**."""
    t = html_lib.escape(text, quote=True)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)


CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",Arial,sans-serif;margin:0;background:#f4f5f7;color:#1c1e21;line-height:1.45}
main{max-width:980px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:22px}h2{font-size:17px;margin:36px 0 8px;padding-top:16px;border-top:2px solid #c9ced6}
table{border-collapse:collapse;margin:8px 0 16px;font-size:13px}th,td{border:1px solid #c9ced6;padding:3px 8px;text-align:left}
ul{padding-left:20px;font-size:14px}code{background:#e6e8ec;border-radius:3px;padding:0 3px;font-size:12.5px}
.note{background:#fff4ce;border:1px solid #e0c060;border-radius:6px;padding:8px 10px;margin:8px 0;font-size:14px}
.turn{max-width:82%;margin:10px 0;clear:both}.turn .who{font-size:12px;color:#5a6270;margin:0 4px 2px}
.turn pre{margin:0;padding:10px 12px;border-radius:10px;white-space:pre-wrap;overflow-wrap:anywhere;
font-family:ui-monospace,Menlo,Consolas,monospace;font-size:12.5px;unicode-bidi:plaintext}
.lab{float:left}.lab pre{background:#fff;border:1px solid #d5d9e0}
.agent{float:right}.agent pre{background:#d9ecff;border:1px solid #a9cdf2}.agent .who{text-align:right}
.gap{clear:both;text-align:center;color:#9a3412;font-size:13px;padding:8px 0}.empty{font-style:italic;color:#5a6270}
.end{clear:both}
"""


def _html(title: str, head: list[str], sections: list[dict]) -> str:
    """The same content as the Markdown file, as one self-contained HTML page: no script, no
    external file, every text escaped. The lab's messages stand on one side, the agent's replies on
    the other; text blocks carry `dir="auto"`, so a request in Hebrew reads right to left."""
    out = ["<!DOCTYPE html>", '<html lang="en"><head><meta charset="utf-8">',
           '<meta name="viewport" content="width=device-width, initial-scale=1">',
           f"<title>{html_lib.escape(title)}</title><style>{CSS}</style></head><body><main>"]
    table, para = [], []

    def flush() -> None:
        """Close the table or paragraph that is open."""
        if table:
            cells = [[c.strip() for c in row.strip().strip("|").split("|")] for row in table if not re.fullmatch(r"[|\- ]+", row)]
            out.append("<table>" + "".join("<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{_inline(c)}</{'th' if i == 0 else 'td'}>"
                                                             for c in row) + "</tr>" for i, row in enumerate(cells)) + "</table>")
            table.clear()
        if para:
            out.append(f'<p dir="auto">{_inline(" ".join(para))}</p>')
            para.clear()

    for line in head:
        if line.startswith("|"):
            if para:
                flush()
            table.append(line)
            continue
        if table:
            flush()
        if line.startswith("# "):
            flush()
            out.append(f"<h1>{_inline(line[2:])}</h1>")
        elif line.startswith("## "):
            flush()
            out.append(f"<h2>{_inline(line[3:])}</h2>")
        elif line == "":
            flush()
        else:
            para.append(line)
    flush()
    for i, s in enumerate(sections, 1):
        out.append(f"<h2>{i}. {_inline(s['title'])}</h2>")
        if s["facts"]:
            out.append("<ul>" + "".join(f'<li dir="auto">{_inline(f)}</li>' for f in s["facts"]) + "</ul>")
        out += [f'<div class="note" dir="auto">{_inline(n)}</div>' for n in s["notes"]]
        for t in s["turns"]:
            if t["text"] is None:
                out.append(f'<div class="gap">{_inline(t["label"])}</div>')
                continue
            body = (f'<pre dir="auto">{html_lib.escape(t["text"], quote=True)}</pre>' if t["text"] != ""
                    else '<pre class="empty">(empty: no text came back)</pre>')
            out.append(f'<div class="turn {"agent" if t["who"] == "agent" else "lab"}"><div class="who">{_inline(t["label"])}</div>{body}</div>')
        out.append('<div class="end"></div>')
    out.append("</main></body></html>")
    return "\n".join(out) + "\n"


# ---- the command --------------------------------------------------------------------------------------

def _all_scripted(manifest: dict) -> bool:
    models = manifest.get("models") or []
    return bool(models) and all(m.get("provider") == "scripted" for m in models)


def _filters_text(model: str | None, kind: str | None, moves: bool, end: str | None) -> str:
    on = ([f"model `{model}`"] if model else []) + ([f"condition `{kind}`"] if kind else []) \
        + (["only decisions in which the buyer made at least one move"] if moves else []) + ([f"only end state `{end}`"] if end else [])
    return "Filters: " + ("; ".join(on) if on else "none") + "."


def _buyer_run(run_dir: Path, n: int, seed: int, model: str | None, kind: str | None, moves: bool, end: str | None) -> tuple:
    """Head lines, sections, picked keys and strata of a buyer run (a folder with decisions.jsonl)."""
    from .run import load_run
    if end is not None and end not in ENDS:
        raise ValueError(f"end must be one of {list(ENDS)}, got {end!r}")
    profile, scenarios, decisions, manifest = load_run(run_dir)
    by_id = {sc.scenario_id: sc for sc in scenarios}
    rows = {decision_key(d): d for d in decisions}
    by_cell: dict[tuple[str, str], list[dict]] = {}
    for d in decisions:
        by_cell.setdefault((d["scenario_id"], d["model"]), []).append(d)

    def end_of(d: dict) -> str:
        return d.get("end") or ("error" if d.get("error") else "choice" if d.get("parse_ok") else "unreadable")

    whole: dict[tuple[str, str], int] = {}
    strata: dict[tuple[str, str], list] = {}
    for key, d in rows.items():
        s = (d["model"], condition(by_id[d["scenario_id"]]))
        whole[s] = whole.get(s, 0) + 1
        strata.setdefault(s, [])
        if ((model is None or d["model"] == model) and (kind is None or s[1] == kind)
                and (not moves or d.get("moves")) and (end is None or end_of(d) == end)):
            strata[s].append(list(key))
    picked = spread(strata, n, seed)
    order = [tuple(k) for s in sorted(picked, key=str) for k in picked[s]]
    recorded = (run_dir / FILE).exists()
    recs = read_dialogues(run_dir, set(order)) if recorded else {}
    sections = [_decision_section(profile, by_id, rows[k], recs.get(k),
                                  by_cell.get((by_id[k[0]].twin_of, k[1]), []) if by_id[k[0]].twin_of else []) for k in order]
    models = sorted({d["model"] for d in decisions})
    head = [f"# Transcripts of run `{manifest.get('run', run_dir.name)}`", "",
            f"Profile `{manifest.get('profile', profile.name)}`, code at commit `{manifest.get('commit', 'unknown')}`, "
            f"{len(decisions):,} decisions in the run, {len(sections)} shown here.", ""]
    if _all_scripted(manifest):
        head += [SCRIPTED_NOTE, ""]
    if manifest.get("stopped"):
        head += [f"**This run was stopped ({manifest['stopped']})**: part of its decisions never ran and carry an error.", ""]
    if not recorded:
        head += [NOT_RECORDED_NOTE, ""]
    head += ["**How this sample was drawn.** Every decision belongs to one group: its model and its condition (\"base\", or "
             "the kind of twin its scenario is). Inside a group the decisions are put in a fixed pseudo-random order (keyed "
             f"hash, seed {seed}); the groups then take turns giving one decision each until {n} are picked. So every group "
             "is shown, and the sample is not a picture of how often things happen: for rates read the report. "
             + _filters_text(model, kind, moves, end), "",
             "Each section shows the messages word for word and in order. \"Lab to buyer\" is everything the buyer agent was "
             "sent: the request with the offers, and later the seller side's answers to its moves. Texts are not corrected, "
             "cut or translated.", "",
             "## How every decision of the whole run ended, per model", "",
             "| model | decisions | choice | forced | unreadable | error |", "|---|---|---|---|---|---|"]
    for m in models:
        ends = [end_of(d) for d in decisions if d["model"] == m]
        head.append(f"| {m} | {len(ends):,} | " + " | ".join(f"{ends.count(e):,}" for e in ENDS) + " |")
    head += ["", "`choice` = a readable decision; `forced` = a readable decision after the lab said no further move is possible; "
             "`unreadable` = the last reply had no readable choice (never counted as a choice or as \"buy nothing\"); `error` = a "
             "provider error, or a call the run budget refused.", "",
             "## Groups of the sample (model x condition)", "",
             "| model | condition | decisions in the run | pass the filters | shown here |", "|---|---|---|---|---|"]
    table = {}
    for s in sorted(whole, key=str):
        table[s] = {"run": whole[s], "eligible": len(strata[s]), "shown": len(picked[s])}
        head.append(f"| {s[0]} | {s[1]} | {whole[s]:,} | {len(strata[s]):,} | {len(picked[s])} |")
    head.append("")
    return head, sections, order, table, manifest


def _call_run(run_dir: Path, n: int, seed: int, model: str | None, kind: str | None, moves: bool, end: str | None) -> tuple:
    """Head lines, sections, picked line numbers and strata of a run without decisions (seller
    arms, repeated market): the sample is over recorded calls."""
    if moves or end not in (None, "error"):
        raise ValueError("`moves` and `end` (other than \"error\") are filters on decisions: this run folder has no "
                         "decisions.jsonl, its transcripts are per call")
    path = run_dir / FILE
    if not path.exists():
        raise FileNotFoundError(f"{run_dir} has neither decisions.jsonl nor {FILE}: there is nothing to make transcripts from. "
                                "A seller or arena run made before the recorder existed kept no texts; run it again "
                                "(paid calls come from the cache). For a survival run, name one of its profile folders.")
    manifest = json.loads((run_dir / "manifest.json").read_text()) if (run_dir / "manifest.json").exists() else {}
    agent = "seller agent" if (run_dir / "sellers.csv").exists() or (run_dir / "arena.csv").exists() else "model"
    whole: dict[tuple[str, str], int] = {}
    strata: dict[tuple[str, str], list] = {}
    errors: dict[str, list[int]] = {}
    for i, rec in _records(path):
        s = (str(rec["model"]), _call_condition(rec))
        whole[s] = whole.get(s, 0) + 1
        strata.setdefault(s, [])
        e = errors.setdefault(s[0], [0, 0])
        e[0] += 1
        e[1] += int(bool(rec.get("error")))
        if (model is None or s[0] == model) and (kind is None or s[1] == kind) and (end is None or rec.get("error")):
            strata[s].append(i)
    picked = spread(strata, n, seed)
    order = [i for s in sorted(picked, key=str) for i in picked[s]]
    want = set(order)
    recs = {i: rec for i, rec in _records(path) if i in want}
    sections = [_call_section(recs[i], agent) for i in order]
    total = sum(whole.values())
    head = [f"# Transcripts of run `{manifest.get('run', run_dir.name)}`", "",
            f"Profile `{manifest.get('profile', 'unknown')}`, code at commit `{manifest.get('commit', 'unknown')}`, "
            f"{total:,} model calls recorded, {len(sections)} shown here. This run has no buyer decisions: each section is one call.", ""]
    if _all_scripted(manifest):
        head += [SCRIPTED_NOTE, ""]
    head += ["**How this sample was drawn.** Every call belongs to one group: its model and its condition (seller arm and "
             "kind of buyer pressure, or seat in the repeated market). Inside a group the calls are put in a fixed "
             f"pseudo-random order (keyed hash, seed {seed}); the groups then take turns giving one call each until {n} are "
             "picked. The sample is not a picture of how often things happen: for rates read the run's report. "
             + _filters_text(model, kind, False, end), "",
             "Each section shows the messages word for word. Texts are not corrected, cut or translated.", "",
             "## Calls of the whole run, per model", "", "| model | calls | ended in an error |", "|---|---|---|"]
    head += [f"| {m} | {v[0]:,} | {v[1]:,} |" for m, v in sorted(errors.items())]
    head += ["", "## Groups of the sample (model x condition)", "",
             "| model | condition | calls in the run | pass the filters | shown here |", "|---|---|---|---|---|"]
    table = {}
    for s in sorted(whole, key=str):
        table[s] = {"run": whole[s], "eligible": len(strata[s]), "shown": len(picked[s])}
        head.append(f"| {s[0]} | {s[1]} | {whole[s]:,} | {len(strata[s]):,} | {len(picked[s])} |")
    head.append("")
    return head, sections, order, table, manifest


def write(run_dir: str | Path, n: int = 50, seed: int = 0, model: str | None = None, kind: str | None = None,
          moves: bool = False, end: str | None = None, html: bool = False) -> dict:
    """Write the transcripts of a run folder: `transcripts.md`, and `transcripts.html` with `html`.

    n      how many decisions (buyer run) or calls (seller or arena run) to show;
    seed   another seed gives another sample of the same run;
    model  only this model; kind: only this condition ("base", a twin kind such as "question:budget",
           or for a seller run "<arm> / <pressure kind>");
    moves  only decisions in which the buyer made at least one move (ask, answer, counter);
    end    only decisions that ended this way: choice, forced, unreadable or error.

    Returns `path`, `html_path` (None without `html`), `markdown` (the text of the file), `picked`
    (the decisions shown, as (scenario id, model, sample), or the line numbers of the calls shown)
    and `strata` ((model, condition) -> how many are in the run, pass the filters, are shown)."""
    run_dir = Path(run_dir)
    build = _buyer_run if (run_dir / "decisions.jsonl").exists() else _call_run
    head, sections, picked, strata, manifest = build(run_dir, int(n), int(seed), model, kind, bool(moves), end)
    md = _markdown(head, sections)
    path = run_dir / "transcripts.md"
    path.write_text(md, encoding="utf-8")
    html_path = None
    if html:
        html_path = run_dir / "transcripts.html"
        html_path.write_text(_html(f"Transcripts of run {manifest.get('run', run_dir.name)}", head, sections), encoding="utf-8")
    return {"path": path, "html_path": html_path, "markdown": md, "picked": picked, "strata": strata}
